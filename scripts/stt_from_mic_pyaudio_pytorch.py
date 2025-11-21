# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "julius",
#     "moshi==0.2.11",
#     "pyaudio",
#     "torch",
# ]
# ///

"""Example of streaming STT from microphone using pyaudio.

This script demonstrates how to:
1. Capture audio from microphone using pyaudio
2. Resample to the model's required sample rate (24kHz)
3. Split audio into chunks of the correct frame size
4. Feed chunks to the STT model in streaming mode
"""

import argparse
import math
import queue
import threading
import time

import julius
import moshi.models
import numpy as np
import pyaudio
import torch


def audio_callback(in_data, frame_count, time_info, status_flags, audio_queue):
    """Callback function for pyaudio stream.
    
    This runs in a separate thread and puts audio data into a queue.
    """
    audio_queue.put(in_data)
    return (None, pyaudio.paContinue)


def capture_audio_pyaudio(
    sample_rate: int,
    chunk_size: int,
    audio_queue: queue.Queue,
    device_index: int = None,
):
    """Capture audio from microphone using pyaudio.
    
    Args:
        sample_rate: Sample rate for audio capture (Hz)
        chunk_size: Number of frames per buffer (samples)
        audio_queue: Queue to put captured audio data
        device_index: Optional device index (None = default)
    
    Returns:
        pyaudio.Stream object
    """
    p = pyaudio.PyAudio()
    
    # Open audio stream
    stream = p.open(
        format=pyaudio.paFloat32,
        channels=1,  # Mono
        rate=sample_rate,
        input=True,
        frames_per_buffer=chunk_size,
        stream_callback=lambda *args: audio_callback(*args, audio_queue),
        input_device_index=device_index,
    )
    
    return stream, p


def main(args):
    # Load model
    if args.vad and args.hf_repo is None:
        args.hf_repo = "kyutai/stt-1b-en_fr-candle"
    
    info = moshi.models.loaders.CheckpointInfo.from_hf_repo(
        args.hf_repo,
        moshi_weights=args.moshi_weight,
        mimi_weights=args.mimi_weight,
        tokenizer=args.tokenizer,
        config_path=args.config_path,
    )
    
    mimi = info.get_mimi(device=args.device)
    tokenizer = info.get_text_tokenizer()
    lm = info.get_moshi(device=args.device, dtype=torch.bfloat16)
    lm_gen = moshi.models.LMGen(lm, temp=0, temp_text=0.0)
    
    # Model audio requirements
    model_sample_rate = mimi.sample_rate  # Typically 24000 Hz
    model_frame_size = mimi.frame_size  # Typically 480 samples (24kHz / 50Hz frame_rate)
    model_frame_rate = mimi.frame_rate  # Typically 50 Hz
    
    print(f"Model requirements:")
    print(f"  Sample rate: {model_sample_rate} Hz")
    print(f"  Frame size: {model_frame_size} samples")
    print(f"  Frame rate: {model_frame_rate} Hz")
    
    # Audio capture setup
    # We'll capture at the model's sample rate to avoid resampling overhead
    capture_sample_rate = model_sample_rate
    
    # Chunk size: Use a multiple of frame_size for efficiency
    # Using 4 frames = 1920 samples (80ms at 24kHz) - same as MLX example
    frames_per_chunk = model_frame_size * 4
    capture_chunk_size = frames_per_chunk
    
    print(f"\nAudio capture setup:")
    print(f"  Capture sample rate: {capture_sample_rate} Hz")
    print(f"  Capture chunk size: {capture_chunk_size} samples ({1000*capture_chunk_size/capture_sample_rate:.1f}ms)")
    
    # Queue for audio data from pyaudio callback
    audio_queue = queue.Queue()
    
    # Start audio capture
    print("\nStarting microphone capture...")
    print("Press Ctrl+C to stop")
    
    stream, pyaudio_instance = capture_audio_pyaudio(
        sample_rate=capture_sample_rate,
        chunk_size=capture_chunk_size,
        audio_queue=audio_queue,
        device_index=args.device_index,
    )
    
    stream.start_stream()
    
    # Buffer to accumulate audio until we have enough for a frame
    audio_buffer = torch.zeros((1, 1, 0), dtype=torch.float32, device=args.device)
    
    # Silence prefix (optional, for better initial transcription)
    audio_silence_prefix_seconds = info.stt_config.get(
        "audio_silence_prefix_seconds", 1.0
    )
    n_prefix_chunks = int(
        math.ceil(audio_silence_prefix_seconds * model_frame_rate)
    )
    silence_chunk = torch.zeros(
        (1, 1, model_frame_size), dtype=torch.float32, device=args.device
    )
    
    last_print_was_vad = False
    
    try:
        # Initialize streaming mode
        with mimi.streaming(1), lm_gen.streaming(1):
            # Send silence prefix
            for _ in range(n_prefix_chunks):
                audio_tokens = mimi.encode(silence_chunk)
                if args.vad:
                    text_tokens, vad_heads = lm_gen.step_with_extra_heads(
                        audio_tokens
                    )
                else:
                    text_tokens = lm_gen.step(audio_tokens)
            
            # Process audio chunks from microphone
            while True:
                # Get audio data from queue (blocking)
                raw_audio = audio_queue.get()
                
                # Convert bytes to numpy array, then to torch tensor
                audio_chunk = np.frombuffer(raw_audio, dtype=np.float32)
                audio_chunk = torch.from_numpy(audio_chunk).to(args.device)
                
                # Reshape to (1, 1, samples) format expected by mimi
                audio_chunk = audio_chunk.unsqueeze(0).unsqueeze(0)
                
                # Add to buffer
                audio_buffer = torch.cat([audio_buffer, audio_chunk], dim=-1)
                
                # Process complete frames
                while audio_buffer.shape[-1] >= model_frame_size:
                    # Extract one frame
                    frame = audio_buffer[:, :, :model_frame_size]
                    audio_buffer = audio_buffer[:, :, model_frame_size:]
                    
                    # Encode audio frame
                    audio_tokens = mimi.encode(frame)
                    
                    # Generate text tokens
                    if args.vad:
                        text_tokens, vad_heads = lm_gen.step_with_extra_heads(
                            audio_tokens
                        )
                        if vad_heads:
                            pr_vad = vad_heads[2][0, 0, 0].cpu().item()
                            if pr_vad > 0.5 and not last_print_was_vad:
                                print("\n[end of turn detected]")
                                last_print_was_vad = True
                    else:
                        text_tokens = lm_gen.step(audio_tokens)
                    
                    # Decode and print text tokens
                    text_token = text_tokens[0, 0, 0].cpu().item()
                    if text_token not in (0, 3):  # Skip padding and end-of-padding tokens
                        _text = tokenizer.id_to_piece(text_token)
                        _text = _text.replace("▁", " ")
                        print(_text, end="", flush=True)
                        last_print_was_vad = False
                
    except KeyboardInterrupt:
        print("\n\nStopping...")
    finally:
        # Cleanup
        stream.stop_stream()
        stream.close()
        pyaudio_instance.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Streaming STT from microphone using pyaudio"
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        help="HF repo to load the STT model from.",
    )
    parser.add_argument(
        "--tokenizer", type=str, help="Path to a local tokenizer file."
    )
    parser.add_argument(
        "--moshi-weight", type=str, help="Path to a local checkpoint file."
    )
    parser.add_argument(
        "--mimi-weight",
        type=str,
        help="Path to a local checkpoint file for Mimi.",
    )
    parser.add_argument(
        "--config-path",
        type=str,
        help="Path to a local config file.",
        default=None,
    )
    parser.add_argument(
        "--vad",
        action="store_true",
        help="Enable VAD (Voice Activity Detection).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device on which to run, defaults to 'cuda'.",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=None,
        help="PyAudio input device index (use --list-devices to see options)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio input devices",
    )
    
    args = parser.parse_args()
    
    if args.list_devices:
        p = pyaudio.PyAudio()
        print("Available audio input devices:")
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if info["maxInputChannels"] > 0:
                print(f"  [{i}] {info['name']} - {info['maxInputChannels']} channels")
        p.terminate()
        exit(0)
    
    main(args)
