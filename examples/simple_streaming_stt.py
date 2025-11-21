#!/usr/bin/env python3
"""
Simple streaming STT example for Ubuntu.

This is a minimal, ready-to-use example that you can integrate into your project.

Requirements:
    pip install moshi>=0.2.6 torch torchaudio sphn julius

Usage:
    python simple_streaming_stt.py audio_file.mp3
"""

import sys
import torch
import moshi.models
import sphn
import julius
import math
import itertools
from typing import Optional


def transcribe_audio_streaming(
    audio_path: str,
    model_name: str = "kyutai/stt-2.6b-en",
    device: str = "cuda",
    enable_vad: bool = False,
    print_tokens: bool = True
) -> str:
    """
    Transcribe an audio file using streaming STT.
    
    Args:
        audio_path: Path to audio file
        model_name: HuggingFace model name (kyutai/stt-2.6b-en or kyutai/stt-1b-en_fr)
        device: Device to use ('cuda' or 'cpu')
        enable_vad: Enable Voice Activity Detection (only works with stt-1b-en_fr)
        print_tokens: Print tokens as they are generated
    
    Returns:
        Complete transcription text
    """
    # Validate VAD requirement
    if enable_vad and "1b-en_fr" not in model_name:
        raise ValueError("VAD only available with kyutai/stt-1b-en_fr model")
    
    # Load model from HuggingFace
    print(f"Loading model: {model_name}")
    checkpoint_info = moshi.models.loaders.CheckpointInfo.from_hf_repo(model_name)
    
    # Initialize components
    print("Initializing components...")
    mimi = checkpoint_info.get_mimi(device=device)
    tokenizer = checkpoint_info.get_text_tokenizer()
    lm = checkpoint_info.get_moshi(device=device, dtype=torch.bfloat16)
    lm_gen = moshi.models.LMGen(lm, temp=0, temp_text=0.0)
    
    # Load and preprocess audio
    print(f"Loading audio: {audio_path}")
    audio, input_sample_rate = sphn.read(audio_path)
    audio = torch.from_numpy(audio).to(device)
    audio = julius.resample_frac(audio, input_sample_rate, mimi.sample_rate)
    
    # Pad to frame size
    if audio.shape[-1] % mimi.frame_size != 0:
        to_pad = mimi.frame_size - audio.shape[-1] % mimi.frame_size
        audio = torch.nn.functional.pad(audio, (0, to_pad))
    
    # Get config values for silence padding
    stt_config = checkpoint_info.stt_config
    audio_silence_prefix_seconds = stt_config.get("audio_silence_prefix_seconds", 1.0)
    audio_delay_seconds = stt_config.get("audio_delay_seconds", 5.0)
    
    # Prepare chunks with silence padding
    n_prefix_chunks = math.ceil(audio_silence_prefix_seconds * mimi.frame_rate)
    n_suffix_chunks = math.ceil(audio_delay_seconds * mimi.frame_rate)
    silence_chunk = torch.zeros(
        (1, 1, mimi.frame_size), dtype=torch.float32, device=device
    )
    
    chunks = itertools.chain(
        itertools.repeat(silence_chunk, n_prefix_chunks),
        torch.split(audio[:, None], mimi.frame_size, dim=-1),
        itertools.repeat(silence_chunk, n_suffix_chunks),
    )
    
    # Stream processing
    print("Transcribing...")
    text_parts = []
    last_print_was_vad = False
    
    with mimi.streaming(1), lm_gen.streaming(1):
        for audio_chunk in chunks:
            audio_tokens = mimi.encode(audio_chunk)
            
            if enable_vad:
                text_tokens, vad_heads = lm_gen.step_with_extra_heads(audio_tokens)
                if vad_heads:
                    pr_vad = vad_heads[2][0, 0, 0].cpu().item()
                    if pr_vad > 0.5 and not last_print_was_vad:
                        if print_tokens:
                            print(" [end of turn detected]", end="", flush=True)
                        last_print_was_vad = True
            else:
                text_tokens = lm_gen.step(audio_tokens)
            
            if text_tokens is not None:
                text_token = text_tokens[0, 0, 0].cpu().item()
                # Skip padding tokens (0 and 3)
                if text_token not in (0, 3):
                    text = tokenizer.id_to_piece(text_token)
                    text = text.replace("▁", " ")  # Replace sentencepiece marker
                    text_parts.append(text)
                    if print_tokens:
                        print(text, end="", flush=True)
                    last_print_was_vad = False
    
    result = "".join(text_parts)
    if print_tokens:
        print()  # New line after streaming output
    
    return result


def main():
    """Command-line interface."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Streaming Speech-to-Text transcription"
    )
    parser.add_argument(
        "audio_file",
        help="Path to audio file to transcribe"
    )
    parser.add_argument(
        "--model",
        default="kyutai/stt-2.6b-en",
        choices=["kyutai/stt-2.6b-en", "kyutai/stt-1b-en_fr"],
        help="Model to use (default: kyutai/stt-2.6b-en)"
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use (default: cuda)"
    )
    parser.add_argument(
        "--vad",
        action="store_true",
        help="Enable Voice Activity Detection (requires stt-1b-en_fr)"
    )
    parser.add_argument(
        "--no-print",
        action="store_true",
        help="Don't print tokens as they are generated"
    )
    
    args = parser.parse_args()
    
    # Auto-select model if VAD is enabled
    if args.vad and "1b-en_fr" not in args.model:
        print("VAD enabled, switching to kyutai/stt-1b-en_fr model")
        args.model = "kyutai/stt-1b-en_fr"
    
    try:
        result = transcribe_audio_streaming(
            args.audio_file,
            model_name=args.model,
            device=args.device,
            enable_vad=args.vad,
            print_tokens=not args.no_print
        )
        
        if args.no_print:
            print(result)
        
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
