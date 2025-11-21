# Speech-to-Text Reusability Guide for Ubuntu

This guide explains how to reuse the speech-to-text (STT) features from this repository in your own Python project running on Ubuntu, with a focus on streaming transcription.

## Quick Answer: PyTorch vs MLX for Ubuntu

**For Ubuntu/Linux, use the PyTorch implementation.** MLX is designed for Apple Silicon (Mac/iPhone) and won't work optimally on Ubuntu. The PyTorch implementation provides:
- ✅ Full streaming support
- ✅ GPU acceleration (CUDA)
- ✅ Word-level timestamps
- ✅ Voice Activity Detection (VAD) support
- ✅ Easy Python integration

## Available Implementations

### 1. PyTorch Implementation (Recommended for Ubuntu)
- **Best for**: Research, development, and Python applications
- **Files**: `scripts/stt_from_file_pytorch.py`, `scripts/stt_from_mic_mlx.py` (note: filename says MLX but it's actually PyTorch-based)
- **Dependencies**: `moshi` package (PyPI)
- **Streaming**: ✅ Yes, native support
- **GPU Support**: ✅ CUDA

### 2. MLX Implementation
- **Best for**: Mac and iPhone only
- **Files**: `scripts/stt_from_file_mlx.py`, `scripts/stt_from_mic_mlx.py`
- **Dependencies**: `moshi-mlx` package
- **Streaming**: ✅ Yes
- **GPU Support**: ❌ Apple Silicon only (not for Ubuntu)

### 3. Rust Server Implementation
- **Best for**: Production deployments with high concurrency
- **Files**: `scripts/stt_from_file_rust_server.py`, `scripts/stt_from_mic_rust_server.py`
- **Dependencies**: Rust server (`moshi-server` crate) + Python client libraries
- **Streaming**: ✅ Yes, via WebSocket
- **GPU Support**: ✅ CUDA

## Core Dependencies

### For PyTorch Implementation (Recommended)

```bash
pip install moshi>=0.2.6
pip install torch torchaudio  # If you need CUDA: torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install librosa soundfile julius sphn
```

**Key packages:**
- `moshi`: Main package containing the STT models and inference code
- `torch`: PyTorch for GPU acceleration
- `sphn`: Audio file reading
- `julius`: Audio resampling
- `librosa`, `soundfile`: Audio processing utilities

## Relevant Files for Reuse

### Primary Scripts
1. **`scripts/stt_from_file_pytorch.py`** - Main streaming STT script with timestamps
2. **`scripts/stt_from_file_with_prompt_pytorch.py`** - STT with text/audio prompts
3. **`stt_pytorch.ipynb`** - Jupyter notebook with examples

### Configuration Files
- `configs/config-stt-en-hf.toml` - Configuration for English model (2.6B)
- `configs/config-stt-en_fr-hf.toml` - Configuration for English+French model (1B)

## Available Models

1. **`kyutai/stt-2.6b-en`** - English-only, 2.6B parameters, 2.5s delay
2. **`kyutai/stt-1b-en_fr`** - English+French, 1B parameters, 0.5s delay, includes semantic VAD

## Usage Examples

### Example 1: Basic Streaming STT from Audio File

```python
"""Basic streaming STT example for Ubuntu."""
import torch
import moshi.models
import sphn
import julius

def transcribe_audio_file(audio_path: str, device: str = "cuda"):
    """
    Transcribe an audio file using streaming STT.
    
    Args:
        audio_path: Path to audio file
        device: Device to run on ('cuda' or 'cpu')
    
    Returns:
        Transcribed text
    """
    # Load model from HuggingFace
    checkpoint_info = moshi.models.loaders.CheckpointInfo.from_hf_repo(
        "kyutai/stt-2.6b-en"  # or "kyutai/stt-1b-en_fr" for bilingual
    )
    
    # Initialize components
    mimi = checkpoint_info.get_mimi(device=device)
    tokenizer = checkpoint_info.get_text_tokenizer()
    lm = checkpoint_info.get_moshi(device=device, dtype=torch.bfloat16)
    lm_gen = moshi.models.LMGen(lm, temp=0, temp_text=0.0)
    
    # Load and preprocess audio
    audio, input_sample_rate = sphn.read(audio_path)
    audio = torch.from_numpy(audio).to(device)
    audio = julius.resample_frac(audio, input_sample_rate, mimi.sample_rate)
    
    # Pad to frame size
    if audio.shape[-1] % mimi.frame_size != 0:
        to_pad = mimi.frame_size - audio.shape[-1] % mimi.frame_size
        audio = torch.nn.functional.pad(audio, (0, to_pad))
    
    # Get config values
    stt_config = checkpoint_info.stt_config
    audio_silence_prefix_seconds = stt_config.get("audio_silence_prefix_seconds", 1.0)
    audio_delay_seconds = stt_config.get("audio_delay_seconds", 5.0)
    
    # Prepare chunks with silence padding
    import math
    import itertools
    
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
    text_parts = []
    with mimi.streaming(1), lm_gen.streaming(1):
        for audio_chunk in chunks:
            audio_tokens = mimi.encode(audio_chunk)
            text_tokens = lm_gen.step(audio_tokens)
            
            if text_tokens is not None:
                text_token = text_tokens[0, 0, 0].cpu().item()
                if text_token not in (0, 3):  # Skip padding tokens
                    text = tokenizer.id_to_piece(text_token)
                    text = text.replace("▁", " ")
                    text_parts.append(text)
                    print(text, end="", flush=True)  # Stream output
    
    return "".join(text_parts)

if __name__ == "__main__":
    result = transcribe_audio_file("audio/bria.mp3")
    print(f"\n\nFinal transcription: {result}")
```

### Example 2: Streaming STT with Voice Activity Detection

```python
"""Streaming STT with VAD support (requires stt-1b-en_fr model)."""
import torch
import moshi.models
import sphn
import julius
import math
import itertools

def transcribe_with_vad(audio_path: str, device: str = "cuda"):
    """
    Transcribe audio with Voice Activity Detection.
    Only works with kyutai/stt-1b-en_fr model.
    """
    checkpoint_info = moshi.models.loaders.CheckpointInfo.from_hf_repo(
        "kyutai/stt-1b-en_fr"  # VAD only available in this model
    )
    
    mimi = checkpoint_info.get_mimi(device=device)
    tokenizer = checkpoint_info.get_text_tokenizer()
    lm = checkpoint_info.get_moshi(device=device, dtype=torch.bfloat16)
    lm_gen = moshi.models.LMGen(lm, temp=0, temp_text=0.0)
    
    # Load audio
    audio, input_sample_rate = sphn.read(audio_path)
    audio = torch.from_numpy(audio).to(device)
    audio = julius.resample_frac(audio, input_sample_rate, mimi.sample_rate)
    
    if audio.shape[-1] % mimi.frame_size != 0:
        to_pad = mimi.frame_size - audio.shape[-1] % mimi.frame_size
        audio = torch.nn.functional.pad(audio, (0, to_pad))
    
    stt_config = checkpoint_info.stt_config
    audio_silence_prefix_seconds = stt_config.get("audio_silence_prefix_seconds", 1.0)
    audio_delay_seconds = stt_config.get("audio_delay_seconds", 5.0)
    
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
    
    text_parts = []
    last_print_was_vad = False
    
    with mimi.streaming(1), lm_gen.streaming(1):
        for audio_chunk in chunks:
            audio_tokens = mimi.encode(audio_chunk)
            text_tokens, vad_heads = lm_gen.step_with_extra_heads(audio_tokens)
            
            if vad_heads:
                pr_vad = vad_heads[2][0, 0, 0].cpu().item()
                if pr_vad > 0.5 and not last_print_was_vad:
                    print(" [end of turn detected]")
                    last_print_was_vad = True
            
            if text_tokens is not None:
                text_token = text_tokens[0, 0, 0].cpu().item()
                if text_token not in (0, 3):
                    text = tokenizer.id_to_piece(text_token)
                    text = text.replace("▁", " ")
                    text_parts.append(text)
                    print(text, end="", flush=True)
                    last_print_was_vad = False
    
    return "".join(text_parts)
```

### Example 3: Reusable STT Class for Your Application

```python
"""Reusable STT class for integration into your application."""
import torch
import moshi.models
import sphn
import julius
import math
import itertools
from typing import Optional, Callable, Iterator
from dataclasses import dataclass

@dataclass
class STTConfig:
    """Configuration for STT model."""
    model_name: str = "kyutai/stt-2.6b-en"
    device: str = "cuda"
    enable_vad: bool = False
    temperature: float = 0.0
    text_temperature: float = 0.0

class StreamingSTT:
    """
    Reusable streaming speech-to-text class.
    
    Usage:
        stt = StreamingSTT(STTConfig(model_name="kyutai/stt-1b-en_fr", enable_vad=True))
        text = stt.transcribe_file("audio.mp3")
        
        # Or stream chunks:
        for chunk_text in stt.transcribe_stream(audio_chunks):
            print(chunk_text, end="", flush=True)
    """
    
    def __init__(self, config: STTConfig):
        self.config = config
        
        # Validate VAD requirement
        if config.enable_vad and "1b-en_fr" not in config.model_name:
            raise ValueError("VAD only available with kyutai/stt-1b-en_fr model")
        
        # Load model
        self.checkpoint_info = moshi.models.loaders.CheckpointInfo.from_hf_repo(
            config.model_name
        )
        
        self.mimi = self.checkpoint_info.get_mimi(device=config.device)
        self.tokenizer = self.checkpoint_info.get_text_tokenizer()
        self.lm = self.checkpoint_info.get_moshi(
            device=config.device,
            dtype=torch.bfloat16
        )
        self.lm_gen = moshi.models.LMGen(
            self.lm,
            temp=config.temperature,
            temp_text=config.text_temperature
        )
        
        # Get config values
        self.stt_config = self.checkpoint_info.stt_config
        self.audio_silence_prefix_seconds = self.stt_config.get(
            "audio_silence_prefix_seconds", 1.0
        )
        self.audio_delay_seconds = self.stt_config.get("audio_delay_seconds", 5.0)
        
    def _prepare_audio(self, audio_path: str) -> torch.Tensor:
        """Load and preprocess audio file."""
        audio, input_sample_rate = sphn.read(audio_path)
        audio = torch.from_numpy(audio).to(self.config.device)
        audio = julius.resample_frac(audio, input_sample_rate, self.mimi.sample_rate)
        
        # Pad to frame size
        if audio.shape[-1] % self.mimi.frame_size != 0:
            to_pad = self.mimi.frame_size - audio.shape[-1] % self.mimi.frame_size
            audio = torch.nn.functional.pad(audio, (0, to_pad))
        
        return audio
    
    def _create_chunks(self, audio: torch.Tensor) -> Iterator[torch.Tensor]:
        """Create audio chunks with silence padding."""
        n_prefix_chunks = math.ceil(
            self.audio_silence_prefix_seconds * self.mimi.frame_rate
        )
        n_suffix_chunks = math.ceil(
            self.audio_delay_seconds * self.mimi.frame_rate
        )
        silence_chunk = torch.zeros(
            (1, 1, self.mimi.frame_size),
            dtype=torch.float32,
            device=self.config.device
        )
        
        return itertools.chain(
            itertools.repeat(silence_chunk, n_prefix_chunks),
            torch.split(audio[:, None], self.mimi.frame_size, dim=-1),
            itertools.repeat(silence_chunk, n_suffix_chunks),
        )
    
    def transcribe_file(
        self,
        audio_path: str,
        callback: Optional[Callable[[str], None]] = None
    ) -> str:
        """
        Transcribe an audio file.
        
        Args:
            audio_path: Path to audio file
            callback: Optional callback function called with each text token
        
        Returns:
            Complete transcription
        """
        audio = self._prepare_audio(audio_path)
        chunks = self._create_chunks(audio)
        
        text_parts = []
        last_print_was_vad = False
        
        with self.mimi.streaming(1), self.lm_gen.streaming(1):
            for audio_chunk in chunks:
                audio_tokens = self.mimi.encode(audio_chunk)
                
                if self.config.enable_vad:
                    text_tokens, vad_heads = self.lm_gen.step_with_extra_heads(
                        audio_tokens
                    )
                    if vad_heads:
                        pr_vad = vad_heads[2][0, 0, 0].cpu().item()
                        if pr_vad > 0.5 and not last_print_was_vad:
                            if callback:
                                callback(" [end of turn detected]")
                            last_print_was_vad = True
                else:
                    text_tokens = self.lm_gen.step(audio_tokens)
                
                if text_tokens is not None:
                    text_token = text_tokens[0, 0, 0].cpu().item()
                    if text_token not in (0, 3):  # Skip padding tokens
                        text = self.tokenizer.id_to_piece(text_token)
                        text = text.replace("▁", " ")
                        text_parts.append(text)
                        if callback:
                            callback(text)
                        last_print_was_vad = False
        
        return "".join(text_parts)
    
    def transcribe_stream(
        self,
        audio_chunks: Iterator[torch.Tensor],
        callback: Optional[Callable[[str], None]] = None
    ) -> Iterator[str]:
        """
        Transcribe streaming audio chunks.
        
        Args:
            audio_chunks: Iterator of audio tensors (shape: [batch, channels, samples])
            callback: Optional callback function called with each text token
        
        Yields:
            Text tokens as they are generated
        """
        with self.mimi.streaming(1), self.lm_gen.streaming(1):
            for audio_chunk in audio_chunks:
                # Ensure correct shape and device
                if audio_chunk.dim() == 2:
                    audio_chunk = audio_chunk.unsqueeze(0)
                if audio_chunk.device != self.config.device:
                    audio_chunk = audio_chunk.to(self.config.device)
                
                audio_tokens = self.mimi.encode(audio_chunk)
                
                if self.config.enable_vad:
                    text_tokens, vad_heads = self.lm_gen.step_with_extra_heads(
                        audio_tokens
                    )
                    if vad_heads:
                        pr_vad = vad_heads[2][0, 0, 0].cpu().item()
                        if pr_vad > 0.5:
                            yield "[end of turn detected]"
                else:
                    text_tokens = self.lm_gen.step(audio_tokens)
                
                if text_tokens is not None:
                    text_token = text_tokens[0, 0, 0].cpu().item()
                    if text_token not in (0, 3):
                        text = self.tokenizer.id_to_piece(text_token)
                        text = text.replace("▁", " ")
                        if callback:
                            callback(text)
                        yield text


# Example usage
if __name__ == "__main__":
    # Basic usage
    stt = StreamingSTT(STTConfig())
    result = stt.transcribe_file("audio/bria.mp3")
    print(f"\nTranscription: {result}")
    
    # With VAD
    stt_vad = StreamingSTT(
        STTConfig(
            model_name="kyutai/stt-1b-en_fr",
            enable_vad=True
        )
    )
    result = stt_vad.transcribe_file("audio/bria.mp3")
    print(f"\nTranscription with VAD: {result}")
```

### Example 4: Integration with Microphone Input

```python
"""Streaming STT from microphone input."""
import torch
import sounddevice as sd
import queue
from StreamingSTT import StreamingSTT, STTConfig

def transcribe_microphone():
    """Transcribe audio from microphone in real-time."""
    stt = StreamingSTT(STTConfig(model_name="kyutai/stt-1b-en_fr", enable_vad=True))
    
    block_queue = queue.Queue()
    sample_rate = 24000  # Model expects 24kHz
    frame_size = 1920  # Chunk size
    
    def audio_callback(indata, frames, time, status):
        """Callback for audio input."""
        block_queue.put(indata.copy())
    
    print("Recording... Speak to get transcribed. Press Ctrl+C to stop.")
    
    try:
        with sd.InputStream(
            channels=1,
            dtype="float32",
            samplerate=sample_rate,
            blocksize=frame_size,
            callback=audio_callback
        ):
            # Convert audio blocks to tensor chunks
            def audio_chunks():
                while True:
                    block = block_queue.get()
                    # Convert to tensor: [channels, samples] -> [1, 1, samples]
                    tensor = torch.from_numpy(block[:, 0]).unsqueeze(0).unsqueeze(0)
                    yield tensor
            
            # Stream transcription
            for text_token in stt.transcribe_stream(audio_chunks()):
                print(text_token, end="", flush=True)
    
    except KeyboardInterrupt:
        print("\nStopped recording.")

if __name__ == "__main__":
    transcribe_microphone()
```

## Key Components to Reuse

### 1. Model Loading
```python
from moshi.models import loaders

checkpoint_info = loaders.CheckpointInfo.from_hf_repo("kyutai/stt-2.6b-en")
mimi = checkpoint_info.get_mimi(device="cuda")
tokenizer = checkpoint_info.get_text_tokenizer()
lm = checkpoint_info.get_moshi(device="cuda", dtype=torch.bfloat16)
```

### 2. Streaming Setup
```python
lm_gen = moshi.models.LMGen(lm, temp=0, temp_text=0.0)

with mimi.streaming(1), lm_gen.streaming(1):
    # Process audio chunks here
    audio_tokens = mimi.encode(audio_chunk)
    text_tokens = lm_gen.step(audio_tokens)
```

### 3. Token Decoding
```python
text_token = text_tokens[0, 0, 0].cpu().item()
if text_token not in (0, 3):  # Skip padding tokens
    text = tokenizer.id_to_piece(text_token)
    text = text.replace("▁", " ")  # Replace sentencepiece marker
```

## Performance Considerations

- **GPU**: Use CUDA for significantly faster inference
- **Batch Size**: For multiple streams, increase batch size in streaming context
- **Model Choice**: 
  - `stt-1b-en_fr`: Lower latency (0.5s), supports VAD, bilingual
  - `stt-2.6b-en`: Higher accuracy, longer delay (2.5s), English only

## Troubleshooting

1. **CUDA out of memory**: Reduce batch size or use CPU
2. **Audio format issues**: Ensure audio is resampled to 24kHz and padded to frame size
3. **Import errors**: Make sure `moshi>=0.2.6` is installed

## Summary

For Ubuntu Python projects:
- ✅ **Use PyTorch implementation** (`moshi` package)
- ✅ **Reuse `scripts/stt_from_file_pytorch.py`** as reference
- ✅ **Streaming is built-in** - use `mimi.streaming()` and `lm_gen.streaming()`
- ✅ **GPU acceleration** works with CUDA
- ❌ **Avoid MLX** - it's for Apple Silicon only

The PyTorch implementation provides everything you need for streaming STT on Ubuntu!
