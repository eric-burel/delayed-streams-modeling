# Quick Start: Reusing STT Features for Ubuntu

## TL;DR

**For Ubuntu, use the PyTorch implementation** (`moshi` package). MLX is for Apple Silicon only.

## Relevant Files

### Core Implementation Files
- `scripts/stt_from_file_pytorch.py` - **Main reference implementation** (streaming with timestamps)
- `scripts/stt_from_file_with_prompt_pytorch.py` - STT with prompts
- `stt_pytorch.ipynb` - Jupyter notebook examples

### Configuration Files
- `configs/config-stt-en-hf.toml` - English model config
- `configs/config-stt-en_fr-hf.toml` - English+French model config

### Ready-to-Use Examples
- `examples/simple_streaming_stt.py` - Minimal example you can copy into your project

## Dependencies

```bash
pip install moshi>=0.2.6
pip install torch torchaudio  # For GPU: add --index-url https://download.pytorch.org/whl/cu121
pip install sphn julius librosa soundfile
```

**Key package**: `moshi` - Contains all the STT models and inference code

## Available Models

1. **`kyutai/stt-2.6b-en`** - English-only, 2.6B params, 2.5s delay
2. **`kyutai/stt-1b-en_fr`** - English+French, 1B params, 0.5s delay, **includes VAD**

## Quick Example

```python
import torch
import moshi.models
import sphn
import julius
import math
import itertools

# Load model
checkpoint_info = moshi.models.loaders.CheckpointInfo.from_hf_repo("kyutai/stt-2.6b-en")
mimi = checkpoint_info.get_mimi(device="cuda")
tokenizer = checkpoint_info.get_text_tokenizer()
lm = checkpoint_info.get_moshi(device="cuda", dtype=torch.bfloat16)
lm_gen = moshi.models.LMGen(lm, temp=0, temp_text=0.0)

# Load audio
audio, sr = sphn.read("audio.mp3")
audio = torch.from_numpy(audio).to("cuda")
audio = julius.resample_frac(audio, sr, mimi.sample_rate)

# Stream transcription
text_parts = []
with mimi.streaming(1), lm_gen.streaming(1):
    for chunk in torch.split(audio[:, None], mimi.frame_size, dim=-1):
        audio_tokens = mimi.encode(chunk)
        text_tokens = lm_gen.step(audio_tokens)
        if text_tokens is not None:
            token = text_tokens[0, 0, 0].cpu().item()
            if token not in (0, 3):  # Skip padding
                text = tokenizer.id_to_piece(token).replace("▁", " ")
                text_parts.append(text)
                print(text, end="", flush=True)  # Stream output

print("\n" + "".join(text_parts))
```

## Inference Methods Comparison

| Method | Best For | Streaming | Ubuntu Support |
|--------|----------|-----------|----------------|
| **PyTorch** | Research, Python apps | ✅ Yes | ✅ **Recommended** |
| MLX | Mac/iPhone | ✅ Yes | ❌ Apple Silicon only |
| Rust Server | Production, high concurrency | ✅ Yes (WebSocket) | ✅ Yes (requires Rust server) |

## For Streaming STT

The PyTorch implementation **natively supports streaming**:
- Use `mimi.streaming(batch_size)` and `lm_gen.streaming(batch_size)` context managers
- Process audio in chunks (frame_size = sample_rate / frame_rate)
- Tokens are generated incrementally as audio is processed

## See Full Guide

For detailed examples and reusable classes, see:
- `STT_REUSABILITY_GUIDE.md` - Comprehensive guide with multiple examples
- `examples/simple_streaming_stt.py` - Ready-to-use script
