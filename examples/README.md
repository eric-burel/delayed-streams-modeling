# STT Usage Examples

This directory contains ready-to-use examples for integrating speech-to-text into your Python project.

## Files

- `simple_streaming_stt.py` - Minimal streaming STT example

## Quick Start

### Installation

```bash
pip install moshi>=0.2.6 torch torchaudio sphn julius
```

### Basic Usage

```bash
python simple_streaming_stt.py audio/bria.mp3
```

### With Voice Activity Detection

```bash
python simple_streaming_stt.py audio/bria.mp3 --model kyutai/stt-1b-en_fr --vad
```

### CPU-only (no GPU)

```bash
python simple_streaming_stt.py audio/bria.mp3 --device cpu
```

## Integration into Your Project

You can import and use the `transcribe_audio_streaming` function directly:

```python
from simple_streaming_stt import transcribe_audio_streaming

# Basic usage
text = transcribe_audio_streaming("audio.mp3")

# With options
text = transcribe_audio_streaming(
    "audio.mp3",
    model_name="kyutai/stt-1b-en_fr",
    device="cuda",
    enable_vad=True,
    print_tokens=False
)
```

## See Also

- `../STT_REUSABILITY_GUIDE.md` - Comprehensive guide with more examples
- `../scripts/stt_from_file_pytorch.py` - Full-featured reference implementation
