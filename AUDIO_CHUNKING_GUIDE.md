# Audio Chunking Guide for Streaming STT

## Overview

When using streaming STT with microphone input (e.g., via `pyaudio`), you need to:

1. **Capture audio** at the correct sample rate (24 kHz)
2. **Split audio** into chunks of the model's frame size (typically 480 samples)
3. **Format chunks** correctly for the model: `(batch, channels, samples)` = `(1, 1, frame_size)`

## Key Requirements

### Sample Rate
- **Model expects**: 24,000 Hz (24 kHz)
- Capture at this rate to avoid resampling overhead

### Frame Size
- **Model frame size**: `mimi.frame_size` (typically 480 samples)
- This equals `sample_rate / frame_rate` (24000 / 50 = 480)
- Each frame represents 20ms of audio (480/24000 = 0.02s)

### Audio Format
- **Type**: `float32` (normalized to [-1.0, 1.0])
- **Channels**: Mono (1 channel)
- **Shape**: `(1, 1, frame_size)` for a single chunk

## How Audio Chunks Are Computed

### From File (Existing Implementation)

In `stt_from_file_pytorch.py`, audio chunks are computed like this:

```python
# Load audio file
audio, input_sample_rate = sphn.read(args.in_file)
audio = torch.from_numpy(audio).to(device)

# Resample to model's sample rate (24kHz)
audio = julius.resample_frac(audio, input_sample_rate, mimi.sample_rate)

# Split into chunks of frame_size
chunks = torch.split(audio[:, None], mimi.frame_size, dim=-1)
```

### From Microphone with PyAudio

Here's how to compute chunks from `pyaudio`:

```python
import pyaudio
import numpy as np
import torch

# Model requirements
model_sample_rate = 24000  # Hz
model_frame_size = 480     # samples (typically)

# Setup PyAudio
p = pyaudio.PyAudio()
stream = p.open(
    format=pyaudio.paFloat32,
    channels=1,  # Mono
    rate=model_sample_rate,
    input=True,
    frames_per_buffer=model_frame_size * 4,  # 1920 samples = 4 frames
)

# Capture and process chunks
audio_buffer = torch.zeros((1, 1, 0), dtype=torch.float32, device=device)

while True:
    # Read audio from stream
    raw_audio = stream.read(model_frame_size * 4)  # Read 4 frames worth
    
    # Convert to numpy, then torch tensor
    audio_chunk = np.frombuffer(raw_audio, dtype=np.float32)
    audio_chunk = torch.from_numpy(audio_chunk).to(device)
    audio_chunk = audio_chunk.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, samples)
    
    # Add to buffer
    audio_buffer = torch.cat([audio_buffer, audio_chunk], dim=-1)
    
    # Extract complete frames
    while audio_buffer.shape[-1] >= model_frame_size:
        frame = audio_buffer[:, :, :model_frame_size]
        audio_buffer = audio_buffer[:, :, model_frame_size:]
        
        # Process frame with STT model
        audio_tokens = mimi.encode(frame)
        text_tokens = lm_gen.step(audio_tokens)
        # ... decode and display text ...
```

## Complete Example

See `scripts/stt_from_mic_pyaudio_pytorch.py` for a complete working example that:

- Captures audio from microphone using `pyaudio`
- Handles the audio callback in a separate thread
- Buffers audio and splits into correct frame sizes
- Feeds chunks to the STT model in streaming mode
- Supports VAD (Voice Activity Detection)

## Alternative: Using sounddevice

The repository also includes examples using `sounddevice` instead of `pyaudio`:

- `scripts/stt_from_mic_mlx.py` (MLX version)
- `scripts/stt_from_mic_rust_server.py` (Rust server version)

Both libraries work similarly - the key is:
1. Capture at 24 kHz
2. Split into 480-sample frames
3. Format as `(1, 1, 480)` tensors

## Why Frame Size Matters

The model processes audio in fixed-size frames:
- **Frame size**: 480 samples = 20ms at 24 kHz
- **Frame rate**: 50 Hz (50 frames per second)
- Each frame produces one step of text tokens

If you send incomplete frames or wrong sizes, the model won't work correctly. Always ensure chunks are exactly `frame_size` samples (or multiples that you then split).

## Resampling

If your microphone doesn't support 24 kHz directly, you'll need to resample:

```python
import julius

# Capture at your microphone's native rate
captured_audio = ...  # shape: (samples,)

# Resample to model's rate
captured_audio = torch.from_numpy(captured_audio)
resampled = julius.resample_frac(
    captured_audio, 
    input_rate=48000,  # Your mic's rate
    output_rate=24000  # Model's rate
)
```

## Summary

**To compute audio chunks from pyaudio:**

1. Set `sample_rate=24000` in PyAudio stream
2. Read chunks (e.g., 1920 samples = 4 frames)
3. Convert bytes → numpy → torch tensor
4. Reshape to `(1, 1, samples)`
5. Split into `frame_size` chunks (480 samples each)
6. Feed each frame to `mimi.encode()` → `lm_gen.step()`

The complete implementation is in `scripts/stt_from_mic_pyaudio_pytorch.py`.
