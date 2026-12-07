"""Audio frontend (core/audio/mel, ARCHITECTURE 4.8): Gemma 4's log-mel
features and WAV reading, against a numpy reference written here from
transformers' Gemma4AudioFeatureExtractor (feature_extraction_gemma4.py,
audio_utils.mel_filter_bank; RESEARCH 25).

Reference algorithm (16 kHz mono float samples):
  pad the samples with zeros to a multiple of 128, prepend 160 zeros;
  frame i = padded[160 i : 160 i + 320] (frames of 321 samples, the last
  dropped: no pre-emphasis), times a periodic Hann window of 320;
  |rfft(frame, 512)| (257 bins) @ HTK mel filters (128, 0 .. 8000 Hz, no
  normalization) -> log(mel + 0.001); frames whose last sample lies in the
  right padding are zero. Frames: (padded + 160 - 321) // 160 + 1.

What it checks: features of a tone + noise signal (lengths that are and are
not multiples of 128) within float32 error; the frame and valid-frame
counts; WAV files (PCM16 stereo mixed to mono, float32) decode to the
samples Python's wave module wrote; non-16 kHz and malformed WAVs are refused.

Extending: resampling (other rates) adds cases with its own reference.
"""

import ctypes
import io
import struct
import wave

import numpy as np
import pytest

SR, FRAME, HOP, FFT, MELS = 16000, 320, 160, 512, 128
FLOOR = 1e-3
F32P = ctypes.POINTER(ctypes.c_float)
U8P = ctypes.POINTER(ctypes.c_uint8)
I64 = ctypes.c_int64


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    from tools import build

    try:
        paths = build.build_native(tmp_path_factory.mktemp("audio"))
    except build.ZigNotFoundError as error:
        pytest.skip(f"Zig not found: {error}")
    lib = ctypes.CDLL(str(paths["lib"]))
    lib.odana_audio_mel_frames.restype = I64
    lib.odana_audio_mel_frames.argtypes = [I64, ctypes.POINTER(I64)]
    lib.odana_audio_log_mel.restype = I64
    lib.odana_audio_log_mel.argtypes = [F32P, I64, F32P, I64]
    lib.odana_audio_wav_samples.restype = I64
    lib.odana_audio_wav_samples.argtypes = [U8P, ctypes.c_double]
    lib.odana_audio_wav_decode.restype = I64
    lib.odana_audio_wav_decode.argtypes = [U8P, ctypes.c_double, F32P, I64]
    return lib


def mel_filters():
    def to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    filter_freqs = to_hz(np.linspace(to_mel(0.0), to_mel(8000.0), MELS + 2))
    fft_freqs = np.linspace(0, SR // 2, FFT // 2 + 1)
    diff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    return np.maximum(0.0, np.minimum(down, up))  # [257, 128]


def reference(samples):
    """(features [frames, 128] float64, valid frames)."""
    n = len(samples)
    padded = np.zeros(-(-n // 128) * 128)
    padded[:n] = samples
    x = np.concatenate([np.zeros(FRAME // 2), padded])
    frames = (len(padded) + HOP - (FRAME + 1)) // HOP + 1
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME) / FRAME)
    out = np.zeros((frames, MELS))
    valid = 0
    filters = mel_filters()
    for i in range(frames):
        frame = x[HOP * i : HOP * i + FRAME] * window
        mag = np.abs(np.fft.rfft(frame, FFT))
        if HOP * i + FRAME - FRAME // 2 < n:  # last sample is real audio
            out[i] = np.log(mag @ filters + FLOOR)
            valid += 1
    return out, valid


@pytest.mark.parametrize("n", [16000, 7777])
def test_log_mel(lib, n):
    rng = np.random.default_rng(n)
    t = np.arange(n) / SR
    samples = (0.5 * np.sin(2 * np.pi * 440 * t) + 0.05 * rng.standard_normal(n)).astype(np.float32)
    expected, valid = reference(samples.astype(np.float64))
    got_valid = I64(0)
    frames = lib.odana_audio_mel_frames(n, ctypes.byref(got_valid))
    assert frames == len(expected) and got_valid.value == valid
    out = np.zeros((frames, MELS), np.float32)
    assert lib.odana_audio_log_mel(samples.ctypes.data_as(F32P), n, out.ctypes.data_as(F32P), out.size) == frames
    np.testing.assert_allclose(out, expected, atol=2e-4, rtol=0)


def wav_bytes(samples, rate=SR, channels=1, sampwidth=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def decode(lib, data):
    buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
    n = lib.odana_audio_wav_samples(buf, len(data))
    if n < 0:
        return None
    out = np.zeros(n, np.float32)
    assert lib.odana_audio_wav_decode(buf, len(data), out.ctypes.data_as(F32P), n) == n
    return out


def test_wav_pcm16_stereo(lib):
    pcm = np.random.default_rng(1).integers(-32768, 32768, (500, 2)).astype("<i2")
    out = decode(lib, wav_bytes(pcm, channels=2))
    np.testing.assert_allclose(out, pcm.astype(np.float64).mean(1) / 32768.0, atol=1e-7)


def test_wav_float32(lib):
    x = np.random.default_rng(2).uniform(-1, 1, 300).astype("<f4")
    body = struct.pack("<HHIIHH", 3, 1, SR, SR * 4, 4, 32)  # WAVE_FORMAT_IEEE_FLOAT
    data = x.tobytes()
    riff = b"WAVE" + b"fmt " + struct.pack("<I", len(body)) + body + b"data" + struct.pack("<I", len(data)) + data
    out = decode(lib, b"RIFF" + struct.pack("<I", len(riff)) + riff)
    np.testing.assert_array_equal(out, x)


def test_wav_refused(lib):
    pcm = np.zeros(100, "<i2")
    assert decode(lib, wav_bytes(pcm, rate=44100)) is None  # needs resampling
    assert decode(lib, wav_bytes(pcm)[:30]) is None  # truncated
    assert decode(lib, b"not a wav file at all, really") is None
