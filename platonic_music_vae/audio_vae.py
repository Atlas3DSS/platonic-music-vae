from __future__ import annotations
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=16)
def _cached_htk_mel_lut(sr: int, n_fft: int, n_mels: int) -> tuple[np.ndarray, np.ndarray]:
    """T1 cached immutable (HTK-Mel filterbank, Moore-Penrose pseudoinverse) LUT."""
    m_pts = np.linspace(2595.0 * np.log10(1.0 + 20.0 / 700.0), 2595.0 * np.log10(1.0 + (sr / 2.0) / 700.0), n_mels + 2)
    hz_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        fl, fc, fr = bins[m - 1], bins[m], bins[m + 1]
        for k in range(fl, fc):
            if fc > fl:
                fb[m - 1, k] = (k - fl) / float(fc - fl)
        for k in range(fc, fr):
            if fr > fc:
                fb[m - 1, k] = (fr - k) / float(fr - fc)
        if fb[m - 1].sum() > 0:
            fb[m - 1] /= fb[m - 1].sum()
    pinv_fb = np.linalg.pinv(fb)
    fb.setflags(write=False)
    pinv_fb.setflags(write=False)
    return fb, pinv_fb


@lru_cache(maxsize=16)
def _cached_hann_window(n_fft: int) -> tuple[np.ndarray, np.ndarray]:
    """T1 cached immutable (Hann window, squared Hann window) LUT."""
    win = np.hanning(n_fft).astype(np.float32)
    win2 = (win ** 2).astype(np.float32)
    win.setflags(write=False)
    win2.setflags(write=False)
    return win, win2


def htk_mel_filterbank(sr: int = 48000, n_fft: int = 2048, n_mels: int = 128) -> np.ndarray:
    """Build a 128-bin triangular HTK-Mel filterbank matrix of shape [n_mels, n_fft // 2 + 1].

    Note: mapping 1025 STFT magnitude bins -> 128 Mel bins is rank-deficient and lossy.
    """
    fb, _ = _cached_htk_mel_lut(int(sr), int(n_fft), int(n_mels))
    return fb.copy()


def rms_tanh_soft_limiter(waveform: np.ndarray, ceiling_db: float = -3.5) -> np.ndarray:
    """Scalar RMS gain compressor `(1 + (rms / 0.25)^2)^(-0.25)` plus `tanh` soft clipper.

    Bounds peak magnitude strictly below `10^(ceiling_db / 20)` (default `-3.5 dBFS`, ~0.6683).
    """
    x = np.asarray(waveform, dtype=np.float32)
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-8)
    g = 1.0 / np.power(1.0 + (rms / 0.25) ** 2, 0.25)
    ceil = float(10.0 ** (ceiling_db / 20.0))
    return (ceil * np.tanh((x * g * 1.4) / ceil)).astype(np.float32)


def encode_audio_latent(waveform: np.ndarray, sr: int = 48000, n_fft: int = 2048, hop: int = 512, n_mels: int = 128) -> dict:
    """Non-learned deterministic STFT + 128-bin HTK-Mel breadboard encoder.

    Stores BOTH log-Mel `samples` (`[1, n_mels, T]` float32) AND the full unquantized STFT
    `phase` tensor (`[1, n_fft // 2 + 1, T]` float32). Because full phase is retained, total
    latent byte size is ~2.23x LARGER than the raw float32 input PCM (zero net compression).
    """
    x = np.asarray(waveform, dtype=np.float32)
    if x.ndim == 3:
        sig = x[0, 0]
    elif x.ndim == 2:
        sig = x[0]
    else:
        sig = x
    win, _ = _cached_hann_window(int(n_fft))
    n_frames = max(1, 1 + (max(len(sig), n_fft) - n_fft + hop - 1) // hop)
    padded = np.pad(sig, (0, max(0, (n_frames - 1) * hop + n_fft - len(sig))))
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop][:n_frames].T * win[:, None]
    stft = np.fft.rfft(frames, axis=0)
    fb, _ = _cached_htk_mel_lut(int(sr), int(n_fft), int(n_mels))
    mel = np.log(np.maximum(fb @ np.abs(stft), 1e-6)).astype(np.float32)
    samples = mel[None, :, :]
    phase = np.angle(stft)[None, :, :].astype(np.float32)
    return {
        "samples": samples,
        "phase": phase,
        "sample_rate": sr,
        "orig_len": int(len(sig)),
        "samples_bytes": int(samples.nbytes),
        "phase_bytes": int(phase.nbytes),
        "total_latent_bytes": int(samples.nbytes + phase.nbytes),
        "certifies_zero_unknowns": False,
    }


def decode_audio_latent(latent: dict, n_fft: int = 2048, hop: int = 512) -> dict:
    """Non-learned deterministic decoder using lossy rank-128 Moore-Penrose pseudoinverse
    (`np.linalg.pinv`) on HTK-Mel magnitudes, overlap-add iSTFT, and `rms_tanh_soft_limiter`.
    """
    sr = int(latent.get("sample_rate", 48000))
    mel = np.exp(np.asarray(latent["samples"][0], dtype=np.float32))
    _, pinv_fb = _cached_htk_mel_lut(sr, int(n_fft), int(mel.shape[0]))
    mag = np.maximum(pinv_fb @ mel, 0.0)
    phase = np.asarray(latent["phase"][0], dtype=np.float32) if "phase" in latent else np.zeros_like(mag)
    frames = np.fft.irfft(mag * np.exp(1j * phase), n=n_fft, axis=0)
    win, win2 = _cached_hann_window(int(n_fft))
    n_frames = frames.shape[1]
    out_len = (n_frames - 1) * hop + n_fft
    y = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)
    for i in range(n_frames):
        y[i * hop : i * hop + n_fft] += frames[:, i] * win
        wsum[i * hop : i * hop + n_fft] += win2
    y /= np.maximum(wsum, 1e-6)
    orig_len = int(latent.get("orig_len", len(y)))
    y = rms_tanh_soft_limiter(y[:orig_len])
    return {"waveform": y[None, None, :], "sample_rate": sr}
