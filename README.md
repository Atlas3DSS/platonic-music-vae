# platonic-music-vae (Stage 5 Atomic — Exp 12 Alpha `t == 0`)

- **Epistemic Status:** `certifies_zero_unknowns: false` (`S = 0` local chart).
- **What This Package Actually Is:** A **non-learned deterministic STFT + 128-bin HTK-Mel filterbank + Moore-Penrose pseudoinverse (`np.linalg.pinv`) breadboard** plus a scalar RMS gain compressor and `tanh` soft-clipping limiter (`rms_tanh_soft_limiter`), matching ComfyUI `0.45.0`'s `AUDIO <-> LATENT{"samples"} <-> AUDIO` dictionary contract with zero ComfyUI dependency. **It is NOT a trained neural audio VAE** (zero learned weights, zero neural vocoder, zero perceptual listening evaluation).
- **License:** Apache-2.0 (see [`LICENSE`](LICENSE) and [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md)).
- **Phase-A Pinned HF Repo:** `Atlas3D/platonic-music-vae` @ `021592c11c06`.

## Components, Measured Error Tolerances & Full Byte/Compute Overhead

1. **Scalar RMS Compressor + `-3.5 dBFS` `tanh` Soft Limiter (`rms_tanh_soft_limiter`):**
   - Applies scalar RMS gain `g = (1 + (rms / 0.25)^2)^(-0.25)` followed by `ceil * tanh((1.4 * g * x) / ceil)` with `ceil = 10^(-3.5 / 20) ≈ 0.6683`.
   - **Sealed Synthetic Clipping Audit (`EXP12-S5-MUSIC-VAE-01`, `Tesla V100-PCIE-32GB`, `1.83 s` elapsed, synthetic 4-second `48 kHz` `[1, 1, 192000]` overdriven test signal):**
     - Clipped samples (`|x| >= 0.995`): `16,716` (flat uncollared) -> `0` (soft-limited input and decoded output).
     - High-frequency aliasing energy ratio (`> 12 kHz`): raw ideal `1.7e-7`, flat uncollared `6.39e-6`, soft-limited `4.3e-7` (`14.9x` lower HF distortion than hard clipping).
2. **Lossy 128-Bin HTK-Mel Filterbank & Rank-128 Moore-Penrose Pseudoinverse (`48 kHz`, `n_fft=2048`, `hop=512`):**
   - Compresses `1025` STFT magnitude bins into `128` triangular HTK-Mel bins and reconstructs magnitudes via lossy `np.linalg.pinv(fb)` (rank `<= 128`).
   - **Measured Finite Reconstruction Error (local CPU probe, synthetic 3-tone `440/1320/3520 Hz` signal, `4 s @ 48 kHz`):**
     - STFT magnitude relative L2 error (`mag_true` vs `pinv(fb) @ mel`): **`0.2757`** (`27.57%`; unit test asserts finite lossy range `0.05 < rel_l2 < 0.50` on a `0.5 s` clip).
     - Full waveform roundtrip relative L2 error (including `rms_tanh_soft_limiter` gain/limiting): **`0.3559`**.
3. **Full Latent Memory / MDL Overhead (Zero Net Compression):**
   - `encode_audio_latent` stores BOTH `samples` (`[1, 128, T]` float32) AND the **full unquantized STFT `phase` tensor (`[1, 1025, T]` float32)** so iSTFT can reconstruct phase without Griffin-Lim or a neural vocoder.
   - **Measured Byte Accounting on `4 s @ 48 kHz` (`192,000` float32 samples = `768,000 B`):**
     - `samples` (`[1, 128, 372]` float32): `190,464 B` (`0.25x` of PCM)
     - `phase` (`[1, 1025, 372]` float32): `1,525,200 B` (`1.99x` of PCM)
     - **Total latent dict payload:** **`1,715,664 B` (`2.23x` LARGER than the raw `768,000 B` input waveform — zero net compression)**.
4. **Local CPU Runtime Probe (`AMD Ryzen 9 5900XT` 16C/32T, `62 GiB` RAM, Linux `6.8.0-149-generic x86_64`, Python `3.12.3`, `4 s @ 48 kHz`):**
   - `encode_audio_latent`: `41.72 ms` (`RTF = 0.0104`)
   - `decode_audio_latent`: `50.91 ms` (`RTF = 0.0127`)
   - Peak traced Python heap RAM (`tracemalloc`): `19.20 MB`

## Scope Boundaries, Baselines & PVF Kill Predicates

- **Local Chart & Scope:** Pure-NumPy STFT/Mel interface breadboard for synthetic/mono `48 kHz` waveforms. Multi-channel stereo inputs are collapsed to channel `0` (`x[0, 0]`).
- **Baselines:** Compared internally only against flat hard clipping on a synthetic 4-second waveform (`EXP12-S5-MUSIC-VAE-01`). External neural audio codecs/VAEs and mastering baselines (EnCodec, Descript Audio Codec / DAC, Stable Audio Open VAE, Griffin-Lim phase reconstruction, ITU-R BS.1770 true-peak brickwall limiters) are **not benchmarked in this repository**.
- **PVF Kill Predicates (Falsification Criteria):**
  - `K1 (Zero Clipping Bound)`: Killed if `rms_tanh_soft_limiter` or `decode_audio_latent` emits any sample with `|x| >= 0.995` on an overdriven `2.5x` sinusoid (`tests/test_platonic_music_vae.py`).
  - `K2 (Explicit Lossy Tolerance)`: Killed if STFT magnitude pseudoinverse reconstruction error exceeds `0.50` relative L2 on the synthetic 3-tone probe, or is misreported as exact (`0.0`).
  - `K3 (Explicit Phase Overhead Accounting)`: Killed if `encode_audio_latent` omits `samples_bytes`, `phase_bytes`, or `total_latent_bytes` matching actual `.nbytes`.

## Limitations & Unverified Gaps (`certifies_zero_unknowns: false`)

1. **Not a neural audio VAE:** No encoder/decoder neural parameters, no learned latent bottleneck, and no generative sampling capability exist in this repository.
2. **Net data expansion, not compression:** Because full `1025 x T` float32 STFT phase is carried in `latent["phase"]`, the latent representation is `2.23x` larger than raw 32-bit PCM. Dropping `phase` falls back to zero-phase iSTFT (`np.zeros_like(mag)`), which severely degrades waveform fidelity.
3. **Mono-only and synthetic test coverage:** `encode_audio_latent` slices `x[0, 0]` (dropping stereo channels), and `tests/test_platonic_music_vae.py` tests only synthetic sine mixtures (no MusicCaps / FMA / real audio perceptual listening tests, PESQ, ViSQOL, or FAD).
4. **No true-peak inter-sample oversampling:** `rms_tanh_soft_limiter` bounds sample-domain amplitude below `10^(-3.5/20)` (`-3.5 dBFS`); inter-sample true-peak (`dBTP`) oversampling per ITU-R BS.1770 is not implemented.

## Verification

```bash
python3 -B -W error -m unittest discover -s tests -v
sha256sum --strict -c SHA256SUMS.txt
```
