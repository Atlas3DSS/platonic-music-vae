import math, unittest
import numpy as np
from platonic_music_vae import (
    decode_audio_latent,
    encode_audio_latent,
    htk_mel_filterbank,
    rms_tanh_soft_limiter,
)


class TestPlatonicMusicVAE(unittest.TestCase):
    def test_encode_decode_contract_zero_clip_and_phase_accounting(self):
        sr = 48000
        t = np.linspace(0.0, 0.5, sr // 2, endpoint=False)
        sig = (2.5 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)[None, None, :]
        mast = rms_tanh_soft_limiter(sig)
        self.assertEqual(int(np.sum(np.abs(mast) >= 0.995)), 0)
        lat = encode_audio_latent(mast, sr=sr)
        self.assertIn("samples", lat)
        self.assertIn("phase", lat)
        self.assertFalse(lat["certifies_zero_unknowns"])
        self.assertEqual(lat["samples"].shape[:2], (1, 128))
        self.assertEqual(lat["phase"].shape[:2], (1, 1025))
        # Explicit MDL accounting: full STFT phase tensor dominates latent size (> input PCM)
        self.assertEqual(lat["samples_bytes"], lat["samples"].nbytes)
        self.assertEqual(lat["phase_bytes"], lat["phase"].nbytes)
        self.assertEqual(lat["total_latent_bytes"], lat["samples"].nbytes + lat["phase"].nbytes)
        self.assertGreater(lat["total_latent_bytes"], sig.nbytes)
        out = decode_audio_latent(lat)
        self.assertEqual(out["sample_rate"], sr)
        self.assertEqual(out["waveform"].shape, sig.shape)
        self.assertEqual(int(np.sum(np.abs(out["waveform"]) >= 0.995)), 0)

    def test_htk_mel_pseudoinverse_is_lossy_with_bounded_error(self):
        sr = 48000
        t = np.linspace(0.0, 0.5, sr // 2, endpoint=False)
        sig = (
            0.5 * np.sin(2.0 * math.pi * 440.0 * t)
            + 0.25 * np.sin(2.0 * math.pi * 1320.0 * t)
            + 0.15 * np.sin(2.0 * math.pi * 3520.0 * t)
        ).astype(np.float32)
        lat = encode_audio_latent(sig, sr=sr)
        fb = htk_mel_filterbank(sr, 2048, 128)
        mel_lin = np.exp(lat["samples"][0])
        mag_rec = np.maximum(np.linalg.pinv(fb) @ mel_lin, 0.0)
        win = np.hanning(2048).astype(np.float32)
        n_frames = lat["samples"].shape[2]
        padded = np.pad(sig, (0, max(0, (n_frames - 1) * 512 + 2048 - len(sig))))
        frames = np.stack([padded[i * 512 : i * 512 + 2048] * win for i in range(n_frames)], axis=-1)
        mag_true = np.abs(np.fft.rfft(frames, axis=0)).astype(np.float32)
        spec_rel_l2 = float(np.linalg.norm(mag_true - mag_rec) / np.linalg.norm(mag_true))
        # Confirm finite non-zero lossy error (strictly > 0.05 and < 0.50 on synthetic 3-tone signal)
        self.assertGreater(spec_rel_l2, 0.05)
        self.assertLess(spec_rel_l2, 0.50)


if __name__ == "__main__":
    unittest.main()
