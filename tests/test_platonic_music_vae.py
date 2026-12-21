import math, unittest
import numpy as np
from platonic_music_vae import decode_audio_latent, encode_audio_latent, so4_ohc_master


class TestPlatonicMusicVAE(unittest.TestCase):
    def test_encode_decode_contract_and_zero_clip(self):
        sr = 48000
        t = np.linspace(0.0, 0.5, sr // 2, endpoint=False)
        sig = (2.5 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)[None, None, :]
        mast = so4_ohc_master(sig)
        self.assertEqual(int(np.sum(np.abs(mast) >= 0.995)), 0)
        lat = encode_audio_latent(mast, sr=sr)
        self.assertIn("samples", lat)
        self.assertEqual(lat["samples"].shape[:2], (1, 128))
        out = decode_audio_latent(lat)
        self.assertEqual(out["sample_rate"], sr)
        self.assertEqual(out["waveform"].shape, sig.shape)
        self.assertEqual(int(np.sum(np.abs(out["waveform"]) >= 0.995)), 0)


if __name__ == "__main__":
    unittest.main()
