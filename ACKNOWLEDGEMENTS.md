# Acknowledgements & Prior Art

`platonic-music-vae` is licensed under the Apache License, Version 2.0 (see [`LICENSE`](LICENSE)). Its signal-processing primitives build on established public-domain and literature methods:

- **Davis, S. B., & Mermelstein, P. (1980).** Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 28(4), 357–366. (Mel-frequency filterbank scale and triangular band decomposition.)
- **Young, S., et al. (HTK Book).** *The HTK Book* (Hidden Markov Model Toolkit), Cambridge University Engineering Department. (HTK Mel frequency warping formula $m = 2595 \log_{10}(1 + f / 700)$ used in `htk_mel_filterbank`.)
- **Moore, E. H. (1920) & Penrose, R. (1955).** A Generalized Inverse for Matrices. *Mathematical Proceedings of the Cambridge Philosophical Society*, 51(3), 406–413. (Moore–Penrose pseudoinverse used in `np.linalg.pinv` magnitude inversion.)
- **Griffin, D. W., & Lim, J. S. (1984).** Signal Estimation from Modified Short-Time Fourier Transform. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 32(2), 236–243. (Overlap-add Hann-windowed STFT/iSTFT reconstruction.)
