import numpy as np
from scipy.signal import welch

from shm.features import peak_frequency, time_features


def test_parabolic_fit_beats_plain_argmax():
    """The whole point of the interpolation is to resolve below bin spacing."""
    fs, true_f = 200.0, 2.037
    t = np.arange(0, 60, 1 / fs)
    f, psd = welch(np.sin(2 * np.pi * true_f * t), fs=fs, nperseg=4096)

    crude = f[np.argmax(psd)]
    refined = peak_frequency(f, psd, (1.5, 2.6))

    assert abs(refined - true_f) < abs(crude - true_f)
    assert abs(refined - true_f) < (f[1] - f[0])


def test_gaussian_noise_has_no_kurtosis_or_skew():
    rng = np.random.default_rng(0)
    feats = time_features(rng.standard_normal(100_000))

    assert abs(feats["kurtosis"]) < 0.05
    assert abs(feats["skew"]) < 0.05
    assert abs(feats["rms"] - 1.0) < 0.02