"""Damage-sensitive features extracted from a conditioned acceleration record."""

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew

# where each mode sits in the healthy structure, widened to allow for the
# downward drift that damage causes
MODE_BANDS = [(1.5, 2.6), (5.0, 6.6), (8.4, 10.2), (11.0, 12.8), (12.9, 14.5)]


def time_features(signal):
    """Statistics of the raw waveform - cheap, but sensitive to excitation level."""
    x = np.asarray(signal, dtype=float)
    rms = np.sqrt(np.mean(x ** 2))
    peak = np.max(np.abs(x))
    return {
        "rms": rms,
        "peak": peak,
        "crest": peak / rms,
        "kurtosis": kurtosis(x),
        "skew": skew(x),
    }


def peak_frequency(f, psd, band):
    """Frequency of the strongest peak in `band`, refined to below bin spacing.

    Welch resolves no better than fs/nperseg, and damage moves a mode by less
    than that. Fitting a parabola through the peak and its two neighbours
    recovers the fraction of a bin that plain argmax throws away.
    """
    mask = (f >= band[0]) & (f <= band[1])
    idx = np.flatnonzero(mask)[np.argmax(psd[mask])]

    if idx == 0 or idx == len(psd) - 1:
        return f[idx]

    y0, y1, y2 = np.log(psd[idx - 1:idx + 2])
    denom = y0 - 2 * y1 + y2
    if denom == 0:
        return f[idx]

    return f[idx] + 0.5 * (y0 - y2) / denom * (f[1] - f[0])


def spectral_features(signal, fs, nperseg=4096):
    """Natural frequencies plus the spectral centre of mass."""
    f, psd = welch(np.asarray(signal, dtype=float), fs=fs, nperseg=nperseg)

    out = {f"f{i}": peak_frequency(f, psd, band)
           for i, band in enumerate(MODE_BANDS, start=1)}
    out["centroid"] = np.sum(f * psd) / np.sum(psd)
    return out


def extract(signal, fs, nperseg=4096):
    """Every feature for one channel of one window."""
    return {**time_features(signal), **spectral_features(signal, fs, nperseg)}


if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd
    from shm.preprocessing import condition

    raw = Path(__file__).resolve().parents[1] / "data" / "raw"
    fs = 200.0

    for name, truth in [("healthy_00.csv", 2.0259), ("s0_severe_00.csv", 1.9403)]:
        signal = pd.read_csv(raw / name)["floor5"].to_numpy()
        feats = extract(condition(signal, fs), fs)
        print(f"\n{name}   (true f1 = {truth} Hz)")
        for key, value in feats.items():
            print(f"  {key:9s} {value:10.4f}")