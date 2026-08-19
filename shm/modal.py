"""Operational modal analysis - mode shapes from ambient response alone."""

import numpy as np
from scipy.signal import csd


def cross_spectral_matrix(signals, fs, nperseg=4096):
    """G[k, i, j] is the cross spectrum of channels i and j at frequency f[k]."""
    signals = np.asarray(signals, dtype=float)
    n_ch = signals.shape[1]

    f, first = csd(signals[:, 0], signals[:, 0], fs=fs, nperseg=nperseg)
    G = np.empty((len(f), n_ch, n_ch), dtype=complex)
    G[:, 0, 0] = first

    for i in range(n_ch):
        for j in range(n_ch):
            if (i, j) != (0, 0):
                _, G[:, i, j] = csd(signals[:, i], signals[:, j], fs=fs, nperseg=nperseg)

    return f, G


def fdd(signals, fs, nperseg=4096):
    """Frequency domain decomposition.

    Returns the frequency axis, the first singular value (a pooled spectrum),
    and the singular vectors that hold the mode shapes.
    """
    f, G = cross_spectral_matrix(signals, fs, nperseg)
    U, S, _ = np.linalg.svd(G)          # batched over every frequency at once
    return f, S[:, 0], U


def mode_shape(f, s1, U, band):
    """Mode shape at the strongest peak inside `band`, normalised and real."""
    mask = (f >= band[0]) & (f <= band[1])
    idx = np.flatnonzero(mask)[np.argmax(s1[mask])]

    vec = U[idx, :, 0]
    ref = np.argmax(np.abs(vec))
    vec = vec * np.exp(-1j * np.angle(vec[ref]))   # rotate so the peak entry is real
    shape = np.real(vec)
    return shape / shape[ref]


def mac(a, b):
    """Modal Assurance Criterion: 1 means the same shape, 0 means unrelated.

    Insensitive to scaling, which is what you want - eigenvector magnitude is
    arbitrary and only the pattern carries meaning.
    """
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    num = np.abs(np.vdot(a, b)) ** 2
    return float(np.real(num / (np.vdot(a, a) * np.vdot(b, b))))