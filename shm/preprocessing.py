"""Signal conditioning applied before any feature is computed."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.signal import detrend as _detrend


def detrend(signal):
    """Strip DC offset and linear drift from every channel."""
    return _detrend(np.asarray(signal, dtype=float), axis=0, type="linear")


def bandpass(signal, fs, low=0.5, high=25.0, order=4):
    """Zero-phase Butterworth bandpass.

    filtfilt runs the filter forwards then backwards, so it introduces no phase
    shift. That matters here: mode shapes are recovered from the phase between
    channels, and an ordinary filter would rotate them.
    """
    sos = butter(order, [low, high], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(signal, dtype=float), axis=0)


def condition(signal, fs, low=0.5, high=25.0):
    """The standard chain: detrend, then bandpass."""
    return bandpass(detrend(signal), fs, low, high)


def windows(signal, fs, window_s=20.0, overlap=0.5):
    """Split a record into overlapping blocks, yielding (start_time, block)."""
    signal = np.asarray(signal, dtype=float)
    n = int(window_s * fs)
    step = int(n * (1 - overlap))
    for start in range(0, len(signal) - n + 1, step):
        yield start / fs, signal[start:start + n]
        
        

if __name__ == "__main__":
    fs = 200.0
    t = np.arange(0, 60, 1 / fs)

    # 2 Hz structural response, buried under a DC offset, a slow drift,
    # and some 60 Hz mains hum
    clean = np.sin(2 * np.pi * 2.0 * t)
    dirty = clean + 5.0 + 0.02 * t + 0.3 * np.sin(2 * np.pi * 60.0 * t)

    fixed = condition(dirty, fs)

    print(f"dirty:  mean {dirty.mean():8.4f}   rms {dirty.std():.4f}")
    print(f"fixed:  mean {fixed.mean():8.4f}   rms {fixed.std():.4f}")
    print(f"clean:  mean {clean.mean():8.4f}   rms {clean.std():.4f}")

    blocks = list(windows(fixed, fs, window_s=20.0, overlap=0.5))
    print(f"\n{len(blocks)} windows, first starts at t={blocks[0][0]}s, "
          f"length {len(blocks[0][1])} samples")