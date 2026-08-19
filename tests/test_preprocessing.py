import numpy as np

from shm.preprocessing import condition, windows


def test_conditioning_strips_offset_drift_and_hum():
    fs = 200.0
    t = np.arange(0, 60, 1 / fs)
    clean = np.sin(2 * np.pi * 2.0 * t)
    dirty = clean + 5.0 + 0.02 * t + 0.3 * np.sin(2 * np.pi * 60.0 * t)

    fixed = condition(dirty, fs)

    assert abs(fixed.mean()) < 0.01
    assert abs(fixed.std() - clean.std()) < 0.01


def test_windows_have_the_right_size_and_spacing():
    fs = 200.0
    blocks = list(windows(np.zeros(int(60 * fs)), fs, window_s=20.0, overlap=0.5))

    assert len(blocks) == 5
    assert all(len(block) == 4000 for _, block in blocks)
    assert blocks[1][0] == 10.0