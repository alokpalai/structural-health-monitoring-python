"""Locate damage from the change in modal drift distribution."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[1]))
from shm.preprocessing import condition
from shm.modal import fdd, mode_shape, drift_index
from shm.features import MODE_BANDS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FIGS = ROOT / "outputs" / "figures"

FS = 200.0
FLOORS = [f"floor{i}" for i in range(1, 6)]
N_MODES = 3
N_SPLITS = 200
ORDER = ["s0_light", "s0_moderate", "s0_severe", "s2_moderate", "s2_severe"]


def shapes_for(name):
    signals = pd.read_csv(RAW / name)[FLOORS].to_numpy()
    f, s1, U = fdd(condition(signals, FS), FS)
    return [mode_shape(f, s1, U, MODE_BANDS[m]) for m in range(N_MODES)]


def align(shapes, reference):
    """Flip any shape pointing the opposite way, so averaging doesn't cancel."""
    return [s if np.dot(s, r) >= 0 else -s for s, r in zip(shapes, reference)]


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(RAW / "manifest.csv")

    # FDD is the expensive part - run it once per record and reuse the shapes
    print(f"extracting mode shapes from {len(manifest)} records...")
    cache = {row.file: shapes_for(row.file) for row in manifest.itertuples()}

    reference = cache[manifest["file"].iloc[0]]
    cache = {name: align(shapes, reference) for name, shapes in cache.items()}

    def mean_shapes(files):
        return [np.mean([cache[n][m] for n in files], axis=0) for m in range(N_MODES)]

    def files_of(name):
        return manifest.loc[manifest["condition"] == name, "file"].tolist()

    healthy_files = files_of("healthy")
    healthy = mean_shapes(healthy_files)

    # what does this index look like when nothing is wrong? split the healthy
    # records 5 against 15, matching the real comparison, and repeat
    rng = np.random.default_rng(0)
    null = []
    for _ in range(N_SPLITS):
        shuffled = list(rng.permutation(healthy_files))
        null.append(np.abs(drift_index(mean_shapes(shuffled[5:]),
                                       mean_shapes(shuffled[:5]))).max())

    limit = np.percentile(null, 99)
    print(f"\nhealthy vs healthy, {N_SPLITS} splits: median {np.median(null):.4f}, "
          f"99th percentile {limit:.4f}\n")

    header = "condition     " + "".join(f"{i:>9d}" for i in range(5))
    print(header + "    picked   significant")

    results = {}
    for name in ORDER:
        index = drift_index(healthy, mean_shapes(files_of(name)))
        results[name] = index
        peak = int(np.argmax(index))
        verdict = "yes" if index[peak] > limit else "no"
        print(f"{name:14s}" + "".join(f"{v:9.4f}" for v in index)
              + f"{peak:9d}{verdict:>13s}")

    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.15
    x = np.arange(5)
    for i, name in enumerate(ORDER):
        ax.bar(x + i * width, results[name], width, label=name)
    ax.axhline(limit, color="red", ls="--", lw=1, label="99% healthy noise floor")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(xticks=x + 2 * width, xlabel="storey", ylabel="change in drift share",
           title="modal drift damage index - true damage at storey 0 and storey 2")
    ax.set_xticklabels([f"storey {i}" for i in range(5)])
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = FIGS / "localisation.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()