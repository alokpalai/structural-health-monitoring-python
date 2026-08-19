"""Recover mode shapes from ambient data and check them against theory."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[1]))
from shm.simulation import Structure, modal_properties
from shm.preprocessing import condition
from shm.modal import fdd, mode_shape, mac
from shm.features import MODE_BANDS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FIGS = ROOT / "outputs" / "figures"

FS = 200.0
FLOORS = [f"floor{i}" for i in range(1, 6)]


def shapes_from(name, n_modes=3):
    signals = pd.read_csv(RAW / name)[FLOORS].to_numpy()
    f, s1, U = fdd(condition(signals, FS), FS)
    return [mode_shape(f, s1, U, MODE_BANDS[m]) for m in range(n_modes)]


def main():
    FIGS.mkdir(parents=True, exist_ok=True)

    building = Structure.uniform(5, 2.0e5, 4.0e8)
    _, theory = modal_properties(building)

    measured = shapes_from("healthy_00.csv")

    print("mode   MAC vs theory")
    for m, shape in enumerate(measured):
        print(f"{m + 1:4d}   {mac(shape, theory[:, m]):.4f}")

    damaged = shapes_from("s0_severe_00.csv")
    print("\nmode   MAC healthy vs damaged")
    for m in range(len(measured)):
        print(f"{m + 1:4d}   {mac(measured[m], damaged[m]):.4f}")

    heights = np.arange(1, 6)
    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
    for m, ax in enumerate(axes):
        ax.plot(theory[:, m], heights, "o-", label="theory")
        ax.plot(measured[m], heights, "s--", label="measured, healthy")
        ax.plot(damaged[m], heights, "^:", label="measured, damaged")
        ax.axvline(0, color="grey", lw=0.5)
        ax.set(xlabel="modal amplitude", title=f"mode {m + 1}")
    axes[0].set_ylabel("floor")
    axes[0].legend(fontsize=8)

    fig.tight_layout()
    out = FIGS / "mode_shapes.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()