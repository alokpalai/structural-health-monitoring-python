
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FIGS = ROOT / "outputs" / "figures"

FS = 200.0
FLOORS = [f"floor{i}" for i in range(1, 6)]


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    healthy = pd.read_csv(RAW / "healthy_00.csv")
    manifest = pd.read_csv(RAW / "manifest.csv")

    fig, axes = plt.subplots(3, 1, figsize=(10, 11))

    # ten seconds of the top floor - is this even a sensible signal?
    window = healthy["time"] <= 10.0
    axes[0].plot(healthy.loc[window, "time"], healthy.loc[window, "floor5"], lw=0.6)
    axes[0].set(xlabel="time (s)", ylabel="accel (m/s2)",
                title="top floor, healthy - 10 s of ambient response")

    # all five floors, full band
    for col in FLOORS:
        f, psd = welch(healthy[col].to_numpy(), fs=FS, nperseg=4096)
        axes[1].semilogy(f, psd, lw=0.8, label=col)
    axes[1].set(xlim=(0, 20), xlabel="frequency (Hz)", ylabel="PSD",
                title="healthy spectra - the five modes")
    axes[1].legend(fontsize=8)

    # one record is far too noisy to compare peaks, so average across
    # every record of each condition
    for condition, label in [("healthy", "healthy"), ("s0_severe", "20% loss, storey 0")]:
        files = manifest.loc[manifest["condition"] == condition, "file"]
        stack = []
        for name in files:
            signal = pd.read_csv(RAW / name)["floor5"].to_numpy()
            f, psd = welch(signal, fs=FS, nperseg=4096)
            stack.append(psd)

        mean_psd = np.mean(stack, axis=0)
        axes[2].semilogy(f, mean_psd, lw=1.2, label=label)

        band = (f > 1.5) & (f < 2.5)
        print(f"{condition}: mode 1 peak at {f[band][np.argmax(mean_psd[band])]:.3f} Hz")

    axes[2].set(xlim=(1.5, 2.5), xlabel="frequency (Hz)", ylabel="PSD",
                title="mode 1, averaged over all records of each condition")
    axes[2].legend()

    fig.tight_layout()
    out = FIGS / "dataset_overview.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()