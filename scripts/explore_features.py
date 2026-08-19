"""How much do features scatter within a condition, and does damage exceed it?"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIGS = ROOT / "outputs" / "figures"

ORDER = ["healthy", "s0_light", "s0_moderate", "s0_severe", "s2_moderate", "s2_severe"]


def main():
    FIGS.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(PROCESSED / "features.csv")

    # mode 1 is strongest at the top floor, so its estimate is cleanest there
    top = features[features["floor"] == "floor5"]

    baseline = top[top["condition"] == "healthy"]["f1"]
    mu, sigma = baseline.mean(), baseline.std()
    print(f"healthy f1: {mu:.4f} +/- {sigma:.4f} Hz  (n={len(baseline)})\n")

    summary = (top.groupby("condition")["f1"]
                  .agg(["mean", "std"])
                  .reindex(ORDER))
    summary["z"] = (summary["mean"] - mu) / sigma
    print(summary.round(4))

    print("\nscatter of f1 by floor (healthy only):")
    print(features[features["condition"] == "healthy"]
          .groupby("floor")["f1"].std().round(4))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    data = [top[top["condition"] == c]["f1"].to_numpy() for c in ORDER]
    axes[0].boxplot(data, tick_labels=ORDER)
    axes[0].axhline(mu, color="grey", ls="--", lw=0.8)
    axes[0].axhspan(mu - 3 * sigma, mu + 3 * sigma, color="grey", alpha=0.15)
    axes[0].set(ylabel="f1 (Hz)", title="mode 1, top floor - grey band is healthy +/- 3 sigma")
    axes[0].tick_params(axis="x", rotation=45)

    for c in ORDER:
        subset = top[top["condition"] == c]
        axes[1].scatter(subset["f1"], subset["f2"], label=c, s=30)
    axes[1].set(xlabel="f1 (Hz)", ylabel="f2 (Hz)", title="conditions in feature space")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    out = FIGS / "feature_scatter.png"
    fig.savefig(out, dpi=150)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()