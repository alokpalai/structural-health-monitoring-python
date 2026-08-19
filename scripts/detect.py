"""Score every record against a healthy baseline and see what trips the alarm."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[1]))
from shm.detection import BaselineModel

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIGS = ROOT / "outputs" / "figures"

# f4 and f5 are unreliable - those modes barely register in the spectrum
FEATURES = ["f1", "f2", "f3"]
ORDER = ["healthy", "s0_light", "s0_moderate", "s0_severe", "s2_moderate", "s2_severe"]


def main():
    features = pd.read_csv(PROCESSED / "features.csv")
    top = features[features["floor"] == "floor5"].reset_index(drop=True)

    # hold out five healthy records - fitting and scoring on the same data
    # would flatter the model and hide overfitting
    healthy = top[top["condition"] == "healthy"]
    train = healthy.iloc[:15]
    held_out = healthy.iloc[15:]

    model = BaselineModel(FEATURES).fit(train)
    limit = model.threshold(alpha=0.01)
    print(f"baseline fitted on {model.n_} records, F limit = {limit:.2f}\n")

    top["distance"] = model.distance(top)

    print("condition       n   mean d2    max d2   flagged")
    for name in ORDER:
        subset = top[top["condition"] == name]
        flagged = (subset["distance"] > limit).mean()
        print(f"{name:14s} {len(subset):3d} {subset['distance'].mean():9.2f} "
              f"{subset['distance'].max():9.2f} {flagged:8.0%}")

    ho = model.distance(held_out)
    print(f"\nheld-out healthy: max d2 = {ho.max():.2f} "
          f"({(ho > limit).sum()}/{len(ho)} false alarms)")

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, name in enumerate(ORDER):
        subset = top[top["condition"] == name]
        ax.scatter(np.full(len(subset), i), subset["distance"], s=35, label=name)
    ax.axhline(limit, color="red", ls="--", lw=1, label="1% false alarm limit")
    ax.set(xticks=range(len(ORDER)), yscale="log",
           ylabel="squared Mahalanobis distance",
           title="novelty score against the healthy baseline")
    ax.set_xticklabels(ORDER, rotation=45)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = FIGS / "novelty_scores.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()