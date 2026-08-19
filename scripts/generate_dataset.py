"""Generate the synthetic SHM dataset: healthy baseline plus damage scenarios."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from shm.simulation import Structure, simulate

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

FS = 200.0
DURATION = 60.0

# label, damaged storey, severity, number of records
SCENARIOS = [
    ("healthy",     None, 0.00, 20),
    ("s0_light",    0,    0.05, 5),
    ("s0_moderate", 0,    0.10, 5),
    ("s0_severe",   0,    0.20, 5),
    ("s2_moderate", 2,    0.10, 5),
    ("s2_severe",   2,    0.20, 5),
]


def main():
    baseline = Structure.uniform(5, 2.0e5, 4.0e8)
    RAW.mkdir(parents=True, exist_ok=True)

    manifest = []
    seed = 0

    for label, storey, severity, n_records in SCENARIOS:
        structure = baseline if storey is None else baseline.with_damage(storey, severity)

        for r in range(n_records):
            seed += 1
            t, accel = simulate(structure, duration=DURATION, fs=FS, seed=seed)

            frame = pd.DataFrame(accel, columns=[f"floor{i + 1}" for i in range(accel.shape[1])])
            frame.insert(0, "time", t)

            name = f"{label}_{r:02d}.csv"
            frame.to_csv(RAW / name, index=False)

            manifest.append({
                "file": name,
                "condition": label,
                "storey": -1 if storey is None else storey,
                "severity": severity,
                "seed": seed,
            })

        print(f"{label}: {n_records} records")

    pd.DataFrame(manifest).to_csv(RAW / "manifest.csv", index=False)
    print(f"\n{len(manifest)} records written to {RAW}")


if __name__ == "__main__":
    main()