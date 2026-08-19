"""Turn every raw record into a row of features."""

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from shm.features import extract
from shm.preprocessing import condition

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

FS = 200.0
FLOORS = [f"floor{i}" for i in range(1, 6)]


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(RAW / "manifest.csv")

    rows = []
    for record in manifest.itertuples():
        frame = pd.read_csv(RAW / record.file)

        for floor in FLOORS:
            signal = condition(frame[floor].to_numpy(), FS)
            rows.append({
                "file": record.file,
                "condition": record.condition,
                "storey": record.storey,
                "severity": record.severity,
                "floor": floor,
                **extract(signal, FS),
            })

    features = pd.DataFrame(rows)
    out = PROCESSED / "features.csv"
    features.to_csv(out, index=False)

    print(f"{len(features)} rows written to {out}\n")
    print(features.groupby("condition")[["f1", "f2", "f3", "rms", "centroid"]]
                  .mean().round(4))


if __name__ == "__main__":
    main()