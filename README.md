# Structural Health Monitoring

Vibration-based damage detection for a multi-storey building, written in Python.

The pipeline simulates a structure under ambient vibration, extracts damage-sensitive
features from the accelerometer records, and tries to answer two questions: is the
structure damaged, and if so, where. The data is simulated rather than measured. That is
a deliberate choice - damage is introduced by reducing the stiffness of a known storey by
a known amount, so every detection can be checked against the truth. On real monitoring
data you never know whether a missed detection was a bad method or an undamaged structure.

## Model

A 5-storey shear frame: each floor is a lumped mass, each storey a spring resisting
relative sideways movement. Floor mass 200 t, storey stiffness 4e8 N/m, 2% Rayleigh
damping. The equations of motion are integrated with Newmark-beta (average acceleration,
unconditionally stable) under random base excitation, which stands in for the wind and
traffic that constantly stir a real building.

Damage is a stiffness reduction in a single storey. The dataset has 45 records of 60 s
at 200 Hz: 20 healthy, and 5 each of 5%, 10% and 20% loss at the ground storey and 10%
and 20% at storey 2.

## Pipeline

1. **Conditioning** - detrend, then a zero-phase 0.5-25 Hz Butterworth bandpass.
   filtfilt is used rather than a one-pass filter because mode shapes are recovered from
   the phase between channels.
2. **Features** - RMS, peak, crest factor, kurtosis, skew, plus the first five natural
   frequencies. Peaks are refined by fitting a parabola through the log-spectrum around
   the maximum, which resolves below the Welch bin spacing.
3. **Detection** - Mahalanobis distance of the frequency vector against a healthy
   baseline. The threshold comes from a scaled F distribution rather than chi-square,
   because the baseline mean and covariance are estimated from a finite sample.
4. **Localisation** - mode shapes are recovered from ambient response by Frequency Domain
   Decomposition, then compared through the change in each storey's share of modal drift.
   The threshold is set by a permutation test on healthy records.

## Results

| method | conditions detected | false alarms |
| --- | --- | --- |
| f1 z-score alone | 0 of 5 | - |
| Mahalanobis on f1-f3 | 2 of 5 (severe only) | 0 of 20 held-out healthy |
| modal drift index | 4 of 5, all localised correctly | 1% by construction |

10% stiffness loss is detected and located correctly. 5% is not detectable by any method
here, and is reported as a miss rather than dressed up.

The single number that explains the difficulty: 20% stiffness loss in a critical storey
moves the fundamental frequency by 4.2%, from 2.026 Hz to 1.940 Hz, while the healthy
records scatter by +/- 0.025 Hz among themselves. Even severe damage sits under three
standard deviations of ordinary variation.

Mode shape distortion is weaker still. MAC between healthy and 20%-damaged mode shapes is
0.9994, 0.9977 and 0.9795 for the first three modes. Differentiating to interstorey drift
is what makes the change usable, because damage is local and displacement is not.

## Validation

- Natural frequencies match the closed-form solution for a uniform shear frame to 10
  decimal places.
- Mode shapes recovered from ambient response alone match the theoretical eigenvectors
  with MAC of 1.0000, 0.9997 and 0.9999 for the first three modes.
- 18 tests covering the model, the filter, the peak interpolation, FDD and the detector.

## Limitations

- **Simulated data.** A shear frame with Rayleigh damping is an idealisation. Real
  structures have nonlinearity, joint friction and soil-structure interaction that this
  model does not produce.
- **Temperature is not modelled.** In practice this is the dominant confounder - a real
  bridge's natural frequency moves 1-2% between morning and afternoon, comparable to the
  damage signal itself. Any deployment would need temperature compensation first.
- **60-second records.** Frequency scatter falls roughly as 1/sqrt(T), so longer records
  would likely bring the 5-10% cases within reach.
- **Requires a healthy baseline.** Every method here compares against known-good data. A
  structure already damaged when monitoring began cannot be assessed this way.
- **Small sample.** Five records per damage condition, so the per-condition detection
  rates carry wide uncertainty.

## Running it

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/generate_dataset.py    # 45 records into data/raw
python scripts/plot_overview.py       # signals and spectra
python scripts/build_features.py      # feature table
python scripts/explore_features.py    # baseline scatter and z scores
python scripts/detect.py              # novelty detection
python scripts/mode_shapes.py         # FDD validation against theory
python scripts/localise.py            # damage localisation

pytest
```

`data/` and `outputs/` are not committed. Every script is seeded, so
`generate_dataset.py` reproduces the dataset exactly.

## Layout

```
shm/            the library
  simulation.py     shear frame model, Newmark integration, ambient records
  preprocessing.py  detrending, bandpass filtering, windowing
  features.py       time and frequency domain features
  modal.py          FDD, mode shapes, MAC, modal drift
  detection.py      Mahalanobis baseline model
scripts/        runnable entry points, one per stage
tests/          pytest suite
notes.md        open questions and things not yet resolved
```
