"""Dashboard: pick a record and see what the monitoring pipeline makes of it."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from scipy.signal import welch

from shm.preprocessing import condition
from shm.detection import BaselineModel
from shm.modal import fdd, mode_shape, drift_index
from shm.features import MODE_BANDS

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

FS = 200.0
FLOORS = [f"floor{i}" for i in range(1, 6)]
N_MODES = 3
FEATURES = ["f1", "f2", "f3"]


@st.cache_data
def load_manifest():
    return pd.read_csv(RAW / "manifest.csv")


@st.cache_data
def load_features():
    return pd.read_csv(PROCESSED / "features.csv")


@st.cache_data
def load_record(name):
    return pd.read_csv(RAW / name)


@st.cache_resource
def baseline_model():
    features = load_features()
    healthy = features[(features["floor"] == "floor5")
                       & (features["condition"] == "healthy")]
    return BaselineModel(FEATURES).fit(healthy.iloc[:15])


@st.cache_data(show_spinner="running FDD on every record, one time only...")
def all_shapes():
    """Mode shapes for every record, sign-aligned to a common reference."""
    manifest = load_manifest()
    raw = {}
    for name in manifest["file"]:
        signals = load_record(name)[FLOORS].to_numpy()
        f, s1, U = fdd(condition(signals, FS), FS)
        raw[name] = [mode_shape(f, s1, U, MODE_BANDS[m]) for m in range(N_MODES)]

    ref = raw[manifest["file"].iloc[0]]
    return {n: [s if np.dot(s, r) >= 0 else -s for s, r in zip(shapes, ref)]
            for n, shapes in raw.items()}


def mean_shapes(cache, files):
    return [np.mean([cache[n][m] for n in files], axis=0) for m in range(N_MODES)]


@st.cache_data
def healthy_files():
    manifest = load_manifest()
    return list(manifest.loc[manifest["condition"] == "healthy", "file"])


@st.cache_data
def single_record_limit():
    """How large does the drift index get for one healthy record against the rest?

    The threshold in localise.py assumes five records are averaged. A single
    record is far noisier, so it needs its own limit - measured leave-one-out.
    """
    cache = all_shapes()
    files = healthy_files()
    null = [np.abs(drift_index(mean_shapes(cache, [f for f in files if f != name]),
                               cache[name])).max()
            for name in files]
    return float(np.percentile(null, 95))


st.set_page_config(page_title="SHM dashboard", layout="wide")
st.title("Structural health monitoring")
st.caption("5-storey shear frame, ambient vibration, 60 s records at 200 Hz")

manifest = load_manifest()
features = load_features()

name = st.sidebar.selectbox("record", manifest["file"])
row = manifest[manifest["file"] == name].iloc[0]

st.sidebar.markdown("**ground truth**")
if row["storey"] < 0:
    st.sidebar.write("undamaged")
else:
    st.sidebar.write(f"storey {row['storey']}, {row['severity']:.0%} stiffness loss")

model = baseline_model()
limit = model.threshold()
feat = features[(features["file"] == name) & (features["floor"] == "floor5")]
score = float(model.distance(feat)[0])

left, middle, right = st.columns(3)
left.metric("f1", f"{feat['f1'].iloc[0]:.4f} Hz")
middle.metric("novelty score", f"{score:.1f}", delta=f"limit {limit:.1f}",
              delta_color="off")
right.metric("verdict", "DAMAGE" if score > limit else "normal")

record = load_record(name)
signal = condition(record["floor5"].to_numpy(), FS)

plot_left, plot_right = st.columns(2)

with plot_left:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    window = record["time"] <= 15.0
    ax.plot(record.loc[window, "time"], record.loc[window, "floor5"], lw=0.6)
    ax.set(xlabel="time (s)", ylabel="accel (m/s2)", title="top floor, first 15 s")
    fig.tight_layout()
    st.pyplot(fig)

with plot_right:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    f, psd = welch(signal, fs=FS, nperseg=4096)
    ax.semilogy(f, psd, lw=0.8)
    ax.axvline(feat["f1"].iloc[0], color="red", ls="--", lw=1,
               label=f"f1 = {feat['f1'].iloc[0]:.3f} Hz")
    ax.set(xlim=(0, 16), xlabel="frequency (Hz)", ylabel="PSD", title="spectrum")
    ax.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)

st.subheader("where is the damage?")

cache = all_shapes()
index = drift_index(mean_shapes(cache, healthy_files()), cache[name])
drift_limit = single_record_limit()

fig, ax = plt.subplots(figsize=(10, 3.5))
colours = ["tab:red" if v > drift_limit else "tab:blue" for v in index]
ax.bar(range(5), index, color=colours)
ax.axhline(drift_limit, color="red", ls="--", lw=1, label="healthy noise floor (95%)")
ax.axhline(0, color="grey", lw=0.8)
ax.set(xticks=range(5), xlabel="storey", ylabel="change in drift share")
ax.set_xticklabels([f"storey {i}" for i in range(5)])
ax.legend(fontsize=8)
fig.tight_layout()
st.pyplot(fig)

peak = int(np.argmax(index))
if index[peak] > drift_limit:
    st.warning(f"drift index points at storey {peak}")
else:
    st.info("no storey clears the healthy noise floor for a single record")