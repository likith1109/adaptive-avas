"""
Adaptive AVAS live demo (Streamlit) -- run with:  streamlit run app.py

Shows the trained Multi-Head MLP and Multi-Head LSTM predicting pedestrian risk and AVAS
warning parameters (volume, pitch, repetition rate) from live slider inputs, and plays a
synthesized warning tone in the browser.

Key demo ideas (Viva Explanation):
  * The MLP only sees the CURRENT frame. The LSTM sees a rolling 20-frame history kept in
    st.session_state, so it has real temporal context.
  * "EV just started moving from a stop" seeds the history with a stationary phase followed by
    an acceleration ramp -- the motion-onset case from reports/figures/motion_onset_case.png.
  * The noise toggle perturbs distance and TTC exactly like the Stage 2.5 ablation, so you can
    show the MLP degrade faster than the LSTM live.
  * Each widget change = one new "frame" (Streamlit reruns on interaction; it is not a 30 fps feed).
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.data.load_pie_annotations import load_config
from src.demo.audio import synthesize_warning_wav
from src.demo.runtime import (
    RISK_NAMES,
    apply_noise,
    build_frame,
    expected_risk,
    load_ablation_macro_f1,
    load_feature_stds,
    load_lstm_artifact,
    load_mlp_artifact,
    make_onset_history,
    run_models,
)

BADGE_COLORS = {"none": "#2e7d32", "low": "#f9a825", "medium": "#ef6c00", "high": "#c62828"}

st.set_page_config(page_title="Adaptive AVAS Demo", layout="wide")

CONFIG = load_config("config.yaml")
DEMO = CONFIG["demo"]
DATA = CONFIG["data"]
MODELS = CONFIG["models"]
EVAL = CONFIG["evaluation"]
FEATURE_COLS = MODELS["feature_columns"]
REG_COLS = MODELS["regression_target_columns"]
SEQ_LEN = int(MODELS["lstm"]["sequence_length"])
MIN_CLOSING = float(DATA["min_closing_speed_ms"])
MAX_TTC = float(DATA["max_ttc_s"])
SEED = int(CONFIG.get("seed", 42))


@st.cache_resource
def get_models():
    """Load both checkpoints once per server session."""
    models_dir = Path(MODELS["models_dir"])
    mlp = load_mlp_artifact(models_dir, FEATURE_COLS, REG_COLS)
    lstm = load_lstm_artifact(models_dir, len(FEATURE_COLS), len(REG_COLS))
    return mlp, lstm


@st.cache_data
def get_feature_stds():
    return load_feature_stds(Path(DATA["output_dataset_path"]), EVAL["noisy_features"])


@st.cache_data
def get_ablation():
    return load_ablation_macro_f1(Path(EVAL["noise_robustness_csv_path"]))


mlp_art, lstm_art = get_models()
feature_stds = get_feature_stds()
ablation = get_ablation()

# ----------------------------------------------------------------------------- session state
ss = st.session_state
INTERP_FRAMES = int(DEMO["interpolation_frames"])
if "history" not in ss:
    ss.history = []  # list of raw (possibly noisy) frames, newest last, max SEQ_LEN
    ss.rng = np.random.default_rng(SEED)
    ss.last_sig = None
    ss.last_inputs = None  # previous (speed, distance, closing) slider values, used for interpolation
    ss.last_onset = False


def reset_history() -> None:
    ss.history = []
    ss.last_sig = None
    ss.last_inputs = None
    ss.last_onset = False


st.title("Adaptive AVAS - live demo")
st.caption(
    "Pedestrian risk + warning-sound parameters from a single-frame MLP or a 20-frame LSTM. "
    "Each slider change adds frames to the history (see the interpolation toggle)."
)

left, right = st.columns([1, 1.25], gap="large")

# ----------------------------------------------------------------------------- inputs
with left:
    st.subheader("Inputs")
    model_choice = st.selectbox(
        "Model",
        ["LSTM", "MLP"],
        index=["LSTM", "MLP"].index(DEMO["default_model"]),
        help="LSTM = 20-frame history (default, stronger under noise). MLP = current frame only.",
    )
    speed = st.slider(
        "EV speed (km/h)",
        float(DEMO["speed_min_kmh"]), float(DEMO["speed_max_kmh"]), float(DEMO["speed_default_kmh"]), 1.0,
    )
    distance = st.slider(
        "Pedestrian distance (m)",
        float(DEMO["distance_min_m"]), float(DEMO["distance_max_m"]), float(DEMO["distance_default_m"]), 0.5,
    )
    closing = st.slider(
        "Relative closing speed (m/s, negative = moving away)",
        float(DEMO["closing_min_ms"]), float(DEMO["closing_max_ms"]), float(DEMO["closing_default_ms"]), 0.1,
    )
    onset = st.toggle(
        "EV just started moving from a stop",
        help="Seeds the history with ~15 stationary frames then an acceleration ramp up to the slider speed.",
    )
    noise_on = st.toggle("Add synthetic sensor noise (distance & TTC)")
    noise_pct = 0
    if noise_on:
        noise_pct = st.slider(
            "Noise level (% of each feature's std)",
            0, int(DEMO["noise_max_pct"]), int(DEMO["noise_max_pct"]) // 2, int(DEMO["noise_step_pct"]),
        )
    interp = st.toggle(
        "Interpolate slider changes",
        value=True,
        key="interp",
        help="On: each slider change inserts smooth intermediate frames. Off: one raw frame per change.",
    )
    if interp:
        st.caption(
            f"**Mode: interpolated** - each slider change adds {INTERP_FRAMES} intermediate frames plus the new "
            "value, so the LSTM sees a smooth, continuous approach. This is closest to a real-world approach "
            "and to the conditions of the Stage 2.5 ablation (smooth trajectories + independent per-frame noise)."
        )
    else:
        st.caption(
            "**Mode: raw** - each slider change adds exactly one frame, so the underlying signal can jump "
            "abruptly. That is a harsher worst-case stress test and physically unrealistic at 30 fps; with the "
            "noise toggle on, the LSTM is penalised for the jumps themselves, not just for sensor noise."
        )
    st.button("Reset history", on_click=reset_history)

    if speed < 0.5 and closing > 1.0 and not onset:
        st.caption("Note: EV is stopped but closing speed is high - physically unusual, shown as entered.")
    if closing < 0:
        st.caption("Negative closing speed is fed to the models as 0 (training data clipped it at 0).")

# ----------------------------------------------------------------------------- update history
sig = (round(speed, 3), round(distance, 3), round(closing, 3), bool(onset), int(noise_pct))
noise_ratio = noise_pct / 100.0


def noisy(frame: np.ndarray) -> np.ndarray:
    return apply_noise(frame, ss.rng, noise_ratio, FEATURE_COLS, EVAL["noisy_features"], feature_stds)


clean_frame = build_frame(speed, distance, closing, MIN_CLOSING, MAX_TTC)
new_vals = (float(speed), float(distance), float(closing))
if onset and not ss.last_onset:
    # Toggle just switched on: build a stationary -> acceleration history
    seeded = make_onset_history(
        speed, distance, closing, SEQ_LEN,
        int(DEMO["onset_stationary_frames"]), int(DEMO["onset_ramp_frames"]), MIN_CLOSING, MAX_TTC,
    )
    ss.history = [noisy(f) for f in seeded]
elif sig != ss.last_sig:
    # Any input change adds frames (dropdowns / buttons / the interpolation toggle do not change sig)
    old_vals = ss.last_inputs
    if interp and old_vals is not None and new_vals != old_vals:
        # Smooth approach: n intermediate frames between old and new values, then the new value itself.
        # Noise (if on) is drawn independently for every frame, like the Stage 2.5 ablation.
        n_mid = INTERP_FRAMES
        for k in range(1, n_mid + 2):
            frac = k / (n_mid + 1)
            v = [o + (nw - o) * frac for o, nw in zip(old_vals, new_vals)]
            ss.history.append(noisy(build_frame(v[0], v[1], v[2], MIN_CLOSING, MAX_TTC)))
    else:
        # Raw mode (or only the noise/onset setting changed): exactly one new frame
        ss.history.append(noisy(clean_frame))
    ss.history = ss.history[-SEQ_LEN:]
ss.last_sig = sig
ss.last_inputs = new_vals
ss.last_onset = bool(onset)

# ----------------------------------------------------------------------------- inference
out = run_models(ss.history, mlp_art, lstm_art)
key = "lstm" if model_choice == "LSTM" else "mlp"
probs_last = out[f"{key}_probs"][-1]
reg_last = out[f"{key}_reg"][-1]
risk_idx = int(np.argmax(probs_last))
risk_name = RISK_NAMES[risk_idx]
volume_db, pitch_hz, rep_hz = [float(v) for v in reg_last]

# ----------------------------------------------------------------------------- outputs
with right:
    st.subheader(f"Prediction ({model_choice})")
    st.markdown(
        f"<div style='display:inline-block;padding:10px 28px;border-radius:10px;"
        f"background:{BADGE_COLORS[risk_name]};color:white;font-size:28px;font-weight:700;'>"
        f"RISK: {risk_name.upper()}</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Class probabilities: " + " | ".join(f"{n} {p:.2f}" for n, p in zip(RISK_NAMES, probs_last))
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Volume", f"{volume_db:.1f} dB")
    c2.metric("Pitch", f"{pitch_hz:.0f} Hz")
    c3.metric("Repetition rate", f"{rep_hz:.2f} Hz")

    st.markdown("**Risk score over the last frames** (0 = none ... 3 = high)")
    n_hist = len(ss.history)
    idx = list(range(-(n_hist - 1), 1))
    chart_df = pd.DataFrame(
        {
            "frame": idx * 2,
            "model": ["MLP (current frame)"] * n_hist + ["LSTM (20-frame window)"] * n_hist,
            "risk score": list(expected_risk(out["mlp_probs"])) + list(expected_risk(out["lstm_probs"])),
        }
    )
    chart = (
        alt.Chart(chart_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("frame:Q", title="frames ago (0 = now)"),
            y=alt.Y("risk score:Q", scale=alt.Scale(domain=[0, 3])),
            color=alt.Color("model:N", legend=alt.Legend(orient="bottom", title=None)),
        )
        .properties(height=220)
    )
    st.altair_chart(chart, width="stretch")
    if n_hist < SEQ_LEN:
        st.caption(
            f"History: {n_hist}/{SEQ_LEN} frames. With few frames the LSTM pads by repeating the first frame, "
            "so move the sliders a few times (or use the motion-onset toggle) to give it real context."
        )
    else:
        st.caption(f"History: {n_hist}/{SEQ_LEN} frames (full window).")
    if not interp:
        st.caption(
            "Tip (raw mode): drag sliders gradually. A big jump between two frames is unrealistic at 30 fps, and "
            "the LSTM deliberately smooths over it, so it lags the MLP at threshold crossings."
        )

    if noise_on:
        last = ss.history[-1]
        i_d, i_t = FEATURE_COLS.index("ped_distance_m"), FEATURE_COLS.index("ttc_s")
        st.caption(
            f"Noise {noise_pct}%: distance {clean_frame[i_d]:.1f} -> {last[i_d]:.1f} m, "
            f"TTC {clean_frame[i_t]:.1f} -> {last[i_t]:.1f} s (what the models actually received)."
        )
    if noise_pct in ablation.index:
        row = ablation.loc[noise_pct]
        st.caption(
            f"Stage 2.5 test-split macro-F1 at {noise_pct}% noise (reports/noise_robustness.csv): "
            f"MLP {row['Multi-Head PyTorch MLP']:.3f} | LSTM {row['Multi-Head PyTorch LSTM']:.3f}"
        )

    st.subheader("Warning tone")
    wav_bytes = synthesize_warning_wav(pitch_hz, volume_db, rep_hz, DEMO["tone"])
    a1, a2 = st.columns([1, 1])
    play_now = a1.button("Play warning tone")
    auto = a2.checkbox("Auto-play on change", value=False)
    st.audio(wav_bytes, format="audio/wav", loop=True, autoplay=bool(play_now or auto))
    st.caption(
        "Tone = sine mixture at the predicted pitch, beeping at the predicted repetition rate. "
        "Loudness is a relative mapping of the predicted dB, not a calibrated level."
    )
