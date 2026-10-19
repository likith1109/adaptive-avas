"""
Model loading, feature construction, history building and inference for the Streamlit demo.

Feature order must match training (config.yaml -> models.feature_columns):
    [ego_speed_kmh, ped_distance_m, relative_speed_ms, ttc_s]
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.models.lstm import (
    LSTMTrainedArtifact,
    MultiHeadAVASLSTM,
    build_sliding_windows_from_array,
    load_saved_mlp_artifact,
)
from src.models.mlp import MLPTrainedArtifact

RISK_NAMES = ["none", "low", "medium", "high"]
RISK_VALUES = np.array([0.0, 1.0, 2.0, 3.0])


def _make_scaler(mean: Any, scale: Any, n_features: int) -> StandardScaler:
    """Rebuild a fitted StandardScaler from the mean/scale stored in a checkpoint."""
    sc = StandardScaler()
    sc.mean_ = np.array(mean, dtype=np.float64)
    sc.scale_ = np.array(scale, dtype=np.float64)
    sc.var_ = sc.scale_ ** 2
    sc.n_features_in_ = n_features
    return sc


def load_lstm_artifact(models_dir: Path, n_features: int, n_targets: int) -> LSTMTrainedArtifact:
    """Load models/multihead_lstm.pt (weights + scalers) for CPU inference."""
    device = torch.device("cpu")
    ckpt = torch.load(models_dir / "multihead_lstm.pt", map_location=device, weights_only=False)
    net = MultiHeadAVASLSTM(
        input_dim=n_features,
        hidden_dim=int(ckpt["hidden_dim"]),
        num_layers=int(ckpt["num_layers"]),
        num_classes=4,
        num_reg_targets=n_targets,
        dropout=float(ckpt["dropout"]),
        seq_len=int(ckpt["seq_len"]),
    ).to(device)
    net.load_state_dict(ckpt["model_state_dict"])
    net.eval()
    return LSTMTrainedArtifact(
        model=net,
        feature_scaler=_make_scaler(ckpt["feature_scaler_mean"], ckpt["feature_scaler_scale"], n_features),
        target_scaler=_make_scaler(ckpt["target_scaler_mean"], ckpt["target_scaler_scale"], n_targets),
        seq_len=int(ckpt["seq_len"]),
        best_epoch=int(ckpt["best_epoch"]),
        val_history=ckpt.get("val_history", []),
        device=device,
    )


def load_mlp_artifact(models_dir: Path, feature_cols: List[str], reg_cols: List[str]) -> MLPTrainedArtifact:
    """Load models/multihead_mlp.pt (weights + scalers) for CPU inference."""
    return load_saved_mlp_artifact(models_dir, feature_cols, reg_cols)


def build_frame(
    speed_kmh: float,
    distance_m: float,
    closing_ms: float,
    min_closing_ms: float,
    max_ttc_s: float,
) -> np.ndarray:
    """
    Build one raw feature frame [speed, distance, relative_speed, ttc] from slider values.

    Matches the training data: relative speed was clipped at >= 0 (a pedestrian moving away
    simply has no closing speed), and TTC = distance / relative_speed, capped at max_ttc_s,
    with TTC = max_ttc_s when the closing speed is below min_closing_ms.
    """
    rel = max(0.0, float(closing_ms))
    if rel >= min_closing_ms:
        ttc = float(np.clip(distance_m / rel, 0.0, max_ttc_s))
    else:
        ttc = float(max_ttc_s)
    return np.array([speed_kmh, distance_m, rel, ttc], dtype=np.float64)


def apply_noise(
    frame: np.ndarray,
    rng: np.random.Generator,
    noise_ratio: float,
    feature_cols: List[str],
    noisy_features: List[str],
    feature_stds: Dict[str, float],
) -> np.ndarray:
    """
    Add zero-mean Gaussian noise (std = noise_ratio * feature std) to distance and TTC,
    exactly like the Stage 2.5 noise-robustness ablation.
    """
    out = frame.copy()
    if noise_ratio <= 0.0:
        return out
    for name in noisy_features:
        idx = feature_cols.index(name)
        out[idx] += rng.normal(0.0, noise_ratio * feature_stds[name])
    return out


def make_onset_history(
    speed_kmh: float,
    distance_m: float,
    closing_ms: float,
    total_frames: int,
    stationary_frames: int,
    ramp_frames: int,
    min_closing_ms: float,
    max_ttc_s: float,
) -> List[np.ndarray]:
    """
    Clean history for the "EV just started moving from a stop" toggle:
      - `stationary_frames` frames with speed 0 and no closing speed,
      - `ramp_frames` frames ramping speed and closing speed up to the slider values,
      - any remaining frames at the full slider values.
    Distance is held at the slider value. The LSTM sees the real onset; the MLP only sees the last frame.
    """
    frames: List[np.ndarray] = []
    for _ in range(stationary_frames):
        frames.append(build_frame(0.0, distance_m, 0.0, min_closing_ms, max_ttc_s))
    for k in range(ramp_frames):
        f = (k + 1) / float(ramp_frames)
        frames.append(build_frame(speed_kmh * f, distance_m, closing_ms * f, min_closing_ms, max_ttc_s))
    while len(frames) < total_frames:
        frames.append(build_frame(speed_kmh, distance_m, closing_ms, min_closing_ms, max_ttc_s))
    return frames[-total_frames:]


def run_models(
    history: List[np.ndarray],
    mlp_art: MLPTrainedArtifact,
    lstm_art: LSTMTrainedArtifact,
) -> Dict[str, np.ndarray]:
    """
    Run both models at every position of the history.

    - MLP: each frame is scored on its own (single-frame model).
    - LSTM: each position gets a 20-frame window ending at that frame (positions near the start
      of the history are padded by repeating the first frame, as during training).
    Returns class probabilities (L, 4) and regression outputs in real units (L, 3) per model.
    """
    X = np.asarray(history, dtype=np.float64)
    n = len(X)

    # Single-frame MLP
    xs = torch.from_numpy(mlp_art.feature_scaler.transform(X).astype(np.float32)).to(mlp_art.device)
    mlp_art.model.eval()
    with torch.no_grad():
        logits, reg_std = mlp_art.model(xs)
        mlp_probs = torch.softmax(logits, dim=1).cpu().numpy()
        mlp_reg = mlp_art.target_scaler.inverse_transform(reg_std.cpu().numpy())

    # 20-frame LSTM
    scaled = lstm_art.feature_scaler.transform(X).astype(np.float32)
    seq = build_sliding_windows_from_array(scaled, np.zeros(n, dtype=np.int64), seq_len=lstm_art.seq_len)
    _, lstm_reg, lstm_probs = lstm_art.predict_from_sequences(seq)

    return {
        "mlp_probs": mlp_probs,
        "mlp_reg": mlp_reg,
        "lstm_probs": lstm_probs,
        "lstm_reg": lstm_reg,
    }


def expected_risk(probs: np.ndarray) -> np.ndarray:
    """Continuous risk score = sum_c c * P(class c), in [0, 3]."""
    return probs @ RISK_VALUES


def load_feature_stds(dataset_path: Path, feature_names: List[str]) -> Dict[str, float]:
    """Std of each noisy feature on the test split (same scale the Stage 2.5 ablation used)."""
    df = pd.read_csv(dataset_path, usecols=["split"] + feature_names)
    test = df[df["split"] == "test"]
    return {f: float(test[f].std(ddof=1)) for f in feature_names}


def load_ablation_macro_f1(noise_csv_path: Path) -> pd.DataFrame:
    """Macro-F1 per model and noise level from reports/noise_robustness.csv (rows=noise_pct)."""
    df = pd.read_csv(noise_csv_path)
    return df.pivot(index="noise_pct", columns="model", values="macro_f1")
