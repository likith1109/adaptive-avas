"""
Stage 2b: Sensor Noise-Robustness Ablation (Zero Retraining).

Why This Ablation Matters (Viva Explanation):
---------------------------------------------
In Stage 2, the `Threshold Rule-Based` and `Random Forest` baselines achieved 1.0000 Macro-F1 on
clean test inputs because the ground-truth risk labels were defined using exact deterministic
cutoffs on `ped_distance_m` and `ttc_s`, and tree splits / hard rules align with those exact
cutoffs when the features are noise-free.

However, in a real electric vehicle deployment, monocular camera bounding-box height and
Time-To-Collision (TTC) estimates suffer from measurement noise (e.g., bounding-box jitter,
road pitch bumps, partial occlusion). This script evaluates all 5 ALREADY-TRAINED Stage 2 models
WITHOUT retraining on the held-out `test` split while injecting increasing levels of zero-mean
Gaussian noise (0%, 5%, 10%, 20%, 30% of each feature's standard deviation) into `ped_distance_m`
and `ttc_s`, while keeping the ground-truth labels (`risk_label` and target warning parameters)
clean and unchanged.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

from src.data.load_pie_annotations import load_config
from src.models.baselines import ConstantAVASBaseline, ThresholdRuleBaseline
from src.models.mlp import MLPTrainedArtifact, MultiHeadAVASMLP


def load_trained_models_without_retraining(
    config: Dict[str, Any],
    train_df: pd.DataFrame,
    chalmers_df: pd.DataFrame,
) -> Dict[str, Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]]:
    """
    Load all 5 Stage 2 models from disk (`models/`) without retraining any model weights:
      1. `Constant-AVAS`          (deterministic constant predictor from Chalmers means)
      2. `Threshold Rule-Based`   (deterministic config.yaml threshold rules + train class means)
      3. `Logistic + Linear Reg`  (loaded from `models/linear_baseline.pkl`)
      4. `Random Forest`          (loaded from `models/random_forest_baseline.pkl`)
      5. `Multi-Head PyTorch MLP` (loaded from `models/multihead_mlp.pt`)
    """
    data_cfg = config["data"]
    models_cfg = config["models"]
    models_dir = Path(models_cfg["models_dir"])
    feature_cols: List[str] = models_cfg["feature_columns"]
    risk_col: str = models_cfg["risk_label_column"]
    reg_cols: List[str] = models_cfg["regression_target_columns"]

    X_train = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_cls_train = train_df[risk_col].to_numpy(dtype=np.int64)
    y_reg_train = train_df[reg_cols].to_numpy(dtype=np.float64)

    # 1. Constant-AVAS
    const_model = ConstantAVASBaseline(
        predicted_risk_label=int(models_cfg["constant_avas"].get("predicted_risk_label", 2))
    ).fit(chalmers_df)

    # 2. Threshold Rule-Based (deterministic threshold rules from config.yaml; class lookup means from train)
    thresh_model = ThresholdRuleBaseline(
        risk_thresholds=data_cfg["risk_thresholds"],
        feature_columns=feature_cols,
    ).fit(X_train, y_cls_train, y_reg_train)

    # 3. Logistic + Linear Regression (loaded from saved pickle)
    lin_pkl_path = models_dir / "linear_baseline.pkl"
    if not lin_pkl_path.exists():
        raise FileNotFoundError(f"Saved linear baseline not found: {lin_pkl_path}")
    with open(lin_pkl_path, "rb") as f:
        lin_bundle = pickle.load(f)

    def predict_linear(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return (
            lin_bundle["clf"].predict(X).astype(np.int64),
            lin_bundle["reg"].predict(X).astype(np.float64),
        )

    # 4. Random Forest (loaded from saved pickle)
    rf_pkl_path = models_dir / "random_forest_baseline.pkl"
    if not rf_pkl_path.exists():
        raise FileNotFoundError(f"Saved Random Forest baseline not found: {rf_pkl_path}")
    with open(rf_pkl_path, "rb") as f:
        rf_bundle = pickle.load(f)

    def predict_rf(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return (
            rf_bundle["clf"].predict(X).astype(np.int64),
            rf_bundle["reg"].predict(X).astype(np.float64),
        )

    # 5. Multi-Head PyTorch MLP (loaded from saved .pt checkpoint)
    mlp_pt_path = models_dir / "multihead_mlp.pt"
    if not mlp_pt_path.exists():
        raise FileNotFoundError(f"Saved Multi-Head MLP checkpoint not found: {mlp_pt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(mlp_pt_path, map_location=device, weights_only=False)

    mlp_net = MultiHeadAVASMLP(
        input_dim=len(feature_cols),
        hidden_dims=[int(h) for h in ckpt["hidden_dims"]],
        num_classes=4,
        num_reg_targets=len(reg_cols),
        dropout=float(ckpt["dropout"]),
    ).to(device)
    mlp_net.load_state_dict(ckpt["model_state_dict"])
    mlp_net.eval()

    feat_scaler = StandardScaler()
    feat_scaler.mean_ = np.array(ckpt["feature_scaler_mean"], dtype=np.float64)
    feat_scaler.scale_ = np.array(ckpt["feature_scaler_scale"], dtype=np.float64)
    feat_scaler.var_ = feat_scaler.scale_ ** 2
    feat_scaler.n_features_in_ = len(feature_cols)

    targ_scaler = StandardScaler()
    targ_scaler.mean_ = np.array(ckpt["target_scaler_mean"], dtype=np.float64)
    targ_scaler.scale_ = np.array(ckpt["target_scaler_scale"], dtype=np.float64)
    targ_scaler.var_ = targ_scaler.scale_ ** 2
    targ_scaler.n_features_in_ = len(reg_cols)

    mlp_artifact = MLPTrainedArtifact(
        model=mlp_net,
        feature_scaler=feat_scaler,
        target_scaler=targ_scaler,
        best_cls_weight=float(ckpt["best_cls_weight"]),
        best_reg_weight=float(ckpt["best_reg_weight"]),
        best_epoch=int(ckpt["best_epoch"]),
        val_history=ckpt.get("val_history", []),
        device=device,
    )

    return {
        "Constant-AVAS": const_model.predict,
        "Threshold Rule-Based": thresh_model.predict,
        "Logistic + Linear Reg": predict_linear,
        "Random Forest": predict_rf,
        "Multi-Head PyTorch MLP": mlp_artifact.predict,
    }


def inject_feature_noise(
    X_clean: np.ndarray,
    feature_columns: List[str],
    noisy_features: List[str],
    feature_stds: Dict[str, float],
    noise_level_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Create a copy of `X_clean` where zero-mean Gaussian noise with standard deviation
    `noise_level_ratio * std(feature)` is injected into each specified feature
    (`ped_distance_m` and `ttc_s`).
    """
    X_noisy = X_clean.copy()
    if noise_level_ratio <= 0.0:
        return X_noisy

    n_samples = X_noisy.shape[0]
    for feat_name in noisy_features:
        col_idx = feature_columns.index(feat_name)
        sigma = noise_level_ratio * feature_stds[feat_name]
        noise = rng.normal(loc=0.0, scale=sigma, size=n_samples)
        X_noisy[:, col_idx] = X_noisy[:, col_idx] + noise

    return X_noisy


def plot_noise_robustness_curves(
    results_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """
    Plot Accuracy, Macro-F1, and Volume MAE degradation curves across noise levels
    (0% to 30%) for all 5 models on a single figure saved to `reports/figures/noise_robustness.png`.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=160)
    styles = {
        "Constant-AVAS": {"color": "#7f7f7f", "marker": "s", "linestyle": "--", "linewidth": 2.0},
        "Threshold Rule-Based": {"color": "#d62728", "marker": "^", "linestyle": "-.", "linewidth": 2.2},
        "Logistic + Linear Reg": {"color": "#ff7f0e", "marker": "D", "linestyle": "-", "linewidth": 2.2},
        "Random Forest": {"color": "#2ca02c", "marker": "o", "linestyle": "-", "linewidth": 2.2},
        "Multi-Head PyTorch MLP": {"color": "#1f77b4", "marker": "P", "linestyle": "-", "linewidth": 2.5},
        "Multi-Head PyTorch LSTM": {"color": "#9467bd", "marker": "*", "linestyle": "-", "linewidth": 2.8},
    }

    panels = [
        ("macro_f1", "Macro-F1 Score (Classification)", "Macro-F1 (Higher is Better)"),
        ("accuracy", "Classification Accuracy", "Accuracy (Higher is Better)"),
        ("mae_volume_db", "Volume Regression Error (MAE)", "Volume MAE in dB (Lower is Better)"),
    ]

    for ax, (metric_col, title, ylabel) in zip(axes, panels):
        for model_name, grp in results_df.groupby("model", sort=False):
            st = styles.get(model_name, {"marker": "o", "linewidth": 2.0})
            ax.plot(
                grp["noise_pct"],
                grp[metric_col],
                label=model_name,
                **st,
                markersize=6.5,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Injected Sensor Noise on Distance & TTC (% of Feature Std)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(sorted(results_df["noise_pct"].unique()))
        ax.set_xticklabels([f"{int(p)}%" for p in sorted(results_df["noise_pct"].unique())])
        ax.grid(True, linestyle=":", alpha=0.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(6, len(labels)),
        bbox_to_anchor=(0.5, 1.05),
        frameon=True,
        fontsize=9.0,
    )
    fig.suptitle(
        "Stage 2b Sensor Noise-Robustness Ablation on Held-Out Test Split (Zero Retraining)",
        fontsize=13,
        fontweight="bold",
        y=1.12,
    )
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def run_noise_robustness_ablation(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    data_cfg = config["data"]
    models_cfg = config["models"]
    eval_cfg = config["evaluation"]

    dataset_path = Path(data_cfg["output_dataset_path"])
    chalmers_profiles_path = Path(data_cfg["chalmers_profiles_path"])
    csv_out_path = Path(eval_cfg["noise_robustness_csv_path"])
    plot_out_path = Path(eval_cfg["noise_robustness_plot_path"])

    feature_cols: List[str] = models_cfg["feature_columns"]
    risk_col: str = models_cfg["risk_label_column"]
    reg_cols: List[str] = models_cfg["regression_target_columns"]
    noisy_features: List[str] = eval_cfg["noisy_features"]
    noise_levels: List[float] = [float(lvl) for lvl in eval_cfg["noise_std_levels"]]

    print(f"[INFO] Loading dataset from {dataset_path.as_posix()} (test split evaluation only) ...")
    df = pd.read_csv(dataset_path)
    chalmers_df = pd.read_csv(chalmers_profiles_path)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    X_test_clean = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_cls_test = test_df[risk_col].to_numpy(dtype=np.int64)
    y_reg_test = test_df[reg_cols].to_numpy(dtype=np.float64)

    # Compute each perturbed feature's standard deviation on the test split
    feature_stds: Dict[str, float] = {
        feat: float(test_df[feat].std(ddof=1)) for feat in noisy_features
    }

    print("[INFO] Loading trained Stage 2 models from models/ without retraining ...")
    predictors = load_trained_models_without_retraining(config, train_df, chalmers_df)

    rows: List[Dict[str, Any]] = []

    for noise_ratio in noise_levels:
        noise_pct = int(round(noise_ratio * 100))
        # Reset RNG deterministically per noise level so every model sees the exact same noisy test inputs
        rng = np.random.default_rng(seed + noise_pct)
        X_test_noisy = inject_feature_noise(
            X_clean=X_test_clean,
            feature_columns=feature_cols,
            noisy_features=noisy_features,
            feature_stds=feature_stds,
            noise_level_ratio=noise_ratio,
            rng=rng,
        )

        for model_name, predict_fn in predictors.items():
            y_cls_pred, y_reg_pred = predict_fn(X_test_noisy)

            acc = float(accuracy_score(y_cls_test, y_cls_pred))
            macro_f1 = float(f1_score(y_cls_test, y_cls_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
            mae_vol = float(mean_absolute_error(y_reg_test[:, 0], y_reg_pred[:, 0]))
            mae_pitch = float(mean_absolute_error(y_reg_test[:, 1], y_reg_pred[:, 1]))
            mae_rep = float(mean_absolute_error(y_reg_test[:, 2], y_reg_pred[:, 2]))

            rows.append(
                {
                    "model": model_name,
                    "noise_std_ratio": noise_ratio,
                    "noise_pct": noise_pct,
                    "accuracy": acc,
                    "macro_f1": macro_f1,
                    "mae_volume_db": mae_vol,
                    "mae_pitch_hz": mae_pitch,
                    "mae_repetition_rate_hz": mae_rep,
                }
            )

    results_df = pd.DataFrame(rows)
    csv_out_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(csv_out_path, index=False, float_format="%.6f")

    plot_noise_robustness_curves(results_df, plot_out_path)
    print_noise_robustness_summary(results_df, feature_stds, csv_out_path, plot_out_path)

    return results_df


def print_noise_robustness_summary(
    results_df: pd.DataFrame,
    feature_stds: Dict[str, float],
    csv_out_path: Path,
    plot_out_path: Path,
) -> None:
    sep = "=" * 112
    subsep = "-" * 112

    print("\n" + sep)
    print("STAGE 2B: SENSOR NOISE-ROBUSTNESS ABLATION SUMMARY (TEST SPLIT ONLY - ZERO RETRAINING)")
    print(sep)
    print(
        "  Perturbed features (100% std) : "
        + ", ".join([f"{k} (std={v:.2f})" for k, v in feature_stds.items()])
    )

    print("\n[1] MACRO-F1 ACROSS NOISE LEVELS (0% -> 30% FEATURE STD)")
    print(subsep)
    f1_pivot = results_df.pivot(index="model", columns="noise_pct", values="macro_f1")
    f1_pivot = f1_pivot.reindex(results_df["model"].unique())
    f1_pivot.columns = [f"{int(c)}% Noise" for c in f1_pivot.columns]
    f1_pivot["Drop (0% -> 30%)"] = f1_pivot["0% Noise"] - f1_pivot["30% Noise"]
    f1_pivot["Rel Drop (%)"] = np.where(
        f1_pivot["0% Noise"] > 0,
        100.0 * f1_pivot["Drop (0% -> 30%)"] / f1_pivot["0% Noise"],
        0.0,
    )
    print(f1_pivot.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n[2] VOLUME MAE (dB) ACROSS NOISE LEVELS (0% -> 30% FEATURE STD)")
    print(subsep)
    vol_pivot = results_df.pivot(index="model", columns="noise_pct", values="mae_volume_db")
    vol_pivot = vol_pivot.reindex(results_df["model"].unique())
    vol_pivot.columns = [f"{int(c)}% Noise" for c in vol_pivot.columns]
    vol_pivot["MAE Increase (0% -> 30%)"] = vol_pivot["30% Noise"] - vol_pivot["0% Noise"]
    print(vol_pivot.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n[3] PITCH MAE (Hz) & REPETITION RATE MAE (Hz) AT 0% VS 30% NOISE")
    print(subsep)
    summary_rows = []
    for mname, grp in results_df.groupby("model", sort=False):
        r0 = grp[grp["noise_pct"] == 0].iloc[0]
        r30 = grp[grp["noise_pct"] == 30].iloc[0]
        summary_rows.append(
            {
                "Model": mname,
                "F1 @ 0%": r0["macro_f1"],
                "F1 @ 30%": r30["macro_f1"],
                "F1 Drop": r0["macro_f1"] - r30["macro_f1"],
                "Vol MAE 0%->30% (dB)": f"{r0['mae_volume_db']:.2f} -> {r30['mae_volume_db']:.2f} (+{r30['mae_volume_db'] - r0['mae_volume_db']:.2f})",
                "Pitch MAE 0%->30% (Hz)": f"{r0['mae_pitch_hz']:.2f} -> {r30['mae_pitch_hz']:.2f} (+{r30['mae_pitch_hz'] - r0['mae_pitch_hz']:.2f})",
                "Rep MAE 0%->30% (Hz)": f"{r0['mae_repetition_rate_hz']:.3f} -> {r30['mae_repetition_rate_hz']:.3f} (+{r30['mae_repetition_rate_hz'] - r0['mae_repetition_rate_hz']:.3f})",
            }
        )
    print(pd.DataFrame(summary_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Identify which model degrades least steeply between 0% and 30% noise
    print("\n[4] DEGRADATION SLOPE ANALYSIS (0% -> 30% SENSOR NOISE)")
    print(subsep)
    active_f1 = f1_pivot.drop(index="Constant-AVAS")
    least_steep_active = active_f1["Drop (0% -> 30%)"].idxmin()
    least_steep_drop = active_f1.loc[least_steep_active, "Drop (0% -> 30%)"]
    highest_f1_at_30 = active_f1["30% Noise"].idxmax()
    highest_f1_val = active_f1.loc[highest_f1_at_30, "30% Noise"]

    print(
        f"  * Trivial baseline note: `Constant-AVAS` has 0.0000 degradation slope because it ignores\n"
        f"    all sensor inputs entirely (Macro-F1 remains flat at {f1_pivot.loc['Constant-AVAS', '0% Noise']:.4f}).\n"
        f"  * Among active feature-based models, `{least_steep_active}` degrades LEAST steeply between\n"
        f"    0% and 30% noise (Macro-F1 drop = {least_steep_drop:.4f}, relative drop = "
        f"{active_f1.loc[least_steep_active, 'Rel Drop (%)']:.2f}%).\n"
        f"  * Highest absolute Macro-F1 at 30% noise: `{highest_f1_at_30}` (Macro-F1 = {highest_f1_val:.4f})."
    )
    print(subsep)
    print(f"  Raw ablation numbers saved to : {csv_out_path.as_posix()}")
    print(f"  Degradation curves saved to   : {plot_out_path.as_posix()}")
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Stage 2b sensor noise-robustness ablation on the held-out test split without retraining."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to project configuration file (default: config.yaml).",
    )
    args = parser.parse_args()
    run_noise_robustness_ablation(args.config)


if __name__ == "__main__":
    main()
