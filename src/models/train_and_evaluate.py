"""
Stage 2: Train and Evaluate All Baseline Models and the Multi-Head PyTorch MLP.

Models Evaluated (Identical Protocol on Held-Out Test Split Only):
------------------------------------------------------------------
1. `Constant-AVAS`                : Always predicts `medium` risk (label=2) + fixed Chalmers mean
                                    volume (dB), pitch (Hz), and repetition rate (Hz).
2. `Threshold Rule-Based`         : Reimplements the TTC and distance risk thresholds from `config.yaml`
                                    directly as a classifier (sanity-check baseline) + class-mean targets.
3. `Logistic + Linear Regression` : Scikit-learn `LogisticRegression` (risk classification) +
                                    `LinearRegression` (volume, pitch, repetition rate).
4. `Random Forest`                : Scikit-learn `RandomForestClassifier` + `RandomForestRegressor`.
5. `Multi-Head PyTorch MLP`       : Shared-trunk neural network with a 4-way classification head and
                                    3-output regression head trained with weighted CE + MSE loss.

Outputs:
--------
- Trained model artifacts in `models/`
- Comparison table (`all models x all metrics`) in `reports/results_stage2.csv`
- Confusion matrix plots per model in `reports/figures/`
- Formatted console comparison table
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
)

from src.data.load_pie_annotations import load_config
from src.models.baselines import (
    ConstantAVASBaseline,
    LinearBaseline,
    RandomForestBaseline,
    ThresholdRuleBaseline,
)
from src.models.mlp import train_and_tune_mlp


def evaluate_predictions(
    model_name: str,
    y_cls_true: np.ndarray,
    y_cls_pred: np.ndarray,
    y_reg_true: np.ndarray,
    y_reg_pred: np.ndarray,
    class_names: List[str],
) -> Tuple[Dict[str, Any], np.ndarray]:
    """
    Compute all required classification and regression metrics on the test split:
      - Macro precision, recall, F1, and accuracy
      - Per-class precision, recall, F1 for each of the 4 risk levels (`none`, `low`, `medium`, `high`)
      - Individual MAE for volume (dB), pitch (Hz), and repetition rate (Hz)
      - 4x4 confusion matrix
    """
    prec_per_cls, rec_per_cls, f1_per_cls, _ = precision_recall_fscore_support(
        y_cls_true,
        y_cls_pred,
        labels=[0, 1, 2, 3],
        zero_division=0,
    )
    macro_prec = float(np.mean(prec_per_cls))
    macro_rec = float(np.mean(rec_per_cls))
    macro_f1 = float(f1_score(y_cls_true, y_cls_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    acc = float(accuracy_score(y_cls_true, y_cls_pred))

    cm = confusion_matrix(y_cls_true, y_cls_pred, labels=[0, 1, 2, 3])

    mae_vol = float(mean_absolute_error(y_reg_true[:, 0], y_reg_pred[:, 0]))
    mae_pitch = float(mean_absolute_error(y_reg_true[:, 1], y_reg_pred[:, 1]))
    mae_rep = float(mean_absolute_error(y_reg_true[:, 2], y_reg_pred[:, 2]))

    row: Dict[str, Any] = {
        "model": model_name,
        "accuracy": acc,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
    }

    for idx, cname in enumerate(class_names):
        row[f"precision_{cname}"] = float(prec_per_cls[idx])
        row[f"recall_{cname}"] = float(rec_per_cls[idx])
        row[f"f1_{cname}"] = float(f1_per_cls[idx])

    row["mae_volume_db"] = mae_vol
    row["mae_pitch_hz"] = mae_pitch
    row["mae_repetition_rate_hz"] = mae_rep

    return row, cm


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    model_name: str,
    save_path: Path,
) -> None:
    """
    Render and save a clean, annotated confusion matrix plot (counts + row percentages)
    for a single model to `reports/figures/`.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=160)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0) * 100.0

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Percentage (%)", fontsize=10)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=f"Test Confusion Matrix — {model_name}",
        ylabel="True Risk Level",
        xlabel="Predicted Risk Level",
    )

    thresh = 50.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "white" if cm_norm[i, j] > thresh else "black"
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({cm_norm[i, j]:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_all_confusion_matrices_grid(
    cms: Dict[str, np.ndarray],
    class_names: List[str],
    save_path: Path,
) -> None:
    """
    Save a multi-panel summary figure comparing all 5 models' confusion matrices side-by-side.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(cms), figsize=(4.2 * len(cms), 4.2), dpi=160)
    if len(cms) == 1:
        axes = [axes]

    for ax, (mname, cm) in zip(axes, cms.items()):
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0) * 100.0
        ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
        ax.set_title(mname, fontsize=10, fontweight="bold")
        ax.set_xticks(np.arange(len(class_names)))
        ax.set_yticks(np.arange(len(class_names)))
        ax.set_xticklabels(class_names, fontsize=8)
        ax.set_yticklabels(class_names, fontsize=8)
        ax.set_xlabel("Predicted", fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel("True", fontsize=9)

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm_norm[i, j] > 50.0 else "black"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}\n{cm_norm[i, j]:.0f}%",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=7.5,
                )

    fig.suptitle("Stage 2 Test-Split Confusion Matrices Across All Models", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def print_stage2_summary(
    results_df: pd.DataFrame,
    cms: Dict[str, np.ndarray],
    class_names: List[str],
    results_csv_path: Path,
    figures_dir: Path,
) -> None:
    """
    Print formatted comparison tables for all models on the test split.
    """
    sep = "=" * 112
    subsep = "-" * 112

    print("\n" + sep)
    print("STAGE 2 FINAL EVALUATION SUMMARY (TEST SPLIT ONLY - N = 108,070 ROWS, 277 PEDESTRIAN TRACKS)")
    print(sep)

    # 1. Main summary table: Macro Classification + Individual Regression MAEs
    main_cols = [
        "model",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "mae_volume_db",
        "mae_pitch_hz",
        "mae_repetition_rate_hz",
    ]
    display_main = results_df[main_cols].copy()
    display_main.columns = [
        "Model",
        "Accuracy",
        "Macro Prec",
        "Macro Recall",
        "Macro F1",
        "MAE Volume (dB)",
        "MAE Pitch (Hz)",
        "MAE Rep Rate (Hz)",
    ]
    print("\n[1] OVERALL MODEL COMPARISON TABLE (MACRO CLASSIFICATION & INDIVIDUAL REGRESSION MAE)")
    print(subsep)
    print(display_main.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # 2. Per-class Precision, Recall, and F1 table
    print("\n[2] PER-CLASS CLASSIFICATION METRICS (PRECISION / RECALL / F1 BY RISK LEVEL)")
    print(subsep)
    per_cls_rows = []
    for _, r in results_df.iterrows():
        per_cls_rows.append(
            {
                "Model": r["model"],
                "none (P/R/F1)": f"{r['precision_none']:.3f}/{r['recall_none']:.3f}/{r['f1_none']:.3f}",
                "low (P/R/F1)": f"{r['precision_low']:.3f}/{r['recall_low']:.3f}/{r['f1_low']:.3f}",
                "medium (P/R/F1)": f"{r['precision_medium']:.3f}/{r['recall_medium']:.3f}/{r['f1_medium']:.3f}",
                "high (P/R/F1)": f"{r['precision_high']:.3f}/{r['recall_high']:.3f}/{r['f1_high']:.3f}",
            }
        )
    print(pd.DataFrame(per_cls_rows).to_string(index=False))

    # 3. Confusion matrices summary
    print("\n[3] TEST-SPLIT CONFUSION MATRICES (Rows = True Risk, Columns = Predicted Risk)")
    print(subsep)
    for mname, cm in cms.items():
        print(f"\n  {mname}:")
        cm_df = pd.DataFrame(
            cm,
            index=[f"True {c}" for c in class_names],
            columns=[f"Pred {c}" for c in class_names],
        )
        print(cm_df.to_string())

    print("\n" + subsep)
    print(f"  Comparison table saved to : {results_csv_path.as_posix()}")
    print(f"  Confusion matrix plots in : {figures_dir.as_posix()}/")
    print(sep)


def run_stage2(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    data_cfg = config["data"]
    models_cfg = config["models"]

    dataset_path = Path(data_cfg["output_dataset_path"])
    chalmers_profiles_path = Path(data_cfg["chalmers_profiles_path"])
    models_dir = Path(models_cfg["models_dir"])
    results_csv_path = Path(models_cfg["results_csv_path"])
    figures_dir = Path(models_cfg["figures_dir"])

    models_dir.mkdir(parents=True, exist_ok=True)
    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    feature_cols: List[str] = models_cfg["feature_columns"]
    risk_col: str = models_cfg["risk_label_column"]
    class_names: List[str] = models_cfg["risk_class_names"]
    reg_cols: List[str] = models_cfg["regression_target_columns"]

    print(f"[INFO] Loading dataset from {dataset_path.as_posix()} ...")
    df = pd.read_csv(dataset_path)
    chalmers_df = pd.read_csv(chalmers_profiles_path)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    X_train = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_cls_train = train_df[risk_col].to_numpy(dtype=np.int64)
    y_reg_train = train_df[reg_cols].to_numpy(dtype=np.float64)

    X_val = val_df[feature_cols].to_numpy(dtype=np.float64)
    y_cls_val = val_df[risk_col].to_numpy(dtype=np.int64)
    y_reg_val = val_df[reg_cols].to_numpy(dtype=np.float64)

    X_test = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_cls_test = test_df[risk_col].to_numpy(dtype=np.int64)
    y_reg_test = test_df[reg_cols].to_numpy(dtype=np.float64)

    results_rows: List[Dict[str, Any]] = []
    confusion_matrices: Dict[str, np.ndarray] = {}

    # -------------------------------------------------------------------------
    # Model 1: Constant-AVAS Baseline
    # -------------------------------------------------------------------------
    print("[1/5] Evaluating Constant-AVAS Baseline ...")
    const_model = ConstantAVASBaseline(
        predicted_risk_label=int(models_cfg["constant_avas"].get("predicted_risk_label", 2))
    ).fit(chalmers_df)
    y_cls_pred, y_reg_pred = const_model.predict(X_test)
    row, cm = evaluate_predictions(
        "Constant-AVAS", y_cls_test, y_cls_pred, y_reg_test, y_reg_pred, class_names
    )
    results_rows.append(row)
    confusion_matrices["Constant-AVAS"] = cm
    plot_confusion_matrix(cm, class_names, "Constant-AVAS", figures_dir / "cm_constant_avas.png")

    # -------------------------------------------------------------------------
    # Model 2: Threshold Rule-Based Baseline
    # -------------------------------------------------------------------------
    print("[2/5] Evaluating Threshold Rule-Based Baseline ...")
    thresh_model = ThresholdRuleBaseline(
        risk_thresholds=data_cfg["risk_thresholds"],
        feature_columns=feature_cols,
    ).fit(X_train, y_cls_train, y_reg_train)
    y_cls_pred, y_reg_pred = thresh_model.predict(X_test)
    row, cm = evaluate_predictions(
        "Threshold Rule-Based", y_cls_test, y_cls_pred, y_reg_test, y_reg_pred, class_names
    )
    results_rows.append(row)
    confusion_matrices["Threshold Rule-Based"] = cm
    plot_confusion_matrix(cm, class_names, "Threshold Rule-Based", figures_dir / "cm_threshold_rule_based.png")

    # -------------------------------------------------------------------------
    # Model 3: Logistic Regression + Linear Regression Baseline
    # -------------------------------------------------------------------------
    print("[3/5] Training & Evaluating Logistic + Linear Regression Baseline ...")
    lin_cfg = models_cfg["logistic_regression"]
    lin_model = LinearBaseline(
        max_iter=int(lin_cfg.get("max_iter", 1000)),
        C=float(lin_cfg.get("C", 1.0)),
        seed=seed,
    ).fit(X_train, y_cls_train, y_reg_train)
    lin_model.save(models_dir / "linear_baseline.pkl")
    y_cls_pred, y_reg_pred = lin_model.predict(X_test)
    row, cm = evaluate_predictions(
        "Logistic + Linear Reg", y_cls_test, y_cls_pred, y_reg_test, y_reg_pred, class_names
    )
    results_rows.append(row)
    confusion_matrices["Logistic + Linear Reg"] = cm
    plot_confusion_matrix(
        cm, class_names, "Logistic + Linear Regression", figures_dir / "cm_logistic_linear_regression.png"
    )

    # -------------------------------------------------------------------------
    # Model 4: Random Forest Classifier + Regressor Baseline
    # -------------------------------------------------------------------------
    print("[4/5] Training & Evaluating Random Forest Baseline ...")
    rf_cfg = models_cfg["random_forest"]
    rf_model = RandomForestBaseline(
        n_estimators=int(rf_cfg.get("n_estimators", 80)),
        max_depth=int(rf_cfg.get("max_depth", 12)),
        min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 20)),
        n_jobs=int(rf_cfg.get("n_jobs", -1)),
        seed=seed,
    ).fit(X_train, y_cls_train, y_reg_train)
    rf_model.save(models_dir / "random_forest_baseline.pkl")
    y_cls_pred, y_reg_pred = rf_model.predict(X_test)
    row, cm = evaluate_predictions(
        "Random Forest", y_cls_test, y_cls_pred, y_reg_test, y_reg_pred, class_names
    )
    results_rows.append(row)
    confusion_matrices["Random Forest"] = cm
    plot_confusion_matrix(cm, class_names, "Random Forest", figures_dir / "cm_random_forest.png")

    # -------------------------------------------------------------------------
    # Model 5: Multi-Head PyTorch MLP
    # -------------------------------------------------------------------------
    print("[5/5] Training, Tuning on Val, & Evaluating Multi-Head PyTorch MLP ...")
    mlp_artifact = train_and_tune_mlp(
        X_train=X_train,
        y_cls_train=y_cls_train,
        y_reg_train=y_reg_train,
        X_val=X_val,
        y_cls_val=y_cls_val,
        y_reg_val=y_reg_val,
        mlp_cfg=models_cfg["mlp"],
        seed=seed,
        save_path=models_dir / "multihead_mlp.pt",
    )
    y_cls_pred, y_reg_pred = mlp_artifact.predict(X_test)
    row, cm = evaluate_predictions(
        "Multi-Head PyTorch MLP", y_cls_test, y_cls_pred, y_reg_test, y_reg_pred, class_names
    )
    results_rows.append(row)
    confusion_matrices["Multi-Head PyTorch MLP"] = cm
    plot_confusion_matrix(cm, class_names, "Multi-Head PyTorch MLP", figures_dir / "cm_multihead_mlp.png")

    # Also save a combined side-by-side confusion matrix plot for easy visual comparison
    plot_all_confusion_matrices_grid(
        confusion_matrices,
        class_names,
        figures_dir / "confusion_matrices_all_models.png",
    )

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(results_csv_path, index=False, float_format="%.6f")

    print_stage2_summary(
        results_df=results_df,
        cms=confusion_matrices,
        class_names=class_names,
        results_csv_path=results_csv_path,
        figures_dir=figures_dir,
    )
    return results_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Stage 2 baselines and Multi-Head PyTorch MLP on avas_dataset.csv."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to project configuration file (default: config.yaml).",
    )
    args = parser.parse_args()
    run_stage2(args.config)


if __name__ == "__main__":
    main()
