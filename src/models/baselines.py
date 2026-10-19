"""
Stage 2 Baseline Models for Adaptive AVAS Risk Classification and Warning Regression.

This module implements four non-neural baselines in increasing order of sophistication:
1. Constant-AVAS Baseline (`ConstantAVASBaseline`):
   - Simulates a traditional non-adaptive AVAS that ignores surrounding pedestrians:
     always predicts `medium` risk (`risk_label = 2`) and outputs fixed constant
     acoustic parameters equal to the Chalmers dataset's overall mean volume (dB),
     pitch (Hz), and repetition rate (Hz).
2. Threshold Rule-Based Baseline (`ThresholdRuleBaseline`):
   - Sanity-check baseline that directly reimplements the TTC and distance risk thresholds
     from `config.yaml`. Because the ground-truth risk labels are defined by these thresholds,
     this baseline verifies pipeline consistency on classification while using per-class
     training-set mean values for the regression targets.
3. Linear Baseline (`LinearBaseline`):
   - `scikit-learn` `LogisticRegression` (for 4-way risk classification) and
     `LinearRegression` (for volume, pitch, and repetition rate) trained on standardized
     kinematic features (`ego_speed_kmh`, `ped_distance_m`, `relative_speed_ms`, `ttc_s`).
4. Random Forest Baseline (`RandomForestBaseline`):
   - Stronger non-neural ensemble baseline using `RandomForestClassifier` and
     `RandomForestRegressor` on the same 4 kinematic features.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ConstantAVASBaseline:
    """
    Baseline 1: Constant-AVAS.
    Always predicts `medium` risk (`label = 2`) and outputs fixed volume, pitch,
    and repetition rate equal to the mean values of the Chalmers AVAS dataset.
    """

    def __init__(self, predicted_risk_label: int = 2) -> None:
        self.predicted_risk_label = int(predicted_risk_label)
        self.fixed_targets = np.zeros(3, dtype=np.float64)

    def fit(self, chalmers_profiles_df: pd.DataFrame) -> "ConstantAVASBaseline":
        vol_mean = float(chalmers_profiles_df["chalmers_mean_volume_db"].mean())
        pitch_mean = float(chalmers_profiles_df["chalmers_mean_pitch_hz"].mean())
        rep_mean = float(chalmers_profiles_df["chalmers_mean_repetition_rate_hz"].mean())
        self.fixed_targets = np.array([vol_mean, pitch_mean, rep_mean], dtype=np.float64)
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n = len(X)
        y_cls_pred = np.full(n, self.predicted_risk_label, dtype=np.int64)
        y_reg_pred = np.tile(self.fixed_targets, (n, 1))
        return y_cls_pred, y_reg_pred


class ThresholdRuleBaseline:
    """
    Baseline 2: Threshold Rule-Based Classifier + Class-Lookup Regressor.
    Reimplements the TTC and pedestrian distance thresholds from `config.yaml` directly
    on the feature matrix `X` as a sanity-check classifier, and predicts the training-split
    mean `(volume, pitch, repetition_rate)` for each predicted risk tier.
    """

    def __init__(
        self,
        risk_thresholds: Dict[str, Any],
        feature_columns: List[str],
    ) -> None:
        self.risk_thresholds = risk_thresholds
        self.dist_idx = feature_columns.index("ped_distance_m")
        self.ttc_idx = feature_columns.index("ttc_s")
        self.class_target_means: Dict[int, np.ndarray] = {}
        self.global_target_mean = np.zeros(3, dtype=np.float64)

    def fit(self, X_train: np.ndarray, y_cls_train: np.ndarray, y_reg_train: np.ndarray) -> "ThresholdRuleBaseline":
        self.global_target_mean = y_reg_train.mean(axis=0)
        for cls_id in range(4):
            mask = y_cls_train == cls_id
            if np.any(mask):
                self.class_target_means[cls_id] = y_reg_train[mask].mean(axis=0)
            else:
                self.class_target_means[cls_id] = self.global_target_mean.copy()
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dist = X[:, self.dist_idx]
        ttc = X[:, self.ttc_idx]

        high_ttc = float(self.risk_thresholds["high"]["max_ttc_s"])
        high_dist = float(self.risk_thresholds["high"]["max_distance_m"])
        med_ttc = float(self.risk_thresholds["medium"]["max_ttc_s"])
        med_dist = float(self.risk_thresholds["medium"]["max_distance_m"])
        low_ttc = float(self.risk_thresholds["low"]["max_ttc_s"])
        low_dist = float(self.risk_thresholds["low"]["max_distance_m"])

        cond_high = (ttc <= high_ttc) | (dist <= high_dist)
        cond_med = (~cond_high) & ((ttc <= med_ttc) | (dist <= med_dist))
        cond_low = (~cond_high) & (~cond_med) & ((ttc <= low_ttc) | (dist <= low_dist))

        y_cls_pred = np.select(
            [cond_high, cond_med, cond_low],
            [3, 2, 1],
            default=0,
        ).astype(np.int64)

        y_reg_pred = np.vstack([self.class_target_means[int(c)] for c in y_cls_pred])
        return y_cls_pred, y_reg_pred


class LinearBaseline:
    """
    Baseline 3: Scikit-Learn Logistic Regression (4-way risk classification) +
    Linear Regression (multi-output regression for volume, pitch, repetition rate).
    """

    def __init__(self, max_iter: int = 1000, C: float = 1.0, seed: int = 42) -> None:
        self.clf_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "logreg",
                    LogisticRegression(
                        C=C,
                        max_iter=max_iter,
                        random_state=seed,
                    ),
                ),
            ]
        )
        self.reg_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("linreg", LinearRegression()),
            ]
        )

    def fit(self, X_train: np.ndarray, y_cls_train: np.ndarray, y_reg_train: np.ndarray) -> "LinearBaseline":
        self.clf_pipeline.fit(X_train, y_cls_train)
        self.reg_pipeline.fit(X_train, y_reg_train)
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        y_cls_pred = self.clf_pipeline.predict(X).astype(np.int64)
        y_reg_pred = self.reg_pipeline.predict(X).astype(np.float64)
        return y_cls_pred, y_reg_pred

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"clf": self.clf_pipeline, "reg": self.reg_pipeline}, f)


class RandomForestBaseline:
    """
    Baseline 4: Scikit-Learn RandomForestClassifier + RandomForestRegressor
    trained on the same kinematic feature vector.
    """

    def __init__(
        self,
        n_estimators: int = 80,
        max_depth: int = 12,
        min_samples_leaf: int = 20,
        n_jobs: int = -1,
        seed: int = 42,
    ) -> None:
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=n_jobs,
            random_state=seed,
        )
        self.reg = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            n_jobs=n_jobs,
            random_state=seed,
        )

    def fit(self, X_train: np.ndarray, y_cls_train: np.ndarray, y_reg_train: np.ndarray) -> "RandomForestBaseline":
        self.clf.fit(X_train, y_cls_train)
        self.reg.fit(X_train, y_reg_train)
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        y_cls_pred = self.clf.predict(X).astype(np.int64)
        y_reg_pred = self.reg.predict(X).astype(np.float64)
        return y_cls_pred, y_reg_pred

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"clf": self.clf, "reg": self.reg}, f)
