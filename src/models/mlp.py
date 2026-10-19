"""
Multi-Head PyTorch MLP for Adaptive AVAS Risk Classification and Acoustic Parameter Regression.

Architecture (Viva Explanation):
--------------------------------
The network uses a shared multi-layer feature extractor (trunk) followed by two task-specific heads:
1. Shared Trunk:
   Maps the standardized kinematic input vector `x = [ego_speed_kmh, ped_distance_m, relative_speed_ms, ttc_s]`
   through fully connected layers with Batch Normalization, ReLU activations, and Dropout:
       Input (4) -> Linear(128) -> BN -> ReLU -> Dropout
                 -> Linear(64)  -> BN -> ReLU -> Dropout
                 -> Linear(32)  -> BN -> ReLU
2. Classification Head (`cls_head`):
   Linear(32 -> 4) producing unnormalized logits for the 4 risk classes (`none`, `low`, `medium`, `high`).
3. Regression Head (`reg_head`):
   Linear(32 -> 3) predicting standardized continuous warning targets:
   `[target_volume_db, target_pitch_hz, target_repetition_rate_hz]`.

Combined Multi-Task Loss:
-------------------------
    L_total = cls_loss_weight * CrossEntropyLoss(logits, y_cls)
            + reg_loss_weight * MSELoss(y_reg_pred_std, y_reg_true_std)

Why standardize regression targets before computing MSE?
Volume (~63-111 dB), pitch (~824-1462 Hz), and repetition rate (~6.2-9.1 Hz) span vastly different
numerical scales. Without standardization, pitch squared error (~10^4) would completely dominate
repetition rate squared error (~0.1). Standardizing each regression target to zero mean and unit
variance on the training split ensures that `MSELoss` weights all three acoustic parameters equally,
and makes `cls_loss_weight = 1.0, reg_loss_weight = 1.0` a well-scaled equal weighting hyperparameter.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class MultiHeadAVASMLP(nn.Module):
    """
    Shared-trunk multi-head Multilayer Perceptron (MLP) that jointly predicts:
      - 4-class pedestrian risk level (`none`, `low`, `medium`, `high`)
      - 3 continuous AVAS acoustic targets (`volume_db`, `pitch_hz`, `repetition_rate_hz`)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        num_classes: int = 4,
        num_reg_targets: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()

        layers: List[nn.Module] = []
        in_features = input_dim
        for i, h_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(in_features, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0.0 and i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(p=dropout))
            in_features = h_dim

        self.shared_trunk = nn.Sequential(*layers)
        self.cls_head = nn.Linear(in_features, num_classes)
        self.reg_head = nn.Linear(in_features, num_reg_targets)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.shared_trunk(x)
        logits = self.cls_head(features)
        reg_out = self.reg_head(features)
        return logits, reg_out


@dataclass
class MLPTrainedArtifact:
    model: MultiHeadAVASMLP
    feature_scaler: StandardScaler
    target_scaler: StandardScaler
    best_cls_weight: float
    best_reg_weight: float
    best_epoch: int
    val_history: List[Dict[str, float]]
    device: torch.device

    def predict(self, X: np.ndarray, batch_size: int = 16384) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run inference on feature array `X` and return:
          - `y_cls_pred`: integer class predictions in {0, 1, 2, 3}
          - `y_reg_pred`: continuous predictions in original units [dB, Hz, Hz]
        """
        self.model.eval()
        X_scaled = torch.from_numpy(self.feature_scaler.transform(X).astype(np.float32)).to(self.device)

        cls_preds: List[np.ndarray] = []
        reg_preds_std: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(X_scaled), batch_size):
                xb = X_scaled[start : start + batch_size]
                logits, reg_std = self.model(xb)
                cls_preds.append(torch.argmax(logits, dim=1).cpu().numpy())
                reg_preds_std.append(reg_std.cpu().numpy())

        y_cls_pred = np.concatenate(cls_preds, axis=0)
        y_reg_std = np.concatenate(reg_preds_std, axis=0)
        y_reg_pred = self.target_scaler.inverse_transform(y_reg_std)
        return y_cls_pred, y_reg_pred


def _set_torch_seeds(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_single_mlp_config(
    X_train_s: np.ndarray,
    y_cls_train: np.ndarray,
    y_reg_train_s: np.ndarray,
    X_val_s: np.ndarray,
    y_cls_val: np.ndarray,
    y_reg_val_s: np.ndarray,
    mlp_cfg: Dict[str, Any],
    cls_weight: float,
    reg_weight: float,
    seed: int,
    device: torch.device,
) -> Tuple[MultiHeadAVASMLP, int, float, float, List[Dict[str, float]]]:
    """
    Train a single MultiHeadAVASMLP with specified loss weights `(cls_weight, reg_weight)`
    on the training split and select the best epoch on the validation split.
    """
    _set_torch_seeds(seed)

    hidden_dims = [int(h) for h in mlp_cfg.get("hidden_dims", [128, 64, 32])]
    dropout = float(mlp_cfg.get("dropout", 0.05))
    batch_size = int(mlp_cfg.get("batch_size", 4096))
    lr = float(mlp_cfg.get("learning_rate", 0.003))
    weight_decay = float(mlp_cfg.get("weight_decay", 1e-4))
    epochs = int(mlp_cfg.get("epochs", 25))
    patience = int(mlp_cfg.get("early_stopping_patience", 5))

    model = MultiHeadAVASMLP(
        input_dim=X_train_s.shape[1],
        hidden_dims=hidden_dims,
        num_classes=4,
        num_reg_targets=y_reg_train_s.shape[1],
        dropout=dropout,
    ).to(device)

    ce_criterion = nn.CrossEntropyLoss()
    mse_criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    X_tr_t = torch.from_numpy(X_train_s).to(device)
    y_cls_tr_t = torch.from_numpy(y_cls_train).to(device)
    y_reg_tr_t = torch.from_numpy(y_reg_train_s).to(device)

    X_va_t = torch.from_numpy(X_val_s).to(device)
    y_cls_va_t = torch.from_numpy(y_cls_val).to(device)
    y_reg_va_t = torch.from_numpy(y_reg_val_s).to(device)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    n_train = len(X_tr_t)
    best_val_metric = float("inf")
    best_val_f1 = 0.0
    best_val_mse = float("inf")
    best_epoch = 1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_improve_epochs = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen)
        train_loss_sum = 0.0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr_t[idx]
            yb_cls = y_cls_tr_t[idx]
            yb_reg = y_reg_tr_t[idx]

            optimizer.zero_grad()
            logits, reg_out = model(xb)
            loss_cls = ce_criterion(logits, yb_cls)
            loss_reg = mse_criterion(reg_out, yb_reg)
            loss = cls_weight * loss_cls + reg_weight * loss_reg
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * len(idx)

        scheduler.step()

        # Validation evaluation
        model.eval()
        with torch.no_grad():
            val_logits, val_reg_out = model(X_va_t)
            val_ce = float(ce_criterion(val_logits, y_cls_va_t).item())
            val_mse = float(mse_criterion(val_reg_out, y_reg_va_t).item())
            val_preds = torch.argmax(val_logits, dim=1).cpu().numpy()

        val_f1 = float(f1_score(y_cls_val, val_preds, average="macro"))
        val_unweighted_loss = val_ce + val_mse

        history.append(
            {
                "epoch": epoch,
                "train_weighted_loss": train_loss_sum / max(1, n_train),
                "val_ce": val_ce,
                "val_mse_std": val_mse,
                "val_f1_macro": val_f1,
                "val_unweighted_loss": val_unweighted_loss,
            }
        )

        if val_unweighted_loss < best_val_metric - 1e-4:
            best_val_metric = val_unweighted_loss
            best_val_f1 = val_f1
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model, best_epoch, best_val_f1, best_val_mse, history


def train_and_tune_mlp(
    X_train: np.ndarray,
    y_cls_train: np.ndarray,
    y_reg_train: np.ndarray,
    X_val: np.ndarray,
    y_cls_val: np.ndarray,
    y_reg_val: np.ndarray,
    mlp_cfg: Dict[str, Any],
    seed: int,
    save_path: Path,
) -> MLPTrainedArtifact:
    """
    Standardize inputs and regression targets on `train`, evaluate equal weighting
    (`cls_loss_weight = 1.0, reg_loss_weight = 1.0`) first on `val` alongside any
    candidate regression weights in `config.yaml`, save the best checkpoint to `models/`,
    and return the trained artifact.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_scaler = StandardScaler()
    target_scaler = StandardScaler()

    X_train_s = feature_scaler.fit_transform(X_train).astype(np.float32)
    X_val_s = feature_scaler.transform(X_val).astype(np.float32)

    y_reg_train_s = target_scaler.fit_transform(y_reg_train).astype(np.float32)
    y_reg_val_s = target_scaler.transform(y_reg_val).astype(np.float32)

    y_cls_train_t = y_cls_train.astype(np.int64)
    y_cls_val_t = y_cls_val.astype(np.int64)

    cls_w = float(mlp_cfg.get("cls_loss_weight", 1.0))
    candidate_reg_weights = [float(w) for w in mlp_cfg.get("candidate_reg_weights", [1.0])]
    if 1.0 not in candidate_reg_weights:
        candidate_reg_weights.insert(0, 1.0)

    best_overall_score = float("inf")
    best_artifact: MLPTrainedArtifact | None = None

    for reg_w in candidate_reg_weights:
        print(
            f"  [MLP Tuning] Training MultiHeadAVASMLP with loss weights "
            f"(w_cls={cls_w:.1f}, w_reg={reg_w:.1f}) on device={device} ..."
        )
        model, best_ep, val_f1, val_mse, hist = _train_single_mlp_config(
            X_train_s=X_train_s,
            y_cls_train=y_cls_train_t,
            y_reg_train_s=y_reg_train_s,
            X_val_s=X_val_s,
            y_cls_val=y_cls_val_t,
            y_reg_val_s=y_reg_val_s,
            mlp_cfg=mlp_cfg,
            cls_weight=cls_w,
            reg_weight=reg_w,
            seed=seed,
            device=device,
        )
        # Combined validation selection metric: (1 - val_f1) + val_mse
        combined_val_score = (1.0 - val_f1) + 0.5 * val_mse
        print(
            f"    -> Best epoch={best_ep:2d} | Val Macro-F1={val_f1:.4f} | "
            f"Val Standardized MSE={val_mse:.4f}"
        )

        if combined_val_score < best_overall_score:
            best_overall_score = combined_val_score
            best_artifact = MLPTrainedArtifact(
                model=model,
                feature_scaler=feature_scaler,
                target_scaler=target_scaler,
                best_cls_weight=cls_w,
                best_reg_weight=reg_w,
                best_epoch=best_ep,
                val_history=hist,
                device=device,
            )

    assert best_artifact is not None
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_artifact.model.state_dict(),
            "feature_scaler_mean": best_artifact.feature_scaler.mean_,
            "feature_scaler_scale": best_artifact.feature_scaler.scale_,
            "target_scaler_mean": best_artifact.target_scaler.mean_,
            "target_scaler_scale": best_artifact.target_scaler.scale_,
            "best_cls_weight": best_artifact.best_cls_weight,
            "best_reg_weight": best_artifact.best_reg_weight,
            "best_epoch": best_artifact.best_epoch,
            "val_history": best_artifact.val_history,
            "hidden_dims": mlp_cfg.get("hidden_dims", [128, 64, 32]),
            "dropout": mlp_cfg.get("dropout", 0.05),
        },
        save_path,
    )
    print(
        f"  [MLP Saved] Best val weights (w_cls={best_artifact.best_cls_weight:.1f}, "
        f"w_reg={best_artifact.best_reg_weight:.1f}, epoch={best_artifact.best_epoch}) -> {save_path.as_posix()}"
    )
    return best_artifact
