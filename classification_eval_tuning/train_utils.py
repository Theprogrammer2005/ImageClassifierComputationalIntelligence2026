"""
Training, LR scheduling, early stopping, evaluation, and telemetry utilities
for Milestone 2 Part A (Classification Evaluation & Hyperparameter Tuning).
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from classification_eval_tuning.classifier import TunableMLP
from config import EVAL_BATCH_SIZE, SEED
from optimizers.base import BaseOptimizer

SCHEMA_FIELDS: Tuple[str, ...] = (
    "run_id",
    "optimizer",
    "lr",
    "epoch",
    "train_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "grad_norm",
    "epoch_time_sec",
    "cumulative_time_sec",
)


def evaluate_model_detailed(
    model: TunableMLP,
    X: np.ndarray,
    y_one_hot: np.ndarray,
    batch_size: int = EVAL_BATCH_SIZE,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """
    Runs inference-mode evaluation (`training=False`, `label_smoothing=0.0`).
    Returns (mean_loss, accuracy, probabilities, predicted_class_indices).
    """
    num_samples = X.shape[0]
    total_loss = 0.0
    probs_chunks: List[np.ndarray] = []

    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        X_batch = X[start:end]
        y_batch_oh = y_one_hot[start:end]

        probs = model.forward(X_batch, training=False)
        batch_loss = model.compute_loss(probs, y_batch_oh, label_smoothing=0.0)
        total_loss += batch_loss * (end - start)
        probs_chunks.append(probs)

    all_probs = np.concatenate(probs_chunks, axis=0)
    preds = np.argmax(all_probs, axis=1)
    y_true_idx = np.argmax(y_one_hot, axis=1)
    acc = float(np.mean(preds == y_true_idx))
    return float(total_loss / num_samples), acc, all_probs, preds


def cosine_lr(
    base_lr: float,
    epoch: int,
    total_epochs: int,
    min_lr_ratio: float = 0.01,
) -> float:
    """Cosine annealing learning rate schedule from base_lr down to min_lr."""
    if total_epochs <= 1:
        return float(base_lr)
    min_lr = base_lr * min_lr_ratio
    progress = (epoch - 1) / (total_epochs - 1)
    return float(min_lr + 0.5 * (base_lr - min_lr) * (1.0 + np.cos(np.pi * progress)))


def _validate_finite(row: Dict[str, Any]) -> None:
    for key in (
        "lr",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "grad_norm",
        "epoch_time_sec",
        "cumulative_time_sec",
    ):
        val = float(row[key])
        if not np.isfinite(val):
            raise FloatingPointError(
                f"Non-finite value in '{key}' ({val}) for run '{row['run_id']}' epoch {row['epoch']}"
            )


def train_experiment(
    run_id: str,
    model: TunableMLP,
    optimizer: BaseOptimizer,
    train_data: Tuple[np.ndarray, np.ndarray, np.ndarray],
    val_data: Tuple[np.ndarray, np.ndarray, np.ndarray],
    log_dir: Union[str, Path],
    checkpoint_dir: Union[str, Path],
    batch_size: int = 64,
    num_epochs: int = 20,
    lr_schedule: str = "constant",
    min_lr_ratio: float = 0.01,
    early_stopping_patience: Optional[int] = None,
    min_delta: float = 1e-4,
    seed: int = SEED,
    config_meta: Optional[Dict[str, Any]] = None,
    checkpoint_prefix: str = "m2_",
) -> Dict[str, Any]:
    """
    Trains `model` deterministically, logs per-epoch CSV/JSON telemetry,
    optionally applies cosine LR decay and early stopping, and saves the
    best-validation checkpoint directly inside `checkpoint_dir` so gitignore
    patterns (`checkpoints/trained/*.npz`) cover it.
    """
    if lr_schedule not in ("constant", "cosine"):
        raise ValueError(f"Unsupported lr_schedule '{lr_schedule}'. Use 'constant' or 'cosine'.")

    log_dir = Path(log_dir)
    checkpoint_dir = Path(checkpoint_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    X_train, y_train_oh, y_train_idx = train_data
    X_val, y_val_oh, _ = val_data
    num_train = X_train.shape[0]

    optimizer.reset()
    base_lr = float(optimizer.lr)
    model.reset_dropout_rng(seed + 1000)
    rng = np.random.default_rng(seed)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_val_epoch = 0
    train_acc_at_best = 0.0

    best_es_acc = -1.0
    best_es_loss = float("inf")
    wait = 0

    best_ckpt_path = checkpoint_dir / f"{checkpoint_prefix}{run_id}_best.npz"
    records: List[Dict[str, Any]] = []
    cumulative_time = 0.0

    print(
        f"\n[Train] === {run_id} | dims={model.layer_dims} act={model.activation} "
        f"drop={model.dropout_rate} ls={model.label_smoothing} | opt={optimizer.name} "
        f"lr={base_lr:g} bs={batch_size} sched={lr_schedule} epochs={num_epochs} "
        f"patience={early_stopping_patience} ==="
    )

    for epoch in range(1, num_epochs + 1):
        t0 = time.perf_counter()

        if lr_schedule == "cosine":
            optimizer.lr = cosine_lr(base_lr, epoch, num_epochs, min_lr_ratio=min_lr_ratio)
        else:
            optimizer.lr = base_lr

        perm = rng.permutation(num_train)
        X_shuf = X_train[perm]
        y_oh_shuf = y_train_oh[perm]
        y_idx_shuf = y_train_idx[perm]

        running_loss = 0.0
        running_correct = 0
        running_grad_norm = 0.0
        num_batches = 0

        for start in range(0, num_train, batch_size):
            end = min(start + batch_size, num_train)
            bs = end - start

            probs = model.forward(X_shuf[start:end], training=True)
            loss = model.compute_loss(
                probs, y_oh_shuf[start:end], label_smoothing=model.label_smoothing
            )
            model.backward(y_oh_shuf[start:end])

            running_grad_norm += model.compute_grad_l2_norm()
            num_batches += 1

            optimizer.step(model.params, model.grads)

            running_loss += loss * bs
            preds = np.argmax(probs, axis=1)
            running_correct += int(np.sum(preds == y_idx_shuf[start:end]))

        train_loss = running_loss / num_train
        train_acc = running_correct / num_train
        mean_grad_norm = running_grad_norm / max(num_batches, 1)

        val_loss, val_acc, _, _ = evaluate_model_detailed(model, X_val, y_val_oh)
        elapsed = time.perf_counter() - t0
        cumulative_time += elapsed

        is_best = (val_acc > best_val_acc) or (
            np.isclose(val_acc, best_val_acc) and val_loss < best_val_loss
        )
        if is_best:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_val_epoch = epoch
            train_acc_at_best = train_acc
            model.save_weights(best_ckpt_path)

        row: Dict[str, Any] = {
            "run_id": run_id,
            "optimizer": optimizer.name,
            "lr": round(float(optimizer.lr), 8),
            "epoch": epoch,
            "train_loss": round(float(train_loss), 6),
            "train_acc": round(float(train_acc), 6),
            "val_loss": round(float(val_loss), 6),
            "val_acc": round(float(val_acc), 6),
            "grad_norm": round(float(mean_grad_norm), 6),
            "epoch_time_sec": round(float(elapsed), 4),
            "cumulative_time_sec": round(float(cumulative_time), 4),
        }
        _validate_finite(row)
        records.append(row)

        print(
            f"  Ep {epoch:02d}/{num_epochs:02d} [lr={optimizer.lr:.2e}, {elapsed:.2f}s] | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:6.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc*100:6.2f}%{' *' if is_best else ''}"
        )

        # Early stopping check (track improvement in either val_acc or val_loss)
        improved_es = False
        if val_acc > best_es_acc + min_delta:
            best_es_acc = val_acc
            improved_es = True
        if val_loss < best_es_loss - min_delta:
            best_es_loss = val_loss
            improved_es = True

        if early_stopping_patience is not None:
            if improved_es:
                wait = 0
            else:
                wait += 1
                if wait >= early_stopping_patience:
                    print(
                        f"  [Early Stopping] Triggered at epoch {epoch} "
                        f"(patience={early_stopping_patience}, best val acc {best_val_acc*100:.2f}% at ep {best_val_epoch})"
                    )
                    break

    # Restore optimizer base LR
    optimizer.lr = base_lr

    final_row = records[-1]
    summary: Dict[str, Any] = {
        "run_id": run_id,
        "config": dict(config_meta or {}),
        "layer_dims": list(model.layer_dims),
        "parameters": model.total_parameters(),
        "activation": model.activation,
        "dropout_rate": model.dropout_rate,
        "label_smoothing": model.label_smoothing,
        "optimizer": optimizer.name,
        "optimizer_config": optimizer.get_config(),
        "lr": base_lr,
        "batch_size": int(batch_size),
        "lr_schedule": lr_schedule,
        "num_epochs_budget": int(num_epochs),
        "early_stopping_patience": early_stopping_patience,
        "best_val_epoch": int(best_val_epoch),
        "best_val_acc": round(float(best_val_acc), 6),
        "best_val_loss": round(float(best_val_loss), 6),
        "train_acc_at_best": round(float(train_acc_at_best), 6),
        "overfit_gap_at_best": round(float(train_acc_at_best - best_val_acc), 6),
        "final_train_acc": float(final_row["train_acc"]),
        "final_val_acc": float(final_row["val_acc"]),
        "final_val_loss": float(final_row["val_loss"]),
        "stopped_epoch": int(final_row["epoch"]),
        "total_time_sec": round(float(cumulative_time), 4),
        "best_checkpoint": str(best_ckpt_path),
    }

    csv_path = log_dir / f"{run_id}.csv"
    json_path = log_dir / f"{run_id}.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(SCHEMA_FIELDS))
        writer.writeheader()
        writer.writerows(records)

    with open(json_path, "w", encoding="utf-8") as f_json:
        json.dump({**summary, "history": records}, f_json, indent=2)

    return {**summary, "history": records, "csv_path": str(csv_path), "json_path": str(json_path)}
