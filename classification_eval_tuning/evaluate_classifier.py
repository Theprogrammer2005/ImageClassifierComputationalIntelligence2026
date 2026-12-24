"""
Final Locked Test Set Evaluation, Visualization, and Technical Report Generator
for Milestone 2 Part A (Classification Evaluation & Hyperparameter Tuning).

Reads `tuning_state.json`, evaluates the untuned baselines and the selected
champion ONCE on the locked 10,000-sample Test Set, generates 6 publication-
quality plots, exports CSV/JSON metric tables, and writes a discussion-ready
Markdown report.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classification_eval_tuning.classifier import TunableMLP
from classification_eval_tuning.train_utils import evaluate_model_detailed
from config import CLASS_NAMES, SPLITS_PATH

DEFAULT_RESULTS_DIR = ROOT / "results" / "classification_eval_tuning"


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _load_test_and_stats(splits_path: Path = SPLITS_PATH):
    with np.load(splits_path) as data:
        X_test = np.array(data["X_test"], dtype=np.float32, copy=True)
        y_test_oh = np.array(data["y_test"], dtype=np.float32, copy=True)
        y_test_idx = np.array(data["y_test_idx"], dtype=np.int64, copy=True)
        mean = np.array(data["mean"], dtype=np.float32, copy=True)
        std = np.array(data["std"], dtype=np.float32, copy=True)
    return X_test, y_test_oh, y_test_idx, mean, std


def _evaluate_run_on_test(
    run_meta: Dict[str, Any],
    X_test: np.ndarray,
    y_test_oh: np.ndarray,
    y_test_idx: np.ndarray,
) -> Dict[str, Any]:
    model = TunableMLP(
        layer_dims=tuple(run_meta["layer_dims"]),
        activation=run_meta["activation"],
        dropout_rate=0.0,
        label_smoothing=0.0,
    )
    model.load_weights(run_meta["best_checkpoint"])
    test_loss, _, probs, preds = evaluate_model_detailed(model, X_test, y_test_oh)

    acc = float(accuracy_score(y_test_idx, preds))
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(
        y_test_idx, preds, average="macro", zero_division=0
    )
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_test_idx, preds, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_test_idx, preds, labels=list(range(len(CLASS_NAMES))), zero_division=0
    )
    cm = confusion_matrix(y_test_idx, preds, labels=list(range(len(CLASS_NAMES))))

    train_acc_at_best = float(run_meta["train_acc_at_best"])
    return {
        "row": {
            "run_id": run_meta["run_id"],
            "layers": "-".join(str(d) for d in run_meta["layer_dims"]),
            "parameters": int(run_meta["parameters"]),
            "activation": run_meta["activation"],
            "optimizer": run_meta["optimizer"],
            "lr": run_meta["lr"],
            "weight_decay": run_meta.get("optimizer_config", {}).get("weight_decay", 0.0),
            "batch_size": int(run_meta["batch_size"]),
            "dropout_rate": float(run_meta["dropout_rate"]),
            "label_smoothing": float(run_meta["label_smoothing"]),
            "lr_schedule": run_meta["lr_schedule"],
            "best_val_epoch": int(run_meta["best_val_epoch"]),
            "val_acc_pct": round(float(run_meta["best_val_acc"]) * 100.0, 2),
            "val_loss": round(float(run_meta["best_val_loss"]), 4),
            "test_acc_pct": round(acc * 100.0, 2),
            "test_loss": round(float(test_loss), 4),
            "macro_precision": round(float(p_mac), 4),
            "macro_recall": round(float(r_mac), 4),
            "macro_f1": round(float(f1_mac), 4),
            "weighted_precision": round(float(p_wt), 4),
            "weighted_recall": round(float(r_wt), 4),
            "weighted_f1": round(float(f1_wt), 4),
            "train_test_gap_pct": round((train_acc_at_best - acc) * 100.0, 2),
            "total_time_sec": round(float(run_meta["total_time_sec"]), 1),
        },
        "per_class": {
            "precision": p_cls,
            "recall": r_cls,
            "f1": f1_cls,
            "support": sup_cls,
        },
        "cm": cm,
        "probs": probs,
        "preds": preds,
    }


def _plot_stage2_activations(state: Dict[str, Any], log_dir: Path, out_path: Path) -> None:
    act_rows = state.get("stage_tables", {}).get("activations", [])
    if not act_rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    palette = plt.cm.tab10.colors
    for idx, r in enumerate(act_rows):
        data = _load_json(log_dir / f"{r['run_id']}.json")
        hist = data["history"]
        epochs = [int(h["epoch"]) for h in hist]
        val_loss = [float(h["val_loss"]) for h in hist]
        val_acc = [float(h["val_acc"]) * 100.0 for h in hist]
        label = f"{r['tag']} (best {r['best_val_acc']:.2f}%)"
        axes[0].plot(epochs, val_loss, marker="o", markevery=max(1, len(epochs) // 8), linewidth=2.0, color=palette[idx], label=label)
        axes[1].plot(epochs, val_acc, marker="o", markevery=max(1, len(epochs) // 8), linewidth=2.0, color=palette[idx], label=label)

    axes[0].set(title="Validation Loss by Activation Function", xlabel="Epoch", ylabel="Cross-Entropy Loss")
    axes[1].set(title="Validation Accuracy by Activation Function", xlabel="Epoch", ylabel="Validation Accuracy (%)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("Stage 2: Activation Function Comparison (Baseline 784-256-128-10, Adam lr=1e-4)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_stage3_4_ablations(state: Dict[str, Any], out_path: Path) -> None:
    s3 = state.get("stage_tables", {}).get("opt_lr", [])
    s4 = state.get("stage_tables", {}).get("regularization", [])
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

    # Panel 1: LR sweep
    lr_rows = [r for r in s3 if r["stage"] == "opt_lr_sweep"]
    if lr_rows:
        labels = [r["tag"] for r in lr_rows]
        vals = [float(r["best_val_acc"]) for r in lr_rows]
        bars = axes[0, 0].bar(labels, vals, color="#4C78A8", edgecolor="black", alpha=0.9)
        axes[0, 0].set(title="Stage 3a: Learning Rate Sweep (Adam, bs=64)", ylabel="Best Val Accuracy (%)")
        axes[0, 0].set_ylim(max(0, min(vals) - 2.0), min(100, max(vals) + 1.5))
        for b, v in zip(bars, vals):
            axes[0, 0].text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel 2: Batch size + Adam vs AdamW
    bs_rows = [r for r in s3 if r["stage"] in ("batch_size_sweep", "optimizer_cmp")]
    if bs_rows:
        labels = [
            f"Adam\n{r['tag']}" if r["stage"] == "batch_size_sweep" else r["tag"].replace("(", "\n(")
            for r in bs_rows
        ]
        vals = [float(r["best_val_acc"]) for r in bs_rows]
        colors = ["#72B7B2" if r["stage"] == "batch_size_sweep" else "#F58518" for r in bs_rows]
        bars = axes[0, 1].bar(labels, vals, color=colors, edgecolor="black", alpha=0.9)
        axes[0, 1].set(title="Stage 3b/c: Batch Size & Optimizer Comparison", ylabel="Best Val Accuracy (%)")
        axes[0, 1].set_ylim(max(0, min(vals) - 2.0), min(100, max(vals) + 1.5))
        axes[0, 1].tick_params(axis="x", labelsize=8.5)
        for b, v in zip(bars, vals):
            axes[0, 1].text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 3: Stage 4 primary regularization — Val Acc vs Overfit Gap
    reg_rows = [r for r in s4 if r["stage"] == "regularization"]
    if reg_rows:
        labels = [r["tag"].replace(" ", "\n") for r in reg_rows]
        x = np.arange(len(labels))
        val_accs = [float(r["best_val_acc"]) for r in reg_rows]
        gaps = [float(r["overfit_gap_pct"]) for r in reg_rows]
        ax_l = axes[1, 0]
        ax_r = ax_l.twinx()
        b1 = ax_l.bar(x - 0.18, val_accs, width=0.35, color="#54A24B", edgecolor="black", alpha=0.9, label="Best Val Acc (%)")
        b2 = ax_r.bar(x + 0.18, gaps, width=0.35, color="#E45756", edgecolor="black", alpha=0.85, label="Train-Val Gap (%)")
        ax_l.set_xticks(x)
        ax_l.set_xticklabels(labels, fontsize=8)
        ax_l.set(title="Stage 4: Regularization (Val Acc vs. Overfit Gap)", ylabel="Best Val Accuracy (%)")
        ax_r.set_ylabel("Overfit Gap (pct pts)")
        ax_l.set_ylim(max(0, min(val_accs) - 2.0), min(100, max(val_accs) + 1.5))
        ax_r.set_ylim(0.0, max(2.0, max(gaps) + 1.8))
        handles = [b1, b2]
        ax_l.legend(handles, ["Best Val Acc (%)", "Train-Val Gap (pct pts)"], loc="upper right", fontsize=8)

    # Panel 4: Single-factor ablations vs best primary
    champ_primary_id = state.get("selections", {}).get("best_primary_reg_run_id")
    ab_rows = [r for r in s4 if r["run_id"] == champ_primary_id or r["stage"] == "ablation"]
    if ab_rows:
        pretty_map = {
            "ablation_ls=0.05": "Label Smooth\n(Cosine, LS=0.05)",
            "ablation_const_lr": "Constant LR\n(No Cosine, LS=0)",
        }
        labels = [
            "Best Primary\n(Cosine, LS=0)" if r["run_id"] == champ_primary_id else pretty_map.get(r["tag"], r["tag"].replace("_", "\n"))
            for r in ab_rows
        ]
        vals = [float(r["best_val_acc"]) for r in ab_rows]
        bars = axes[1, 1].bar(labels, vals, color=["#4C78A8", "#B279A2", "#FF9DA6"][: len(vals)], edgecolor="black", alpha=0.9)
        axes[1, 1].set(title="Stage 4: Label Smoothing & LR Schedule Ablation", ylabel="Best Val Accuracy (%)")
        axes[1, 1].set_ylim(max(0, min(vals) - 2.0), min(100, max(vals) + 1.5))
        for b, v in zip(bars, vals):
            axes[1, 1].text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    for ax in (axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]):
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Stages 3 & 4: Hyperparameter Tuning & Regularization Ablations (Validation Set)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_before_vs_after(base_id: str, champ_id: str, log_dir: Path, out_path: Path) -> None:
    base = _load_json(log_dir / f"{base_id}.json")
    champ = _load_json(log_dir / f"{champ_id}.json")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    for data, label, color in ((base, f"Untuned ({base_id})", "#E45756"), (champ, f"Tuned Champion ({champ_id})", "#4C78A8")):
        hist = data["history"]
        ep = [int(h["epoch"]) for h in hist]
        axes[0].plot(ep, [float(h["train_loss"]) for h in hist], "--", color=color, alpha=0.85, linewidth=1.8, label=f"{label} Train")
        axes[0].plot(ep, [float(h["val_loss"]) for h in hist], "-", color=color, linewidth=2.2, label=f"{label} Val")
        axes[1].plot(ep, [float(h["train_acc"]) * 100.0 for h in hist], "--", color=color, alpha=0.85, linewidth=1.8, label=f"{label} Train")
        axes[1].plot(ep, [float(h["val_acc"]) * 100.0 for h in hist], "-", color=color, linewidth=2.2, label=f"{label} Val")
        axes[1].axvline(data["best_val_epoch"], color=color, linestyle=":", alpha=0.6)

    axes[0].set(title="Cross-Entropy Loss (Train vs. Val)", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Classification Accuracy (Train vs. Val)", xlabel="Epoch", ylabel="Accuracy (%)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.suptitle("Before vs. After Tuning: Overfitting Mitigation & Generalization", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(cm: np.ndarray, out_path: Path, title_suffix: str) -> None:
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8))
    for ax, mat, fmt, title, cbar_label in (
        (axes[0], cm, "d", "Raw Counts", "Samples"),
        (axes[1], cm_norm, ".1f", "Row-Normalized (%)", "Recall (%)"),
    ):
        im = ax.imshow(mat, interpolation="nearest", cmap="Blues")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_label, fontsize=9)
        ax.set(
            xticks=np.arange(len(CLASS_NAMES)),
            yticks=np.arange(len(CLASS_NAMES)),
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ylabel="True Label",
            xlabel="Predicted Label",
            title=title,
        )
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor", fontsize=8.5)
        plt.setp(ax.get_yticklabels(), fontsize=8.5)
        thresh = mat.max() * 0.5
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                text = f"{val:{fmt}}" if fmt == "d" else f"{val:{fmt}}%"
                ax.text(j, i, text, ha="center", va="center", fontsize=7.2, color="white" if val > thresh else "black")

    fig.suptitle(f"Locked Test Set Confusion Matrix — {title_suffix}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_per_class_metrics(per_class: Dict[str, np.ndarray], out_path: Path, title_suffix: str) -> None:
    x = np.arange(len(CLASS_NAMES))
    width = 0.26
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.bar(x - width, per_class["precision"] * 100.0, width, label="Precision", color="#4C78A8", edgecolor="black", alpha=0.9)
    ax.bar(x, per_class["recall"] * 100.0, width, label="Recall", color="#F58518", edgecolor="black", alpha=0.9)
    ax.bar(x + width, per_class["f1"] * 100.0, width, label="F1-score", color="#54A24B", edgecolor="black", alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=28, ha="right", fontsize=9)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(max(0.0, min(per_class["f1"].min(), per_class["recall"].min(), per_class["precision"].min()) * 100.0 - 8.0), 107.0)
    ax.set_title(f"Per-Class Precision, Recall & F1-score (Locked Test Set) — {title_suffix}", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=3, fontsize=9.5, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_misclassified_samples(
    X_test: np.ndarray,
    y_test_idx: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    out_path: Path,
    count: int = 15,
) -> None:
    wrong_idx = np.where(preds != y_test_idx)[0]
    if len(wrong_idx) == 0:
        return
    confs = probs[wrong_idx, preds[wrong_idx]]
    top_order = np.argsort(-confs)[:count]
    chosen = wrong_idx[top_order]

    cols = 5
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(13.5, 2.9 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, sample_idx in zip(axes_flat, chosen):
        img = np.clip(X_test[sample_idx] * std[0] + mean[0], 0.0, 1.0).reshape(28, 28)
        true_name = CLASS_NAMES[int(y_test_idx[sample_idx])]
        pred_name = CLASS_NAMES[int(preds[sample_idx])]
        conf_pct = float(probs[sample_idx, preds[sample_idx]]) * 100.0
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"True: {true_name}\nPred: {pred_name} ({conf_pct:.1f}%)", fontsize=8.5, color="#B22222")

    fig.suptitle("Highest-Confidence Misclassified Test Samples (Champion Model)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_markdown_report(
    report_path: Path,
    state: Dict[str, Any],
    comparison_rows: List[Dict[str, Any]],
    per_class_rows: List[Dict[str, Any]],
    pair_rows: List[Dict[str, Any]],
    champ_id: str,
    base_id: str,
) -> None:
    champ_row = next(r for r in comparison_rows if r["run_id"] == champ_id)
    base_row = next(r for r in comparison_rows if r["run_id"] == base_id)
    sel = state["selections"]

    delta_acc = champ_row["test_acc_pct"] - base_row["test_acc_pct"]
    delta_f1 = champ_row["macro_f1"] - base_row["macro_f1"]
    delta_loss = champ_row["test_loss"] - base_row["test_loss"]
    delta_gap = champ_row["train_test_gap_pct"] - base_row["train_test_gap_pct"]

    lines = [
        "# Milestone 2 — Part A: Classification Evaluation & Hyperparameter Tuning Report",
        "",
        "## 1. Experimental Protocol (Zero Test Leakage)",
        "- **Dataset**: Fashion-MNIST (`51,000` train / `9,000` stratified val / `10,000` locked test), standardized strictly on train split statistics (`SEED=42`).",
        "- **Model Family**: Pure-NumPy MLP (`TunableMLP`) with selectable activations (`relu`, `leaky_relu`, `tanh`, `gelu`), inverted Dropout, optional Label Smoothing CCE, Adam/AdamW optimizers, Cosine Annealing LR schedule, and Early Stopping.",
        "- **Selection Discipline**: All architecture, activation, optimizer, LR, batch size, and regularization decisions (Stages 1–4) used the **9,000-sample Validation Set only**. The **10,000-sample Locked Test Set** was evaluated **once** at the end for final reporting.",
        "- **Gradient Verification**: All forward/backward derivatives (4 activations, inverted dropout, label smoothing) verified numerically via central finite differences (`float64`, max relative error `< 5e-6`), plus exact bit-for-bit parity with Phase 1's `FixedBenchmarkMLP`.",
        "",
        "## 2. Locked Test Set Comparison (Untuned Baselines vs. Tuned Champion)",
        "",
        "| Run ID | Layers | Params | Act | Opt | LR | WD | BS | Drop | LS | Sched | Best Ep | Val Acc | Test Acc | Test Loss | Macro F1 | Train–Test Gap | Time (s) |",
        "| :--- | :--- | ---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in comparison_rows:
        tag = f"**{r['run_id']}**" if r["run_id"] == champ_id else r["run_id"]
        lines.append(
            f"| {tag} | `{r['layers']}` | {r['parameters']:,} | `{r['activation']}` | `{r['optimizer']}` | "
            f"`{r['lr']:g}` | `{r['weight_decay']:g}` | {r['batch_size']} | {r['dropout_rate']} | {r['label_smoothing']} | "
            f"`{r['lr_schedule']}` | {r['best_val_epoch']} | {r['val_acc_pct']:.2f}% | "
            f"**{r['test_acc_pct']:.2f}%** | {r['test_loss']:.4f} | {r['macro_f1']:.4f} | {r['train_test_gap_pct']:+.2f}% | {r['total_time_sec']:.1f} |"
        )

    lines += [
        "",
        f"### Key Gain vs. Matching Untuned Baseline (`{base_id}` → `{champ_id}`)",
        f"- **Locked Test Accuracy**: `{base_row['test_acc_pct']:.2f}%` → **`{champ_row['test_acc_pct']:.2f}%`** ({delta_acc:+.2f} percentage points)",
        f"- **Locked Test Loss**: `{base_row['test_loss']:.4f}` → **`{champ_row['test_loss']:.4f}`** ({delta_loss:+.4f})",
        f"- **Macro F1-score**: `{base_row['macro_f1']:.4f}` → **`{champ_row['macro_f1']:.4f}`** ({delta_f1:+.4f})",
        f"- **Train–Test Generalization Gap**: `{base_row['train_test_gap_pct']:+.2f}%` → **`{champ_row['train_test_gap_pct']:+.2f}%`** ({delta_gap:+.2f} pct pts)",
        "",
        "## 3. Staged Validation Tuning Summary",
        f"- **Selected Activation (Stage 2)**: `{sel.get('best_activation')}` (from `{sel.get('best_activation_run_id')}`)",
        f"- **Selected Learning Rate (Stage 3a)**: `{sel.get('best_lr')}`",
        f"- **Selected Batch Size (Stage 3b)**: `{sel.get('best_batch_size')}`",
        f"- **Stage 3c Optimizer Winner**: `{sel.get('best_stage3_optimizer')}`",
        f"- **Champion Configuration (Stage 4)**: `{champ_id}`",
        "",
        "See full stage CSVs in `tables/stage1_baselines.csv`, `stage2_activations.csv`, `stage3_opt_lr_bs.csv`, and `stage4_regularization.csv`.",
        "",
        f"## 4. Per-Class Test Metrics — Champion (`{champ_id}`)",
        "",
        "| Class | Precision | Recall | F1-score | Baseline F1 | Δ F1 | Support |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | ---: |",
    ]
    for r in per_class_rows:
        lines.append(
            f"| {r['class_name']} | {r['precision']:.4f} | {r['recall']:.4f} | **{r['f1']:.4f}** | "
            f"{r['baseline_f1']:.4f} | {r['delta_f1']:+.4f} | {r['support']} |"
        )

    lines += [
        "",
        "## 5. Top Misclassified Class Pairs (Locked Test Set)",
        "",
        "| Rank | True Class | Predicted Class | Errors | Share of Total Errors (%) |",
        "| :---: | :--- | :--- | ---: | :---: |",
    ]
    for r in pair_rows:
        lines.append(
            f"| {r['rank']} | {r['true_class']} | {r['predicted_class']} | {r['count']} | {r['pct_of_all_errors']:.2f}% |"
        )

    lines += [
        "",
        "## 6. Generated Figures (`plots/`)",
        "- `plots/stage2_activations.png` — Validation loss & accuracy curves across ReLU, Leaky ReLU, Tanh, and GELU.",
        "- `plots/stage3_4_tuning_ablations.png` — LR sweep, batch size, optimizer comparison, regularization overfitting gap, and Cosine LR / Label Smoothing ablations.",
        "- `plots/before_vs_after_curves.png` — Train vs. Validation curves comparing matching untuned baseline vs. tuned champion.",
        "- `plots/confusion_matrix_tuned.png` — Raw counts and row-normalized (%) confusion matrices on the locked test set.",
        "- `plots/per_class_metrics.png` — Per-class Precision, Recall, and F1-score bar chart.",
        "- `plots/misclassified_samples.png` — Top-15 highest-confidence misclassified test images reconstructed to 28×28 grayscale.",
        "",
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate M2 Part A baselines and champion on locked test set.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    log_dir = results_dir / "logs"
    tables_dir = results_dir / "tables"
    plots_dir = results_dir / "plots"
    tables_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    state = _load_json(results_dir / "tuning_state.json")
    runs = state["runs"]
    selections = state["selections"]

    champ_id = selections["champion_run_id"]
    base_id = selections["matching_baseline_id"]

    eval_ids: List[str] = []
    for candidate in ("baseline_small", "baseline_medium", "baseline_deep", champ_id):
        if candidate in runs and candidate not in eval_ids:
            eval_ids.append(candidate)

    X_test, y_test_oh, y_test_idx, mean, std = _load_test_and_stats()
    print(f"[Eval] Evaluating {len(eval_ids)} models ONCE on locked test set ({X_test.shape[0]:,} samples)...")

    eval_results: Dict[str, Dict[str, Any]] = {}
    comparison_rows: List[Dict[str, Any]] = []
    for rid in eval_ids:
        res = _evaluate_run_on_test(runs[rid], X_test, y_test_oh, y_test_idx)
        eval_results[rid] = res
        comparison_rows.append(res["row"])
        r = res["row"]
        print(
            f"  [{rid:<24}] Test Acc: {r['test_acc_pct']:6.2f}% | Test Loss: {r['test_loss']:.4f} | "
            f"Macro F1: {r['macro_f1']:.4f} | Gap: {r['train_test_gap_pct']:+.2f}%"
        )

    _write_csv(tables_dir / "locked_test_comparison.csv", comparison_rows)
    with open(tables_dir / "locked_test_comparison.json", "w", encoding="utf-8") as f:
        json.dump({"selections": selections, "comparison": comparison_rows}, f, indent=2)

    champ_res = eval_results[champ_id]
    base_res = eval_results[base_id]

    per_class_rows = []
    for i, cname in enumerate(CLASS_NAMES):
        f1_c = float(champ_res["per_class"]["f1"][i])
        f1_b = float(base_res["per_class"]["f1"][i])
        per_class_rows.append(
            {
                "class_id": i,
                "class_name": cname,
                "precision": round(float(champ_res["per_class"]["precision"][i]), 4),
                "recall": round(float(champ_res["per_class"]["recall"][i]), 4),
                "f1": round(f1_c, 4),
                "baseline_f1": round(f1_b, 4),
                "delta_f1": round(f1_c - f1_b, 4),
                "support": int(champ_res["per_class"]["support"][i]),
            }
        )
    _write_csv(tables_dir / "champion_per_class_metrics.csv", per_class_rows)

    cm = champ_res["cm"]
    with open(tables_dir / "champion_confusion_matrix.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *CLASS_NAMES])
        for i, cname in enumerate(CLASS_NAMES):
            writer.writerow([cname, *cm[i].tolist()])

    total_errors = int(cm.sum() - np.trace(cm))
    pairs = []
    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), CLASS_NAMES[i], CLASS_NAMES[j]))
    pairs.sort(reverse=True)
    pair_rows = [
        {
            "rank": rank,
            "true_class": t,
            "predicted_class": p,
            "count": cnt,
            "pct_of_all_errors": round(100.0 * cnt / max(total_errors, 1), 2),
        }
        for rank, (cnt, t, p) in enumerate(pairs[:10], start=1)
    ]
    _write_csv(tables_dir / "top_misclassified_pairs.csv", pair_rows)

    # Generate all 6 plots
    _plot_stage2_activations(state, log_dir, plots_dir / "stage2_activations.png")
    _plot_stage3_4_ablations(state, plots_dir / "stage3_4_tuning_ablations.png")
    _plot_before_vs_after(base_id, champ_id, log_dir, plots_dir / "before_vs_after_curves.png")
    _plot_confusion_matrix(cm, plots_dir / "confusion_matrix_tuned.png", champ_id)
    _plot_per_class_metrics(champ_res["per_class"], plots_dir / "per_class_metrics.png", champ_id)
    _plot_misclassified_samples(
        X_test,
        y_test_idx,
        champ_res["preds"],
        champ_res["probs"],
        mean,
        std,
        plots_dir / "misclassified_samples.png",
    )

    report_path = results_dir / "evaluation_and_tuning_report.md"
    _write_markdown_report(report_path, state, comparison_rows, per_class_rows, pair_rows, champ_id, base_id)
    print(f"[Eval] Complete. Tables -> {tables_dir} | Plots -> {plots_dir} | Report -> {report_path}")


if __name__ == "__main__":
    main()
