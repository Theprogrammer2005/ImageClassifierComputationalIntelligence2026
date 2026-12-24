"""
Staged validation-only hyperparameter tuning runner for Milestone 2 Part A.

Stages:
  1. baselines      - Reproduce small / baseline / deep ReLU MLPs (Adam lr=1e-4, 20 ep)
  2. activations    - Compare relu, leaky_relu, tanh, gelu on baseline architecture
  3. opt_lr         - Sweep LR, batch size, and Adam vs AdamW on winning activation
  4. regularization - Compare Dropout, AdamW weight decay, Cosine LR, and Label Smoothing
                      with Early Stopping on baseline & deep architectures

The locked 10,000-sample Test Set is NEVER loaded or touched in this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classification_eval_tuning.classifier import TunableMLP
from classification_eval_tuning.train_utils import train_experiment
from config import SEED, TRAINED_WEIGHTS_DIR, set_global_determinism
from data_pipeline import load_locked_dataset
from optimizers.implementations import AdamStrategy
from optimizers.plugins.adamW import AdamWStrategy

ARCHITECTURES: Dict[str, Tuple[int, ...]] = {
    "small": (784, 128, 10),
    "baseline": (784, 256, 128, 10),
    "deep": (784, 512, 256, 128, 10),
}

DEFAULT_RESULTS_DIR = ROOT / "results" / "classification_eval_tuning"


def _select_best(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    return max(records, key=lambda r: (float(r["best_val_acc"]), -float(r["best_val_loss"])))


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _compact_row(summary: Dict[str, Any], stage: str, tag: str) -> Dict[str, Any]:
    opt_cfg = summary.get("optimizer_config", {})
    return {
        "stage": stage,
        "tag": tag,
        "run_id": summary["run_id"],
        "arch": summary.get("config", {}).get("arch", ""),
        "layers": "-".join(str(d) for d in summary["layer_dims"]),
        "parameters": summary["parameters"],
        "activation": summary["activation"],
        "optimizer": summary["optimizer"],
        "lr": summary["lr"],
        "weight_decay": opt_cfg.get("weight_decay", 0.0),
        "batch_size": summary["batch_size"],
        "dropout_rate": summary["dropout_rate"],
        "label_smoothing": summary["label_smoothing"],
        "lr_schedule": summary["lr_schedule"],
        "best_val_epoch": summary["best_val_epoch"],
        "stopped_epoch": summary["stopped_epoch"],
        "best_val_acc": round(summary["best_val_acc"] * 100.0, 2),
        "best_val_loss": round(summary["best_val_loss"], 4),
        "train_acc_at_best": round(summary["train_acc_at_best"] * 100.0, 2),
        "overfit_gap_pct": round(summary["overfit_gap_at_best"] * 100.0, 2),
        "final_val_acc": round(summary["final_val_acc"] * 100.0, 2),
        "final_val_loss": round(summary["final_val_loss"], 4),
        "total_time_sec": round(summary["total_time_sec"], 1),
    }


def _load_state(state_path: Path) -> Dict[str, Any]:
    if state_path.exists():
        with open(state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"runs": {}, "selections": {}, "stage_tables": {}}


def _save_state(state_path: Path, state: Dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def _strip_history(summary: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in summary.items() if k != "history"}


def _build_optimizer(opt_name: str, lr: float, weight_decay: float = 0.01):
    if opt_name == "Adam":
        return AdamStrategy(lr=lr)
    if opt_name == "AdamW":
        return AdamWStrategy(lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{opt_name}'")


def _execute_run(
    run_id: str,
    arch: str,
    activation: str,
    opt_name: str,
    lr: float,
    batch_size: int,
    num_epochs: int,
    train_data,
    val_data,
    log_dir: Path,
    checkpoint_dir: Path,
    checkpoint_prefix: str,
    dropout_rate: float = 0.0,
    label_smoothing: float = 0.0,
    weight_decay: float = 0.0,
    lr_schedule: str = "constant",
    early_stopping_patience: int | None = None,
    seed: int = SEED,
) -> Dict[str, Any]:
    dims = ARCHITECTURES[arch]
    model = TunableMLP(
        layer_dims=dims,
        activation=activation,
        dropout_rate=dropout_rate,
        label_smoothing=label_smoothing,
        seed=seed,
        dtype=np.float32,
    )
    optimizer = _build_optimizer(opt_name, lr=lr, weight_decay=weight_decay)
    meta = {
        "arch": arch,
        "activation": activation,
        "optimizer": opt_name,
        "lr": lr,
        "weight_decay": weight_decay if opt_name == "AdamW" else 0.0,
        "batch_size": batch_size,
        "dropout_rate": dropout_rate,
        "label_smoothing": label_smoothing,
        "lr_schedule": lr_schedule,
    }
    return train_experiment(
        run_id=run_id,
        model=model,
        optimizer=optimizer,
        train_data=train_data,
        val_data=val_data,
        log_dir=log_dir,
        checkpoint_dir=checkpoint_dir,
        batch_size=batch_size,
        num_epochs=num_epochs,
        lr_schedule=lr_schedule,
        early_stopping_patience=early_stopping_patience,
        seed=seed,
        config_meta=meta,
        checkpoint_prefix=checkpoint_prefix,
    )


def _subset_split(split: Tuple[np.ndarray, np.ndarray, np.ndarray], n: int):
    return (split[0][:n], split[1][:n], split[2][:n])


def run_stage_baselines(
    state: Dict[str, Any],
    train_data,
    val_data,
    epochs: int,
    log_dir: Path,
    tables_dir: Path,
    ckpt_dir: Path,
    ckpt_prefix: str,
) -> None:
    print("\n" + "=" * 80)
    print("STAGE 1: Baseline Reproduction (small / baseline / deep, ReLU, Adam lr=1e-4)")
    print("=" * 80)
    rows = []
    for arch in ("small", "baseline", "deep"):
        run_id = "baseline_medium" if arch == "baseline" else f"baseline_{arch}"
        res = _execute_run(
            run_id=run_id,
            arch=arch,
            activation="relu",
            opt_name="Adam",
            lr=1e-4,
            batch_size=64,
            num_epochs=epochs,
            train_data=train_data,
            val_data=val_data,
            log_dir=log_dir,
            checkpoint_dir=ckpt_dir,
            checkpoint_prefix=ckpt_prefix,
        )
        summary = _strip_history(res)
        state["runs"][run_id] = summary
        rows.append(_compact_row(summary, "baselines", arch))

    _write_csv(tables_dir / "stage1_baselines.csv", rows)
    state["stage_tables"]["baselines"] = rows


def run_stage_activations(
    state: Dict[str, Any],
    train_data,
    val_data,
    epochs: int,
    log_dir: Path,
    tables_dir: Path,
    ckpt_dir: Path,
    ckpt_prefix: str,
) -> None:
    print("\n" + "=" * 80)
    print("STAGE 2: Activation Function Comparison (baseline arch, Adam lr=1e-4)")
    print("=" * 80)
    rows = []
    candidates: List[Dict[str, Any]] = []

    if "baseline_medium" in state["runs"]:
        relu_summary = state["runs"]["baseline_medium"]
        print("  [Reuse] baseline_medium satisfies act=relu under identical settings.")
    else:
        res = _execute_run(
            run_id="act_relu",
            arch="baseline",
            activation="relu",
            opt_name="Adam",
            lr=1e-4,
            batch_size=64,
            num_epochs=epochs,
            train_data=train_data,
            val_data=val_data,
            log_dir=log_dir,
            checkpoint_dir=ckpt_dir,
            checkpoint_prefix=ckpt_prefix,
        )
        relu_summary = _strip_history(res)
        state["runs"]["act_relu"] = relu_summary
    candidates.append(relu_summary)
    rows.append(_compact_row(relu_summary, "activations", "relu"))

    for act in ("leaky_relu", "tanh", "gelu"):
        run_id = f"act_{act}"
        res = _execute_run(
            run_id=run_id,
            arch="baseline",
            activation=act,
            opt_name="Adam",
            lr=1e-4,
            batch_size=64,
            num_epochs=epochs,
            train_data=train_data,
            val_data=val_data,
            log_dir=log_dir,
            checkpoint_dir=ckpt_dir,
            checkpoint_prefix=ckpt_prefix,
        )
        summary = _strip_history(res)
        state["runs"][run_id] = summary
        candidates.append(summary)
        rows.append(_compact_row(summary, "activations", act))

    winner = _select_best(candidates)
    state["selections"]["best_activation"] = winner["activation"]
    state["selections"]["best_activation_run_id"] = winner["run_id"]
    print(
        f"\n[Stage 2 Winner] activation='{winner['activation']}' "
        f"(val_acc={winner['best_val_acc']*100:.2f}%, val_loss={winner['best_val_loss']:.4f})"
    )
    _write_csv(tables_dir / "stage2_activations.csv", rows)
    state["stage_tables"]["activations"] = rows


def run_stage_opt_lr(
    state: Dict[str, Any],
    train_data,
    val_data,
    epochs: int,
    log_dir: Path,
    tables_dir: Path,
    ckpt_dir: Path,
    ckpt_prefix: str,
) -> None:
    best_act = state["selections"].get("best_activation")
    if not best_act:
        raise RuntimeError("Stage 2 selection missing. Run --stage activations first.")
    best_act_run_id = state["selections"]["best_activation_run_id"]

    print("\n" + "=" * 80)
    print(f"STAGE 3: LR, Batch Size & Optimizer Sweep (baseline arch, act={best_act})")
    print("=" * 80)
    rows = []

    # 3a. Learning rate sweep (Adam, bs=64)
    lr_candidates: List[Dict[str, Any]] = []
    lr_run_map: Dict[float, Dict[str, Any]] = {}
    for lr in (1e-4, 3e-4, 5e-4, 1e-3):
        if lr == 1e-4 and best_act_run_id in state["runs"]:
            summary = state["runs"][best_act_run_id]
            print(f"  [Reuse] {best_act_run_id} satisfies Adam lr=1e-4 bs=64.")
        else:
            lr_tag = f"{lr:.0e}".replace("e-0", "e-")
            run_id = f"opt_adam_lr{lr_tag}_bs64"
            res = _execute_run(
                run_id=run_id,
                arch="baseline",
                activation=best_act,
                opt_name="Adam",
                lr=lr,
                batch_size=64,
                num_epochs=epochs,
                train_data=train_data,
                val_data=val_data,
                log_dir=log_dir,
                checkpoint_dir=ckpt_dir,
                checkpoint_prefix=ckpt_prefix,
            )
            summary = _strip_history(res)
            state["runs"][run_id] = summary
        lr_candidates.append(summary)
        lr_run_map[lr] = summary
        rows.append(_compact_row(summary, "opt_lr_sweep", f"lr={lr:g}"))

    best_lr_summary = _select_best(lr_candidates)
    best_lr = float(best_lr_summary["lr"])
    state["selections"]["best_lr"] = best_lr
    print(f"\n[Stage 3a Winner] lr={best_lr:g} (val_acc={best_lr_summary['best_val_acc']*100:.2f}%)")

    # 3b. Batch size sweep (Adam, best_lr)
    bs_candidates: List[Dict[str, Any]] = []
    bs_run_map: Dict[int, Dict[str, Any]] = {}
    lr_tag_best = f"{best_lr:.0e}".replace("e-0", "e-")
    for bs in (32, 64, 128):
        if bs == 64:
            summary = lr_run_map[best_lr]
            print(f"  [Reuse] {summary['run_id']} satisfies Adam lr={best_lr:g} bs=64.")
        else:
            run_id = f"opt_adam_lr{lr_tag_best}_bs{bs}"
            res = _execute_run(
                run_id=run_id,
                arch="baseline",
                activation=best_act,
                opt_name="Adam",
                lr=best_lr,
                batch_size=bs,
                num_epochs=epochs,
                train_data=train_data,
                val_data=val_data,
                log_dir=log_dir,
                checkpoint_dir=ckpt_dir,
                checkpoint_prefix=ckpt_prefix,
            )
            summary = _strip_history(res)
            state["runs"][run_id] = summary
        bs_candidates.append(summary)
        bs_run_map[bs] = summary
        rows.append(_compact_row(summary, "batch_size_sweep", f"bs={bs}"))

    best_bs_summary = _select_best(bs_candidates)
    best_bs = int(best_bs_summary["batch_size"])
    state["selections"]["best_batch_size"] = best_bs
    print(f"\n[Stage 3b Winner] batch_size={best_bs} (val_acc={best_bs_summary['best_val_acc']*100:.2f}%)")

    # 3c. Optimizer comparison: Adam vs AdamW(wd=0.01) at (best_lr, best_bs)
    adam_ref = bs_run_map[best_bs]
    rows.append(_compact_row(adam_ref, "optimizer_cmp", "Adam"))

    adamw_run_id = f"opt_adamw_wd1e-2_lr{lr_tag_best}_bs{best_bs}"
    res_w = _execute_run(
        run_id=adamw_run_id,
        arch="baseline",
        activation=best_act,
        opt_name="AdamW",
        lr=best_lr,
        weight_decay=0.01,
        batch_size=best_bs,
        num_epochs=epochs,
        train_data=train_data,
        val_data=val_data,
        log_dir=log_dir,
        checkpoint_dir=ckpt_dir,
        checkpoint_prefix=ckpt_prefix,
    )
    adamw_summary = _strip_history(res_w)
    state["runs"][adamw_run_id] = adamw_summary
    rows.append(_compact_row(adamw_summary, "optimizer_cmp", "AdamW(wd=0.01)"))

    best_opt_summary = _select_best([adam_ref, adamw_summary])
    state["selections"]["best_stage3_optimizer"] = best_opt_summary["optimizer"]
    print(
        f"\n[Stage 3c Winner] optimizer={best_opt_summary['optimizer']} "
        f"(val_acc={best_opt_summary['best_val_acc']*100:.2f}%, val_loss={best_opt_summary['best_val_loss']:.4f})"
    )

    _write_csv(tables_dir / "stage3_opt_lr_bs.csv", rows)
    state["stage_tables"]["opt_lr"] = rows


def run_stage_regularization(
    state: Dict[str, Any],
    train_data,
    val_data,
    reg_epochs: int,
    patience: int,
    log_dir: Path,
    tables_dir: Path,
    ckpt_dir: Path,
    ckpt_prefix: str,
) -> None:
    best_act = state["selections"].get("best_activation")
    best_lr = state["selections"].get("best_lr")
    best_bs = state["selections"].get("best_batch_size")
    if best_act is None or best_lr is None or best_bs is None:
        raise RuntimeError("Stage 2/3 selections missing. Run earlier stages first.")

    print("\n" + "=" * 80)
    print(
        f"STAGE 4: Regularization, Schedule & Loss Ablations "
        f"(act={best_act}, AdamW lr={best_lr:g}, bs={best_bs}, epochs={reg_epochs}, patience={patience})"
    )
    print("=" * 80)

    primary_specs = [
        ("reg_base_d02_wd1e2_cos", "baseline", 0.2, 0.01, "cosine", 0.0),
        ("reg_base_d03_wd1e2_cos", "baseline", 0.3, 0.01, "cosine", 0.0),
        ("reg_deep_d02_wd1e2_cos", "deep", 0.2, 0.01, "cosine", 0.0),
        ("reg_deep_d03_wd1e2_cos", "deep", 0.3, 0.01, "cosine", 0.0),
        ("reg_deep_d02_wd5e2_cos", "deep", 0.2, 0.05, "cosine", 0.0),
    ]

    rows = []
    primary_results: List[Dict[str, Any]] = []
    for run_id, arch, drop, wd, sched, ls in primary_specs:
        res = _execute_run(
            run_id=run_id,
            arch=arch,
            activation=best_act,
            opt_name="AdamW",
            lr=float(best_lr),
            weight_decay=wd,
            batch_size=int(best_bs),
            num_epochs=reg_epochs,
            train_data=train_data,
            val_data=val_data,
            log_dir=log_dir,
            checkpoint_dir=ckpt_dir,
            checkpoint_prefix=ckpt_prefix,
            dropout_rate=drop,
            label_smoothing=ls,
            lr_schedule=sched,
            early_stopping_patience=patience,
        )
        summary = _strip_history(res)
        state["runs"][run_id] = summary
        primary_results.append(summary)
        rows.append(_compact_row(summary, "regularization", f"{arch} d={drop} wd={wd}"))

    best_primary = _select_best(primary_results)
    cfg = best_primary["config"]
    print(
        f"\n[Stage 4 Primary Winner] {best_primary['run_id']} "
        f"(val_acc={best_primary['best_val_acc']*100:.2f}%, gap={best_primary['overfit_gap_at_best']*100:.2f}%)"
    )

    # Single-factor ablations on top of best primary config
    ablation_specs = [
        (
            "reg_best_ls005",
            "ablation_ls=0.05",
            cfg["arch"],
            cfg["dropout_rate"],
            cfg["weight_decay"],
            cfg["lr_schedule"],
            0.05,
        ),
        (
            "reg_best_const_lr",
            "ablation_const_lr",
            cfg["arch"],
            cfg["dropout_rate"],
            cfg["weight_decay"],
            "constant",
            0.0,
        ),
    ]

    all_stage4 = list(primary_results)
    for run_id, tag, arch, drop, wd, sched, ls in ablation_specs:
        res = _execute_run(
            run_id=run_id,
            arch=arch,
            activation=best_act,
            opt_name="AdamW",
            lr=float(best_lr),
            weight_decay=wd,
            batch_size=int(best_bs),
            num_epochs=reg_epochs,
            train_data=train_data,
            val_data=val_data,
            log_dir=log_dir,
            checkpoint_dir=ckpt_dir,
            checkpoint_prefix=ckpt_prefix,
            dropout_rate=drop,
            label_smoothing=ls,
            lr_schedule=sched,
            early_stopping_patience=patience,
        )
        summary = _strip_history(res)
        state["runs"][run_id] = summary
        all_stage4.append(summary)
        rows.append(_compact_row(summary, "ablation", tag))

    champion = _select_best(all_stage4)
    champ_arch = champion["config"]["arch"]
    matching_baseline = "baseline_deep" if champ_arch == "deep" else "baseline_medium"

    state["selections"]["best_primary_reg_run_id"] = best_primary["run_id"]
    state["selections"]["champion_run_id"] = champion["run_id"]
    state["selections"]["matching_baseline_id"] = matching_baseline
    print(
        f"\n[CHAMPION SELECTED] {champion['run_id']} | "
        f"val_acc={champion['best_val_acc']*100:.2f}% | val_loss={champion['best_val_loss']:.4f} | "
        f"overfit_gap={champion['overfit_gap_at_best']*100:.2f}% | matching_baseline={matching_baseline}"
    )

    _write_csv(tables_dir / "stage4_regularization.csv", rows)
    state["stage_tables"]["regularization"] = rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Staged hyperparameter tuning for M2 Part A.")
    parser.add_argument(
        "--stage",
        choices=("all", "baselines", "activations", "opt_lr", "regularization"),
        default="all",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Epoch budget for Stages 1-3.")
    parser.add_argument("--reg-epochs", type=int, default=35, help="Max epochs for Stage 4.")
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience for Stage 4.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test: 1 epoch on a 2,000-sample subset in _smoke_test/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    splits = load_locked_dataset()
    train_data = splits["train"]
    val_data = splits["val"]

    if args.quick:
        results_dir = DEFAULT_RESULTS_DIR / "_smoke_test"
        ckpt_prefix = "m2_smoke_"
        train_data = _subset_split(train_data, 2000)
        val_data = _subset_split(val_data, 1000)
        epochs = 1
        reg_epochs = 1
        patience = 2
        print("[QUICK MODE] Running 1-epoch smoke test on 2,000 train / 1,000 val samples.")
    else:
        results_dir = DEFAULT_RESULTS_DIR
        ckpt_prefix = "m2_"
        epochs = args.epochs
        reg_epochs = args.reg_epochs
        patience = args.patience

    log_dir = results_dir / "logs"
    tables_dir = results_dir / "tables"
    state_path = results_dir / "tuning_state.json"
    state = _load_state(state_path)

    stages = (
        ("baselines", "activations", "opt_lr", "regularization")
        if args.stage == "all"
        else (args.stage,)
    )

    for stage in stages:
        if stage == "baselines":
            run_stage_baselines(
                state, train_data, val_data, epochs, log_dir, tables_dir, TRAINED_WEIGHTS_DIR, ckpt_prefix
            )
        elif stage == "activations":
            run_stage_activations(
                state, train_data, val_data, epochs, log_dir, tables_dir, TRAINED_WEIGHTS_DIR, ckpt_prefix
            )
        elif stage == "opt_lr":
            run_stage_opt_lr(
                state, train_data, val_data, epochs, log_dir, tables_dir, TRAINED_WEIGHTS_DIR, ckpt_prefix
            )
        elif stage == "regularization":
            run_stage_regularization(
                state,
                train_data,
                val_data,
                reg_epochs,
                patience,
                log_dir,
                tables_dir,
                TRAINED_WEIGHTS_DIR,
                ckpt_prefix,
            )
        _save_state(state_path, state)

    print(f"\n[Done] Tuning state saved to: {state_path}")


if __name__ == "__main__":
    main()
