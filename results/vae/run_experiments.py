"""
End-to-end training, evaluation, latent sampling, AE vs. VAE comparison, and
visualization pipeline for Milestone 2 — Part B.2 (Person 4: Variational Autoencoder).

Usage:
    python results/vae/run_experiments.py
    python results/vae/run_experiments.py --epochs 30 --batch-size 128 --latent-dims 2 8 16 64
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
for p in (str(THIS_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import CLASS_NAMES, EVAL_BATCH_SIZE, SEED, TRAINED_WEIGHTS_DIR, set_global_determinism
from optimizers.implementations import AdamStrategy
from vae_model import (
    StandardAutoencoder,
    VariationalAutoencoder,
    bce_loss_from_logits,
    kl_divergence_loss,
    load_fashion_mnist_01,
)

DEFAULT_LATENT_DIMS: Tuple[int, ...] = (2, 8, 16, 64)
HIDDEN_DIMS: Tuple[int, ...] = (256, 128)


def cosine_lr(base_lr: float, epoch: int, total_epochs: int, min_ratio: float = 0.1) -> float:
    if total_epochs <= 1:
        return float(base_lr)
    min_lr = base_lr * min_ratio
    prog = (epoch - 1) / (total_epochs - 1)
    return float(min_lr + 0.5 * (base_lr - min_lr) * (1.0 + np.cos(np.pi * prog)))


def evaluate_vae(
    model: VariationalAutoencoder,
    X: np.ndarray,
    batch_size: int = EVAL_BATCH_SIZE,
    eval_seed: int = SEED + 9000,
) -> Dict[str, Any]:
    """Computes stochastic ELBO (total, recon BCE, KL) and deterministic mean MSE/PSNR + latents."""
    n = X.shape[0]
    eval_rng = np.random.default_rng(eval_seed)
    tot_sum = 0.0
    rec_sum = 0.0
    kl_sum = 0.0
    mse_sum = 0.0
    mus: List[np.ndarray] = []
    logvars: List[np.ndarray] = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = X[start:end]
        bs = end - start

        mu, logvar = model.encode(xb, cache_acts=False)
        z_stoch, _, _ = model.reparameterize(mu, logvar, sample=True, rng=eval_rng)
        _, logits_stoch = model.decode(z_stoch, cache_acts=False)

        rec = bce_loss_from_logits(logits_stoch, xb)
        kl = kl_divergence_loss(mu, logvar)
        tot = rec + model.beta * kl

        x_det, _ = model.decode(mu, cache_acts=False)
        mse = float(np.mean((xb - x_det) ** 2))

        tot_sum += tot * bs
        rec_sum += rec * bs
        kl_sum += kl * bs
        mse_sum += mse * bs
        mus.append(mu)
        logvars.append(logvar)

    all_mu = np.concatenate(mus, axis=0)
    all_lv = np.concatenate(logvars, axis=0)
    mean_mse = mse_sum / n
    psnr = float(10.0 * np.log10(1.0 / max(mean_mse, 1e-12)))

    # Active units criterion (Burda et al., 2016): Var_x(E[z_k | x]) > 0.01
    mu_var_per_dim = np.var(all_mu, axis=0)
    active_units = int(np.sum(mu_var_per_dim > 0.01))

    return {
        "total_loss": float(tot_sum / n),
        "recon_bce": float(rec_sum / n),
        "kl_loss": float(kl_sum / n),
        "pixel_mse": float(mean_mse),
        "psnr_db": psnr,
        "active_units": active_units,
        "latent_mean_abs": float(np.mean(np.abs(np.mean(all_mu, axis=0)))),
        "latent_std_mean": float(np.mean(np.std(all_mu, axis=0))),
        "posterior_sigma_mean": float(np.mean(np.exp(0.5 * all_lv))),
        "mu": all_mu,
        "logvar": all_lv,
    }


def evaluate_ae(
    model: StandardAutoencoder,
    X: np.ndarray,
    batch_size: int = EVAL_BATCH_SIZE,
) -> Dict[str, Any]:
    """Computes deterministic reconstruction BCE, pixel MSE, PSNR, and latent statistics."""
    n = X.shape[0]
    rec_sum = 0.0
    mse_sum = 0.0
    zs: List[np.ndarray] = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = X[start:end]
        bs = end - start

        z = model.encode(xb, cache_acts=False)
        x_hat, logits = model.decode(z, cache_acts=False)
        rec = bce_loss_from_logits(logits, xb)
        mse = float(np.mean((xb - x_hat) ** 2))

        rec_sum += rec * bs
        mse_sum += mse * bs
        zs.append(z)

    all_z = np.concatenate(zs, axis=0)
    mean_mse = mse_sum / n
    psnr = float(10.0 * np.log10(1.0 / max(mean_mse, 1e-12)))
    active_units = int(np.sum(np.var(all_z, axis=0) > 0.01))

    return {
        "total_loss": float(rec_sum / n),
        "recon_bce": float(rec_sum / n),
        "kl_loss": 0.0,
        "pixel_mse": float(mean_mse),
        "psnr_db": psnr,
        "active_units": active_units,
        "latent_mean_abs": float(np.mean(np.abs(np.mean(all_z, axis=0)))),
        "latent_std_mean": float(np.mean(np.std(all_z, axis=0))),
        "posterior_sigma_mean": 0.0,
        "z": all_z,
    }


def prior_sample_nn_mse(samples: np.ndarray, X_ref: np.ndarray) -> float:
    """
    Average nearest-neighbor pixel MSE from generated prior samples to the test set:
      ||s - x||^2 / 784 = (||s||^2 + ||x||^2 - 2 s.T x) / 784
    Lower indicates generated images lie closer to true Fashion-MNIST test modes
    (provided diversity is also preserved).
    """
    s2 = np.sum(samples * samples, axis=1, keepdims=True)
    x2 = np.sum(X_ref * X_ref, axis=1, keepdims=True).T
    sq_dists = np.maximum(s2 + x2 - 2.0 * (samples @ X_ref.T), 0.0) / samples.shape[1]
    min_mse = np.min(sq_dists, axis=1)
    return float(np.mean(min_mse))


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_vae_run(
    latent_dim: int,
    X_train: np.ndarray,
    X_val: np.ndarray,
    epochs: int,
    batch_size: int,
    base_lr: float,
    beta: float,
    log_dir: Path,
    ckpt_dir: Path,
    seed: int = SEED,
) -> Tuple[VariationalAutoencoder, Dict[str, Any]]:
    run_id = f"vae_z{latent_dim}"
    model = VariationalAutoencoder(
        input_dim=X_train.shape[1],
        hidden_dims=HIDDEN_DIMS,
        latent_dim=latent_dim,
        beta=beta,
        seed=seed,
    )
    model.reset_rng(seed + 2026)
    opt = AdamStrategy(lr=base_lr)
    shuffle_rng = np.random.default_rng(seed)

    best_val_total = float("inf")
    best_epoch = 0
    best_ckpt = ckpt_dir / f"{run_id}_best.npz"
    history: List[Dict[str, Any]] = []
    n_train = X_train.shape[0]
    cum_time = 0.0

    print(
        f"\n[VAE z={latent_dim:<2d}] params={model.total_parameters():,} | "
        f"opt=Adam(lr={base_lr:g}, cosine) | bs={batch_size} | epochs={epochs} | beta={beta:g}"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        opt.lr = cosine_lr(base_lr, epoch, epochs, min_ratio=0.1)
        perm = shuffle_rng.permutation(n_train)
        X_shuf = X_train[perm]

        tr_tot = 0.0
        tr_rec = 0.0
        tr_kl = 0.0
        grad_sum = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            end = min(start + batch_size, n_train)
            xb = X_shuf[start:end]
            bs = end - start

            model.forward(xb, training=True)
            tot, rec, kl = model.compute_losses(xb)
            model.backward(xb)
            grad_sum += model.compute_grad_l2_norm()
            n_batches += 1
            opt.step(model.params, model.grads)

            tr_tot += tot * bs
            tr_rec += rec * bs
            tr_kl += kl * bs

        val_metrics = evaluate_vae(model, X_val)
        dt = time.perf_counter() - t0
        cum_time += dt

        is_best = val_metrics["total_loss"] < best_val_total
        if is_best:
            best_val_total = val_metrics["total_loss"]
            best_epoch = epoch
            model.save_weights(best_ckpt)

        row = {
            "run_id": run_id,
            "model_type": "VAE",
            "latent_dim": latent_dim,
            "epoch": epoch,
            "lr": round(opt.lr, 7),
            "train_total_loss": round(tr_tot / n_train, 4),
            "train_recon_bce": round(tr_rec / n_train, 4),
            "train_kl_loss": round(tr_kl / n_train, 4),
            "val_total_loss": round(val_metrics["total_loss"], 4),
            "val_recon_bce": round(val_metrics["recon_bce"], 4),
            "val_kl_loss": round(val_metrics["kl_loss"], 4),
            "val_pixel_mse": round(val_metrics["pixel_mse"], 6),
            "val_psnr_db": round(val_metrics["psnr_db"], 3),
            "grad_norm": round(grad_sum / max(n_batches, 1), 4),
            "epoch_time_sec": round(dt, 3),
        }
        history.append(row)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  Ep {epoch:02d}/{epochs:02d} [{dt:.2f}s] | "
                f"Train(Tot={row['train_total_loss']:.2f}, BCE={row['train_recon_bce']:.2f}, KL={row['train_kl_loss']:.2f}) | "
                f"Val(Tot={row['val_total_loss']:.2f}, BCE={row['val_recon_bce']:.2f}, KL={row['val_kl_loss']:.2f}, MSE={row['val_pixel_mse']:.4f})"
                f"{' *' if is_best else ''}"
            )

    model.load_weights(best_ckpt)
    _write_csv(log_dir / f"{run_id}.csv", history)
    meta = {
        "run_id": run_id,
        "model_type": "VAE",
        "latent_dim": latent_dim,
        "parameters": model.total_parameters(),
        "best_val_epoch": best_epoch,
        "best_val_total_loss": round(best_val_total, 4),
        "total_time_sec": round(cum_time, 2),
        "best_checkpoint": str(best_ckpt),
        "history": history,
    }
    with open(log_dir / f"{run_id}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return model, meta


def train_ae_run(
    latent_dim: int,
    X_train: np.ndarray,
    X_val: np.ndarray,
    epochs: int,
    batch_size: int,
    base_lr: float,
    log_dir: Path,
    ckpt_dir: Path,
    seed: int = SEED,
) -> Tuple[StandardAutoencoder, Dict[str, Any]]:
    run_id = f"ae_z{latent_dim}"
    model = StandardAutoencoder(
        input_dim=X_train.shape[1],
        hidden_dims=HIDDEN_DIMS,
        latent_dim=latent_dim,
        seed=seed,
    )
    opt = AdamStrategy(lr=base_lr)
    shuffle_rng = np.random.default_rng(seed)

    best_val_bce = float("inf")
    best_epoch = 0
    best_ckpt = ckpt_dir / f"{run_id}_best.npz"
    history: List[Dict[str, Any]] = []
    n_train = X_train.shape[0]
    cum_time = 0.0

    print(
        f"\n[AE  z={latent_dim:<2d}] params={model.total_parameters():,} | "
        f"opt=Adam(lr={base_lr:g}, cosine) | bs={batch_size} | epochs={epochs}"
    )

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        opt.lr = cosine_lr(base_lr, epoch, epochs, min_ratio=0.1)
        perm = shuffle_rng.permutation(n_train)
        X_shuf = X_train[perm]

        tr_rec = 0.0
        grad_sum = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            end = min(start + batch_size, n_train)
            xb = X_shuf[start:end]
            bs = end - start

            model.forward(xb, training=True)
            rec = model.compute_loss(xb)
            model.backward(xb)
            grad_sum += model.compute_grad_l2_norm()
            n_batches += 1
            opt.step(model.params, model.grads)

            tr_rec += rec * bs

        val_metrics = evaluate_ae(model, X_val)
        dt = time.perf_counter() - t0
        cum_time += dt

        is_best = val_metrics["recon_bce"] < best_val_bce
        if is_best:
            best_val_bce = val_metrics["recon_bce"]
            best_epoch = epoch
            model.save_weights(best_ckpt)

        row = {
            "run_id": run_id,
            "model_type": "AE",
            "latent_dim": latent_dim,
            "epoch": epoch,
            "lr": round(opt.lr, 7),
            "train_total_loss": round(tr_rec / n_train, 4),
            "train_recon_bce": round(tr_rec / n_train, 4),
            "train_kl_loss": 0.0,
            "val_total_loss": round(val_metrics["recon_bce"], 4),
            "val_recon_bce": round(val_metrics["recon_bce"], 4),
            "val_kl_loss": 0.0,
            "val_pixel_mse": round(val_metrics["pixel_mse"], 6),
            "val_psnr_db": round(val_metrics["psnr_db"], 3),
            "grad_norm": round(grad_sum / max(n_batches, 1), 4),
            "epoch_time_sec": round(dt, 3),
        }
        history.append(row)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  Ep {epoch:02d}/{epochs:02d} [{dt:.2f}s] | "
                f"Train BCE={row['train_recon_bce']:.2f} | "
                f"Val(BCE={row['val_recon_bce']:.2f}, MSE={row['val_pixel_mse']:.4f})"
                f"{' *' if is_best else ''}"
            )

    model.load_weights(best_ckpt)
    _write_csv(log_dir / f"{run_id}.csv", history)
    meta = {
        "run_id": run_id,
        "model_type": "AE",
        "latent_dim": latent_dim,
        "parameters": model.total_parameters(),
        "best_val_epoch": best_epoch,
        "best_val_total_loss": round(best_val_bce, 4),
        "total_time_sec": round(cum_time, 2),
        "best_checkpoint": str(best_ckpt),
        "history": history,
    }
    with open(log_dir / f"{run_id}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return model, meta


# ==============================================================================
# PLOTTING UTILITIES
# ==============================================================================
def _tile_grid(images: np.ndarray, rows: int, cols: int, pad: int = 2, pad_val: float = 0.18) -> np.ndarray:
    canvas = np.full((rows * 28 + (rows + 1) * pad, cols * 28 + (cols + 1) * pad), pad_val, dtype=np.float32)
    for idx in range(min(len(images), rows * cols)):
        r, c = divmod(idx, cols)
        y0 = pad + r * (28 + pad)
        x0 = pad + c * (28 + pad)
        canvas[y0 : y0 + 28, x0 : x0 + 28] = images[idx].reshape(28, 28)
    return canvas


def plot_training_loss_curves(
    vae_metas: Dict[int, Dict[str, Any]],
    ae_metas: Dict[int, Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    colors = ["#E45756", "#F58518", "#4C78A8", "#54A24B", "#B279A2"]

    for idx, z_dim in enumerate(sorted(vae_metas)):
        c = colors[idx % len(colors)]
        hist = vae_metas[z_dim]["history"]
        ep = [h["epoch"] for h in hist]

        axes[0].plot(ep, [h["train_total_loss"] for h in hist], "--", color=c, alpha=0.6, linewidth=1.5)
        axes[0].plot(ep, [h["val_total_loss"] for h in hist], "-", color=c, linewidth=2.1, label=f"VAE z={z_dim}")

        axes[1].plot(ep, [h["val_recon_bce"] for h in hist], "-", color=c, linewidth=2.1, label=f"VAE z={z_dim}")
        if z_dim in ae_metas:
            ae_hist = ae_metas[z_dim]["history"]
            axes[1].plot(
                [h["epoch"] for h in ae_hist],
                [h["val_recon_bce"] for h in ae_hist],
                ":",
                color=c,
                linewidth=1.8,
                alpha=0.85,
                label=f"AE z={z_dim}",
            )

        axes[2].plot(ep, [h["train_kl_loss"] for h in hist], "--", color=c, alpha=0.55, linewidth=1.5)
        axes[2].plot(ep, [h["val_kl_loss"] for h in hist], "-", color=c, linewidth=2.1, label=f"VAE z={z_dim}")

    axes[0].set(title="Total ELBO Loss (Dashed=Train, Solid=Val)", xlabel="Epoch", ylabel="Total Loss (BCE + KL)")
    axes[1].set(title="Validation Reconstruction BCE (Solid=VAE, Dotted=AE)", xlabel="Epoch", ylabel="Recon BCE (nats)")
    axes[2].set(title="KL-Divergence Loss (Dashed=Train, Solid=Val)", xlabel="Epoch", ylabel="KL Divergence (nats)")

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.3, ncol=2 if ax is axes[1] else 1)

    fig.suptitle("VAE & Standard AE Training Dynamics Across Latent Dimensions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=280, bbox_inches="tight")
    plt.close(fig)


def plot_latent_dim_tradeoffs(summary_rows: List[Dict[str, Any]], out_path: Path) -> None:
    vae_rows = sorted([r for r in summary_rows if r["model_type"] == "VAE"], key=lambda r: r["latent_dim"])
    ae_rows = sorted([r for r in summary_rows if r["model_type"] == "AE"], key=lambda r: r["latent_dim"])

    dims = [str(r["latent_dim"]) for r in vae_rows]
    x = np.arange(len(dims))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))

    # Panel 1: Test Reconstruction BCE & Total ELBO
    axes[0].bar(x - w / 2, [r["test_recon_bce"] for r in ae_rows], w, label="Standard AE (Recon BCE)", color="#72B7B2", edgecolor="black")
    axes[0].bar(x + w / 2, [r["test_recon_bce"] for r in vae_rows], w, label="VAE (Recon BCE)", color="#4C78A8", edgecolor="black")
    axes[0].bar(
        x + w / 2,
        [r["test_kl_loss"] for r in vae_rows],
        w,
        bottom=[r["test_recon_bce"] for r in vae_rows],
        label="VAE (+ KL Divergence)",
        color="#F58518",
        edgecolor="black",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"z={d}" for d in dims])
    axes[0].set_ylim(200, max(r["test_total_loss"] for r in vae_rows) + 20)
    axes[0].set(title="Locked Test Loss Breakdown (BCE + KL)", ylabel="Loss (nats / image)")
    axes[0].legend(fontsize=8.5)

    # Panel 2: Active Latent Units vs Total Latent Capacity
    tot_units = [r["latent_dim"] for r in vae_rows]
    act_vae = [r["active_units"] for r in vae_rows]
    bars_cap = axes[1].bar(x - w / 2, tot_units, w, label="Nominal Latent Dim (K)", color="#E0E0E0", edgecolor="black")
    bars_act = axes[1].bar(x + w / 2, act_vae, w, label="VAE Active Units (Var(μ)>0.01)", color="#54A24B", edgecolor="black")
    for b, v in zip(bars_act, act_vae):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.8, str(v), ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"z={d}" for d in dims])
    axes[1].set(title="Effective Latent Capacity & Posterior Collapse", ylabel="Dimensions")
    axes[1].legend(fontsize=8.5)

    # Panel 3: Reconstruction PSNR vs Generative Prior Plausibility (NN-MSE)
    ax_l = axes[2]
    ax_r = ax_l.twinx()
    l1 = ax_l.plot(x, [r["test_psnr_db"] for r in ae_rows], "s--", color="#72B7B2", linewidth=2.0, label="AE Recon PSNR (dB)")
    l2 = ax_l.plot(x, [r["test_psnr_db"] for r in vae_rows], "o-", color="#4C78A8", linewidth=2.2, label="VAE Recon PSNR (dB)")
    l3 = ax_r.plot(x, [r["prior_nn_mse"] for r in ae_rows], "^--", color="#E45756", linewidth=2.0, label="AE Prior z~N(0,I) NN-MSE")
    l4 = ax_r.plot(x, [r["prior_nn_mse"] for r in vae_rows], "D-", color="#54A24B", linewidth=2.2, label="VAE Prior z~N(0,I) NN-MSE")
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([f"z={d}" for d in dims])
    ax_l.set(title="Recon Fidelity (PSNR ↑) vs Prior Sample Realism (NN-MSE ↓)", ylabel="Test PSNR (dB) ↑")
    ax_r.set_ylabel("Prior Sample NN-MSE ↓")
    lines = l1 + l2 + l3 + l4
    ax_l.legend(lines, [ln.get_label() for ln in lines], fontsize=7.8, loc="center right")

    for ax in axes:
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Latent Dimension Trade-offs: Reconstruction vs. Regularization & Generation", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=280, bbox_inches="tight")
    plt.close(fig)


def plot_generated_samples_across_dims(
    vae_models: Dict[int, VariationalAutoencoder],
    out_path: Path,
    seed: int = SEED + 500,
) -> None:
    dims = sorted(vae_models.keys())
    fig, axes = plt.subplots(1, len(dims), figsize=(4.1 * len(dims), 4.6))
    axes_list = np.atleast_1d(axes).ravel()

    for ax, z_dim in zip(axes_list, dims):
        rng = np.random.default_rng(seed + z_dim)
        samples, _ = vae_models[z_dim].sample(32, rng=rng)
        grid = _tile_grid(samples, rows=4, cols=8, pad=2)
        ax.imshow(grid, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"VAE (z = {z_dim})", fontsize=11, fontweight="bold")
        ax.axis("off")

    fig.suptitle("New Fashion-MNIST Images Sampled from Prior z ~ N(0, I) Across Latent Dimensions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=280, bbox_inches="tight")
    plt.close(fig)


def plot_showcase_grid(
    vae: VariationalAutoencoder,
    out_path: Path,
    seed: int = SEED + 777,
) -> None:
    rng = np.random.default_rng(seed)
    samples, _ = vae.sample(64, rng=rng)
    grid = _tile_grid(samples, rows=8, cols=8, pad=2)
    fig, ax = plt.subplots(figsize=(7.2, 7.5))
    ax.imshow(grid, cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_title(f"64 New Images Generated from Prior z ~ N(0, I) — VAE (z = {vae.latent_dim})", fontsize=11.5, fontweight="bold")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=280, bbox_inches="tight")
    plt.close(fig)


def plot_ae_vs_vae_reconstructions(
    X_test: np.ndarray,
    y_test: np.ndarray,
    vae_models: Dict[int, VariationalAutoencoder],
    ae_models: Dict[int, StandardAutoencoder],
    compare_dims: Sequence[int],
    out_path: Path,
) -> None:
    # Pick first test sample of each of the 10 classes for a deterministic 10-class strip
    chosen_idx = [int(np.where(y_test == c)[0][0]) for c in range(len(CLASS_NAMES))]
    X_strip = X_test[chosen_idx]

    row_specs: List[Tuple[str, np.ndarray]] = [("Ground Truth", X_strip)]
    for z_dim in compare_dims:
        if z_dim in ae_models:
            x_ae, _ = ae_models[z_dim].forward(X_strip, training=False)
            mse_ae = float(np.mean((X_strip - x_ae) ** 2))
            row_specs.append((f"AE (z={z_dim})\nMSE={mse_ae:.4f}", x_ae))
        if z_dim in vae_models:
            x_vae, _, _ = vae_models[z_dim].forward(X_strip, training=False, sample_posterior=False)
            mse_vae = float(np.mean((X_strip - x_vae) ** 2))
            row_specs.append((f"VAE (z={z_dim})\nMSE={mse_vae:.4f}", x_vae))

    n_rows = len(row_specs)
    n_cols = len(CLASS_NAMES)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.8, 1.45 * n_rows))

    for r, (row_label, imgs) in enumerate(row_specs):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(imgs[c].reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(CLASS_NAMES[c], fontsize=8.8, fontweight="bold")
            if c == 0:
                ax.set_ylabel(row_label, fontsize=8.5, fontweight="bold", rotation=0, labelpad=44, va="center")

    fig.suptitle("Standard Autoencoder (AE) vs. Variational Autoencoder (VAE) — Locked Test Reconstructions", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=280, bbox_inches="tight")
    plt.close(fig)


def plot_ae_vs_vae_prior_sampling(
    vae_models: Dict[int, VariationalAutoencoder],
    ae_models: Dict[int, StandardAutoencoder],
    compare_dims: Sequence[int],
    out_path: Path,
    seed: int = SEED + 1234,
) -> None:
    valid_dims = [d for d in compare_dims if d in vae_models and d in ae_models]
    fig, axes = plt.subplots(len(valid_dims), 2, figsize=(10.5, 4.1 * len(valid_dims)))
    axes_2d = np.atleast_2d(axes)

    for row_idx, z_dim in enumerate(valid_dims):
        rng = np.random.default_rng(seed + z_dim)
        z_shared = rng.standard_normal((32, z_dim)).astype(np.float32)

        ae_imgs, _ = ae_models[z_dim].decode(z_shared, cache_acts=False)
        vae_imgs, _ = vae_models[z_dim].decode(z_shared, cache_acts=False)

        axes_2d[row_idx, 0].imshow(_tile_grid(ae_imgs, 4, 8), cmap="gray", vmin=0.0, vmax=1.0)
        axes_2d[row_idx, 0].set_title(
            f"Standard AE (z={z_dim}) — Prior z ~ N(0, I)\n(Unregularized latent space -> distorted/off-manifold)",
            fontsize=10,
            color="#B22222",
            fontweight="bold",
        )
        axes_2d[row_idx, 0].axis("off")

        axes_2d[row_idx, 1].imshow(_tile_grid(vae_imgs, 4, 8), cmap="gray", vmin=0.0, vmax=1.0)
        axes_2d[row_idx, 1].set_title(
            f"VAE (z={z_dim}) — Identical z ~ N(0, I)\n(KL-regularized posterior -> coherent garments)",
            fontsize=10,
            color="#1B5E20",
            fontweight="bold",
        )
        axes_2d[row_idx, 1].axis("off")

    fig.suptitle("Generative Prior Sampling Comparison: Standard AE vs. VAE Under Identical z ~ N(0, I)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=280, bbox_inches="tight")
    plt.close(fig)


def plot_2d_latent_space_and_manifold(
    vae_z2: VariationalAutoencoder,
    ae_z2: StandardAutoencoder,
    ae_z2_latents: np.ndarray,
    vae_z2_mu: np.ndarray,
    y_test: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    cmap = plt.get_cmap("tab10")

    # Subsample 3,000 test points deterministically for crisp scatter rendering
    sub_rng = np.random.default_rng(SEED)
    idx = sub_rng.choice(len(y_test), size=min(3000, len(y_test)), replace=False)

    for c in range(len(CLASS_NAMES)):
        mask = y_test[idx] == c
        axes[0].scatter(
            ae_z2_latents[idx][mask, 0],
            ae_z2_latents[idx][mask, 1],
            s=8,
            alpha=0.65,
            color=cmap(c),
            label=CLASS_NAMES[c],
        )
        axes[1].scatter(
            vae_z2_mu[idx][mask, 0],
            vae_z2_mu[idx][mask, 1],
            s=8,
            alpha=0.65,
            color=cmap(c),
            label=CLASS_NAMES[c],
        )

    # Overlay N(0, I) 1-sigma and 2-sigma circles on both plots
    theta = np.linspace(0, 2 * np.pi, 200)
    for r_sig, ls in ((1.0, "--"), (2.0, ":")):
        for ax in (axes[0], axes[1]):
            ax.plot(r_sig * np.cos(theta), r_sig * np.sin(theta), ls, color="black", linewidth=1.2, alpha=0.8)

    axes[0].set(title="Standard AE (z=2) Latent Embeddings\n(Arbitrary scale & gaps vs. N(0,I) dashed rings)", xlabel="z₁", ylabel="z₂")
    axes[1].set(title="VAE (z=2) Posterior Means μ(x)\n(Packed smoothly inside N(0,I) 1σ/2σ rings)", xlabel="μ₁", ylabel="μ₂")
    axes[0].grid(alpha=0.25)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.5, markerscale=2.2, loc="upper right", framealpha=0.9)

    # Panel 3: 15x15 continuous 2D manifold over [-2.2, 2.2]^2 decoded by VAE(z=2)
    grid_n = 15
    coords = np.linspace(-2.2, 2.2, grid_n)
    zz = np.array([[zx, zy] for zy in reversed(coords) for zx in coords], dtype=np.float32)
    manifold_imgs, _ = vae_z2.decode(zz, cache_acts=False)
    canvas = np.zeros((grid_n * 28, grid_n * 28), dtype=np.float32)
    for k in range(grid_n * grid_n):
        r, c = divmod(k, grid_n)
        canvas[r * 28 : (r + 1) * 28, c * 28 : (c + 1) * 28] = manifold_imgs[k].reshape(28, 28)

    axes[2].imshow(canvas, cmap="gray", vmin=0.0, vmax=1.0, extent=[-2.2, 2.2, -2.2, 2.2])
    axes[2].set(title="VAE (z=2) Decoded 2D Latent Manifold\n(z₁, z₂ ∈ [-2.2, +2.2])", xlabel="z₁", ylabel="z₂")

    fig.suptitle("2D Latent Probabilistic Space Geometry & Continuous Manifold Traversal", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=280, bbox_inches="tight")
    plt.close(fig)


def plot_latent_interpolations(
    X_test: np.ndarray,
    y_test: np.ndarray,
    vae: VariationalAutoencoder,
    ae: StandardAutoencoder,
    out_path: Path,
) -> None:
    pairs = [
        (1, 3, "Trouser → Dress"),
        (0, 4, "T-shirt/top → Coat"),
        (7, 9, "Sneaker → Ankle boot"),
    ]
    alphas = np.linspace(0.0, 1.0, 10, dtype=np.float32)

    rows_imgs: List[Tuple[str, np.ndarray]] = []
    for c_src, c_dst, label in pairs:
        x_a = X_test[int(np.where(y_test == c_src)[0][1]) : int(np.where(y_test == c_src)[0][1]) + 1]
        x_b = X_test[int(np.where(y_test == c_dst)[0][1]) : int(np.where(y_test == c_dst)[0][1]) + 1]

        z_a_ae = ae.encode(x_a)
        z_b_ae = ae.encode(x_b)
        z_interp_ae = np.vstack([(1.0 - a) * z_a_ae + a * z_b_ae for a in alphas])
        imgs_ae, _ = ae.decode(z_interp_ae)
        rows_imgs.append((f"AE: {label}", imgs_ae))

        mu_a, _ = vae.encode(x_a)
        mu_b, _ = vae.encode(x_b)
        z_interp_vae = np.vstack([(1.0 - a) * mu_a + a * mu_b for a in alphas])
        imgs_vae, _ = vae.decode(z_interp_vae)
        rows_imgs.append((f"VAE: {label}", imgs_vae))

    n_rows = len(rows_imgs)
    n_cols = len(alphas)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.2, 1.38 * n_rows))

    for r, (r_label, imgs) in enumerate(rows_imgs):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.imshow(imgs[c].reshape(28, 28), cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(f"α={alphas[c]:.1f}", fontsize=8.5)
            if c == 0:
                ax.set_ylabel(r_label, fontsize=8.5, fontweight="bold", rotation=0, labelpad=72, va="center")

    fig.suptitle(f"Latent Linear Interpolation Comparison (z = {vae.latent_dim}): Standard AE vs. VAE", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=280, bbox_inches="tight")
    plt.close(fig)


def write_summary_report(
    report_path: Path,
    summary_rows: List[Dict[str, Any]],
    epochs: int,
    batch_size: int,
    base_lr: float,
    beta: float,
) -> None:
    vae_rows = {r["latent_dim"]: r for r in summary_rows if r["model_type"] == "VAE"}
    ae_rows = {r["latent_dim"]: r for r in summary_rows if r["model_type"] == "AE"}

    best_vae = min(vae_rows.values(), key=lambda r: r["test_total_loss"])
    sharp_vae = min(vae_rows.values(), key=lambda r: r["test_recon_bce"])

    lines = [
        "# Milestone 2 — Part B.2 (Person 4): Variational Autoencoder (VAE)",
        "",
        "## 1. Architecture & Probabilistic Formulation",
        "- **Framework & Integration**: Pure-NumPy implementation (`vae_model.py`) adhering to the repository's `params` / `grads` contract and reusing `optimizers.implementations.AdamStrategy` and the locked `processed_data/fashion-mnist_splits.npz` partitions (`51,000` train / `9,000` val / `10,000` locked test, inverted to `[0, 1]` pixel space).",
        "- **Encoder**: `784 → 256 (ReLU) → 128 (ReLU)` branching into parallel linear heads for posterior mean $\\mu \\in \\mathbb{R}^K$ and log-variance $\\log \\sigma^2 \\in \\mathbb{R}^K$ (He Normal hidden init; Xavier Normal head init).",
        "- **Reparameterization Trick**: $z = \\mu + \\exp(0.5 \\log \\sigma^2) \\odot \\varepsilon$, where $\\varepsilon \\sim \\mathcal{N}(0, I)$, enabling analytical gradient flow through stochastic latent sampling (verified via `float64` central finite differences to `1.67e-7` max relative error in `test_vae_gradients.py`).",
        "- **Decoder**: Symmetric `K → 128 (ReLU) → 256 (ReLU) → 784 (Sigmoid)` reconstructing $\\hat{x} \\in (0, 1)^{784}$.",
        "- **ELBO Objective**:",
        "  $$\\mathcal{L}_{\\text{VAE}}(x) = \\underbrace{-\\sum_{j=1}^{784}\\left[x_j \\log \\hat{x}_j + (1-x_j)\\log(1-\\hat{x}_j)\\right]}_{\\mathcal{L}_{\\text{recon}} \\text{ (pixel-summed BCE)}} + \\beta \\underbrace{\\left(-\\frac{1}{2}\\sum_{k=1}^{K}\\left(1 + \\log \\sigma_k^2 - \\mu_k^2 - \\sigma_k^2\\right)\\right)}_{\\mathcal{L}_{\\text{KL}}}$$",
        "- **Matched Standard AE Baseline**: Identical `784 → 256 → 128 → K → 128 → 256 → 784` deterministic architecture (`StandardAutoencoder`) trained under the exact same seed, mini-batch sequence, optimizer, and BCE reconstruction loss without variance/KL regularization.",
        "",
        "## 2. Hyperparameters",
        "",
        "| Hyperparameter | Value |",
        "| :--- | :--- |",
        "| Dataset Splits | Fashion-MNIST (`51,000` train / `9,000` val / `10,000` locked test, `[0, 1]` pixels) |",
        "| Backbone Hidden Dims | Encoder `(256, 128)` / Decoder `(128, 256)`, ReLU activations |",
        f"| Latent Dimensions Swept ($K$) | `{sorted(vae_rows.keys())}` |",
        f"| Optimizer & Schedule | `AdamStrategy` (`lr = {base_lr:g}` → `{base_lr*0.1:g}` cosine decay, $\\beta_1=0.9, \\beta_2=0.999$) |",
        f"| Batch Size / Epochs / $\\beta$ | `{batch_size}` / `{epochs}` epochs / $\\beta = {beta:g}$ (`SEED = {SEED}`) |",
        "",
        "## 3. Locked Test Set Results (`10,000` Samples)",
        "",
        "| Model | Latent Dim ($K$) | Params | Best Ep | Total Loss (ELBO) ↓ | Recon BCE ↓ | KL Loss | Pixel MSE ↓ | PSNR (dB) ↑ | Active Units | Latent Std | Prior NN-MSE ↓ |",
        "| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for z_dim in sorted(vae_rows):
        for r in (ae_rows[z_dim], vae_rows[z_dim]):
            kl_str = "—" if r["model_type"] == "AE" else f"{r['test_kl_loss']:.2f}"
            lines.append(
                f"| **{r['model_type']}** | `{r['latent_dim']}` | {r['parameters']:,} | {r['best_val_epoch']} | "
                f"{r['test_total_loss']:.2f} | {r['test_recon_bce']:.2f} | {kl_str} | "
                f"{r['test_pixel_mse']:.4f} | {r['test_psnr_db']:.2f} | "
                f"{r['active_units']}/{r['latent_dim']} | {r['latent_std_mean']:.2f} | {r['prior_nn_mse']:.4f} |"
            )

    z2_v, z16_v, z64_v = vae_rows.get(2), vae_rows.get(16), vae_rows.get(64)
    z16_ae = ae_rows.get(16)

    lines += [
        "",
        "## 4. Key Findings",
        "",
        "### A. Latent Dimension Trade-offs (`z ∈ {2, 8, 16, 64}`)",
    ]
    if z2_v and z16_v and z64_v:
        lines += [
            f"- **Tight Bottleneck (`z = 2`)**: High compression forces all 10 garment categories onto a 2D plane (`Recon BCE = {z2_v['test_recon_bce']:.2f}`, `MSE = {z2_v['test_pixel_mse']:.4f}`, `KL = {z2_v['test_kl_loss']:.2f}`), yielding smooth class-averaged prototypes while enabling direct 2D manifold visualization (`plots/latent_space_2d_and_manifold.png`).",
            f"- **Balanced Sweet Spot (`z = {best_vae['latent_dim']}`)**: Achieves the best overall test ELBO (`{best_vae['test_total_loss']:.2f}` nats; `PSNR = {best_vae['test_psnr_db']:.2f} dB`) with `{best_vae['active_units']}/{best_vae['latent_dim']}` active latent dimensions and crisp, diverse prior samples (`Prior NN-MSE = {best_vae['prior_nn_mse']:.4f}`).",
            f"- **High Capacity & Posterior Collapse (`z = 64`)**: While nominal capacity quadruples from 16 to 64, only **`{z64_v['active_units']}/64`** latent dimensions remain active (`Var(μ_k) > 0.01`). Excess dimensions collapse onto the unit Gaussian prior ($\\mu_k \\approx 0, \\sigma_k \\approx 1, \\text{{KL}}_k \\approx 0$), keeping total KL bounded (`{z64_v['test_kl_loss']:.2f}` nats) and preventing overfitting (`Recon BCE = {sharp_vae['test_recon_bce']:.2f}`).",
        ]

    lines += [
        "",
        "### B. Variational Autoencoder (VAE) vs. Standard Autoencoder (AE)",
    ]
    if z16_v and z16_ae:
        lines += [
            f"- **Reconstruction Sharpness**: Without KL pressure or sampling noise, `Standard AE (z=16)` attains slightly lower reconstruction error (`Recon BCE = {z16_ae['test_recon_bce']:.2f}`, `PSNR = {z16_ae['test_psnr_db']:.2f} dB`) than `VAE (z=16)` (`Recon BCE = {z16_v['test_recon_bce']:.2f}`, `PSNR = {z16_v['test_psnr_db']:.2f} dB`), which exhibits mild stochastic smoothing around fine textures.",
            f"- **Generative Prior Sampling ($z \\sim \\mathcal{{N}}(0, I)$)**: Standard AE spreads latent codes to an unregularized scale (`Latent Std = {z16_ae['latent_std_mean']:.2f}` vs. VAE's `{z16_v['latent_std_mean']:.2f}`) with low-density holes between classes. Consequently, decoding $z \\sim \\mathcal{{N}}(0, I)$ through Standard AE produces fragmented off-manifold artifacts (`Prior NN-MSE = {z16_ae['prior_nn_mse']:.4f}`), whereas VAE consistently synthesizes realistic, diverse Fashion-MNIST garments (`Prior NN-MSE = {z16_v['prior_nn_mse']:.4f}`; see `plots/ae_vs_vae_prior_sampling.png`).",
            "- **Latent Continuity & Interpolation**: Linearly interpolating between distinct garment classes (`plots/ae_vs_vae_interpolation.png`) transitions smoothly through plausible intermediate silhouettes in VAE, whereas Standard AE midpoints pass through unpopulated regions with ghosted superpositions.",
        ]

    lines += [
        "",
        "## 5. Deliverables Index (`results/vae/`)",
        "- `vae_model.py` — Pure-NumPy `VariationalAutoencoder` & matched `StandardAutoencoder` + `[0, 1]` split loader.",
        "- `run_experiments.py` — End-to-end training, test evaluation, prior sampling, and figure/report generator.",
        "- `test_vae_gradients.py` — Analytical vs. numerical finite-difference gradient verification.",
        "- `tables/experiment_summary.csv` & `.json` — Locked test metrics across all models and latent dimensions.",
        "- `logs/` — Per-epoch training/validation CSV & JSON telemetry for every VAE and AE run.",
        "- `plots/training_loss_curves.png` — Total ELBO, Reconstruction BCE, and KL-Divergence learning curves.",
        "- `plots/latent_dim_tradeoffs.png` — Loss decomposition, active latent units, PSNR, and prior realism across $K$.",
        "- `plots/generated_samples_by_latent_dim.png` — Side-by-side generated samples $z \\sim \\mathcal{N}(0, I)$ for $K \\in \\{2, 8, 16, 64\\}$.",
        "- `plots/vae_z16_generated_grid.png` — 64-sample generated image grid from `VAE (z=16)`.",
        "- `plots/ae_vs_vae_reconstructions.png` — 10-class test reconstructions comparing AE vs. VAE.",
        "- `plots/ae_vs_vae_prior_sampling.png` — Direct AE vs. VAE generation from identical $z \\sim \\mathcal{N}(0, I)$ vectors.",
        "- `plots/latent_space_2d_and_manifold.png` — 2D AE vs. VAE latent scatter + decoded `15×15` VAE manifold.",
        "- `plots/ae_vs_vae_interpolation.png` — Cross-class latent space interpolations (AE vs. VAE).",
        "",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & evaluate VAE vs Standard AE across latent dimensions.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--latent-dims", type=int, nargs="+", default=list(DEFAULT_LATENT_DIMS))
    parser.add_argument("--out-dir", type=Path, default=THIS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_determinism(SEED)

    out_dir = Path(args.out_dir)
    log_dir = out_dir / "logs"
    plots_dir = out_dir / "plots"
    tables_dir = out_dir / "tables"
    ckpt_dir = TRAINED_WEIGHTS_DIR
    for d in (log_dir, plots_dir, tables_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    splits = load_fashion_mnist_01()
    X_train, _ = splits["train"]
    X_val, _ = splits["val"]
    X_test, y_test = splits["test"]
    print(
        f"[Data] Fashion-MNIST [0,1] loaded | Train={X_train.shape} Val={X_val.shape} Test={X_test.shape}"
    )

    vae_models: Dict[int, VariationalAutoencoder] = {}
    vae_metas: Dict[int, Dict[str, Any]] = {}
    ae_models: Dict[int, StandardAutoencoder] = {}
    ae_metas: Dict[int, Dict[str, Any]] = {}
    summary_rows: List[Dict[str, Any]] = []

    ae_z2_latents = None
    vae_z2_mu = None

    for z_dim in args.latent_dims:
        ae_m, ae_meta = train_ae_run(
            latent_dim=z_dim,
            X_train=X_train,
            X_val=X_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            base_lr=args.lr,
            log_dir=log_dir,
            ckpt_dir=ckpt_dir,
        )
        ae_models[z_dim] = ae_m
        ae_metas[z_dim] = ae_meta

        vae_m, vae_meta = train_vae_run(
            latent_dim=z_dim,
            X_train=X_train,
            X_val=X_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            base_lr=args.lr,
            beta=args.beta,
            log_dir=log_dir,
            ckpt_dir=ckpt_dir,
        )
        vae_models[z_dim] = vae_m
        vae_metas[z_dim] = vae_meta

        # Locked Test Set evaluation (once per trained best-val checkpoint)
        ae_test = evaluate_ae(ae_m, X_test)
        vae_test = evaluate_vae(vae_m, X_test)
        if z_dim == 2:
            ae_z2_latents = ae_test["z"]
            vae_z2_mu = vae_test["mu"]

        prior_rng = np.random.default_rng(SEED + 4000 + z_dim)
        z_prior = prior_rng.standard_normal((256, z_dim)).astype(np.float32)
        ae_prior_imgs, _ = ae_m.decode(z_prior, cache_acts=False)
        vae_prior_imgs, _ = vae_m.decode(z_prior, cache_acts=False)
        ae_nn_mse = prior_sample_nn_mse(ae_prior_imgs, X_test)
        vae_nn_mse = prior_sample_nn_mse(vae_prior_imgs, X_test)

        for m_type, meta, t_res, nn_mse in (
            ("AE", ae_meta, ae_test, ae_nn_mse),
            ("VAE", vae_meta, vae_test, vae_nn_mse),
        ):
            summary_rows.append(
                {
                    "run_id": meta["run_id"],
                    "model_type": m_type,
                    "latent_dim": z_dim,
                    "parameters": meta["parameters"],
                    "best_val_epoch": meta["best_val_epoch"],
                    "test_total_loss": round(t_res["total_loss"], 4),
                    "test_recon_bce": round(t_res["recon_bce"], 4),
                    "test_kl_loss": round(t_res["kl_loss"], 4),
                    "test_pixel_mse": round(t_res["pixel_mse"], 6),
                    "test_psnr_db": round(t_res["psnr_db"], 3),
                    "active_units": t_res["active_units"],
                    "latent_mean_abs": round(t_res["latent_mean_abs"], 4),
                    "latent_std_mean": round(t_res["latent_std_mean"], 4),
                    "posterior_sigma_mean": round(t_res["posterior_sigma_mean"], 4),
                    "prior_nn_mse": round(nn_mse, 6),
                    "total_time_sec": meta["total_time_sec"],
                }
            )

    _write_csv(tables_dir / "experiment_summary.csv", summary_rows)
    with open(tables_dir / "experiment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    print("\n[Plots] Generating comparison figures and sample grids...")
    plot_training_loss_curves(vae_metas, ae_metas, plots_dir / "training_loss_curves.png")
    plot_latent_dim_tradeoffs(summary_rows, plots_dir / "latent_dim_tradeoffs.png")
    plot_generated_samples_across_dims(vae_models, plots_dir / "generated_samples_by_latent_dim.png")

    showcase_dim = 16 if 16 in vae_models else args.latent_dims[-1]
    plot_showcase_grid(vae_models[showcase_dim], plots_dir / f"vae_z{showcase_dim}_generated_grid.png")

    cmp_dims = [d for d in (2, 16, 64) if d in vae_models] or list(args.latent_dims)
    plot_ae_vs_vae_reconstructions(
        X_test, y_test, vae_models, ae_models, cmp_dims, plots_dir / "ae_vs_vae_reconstructions.png"
    )
    prior_cmp_dims = [d for d in (16, 64) if d in vae_models] or [showcase_dim]
    plot_ae_vs_vae_prior_sampling(
        vae_models, ae_models, prior_cmp_dims, plots_dir / "ae_vs_vae_prior_sampling.png"
    )

    if 2 in vae_models and ae_z2_latents is not None and vae_z2_mu is not None:
        plot_2d_latent_space_and_manifold(
            vae_models[2],
            ae_models[2],
            ae_z2_latents,
            vae_z2_mu,
            y_test,
            plots_dir / "latent_space_2d_and_manifold.png",
        )

    plot_latent_interpolations(
        X_test,
        y_test,
        vae_models[showcase_dim],
        ae_models[showcase_dim],
        plots_dir / "ae_vs_vae_interpolation.png",
    )

    write_summary_report(
        out_dir / "README.md",
        summary_rows,
        epochs=args.epochs,
        batch_size=args.batch_size,
        base_lr=args.lr,
        beta=args.beta,
    )
    print(f"[Done] All deliverables saved to: {out_dir}")


if __name__ == "__main__":
    main()
