"""
Finite-difference gradient verification for VariationalAutoencoder and StandardAutoencoder.

Run:
    python results/vae/test_vae_gradients.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from vae_model import StandardAutoencoder, VariationalAutoencoder


def verify_vae_gradients(delta: float = 1e-5, tol: float = 1e-5) -> None:
    rng = np.random.default_rng(101)
    X = rng.uniform(0.05, 0.95, size=(6, 14)).astype(np.float64)

    vae = VariationalAutoencoder(
        input_dim=14,
        hidden_dims=(10, 7),
        latent_dim=4,
        beta=1.0,
        seed=17,
        dtype=np.float64,
    )
    for k in vae.params:
        if k.startswith("b_"):
            vae.params[k] = rng.normal(0.0, 0.1, size=vae.params[k].shape)

    vae.reset_rng(777)
    vae.forward(X, training=True)
    vae.backward(X)
    analytical = {k: v.copy() for k, v in vae.grads.items()}

    max_rel_err = 0.0
    worst_key = ""
    for key, param in vae.params.items():
        grad_a = analytical[key]
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]

            param[idx] = orig + delta
            vae.reset_rng(777)
            vae.forward(X, training=True)
            loss_p, _, _ = vae.compute_losses(X)

            param[idx] = orig - delta
            vae.reset_rng(777)
            vae.forward(X, training=True)
            loss_m, _, _ = vae.compute_losses(X)

            param[idx] = orig
            grad_n = (loss_p - loss_m) / (2.0 * delta)
            rel_err = abs(grad_a[idx] - grad_n) / max(1e-8, abs(grad_a[idx]) + abs(grad_n))
            if rel_err > max_rel_err:
                max_rel_err = rel_err
                worst_key = key
            it.iternext()

    print(f"  [PASS] VAE gradients (Recon + KL + Reparam): max_rel_err={max_rel_err:.3e} ({worst_key})")
    assert max_rel_err < tol, f"VAE gradient check failed: {max_rel_err:.3e}"


def verify_ae_gradients(delta: float = 1e-5, tol: float = 1e-5) -> None:
    rng = np.random.default_rng(202)
    X = rng.uniform(0.05, 0.95, size=(6, 14)).astype(np.float64)

    ae = StandardAutoencoder(
        input_dim=14,
        hidden_dims=(10, 7),
        latent_dim=4,
        seed=17,
        dtype=np.float64,
    )
    for k in ae.params:
        if k.startswith("b_"):
            ae.params[k] = rng.normal(0.0, 0.1, size=ae.params[k].shape)

    ae.forward(X, training=True)
    ae.backward(X)
    analytical = {k: v.copy() for k, v in ae.grads.items()}

    max_rel_err = 0.0
    for key, param in ae.params.items():
        grad_a = analytical[key]
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]

            param[idx] = orig + delta
            ae.forward(X, training=True)
            loss_p = ae.compute_loss(X)

            param[idx] = orig - delta
            ae.forward(X, training=True)
            loss_m = ae.compute_loss(X)

            param[idx] = orig
            grad_n = (loss_p - loss_m) / (2.0 * delta)
            rel_err = abs(grad_a[idx] - grad_n) / max(1e-8, abs(grad_a[idx]) + abs(grad_n))
            max_rel_err = max(max_rel_err, rel_err)
            it.iternext()

    print(f"  [PASS] Standard AE gradients (Recon BCE):    max_rel_err={max_rel_err:.3e}")
    assert max_rel_err < tol, f"AE gradient check failed: {max_rel_err:.3e}"


if __name__ == "__main__":
    print("Running finite-difference gradient verification (float64)...")
    verify_vae_gradients()
    verify_ae_gradients()
    vae_test = VariationalAutoencoder(latent_dim=16)
    samples, z = vae_test.sample(8)
    assert samples.shape == (8, 784) and z.shape == (8, 16)
    assert 0.0 <= float(samples.min()) and float(samples.max()) <= 1.0
    print("  [PASS] Prior sampling z ~ N(0, I) shape & [0, 1] pixel bounds verified.")
