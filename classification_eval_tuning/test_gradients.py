"""
Finite-difference gradient verification for TunableMLP and parity check
against Phase 1's FixedBenchmarkMLP.

Run:
    python classification_eval_tuning/test_gradients.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from classification_eval_tuning.classifier import TunableMLP
from model import FixedBenchmarkMLP


def check_gradients_for_config(
    name: str,
    activation: str,
    dropout_rate: float = 0.0,
    label_smoothing: float = 0.0,
    delta: float = 1e-5,
    tol: float = 1e-5,
) -> float:
    rng = np.random.default_rng(123)
    layer_dims = (12, 8, 6, 4)
    batch_size = 5
    X = rng.normal(0.0, 1.0, size=(batch_size, layer_dims[0])).astype(np.float64)
    y_idx = rng.integers(0, layer_dims[-1], size=batch_size)
    y_oh = np.eye(layer_dims[-1], dtype=np.float64)[y_idx]

    model = TunableMLP(
        layer_dims=layer_dims,
        activation=activation,
        dropout_rate=dropout_rate,
        label_smoothing=label_smoothing,
        seed=7,
        dtype=np.float64,
    )
    # Perturb zero-initialized biases slightly in the test only so ReLU / LeakyReLU
    # pre-activations do not sit exactly on the non-differentiable kink at Z == 0.
    bias_rng = np.random.default_rng(456)
    for key in model.params:
        if key.startswith("b"):
            model.params[key] = bias_rng.normal(0.0, 0.1, size=model.params[key].shape)

    # Analytical backward pass
    model.reset_dropout_rng(999)
    probs = model.forward(X, training=True)
    model.backward(y_oh)
    analytical = {k: v.copy() for k, v in model.grads.items()}

    max_rel_err = 0.0
    for key in model.params:
        param = model.params[key]
        grad_a = analytical[key]
        it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = param[idx]

            param[idx] = orig + delta
            model.reset_dropout_rng(999)
            p_plus = model.forward(X, training=True)
            loss_plus = model.compute_loss(p_plus, y_oh, label_smoothing=label_smoothing)

            param[idx] = orig - delta
            model.reset_dropout_rng(999)
            p_minus = model.forward(X, training=True)
            loss_minus = model.compute_loss(p_minus, y_oh, label_smoothing=label_smoothing)

            param[idx] = orig
            grad_n = (loss_plus - loss_minus) / (2.0 * delta)
            denom = max(1e-8, abs(grad_a[idx]) + abs(grad_n))
            rel_err = abs(grad_a[idx] - grad_n) / denom
            if rel_err > max_rel_err:
                max_rel_err = rel_err
            it.iternext()

    status = "PASS" if max_rel_err < tol else "FAIL"
    print(f"  [{status}] {name:<32} max_rel_err = {max_rel_err:.3e} (tol={tol:.1e})")
    if max_rel_err >= tol:
        raise AssertionError(f"Gradient check failed for {name}: {max_rel_err:.3e} >= {tol:.1e}")
    return max_rel_err


def check_parity_with_fixed_mlp() -> None:
    layer_dims = (784, 256, 128, 10)
    seed = 42
    rng = np.random.default_rng(99)
    X = rng.normal(0.0, 1.0, size=(16, layer_dims[0])).astype(np.float32)
    y_oh = np.eye(layer_dims[-1], dtype=np.float32)[rng.integers(0, layer_dims[-1], size=16)]

    ref = FixedBenchmarkMLP(layer_dims=layer_dims, seed=seed)
    tun = TunableMLP(
        layer_dims=layer_dims,
        activation="relu",
        dropout_rate=0.0,
        label_smoothing=0.0,
        seed=seed,
        dtype=np.float32,
    )

    for key in ref.params:
        assert np.array_equal(ref.params[key], tun.params[key]), f"Weight mismatch on {key}"

    p_ref = ref.forward(X, training=True)
    p_tun = tun.forward(X, training=True)
    assert np.array_equal(p_ref, p_tun), "Forward probability mismatch vs FixedBenchmarkMLP"

    l_ref = ref.compute_loss(p_ref, y_oh)
    l_tun = tun.compute_loss(p_tun, y_oh, label_smoothing=0.0)
    assert l_ref == l_tun, f"Loss mismatch: {l_ref} vs {l_tun}"

    ref.backward(y_oh)
    tun.backward(y_oh)
    for key in ref.grads:
        assert np.array_equal(ref.grads[key], tun.grads[key]), f"Gradient mismatch on {key}"

    print("  [PASS] Bit-for-bit parity with FixedBenchmarkMLP (weights, forward, loss, grads)")


def main() -> None:
    print("Running finite-difference gradient verification (float64)...")
    configs = [
        ("relu", "relu", 0.0, 0.0),
        ("leaky_relu", "leaky_relu", 0.0, 0.0),
        ("tanh", "tanh", 0.0, 0.0),
        ("gelu", "gelu", 0.0, 0.0),
        ("gelu + label_smoothing=0.1", "gelu", 0.0, 0.1),
        ("relu + dropout=0.3", "relu", 0.3, 0.0),
    ]
    for name, act, drop, ls in configs:
        check_gradients_for_config(name, act, dropout_rate=drop, label_smoothing=ls)

    print("Running parity check vs Phase 1 FixedBenchmarkMLP (float32)...")
    check_parity_with_fixed_mlp()
    print("All verification checks PASSED.")


if __name__ == "__main__":
    main()
