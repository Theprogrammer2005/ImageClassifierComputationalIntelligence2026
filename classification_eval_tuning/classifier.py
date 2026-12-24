"""
Tunable NumPy Multi-Layer Perceptron for Milestone 2 Part A (Classification).

Extends the repo's FixedBenchmarkMLP design with:
  - Selectable hidden activations: relu, leaky_relu, tanh, gelu (tanh approx)
  - Inverted dropout (per hidden layer, deterministic RNG, off at inference)
  - Optional label smoothing for Categorical Cross-Entropy loss
  - Matching `params` / `grads` dict interface so Phase 1 optimizers plug in directly
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np

from config import LAYER_DIMS, SEED

SUPPORTED_ACTIVATIONS: Tuple[str, ...] = ("relu", "leaky_relu", "tanh", "gelu")


class TunableMLP:
    """Pure-NumPy configurable MLP compatible with BaseOptimizer strategies."""

    def __init__(
        self,
        layer_dims: Tuple[int, ...] = LAYER_DIMS,
        activation: str = "relu",
        dropout_rate: float = 0.0,
        label_smoothing: float = 0.0,
        leaky_alpha: float = 0.01,
        seed: int = SEED,
        dtype: type = np.float32,
    ) -> None:
        if len(layer_dims) < 2:
            raise ValueError("layer_dims must specify at least input and output dimensions.")
        activation = activation.lower()
        if activation not in SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation '{activation}'. Choose from {SUPPORTED_ACTIVATIONS}."
            )
        if not (0.0 <= dropout_rate < 1.0):
            raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}.")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}.")
        if leaky_alpha <= 0.0:
            raise ValueError(f"leaky_alpha must be > 0, got {leaky_alpha}.")

        self.layer_dims = tuple(layer_dims)
        self.num_layers = len(self.layer_dims) - 1
        self.num_classes = self.layer_dims[-1]
        self.activation = activation
        self.dropout_rate = float(dropout_rate)
        self.label_smoothing = float(label_smoothing)
        self.leaky_alpha = float(leaky_alpha)
        self.seed = int(seed)
        self.dtype = np.dtype(dtype)

        self.dropout_rng = np.random.default_rng(self.seed + 1000)

        self.params: Dict[str, np.ndarray] = {}
        self.grads: Dict[str, np.ndarray] = {}
        self.cache: Dict[str, np.ndarray] = {}

        self._initialize_weights(self.seed)

    def _initialize_weights(self, seed: int) -> None:
        """He Normal for ReLU/LeakyReLU/GELU hidden layers; Xavier Normal for Tanh & output."""
        rng = np.random.default_rng(seed)
        self.params.clear()
        self.grads.clear()
        self.cache.clear()

        for layer_idx in range(1, self.num_layers + 1):
            n_in = self.layer_dims[layer_idx - 1]
            n_out = self.layer_dims[layer_idx]

            if layer_idx < self.num_layers and self.activation in ("relu", "leaky_relu", "gelu"):
                std = np.sqrt(2.0 / n_in)
            else:
                std = np.sqrt(1.0 / n_in)

            w_key = f"W{layer_idx}"
            b_key = f"b{layer_idx}"
            self.params[w_key] = rng.normal(0.0, std, size=(n_in, n_out)).astype(self.dtype)
            self.params[b_key] = np.zeros((1, n_out), dtype=self.dtype)
            self.grads[w_key] = np.zeros_like(self.params[w_key])
            self.grads[b_key] = np.zeros_like(self.params[b_key])

    def reset_dropout_rng(self, seed: int | None = None) -> None:
        """Resets the dropout RNG for deterministic training or finite-difference checks."""
        rng_seed = (self.seed + 1000) if seed is None else int(seed)
        self.dropout_rng = np.random.default_rng(rng_seed)

    def _activate(self, Z: np.ndarray) -> np.ndarray:
        zero = self.dtype.type(0.0)
        if self.activation == "relu":
            return np.maximum(zero, Z)
        if self.activation == "leaky_relu":
            alpha = self.dtype.type(self.leaky_alpha)
            return np.where(Z > zero, Z, alpha * Z).astype(self.dtype, copy=False)
        if self.activation == "tanh":
            return np.tanh(Z).astype(self.dtype, copy=False)
        # gelu (tanh approximation)
        c = self.dtype.type(np.sqrt(2.0 / np.pi))
        k = self.dtype.type(0.044715)
        half = self.dtype.type(0.5)
        one = self.dtype.type(1.0)
        u = c * (Z + k * (Z * Z * Z))
        t = np.tanh(u)
        return (half * Z * (one + t)).astype(self.dtype, copy=False)

    def _activation_backward(self, dA: np.ndarray, Z: np.ndarray) -> np.ndarray:
        zero = self.dtype.type(0.0)
        one = self.dtype.type(1.0)
        if self.activation == "relu":
            dZ = np.array(dA, dtype=self.dtype, copy=True)
            dZ[Z <= zero] = zero
            return dZ
        if self.activation == "leaky_relu":
            alpha = self.dtype.type(self.leaky_alpha)
            grad = np.where(Z > zero, one, alpha).astype(self.dtype, copy=False)
            return (dA * grad).astype(self.dtype, copy=False)
        if self.activation == "tanh":
            t = np.tanh(Z)
            return (dA * (one - t * t)).astype(self.dtype, copy=False)
        # gelu backward (tanh approximation)
        c = self.dtype.type(np.sqrt(2.0 / np.pi))
        k = self.dtype.type(0.044715)
        half = self.dtype.type(0.5)
        three = self.dtype.type(3.0)
        Z2 = Z * Z
        u = c * (Z + k * Z2 * Z)
        t = np.tanh(u)
        dt_du = one - t * t
        du_dz = c * (one + three * k * Z2)
        dgelu = half * (one + t) + half * Z * dt_du * du_dz
        return (dA * dgelu).astype(self.dtype, copy=False)

    @staticmethod
    def _softmax(Z: np.ndarray) -> np.ndarray:
        shifted = Z - np.max(Z, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    @staticmethod
    def smooth_targets(y_one_hot: np.ndarray, label_smoothing: float) -> np.ndarray:
        """Converts one-hot labels to label-smoothed targets."""
        if label_smoothing <= 0.0:
            return y_one_hot
        num_classes = y_one_hot.shape[1]
        eps = y_one_hot.dtype.type(label_smoothing)
        one = y_one_hot.dtype.type(1.0)
        return (one - eps) * y_one_hot + (eps / y_one_hot.dtype.type(num_classes))

    def forward(self, X: np.ndarray, training: bool = True) -> np.ndarray:
        """Computes class probabilities of shape (N, num_classes)."""
        A = np.asarray(X, dtype=self.dtype)
        if training:
            self.cache["A0"] = A

        use_dropout = training and self.dropout_rate > 0.0
        keep_prob = self.dtype.type(1.0 - self.dropout_rate)

        for layer_idx in range(1, self.num_layers):
            Z = A @ self.params[f"W{layer_idx}"] + self.params[f"b{layer_idx}"]
            A = self._activate(Z)

            if training:
                self.cache[f"Z{layer_idx}"] = Z
                if use_dropout:
                    mask = (self.dropout_rng.random(A.shape) < float(keep_prob)).astype(
                        self.dtype
                    ) / keep_prob
                    A = A * mask
                    self.cache[f"D{layer_idx}"] = mask
                elif f"D{layer_idx}" in self.cache:
                    del self.cache[f"D{layer_idx}"]
                self.cache[f"A{layer_idx}"] = A

        L = self.num_layers
        ZL = A @ self.params[f"W{L}"] + self.params[f"b{L}"]
        AL = self._softmax(ZL)
        if training:
            self.cache[f"Z{L}"] = ZL
            self.cache[f"A{L}"] = AL
        return AL

    @staticmethod
    def compute_loss(
        probs: np.ndarray,
        y_one_hot: np.ndarray,
        label_smoothing: float = 0.0,
    ) -> float:
        """Sample-averaged (optionally label-smoothed) Categorical Cross-Entropy loss."""
        eps = 1e-12
        probs_clipped = np.clip(probs, eps, 1.0 - eps)
        targets = TunableMLP.smooth_targets(y_one_hot, label_smoothing)
        num_samples = targets.shape[0]
        return float(-np.sum(targets * np.log(probs_clipped)) / num_samples)

    def backward(self, y_one_hot: np.ndarray) -> None:
        """Computes analytical gradients into `self.grads`."""
        y_oh = np.asarray(y_one_hot, dtype=self.dtype)
        y_target = self.smooth_targets(y_oh, self.label_smoothing)
        num_samples = y_target.shape[0]
        L = self.num_layers

        dZ = ((self.cache[f"A{L}"] - y_target) / self.dtype.type(num_samples)).astype(
            self.dtype, copy=False
        )

        for layer_idx in reversed(range(1, L + 1)):
            A_prev = self.cache[f"A{layer_idx - 1}"]
            self.grads[f"W{layer_idx}"] = (A_prev.T @ dZ).astype(self.dtype, copy=False)
            self.grads[f"b{layer_idx}"] = np.sum(dZ, axis=0, keepdims=True).astype(
                self.dtype, copy=False
            )

            if layer_idx > 1:
                dA_prev = dZ @ self.params[f"W{layer_idx}"].T
                mask_key = f"D{layer_idx - 1}"
                if mask_key in self.cache:
                    dA_prev = dA_prev * self.cache[mask_key]
                dZ = self._activation_backward(dA_prev, self.cache[f"Z{layer_idx - 1}"])

    def compute_grad_l2_norm(self) -> float:
        sq_sum = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in self.grads.values())
        return float(np.sqrt(sq_sum))

    def compute_weight_l2_norm(self) -> float:
        sq_sum = sum(float(np.sum(p.astype(np.float64) ** 2)) for p in self.params.values())
        return float(np.sqrt(sq_sum))

    def total_parameters(self) -> int:
        return sum(int(param.size) for param in self.params.values())

    def save_weights(self, filepath: Union[str, Path]) -> Path:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        np.savez(filepath, **{k: v.copy() for k, v in self.params.items()})
        return filepath

    def load_weights(self, filepath: Union[str, Path]) -> None:
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Weight checkpoint not found at {filepath}")

        with np.load(filepath) as loaded:
            for key in self.params:
                if key not in loaded:
                    raise KeyError(f"Checkpoint {filepath} is missing parameter '{key}'")
                if loaded[key].shape != self.params[key].shape:
                    raise ValueError(
                        f"Shape mismatch for '{key}': expected {self.params[key].shape}, "
                        f"got {loaded[key].shape}"
                    )
                self.params[key] = np.array(loaded[key], dtype=self.dtype, copy=True)
                self.grads[key].fill(0.0)
        self.cache.clear()
