"""
Milestone 2 — Part B.2 (Person 4): Variational Autoencoder (VAE) & Matched Standard AE.

Pure-NumPy implementations following the repository's `params` / `grads` dictionary
contract so `optimizers.implementations.AdamStrategy` plugs in directly without
duplicating shared optimizer or dataset pipeline utilities.
"""

from __future__ import annotations

import os

# Prevent OpenBLAS 24-thread contention on medium mini-batch GEMMs
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import SEED, SPLITS_PATH
from data_pipeline import prepare_and_save_dataset

LOGVAR_CLIP: float = 10.0


def load_fashion_mnist_01(
    splits_path: Union[str, Path] = SPLITS_PATH,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Loads the repository's locked Fashion-MNIST splits (51k train / 9k val / 10k test)
    and inverts the train-fitted z-score standardization back to [0, 1] pixel space
    for Bernoulli / BCE and pixel-MSE generative modeling.
    """
    splits_path = Path(splits_path)
    if not splits_path.exists():
        prepare_and_save_dataset()

    with np.load(splits_path) as data:
        mean = np.asarray(data["mean"], dtype=np.float32)
        std = np.asarray(data["std"], dtype=np.float32)

        def _to_01(x_key: str) -> np.ndarray:
            x = np.asarray(data[x_key], dtype=np.float32)
            return np.clip(x * std + mean, 0.0, 1.0).astype(np.float32, copy=False)

        return {
            "train": (_to_01("X_train"), np.array(data["y_train_idx"], dtype=np.int64, copy=True)),
            "val": (_to_01("X_val"), np.array(data["y_val_idx"], dtype=np.int64, copy=True)),
            "test": (_to_01("X_test"), np.array(data["y_test_idx"], dtype=np.int64, copy=True)),
        }


def _stable_sigmoid(s: np.ndarray) -> np.ndarray:
    """Overflow-safe vectorized logistic sigmoid."""
    lim = s.dtype.type(80.0)
    one = s.dtype.type(1.0)
    return one / (one + np.exp(-np.clip(s, -lim, lim)))


def bce_loss_from_logits(logits: np.ndarray, targets: np.ndarray) -> float:
    """
    Sample-averaged, pixel-summed Binary Cross-Entropy from decoder pre-sigmoid logits:
      sum_j [ max(s_j, 0) - s_j * x_j + log(1 + exp(-|s_j|)) ]
    """
    per_pixel = np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))
    return float(np.sum(per_pixel) / targets.shape[0])


def kl_divergence_loss(mu: np.ndarray, logvar: np.ndarray) -> float:
    """
    Sample-averaged, latent-summed analytical KL divergence D_KL(N(mu, sigma^2) || N(0, I)):
      -0.5 * sum_k (1 + log(sigma_k^2) - mu_k^2 - sigma_k^2)
    """
    kl = -0.5 * np.sum(1.0 + logvar - mu * mu - np.exp(logvar), axis=1)
    return float(np.mean(kl))


class VariationalAutoencoder:
    """
    Fully-connected Variational Autoencoder:
      Encoder: x -> h_1 -> ... -> h_L -> (mu, logvar)
      Reparameterization: z = mu + exp(0.5 * logvar) * eps,  eps ~ N(0, I)
      Decoder: z -> d_1 -> ... -> d_L -> sigmoid(logits) = x_hat
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: Tuple[int, ...] = (256, 128),
        latent_dim: int = 16,
        beta: float = 1.0,
        seed: int = SEED,
        dtype: type = np.float32,
    ) -> None:
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.decoder_dims = tuple(reversed(self.hidden_dims))
        self.latent_dim = int(latent_dim)
        self.beta = float(beta)
        self.seed = int(seed)
        self.dtype = np.dtype(dtype)

        self.rng = np.random.default_rng(self.seed + 2026)
        self.params: Dict[str, np.ndarray] = {}
        self.grads: Dict[str, np.ndarray] = {}
        self.cache: Dict[str, np.ndarray] = {}

        self._initialize_weights(self.seed)

    def _initialize_weights(self, seed: int) -> None:
        """He Normal for ReLU hidden layers; Xavier Normal for latent & output heads."""
        rng = np.random.default_rng(seed)
        self.params.clear()
        self.grads.clear()
        self.cache.clear()

        def _add_layer(prefix: str, n_in: int, n_out: int, he: bool) -> None:
            std = np.sqrt((2.0 if he else 1.0) / n_in)
            self.params[f"W_{prefix}"] = rng.normal(0.0, std, size=(n_in, n_out)).astype(self.dtype)
            self.params[f"b_{prefix}"] = np.zeros((1, n_out), dtype=self.dtype)
            self.grads[f"W_{prefix}"] = np.zeros_like(self.params[f"W_{prefix}"])
            self.grads[f"b_{prefix}"] = np.zeros_like(self.params[f"b_{prefix}"])

        # Encoder hidden layers
        enc_dims = (self.input_dim, *self.hidden_dims)
        for i in range(len(self.hidden_dims)):
            _add_layer(f"enc{i + 1}", enc_dims[i], enc_dims[i + 1], he=True)

        # Latent probabilistic heads: mu and log(sigma^2)
        last_enc = enc_dims[-1]
        _add_layer("mu", last_enc, self.latent_dim, he=False)
        _add_layer("logvar", last_enc, self.latent_dim, he=False)

        # Decoder hidden layers + sigmoid output head
        dec_dims = (self.latent_dim, *self.decoder_dims)
        for i in range(len(self.decoder_dims)):
            _add_layer(f"dec{i + 1}", dec_dims[i], dec_dims[i + 1], he=True)
        _add_layer("out", dec_dims[-1], self.input_dim, he=False)

    def reset_rng(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng((self.seed + 2026) if seed is None else int(seed))

    def encode(self, X: np.ndarray, cache_acts: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Maps input X to latent distribution parameters (mu, logvar)."""
        A = np.asarray(X, dtype=self.dtype)
        if cache_acts:
            self.cache["enc_A0"] = A
        zero = self.dtype.type(0.0)

        for i in range(1, len(self.hidden_dims) + 1):
            Z = A @ self.params[f"W_enc{i}"] + self.params[f"b_enc{i}"]
            A = np.maximum(zero, Z)
            if cache_acts:
                self.cache[f"enc_Z{i}"] = Z
                self.cache[f"enc_A{i}"] = A

        mu = A @ self.params["W_mu"] + self.params["b_mu"]
        raw_logvar = A @ self.params["W_logvar"] + self.params["b_logvar"]
        clip_lim = self.dtype.type(LOGVAR_CLIP)
        logvar = np.clip(raw_logvar, -clip_lim, clip_lim)

        if cache_acts:
            self.cache["raw_logvar"] = raw_logvar
            self.cache["mu"] = mu
            self.cache["logvar"] = logvar
        return mu, logvar

    def reparameterize(
        self,
        mu: np.ndarray,
        logvar: np.ndarray,
        sample: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """z = mu + exp(0.5 * logvar) * eps, with eps ~ N(0, I)."""
        half = self.dtype.type(0.5)
        std = np.exp(half * logvar)
        if not sample:
            eps = np.zeros_like(mu)
            return mu.copy(), std, eps
        gen = self.rng if rng is None else rng
        eps = gen.standard_normal(mu.shape).astype(self.dtype, copy=False)
        z = mu + std * eps
        return z, std, eps

    def decode(
        self, z: np.ndarray, cache_acts: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Maps latent code z to reconstructed probabilities x_hat in (0, 1) and logits."""
        A = np.asarray(z, dtype=self.dtype)
        if cache_acts:
            self.cache["dec_A0"] = A
        zero = self.dtype.type(0.0)

        for i in range(1, len(self.decoder_dims) + 1):
            Z = A @ self.params[f"W_dec{i}"] + self.params[f"b_dec{i}"]
            A = np.maximum(zero, Z)
            if cache_acts:
                self.cache[f"dec_Z{i}"] = Z
                self.cache[f"dec_A{i}"] = A

        logits = A @ self.params["W_out"] + self.params["b_out"]
        x_hat = _stable_sigmoid(logits)
        if cache_acts:
            self.cache["logits"] = logits
            self.cache["x_hat"] = x_hat
        return x_hat, logits

    def forward(
        self,
        X: np.ndarray,
        training: bool = True,
        sample_posterior: Optional[bool] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Full VAE pass returning (x_hat, mu, logvar)."""
        if sample_posterior is None:
            sample_posterior = training
        mu, logvar = self.encode(X, cache_acts=training)
        z, std, eps = self.reparameterize(mu, logvar, sample=sample_posterior, rng=rng)
        if training:
            self.cache["std"] = std
            self.cache["eps"] = eps
        x_hat, _ = self.decode(z, cache_acts=training)
        return x_hat, mu, logvar

    def compute_losses(
        self,
        X: np.ndarray,
        logits: Optional[np.ndarray] = None,
        mu: Optional[np.ndarray] = None,
        logvar: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float]:
        """Returns (total_loss, recon_bce_loss, kl_loss) averaged per sample."""
        logits_arr = self.cache["logits"] if logits is None else logits
        mu_arr = self.cache["mu"] if mu is None else mu
        logvar_arr = self.cache["logvar"] if logvar is None else logvar

        recon = bce_loss_from_logits(logits_arr, X)
        kl = kl_divergence_loss(mu_arr, logvar_arr)
        total = recon + self.beta * kl
        return float(total), float(recon), float(kl)

    def backward(self, X: np.ndarray) -> None:
        """Analytical backpropagation of Recon BCE + beta * KL through reparameterization."""
        X_arr = np.asarray(X, dtype=self.dtype)
        n = self.dtype.type(X_arr.shape[0])
        half = self.dtype.type(0.5)
        one = self.dtype.type(1.0)
        zero = self.dtype.type(0.0)
        beta = self.dtype.type(self.beta)

        # 1. Output layer: d(BCE)/d(logits) = (x_hat - X) / N
        dZ = ((self.cache["x_hat"] - X_arr) / n).astype(self.dtype, copy=False)
        n_dec = len(self.decoder_dims)
        dec_last_A = self.cache[f"dec_A{n_dec}"] if n_dec > 0 else self.cache["dec_A0"]
        self.grads["W_out"] = (dec_last_A.T @ dZ).astype(self.dtype, copy=False)
        self.grads["b_out"] = np.sum(dZ, axis=0, keepdims=True).astype(self.dtype, copy=False)

        dA = dZ @ self.params["W_out"].T

        # 2. Decoder hidden layers (reverse order) -> yields dz = dL_recon / dz
        for i in reversed(range(1, n_dec + 1)):
            dZ_dec = np.where(self.cache[f"dec_Z{i}"] > zero, dA, zero).astype(
                self.dtype, copy=False
            )
            A_prev = self.cache[f"dec_A{i - 1}"]
            self.grads[f"W_dec{i}"] = (A_prev.T @ dZ_dec).astype(self.dtype, copy=False)
            self.grads[f"b_dec{i}"] = np.sum(dZ_dec, axis=0, keepdims=True).astype(
                self.dtype, copy=False
            )
            dA = dZ_dec @ self.params[f"W_dec{i}"].T

        dz = dA  # shape (N, latent_dim)

        # 3. Reparameterization + KL divergence gradients w.r.t. mu and logvar
        mu = self.cache["mu"]
        logvar = self.cache["logvar"]
        raw_logvar = self.cache["raw_logvar"]
        std = self.cache["std"]
        eps = self.cache["eps"]

        dmu = dz + (beta / n) * mu
        dlogvar_unclipped = dz * eps * (half * std) + (beta * half / n) * (np.exp(logvar) - one)
        clip_lim = self.dtype.type(LOGVAR_CLIP)
        clip_mask = ((raw_logvar > -clip_lim) & (raw_logvar < clip_lim)).astype(self.dtype)
        dlogvar = dlogvar_unclipped * clip_mask

        # 4. Latent heads -> last encoder hidden activation
        n_enc = len(self.hidden_dims)
        enc_last_A = self.cache[f"enc_A{n_enc}"] if n_enc > 0 else self.cache["enc_A0"]
        self.grads["W_mu"] = (enc_last_A.T @ dmu).astype(self.dtype, copy=False)
        self.grads["b_mu"] = np.sum(dmu, axis=0, keepdims=True).astype(self.dtype, copy=False)
        self.grads["W_logvar"] = (enc_last_A.T @ dlogvar).astype(self.dtype, copy=False)
        self.grads["b_logvar"] = np.sum(dlogvar, axis=0, keepdims=True).astype(
            self.dtype, copy=False
        )

        dA_enc = dmu @ self.params["W_mu"].T + dlogvar @ self.params["W_logvar"].T

        # 5. Encoder hidden layers (reverse order)
        for i in reversed(range(1, n_enc + 1)):
            dZ_enc = np.where(self.cache[f"enc_Z{i}"] > zero, dA_enc, zero).astype(
                self.dtype, copy=False
            )
            A_prev = self.cache[f"enc_A{i - 1}"]
            self.grads[f"W_enc{i}"] = (A_prev.T @ dZ_enc).astype(self.dtype, copy=False)
            self.grads[f"b_enc{i}"] = np.sum(dZ_enc, axis=0, keepdims=True).astype(
                self.dtype, copy=False
            )
            if i > 1:
                dA_enc = dZ_enc @ self.params[f"W_enc{i}"].T

    def sample(
        self,
        num_samples: int,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Samples z ~ N(0, I) and decodes new images x_gen in (0, 1)."""
        gen = self.rng if rng is None else rng
        z = gen.standard_normal((num_samples, self.latent_dim)).astype(self.dtype)
        x_gen, _ = self.decode(z, cache_acts=False)
        return x_gen, z

    def compute_grad_l2_norm(self) -> float:
        sq_sum = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in self.grads.values())
        return float(np.sqrt(sq_sum))

    def total_parameters(self) -> int:
        return sum(int(p.size) for p in self.params.values())

    def save_weights(self, filepath: Union[str, Path]) -> Path:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        np.savez(filepath, **{k: v.copy() for k, v in self.params.items()})
        return filepath

    def load_weights(self, filepath: Union[str, Path]) -> None:
        filepath = Path(filepath)
        with np.load(filepath) as loaded:
            for key in self.params:
                self.params[key] = np.array(loaded[key], dtype=self.dtype, copy=True)
                self.grads[key].fill(0.0)
        self.cache.clear()


class StandardAutoencoder:
    """
    Matched deterministic Standard Autoencoder (AE) baseline with identical
    encoder/decoder hidden backbone, initialization, and BCE reconstruction objective,
    differing strictly by removing the probabilistic latent variance head and KL prior.
    """

    def __init__(
        self,
        input_dim: int = 784,
        hidden_dims: Tuple[int, ...] = (256, 128),
        latent_dim: int = 16,
        seed: int = SEED,
        dtype: type = np.float32,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(d) for d in hidden_dims)
        self.decoder_dims = tuple(reversed(self.hidden_dims))
        self.latent_dim = int(latent_dim)
        self.seed = int(seed)
        self.dtype = np.dtype(dtype)

        self.rng = np.random.default_rng(self.seed + 3030)
        self.params: Dict[str, np.ndarray] = {}
        self.grads: Dict[str, np.ndarray] = {}
        self.cache: Dict[str, np.ndarray] = {}

        self._initialize_weights(self.seed)

    def _initialize_weights(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.params.clear()
        self.grads.clear()
        self.cache.clear()

        def _add_layer(prefix: str, n_in: int, n_out: int, he: bool) -> None:
            std = np.sqrt((2.0 if he else 1.0) / n_in)
            self.params[f"W_{prefix}"] = rng.normal(0.0, std, size=(n_in, n_out)).astype(self.dtype)
            self.params[f"b_{prefix}"] = np.zeros((1, n_out), dtype=self.dtype)
            self.grads[f"W_{prefix}"] = np.zeros_like(self.params[f"W_{prefix}"])
            self.grads[f"b_{prefix}"] = np.zeros_like(self.params[f"b_{prefix}"])

        enc_dims = (self.input_dim, *self.hidden_dims)
        for i in range(len(self.hidden_dims)):
            _add_layer(f"enc{i + 1}", enc_dims[i], enc_dims[i + 1], he=True)
        _add_layer("z", enc_dims[-1], self.latent_dim, he=False)

        dec_dims = (self.latent_dim, *self.decoder_dims)
        for i in range(len(self.decoder_dims)):
            _add_layer(f"dec{i + 1}", dec_dims[i], dec_dims[i + 1], he=True)
        _add_layer("out", dec_dims[-1], self.input_dim, he=False)

    def encode(self, X: np.ndarray, cache_acts: bool = False) -> np.ndarray:
        A = np.asarray(X, dtype=self.dtype)
        if cache_acts:
            self.cache["enc_A0"] = A
        zero = self.dtype.type(0.0)
        for i in range(1, len(self.hidden_dims) + 1):
            Z = A @ self.params[f"W_enc{i}"] + self.params[f"b_enc{i}"]
            A = np.maximum(zero, Z)
            if cache_acts:
                self.cache[f"enc_Z{i}"] = Z
                self.cache[f"enc_A{i}"] = A
        z = A @ self.params["W_z"] + self.params["b_z"]
        if cache_acts:
            self.cache["z"] = z
        return z

    def decode(self, z: np.ndarray, cache_acts: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        A = np.asarray(z, dtype=self.dtype)
        if cache_acts:
            self.cache["dec_A0"] = A
        zero = self.dtype.type(0.0)
        for i in range(1, len(self.decoder_dims) + 1):
            Z = A @ self.params[f"W_dec{i}"] + self.params[f"b_dec{i}"]
            A = np.maximum(zero, Z)
            if cache_acts:
                self.cache[f"dec_Z{i}"] = Z
                self.cache[f"dec_A{i}"] = A
        logits = A @ self.params["W_out"] + self.params["b_out"]
        x_hat = _stable_sigmoid(logits)
        if cache_acts:
            self.cache["logits"] = logits
            self.cache["x_hat"] = x_hat
        return x_hat, logits

    def forward(self, X: np.ndarray, training: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        z = self.encode(X, cache_acts=training)
        x_hat, _ = self.decode(z, cache_acts=training)
        return x_hat, z

    def compute_loss(self, X: np.ndarray, logits: Optional[np.ndarray] = None) -> float:
        logits_arr = self.cache["logits"] if logits is None else logits
        return bce_loss_from_logits(logits_arr, X)

    def backward(self, X: np.ndarray) -> None:
        X_arr = np.asarray(X, dtype=self.dtype)
        n = self.dtype.type(X_arr.shape[0])
        zero = self.dtype.type(0.0)

        dZ = ((self.cache["x_hat"] - X_arr) / n).astype(self.dtype, copy=False)
        n_dec = len(self.decoder_dims)
        dec_last_A = self.cache[f"dec_A{n_dec}"] if n_dec > 0 else self.cache["dec_A0"]
        self.grads["W_out"] = (dec_last_A.T @ dZ).astype(self.dtype, copy=False)
        self.grads["b_out"] = np.sum(dZ, axis=0, keepdims=True).astype(self.dtype, copy=False)
        dA = dZ @ self.params["W_out"].T

        for i in reversed(range(1, n_dec + 1)):
            dZ_dec = np.where(self.cache[f"dec_Z{i}"] > zero, dA, zero).astype(
                self.dtype, copy=False
            )
            A_prev = self.cache[f"dec_A{i - 1}"]
            self.grads[f"W_dec{i}"] = (A_prev.T @ dZ_dec).astype(self.dtype, copy=False)
            self.grads[f"b_dec{i}"] = np.sum(dZ_dec, axis=0, keepdims=True).astype(
                self.dtype, copy=False
            )
            dA = dZ_dec @ self.params[f"W_dec{i}"].T

        dz = dA
        n_enc = len(self.hidden_dims)
        enc_last_A = self.cache[f"enc_A{n_enc}"] if n_enc > 0 else self.cache["enc_A0"]
        self.grads["W_z"] = (enc_last_A.T @ dz).astype(self.dtype, copy=False)
        self.grads["b_z"] = np.sum(dz, axis=0, keepdims=True).astype(self.dtype, copy=False)
        dA_enc = dz @ self.params["W_z"].T

        for i in reversed(range(1, n_enc + 1)):
            dZ_enc = np.where(self.cache[f"enc_Z{i}"] > zero, dA_enc, zero).astype(
                self.dtype, copy=False
            )
            A_prev = self.cache[f"enc_A{i - 1}"]
            self.grads[f"W_enc{i}"] = (A_prev.T @ dZ_enc).astype(self.dtype, copy=False)
            self.grads[f"b_enc{i}"] = np.sum(dZ_enc, axis=0, keepdims=True).astype(
                self.dtype, copy=False
            )
            if i > 1:
                dA_enc = dZ_enc @ self.params[f"W_enc{i}"].T

    def sample(
        self,
        num_samples: int,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Decodes z ~ N(0, I) to test prior sampling on an unregularized latent space."""
        gen = self.rng if rng is None else rng
        z = gen.standard_normal((num_samples, self.latent_dim)).astype(self.dtype)
        x_gen, _ = self.decode(z, cache_acts=False)
        return x_gen, z

    def compute_grad_l2_norm(self) -> float:
        sq_sum = sum(float(np.sum(g.astype(np.float64) ** 2)) for g in self.grads.values())
        return float(np.sqrt(sq_sum))

    def total_parameters(self) -> int:
        return sum(int(p.size) for p in self.params.values())

    def save_weights(self, filepath: Union[str, Path]) -> Path:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        np.savez(filepath, **{k: v.copy() for k, v in self.params.items()})
        return filepath

    def load_weights(self, filepath: Union[str, Path]) -> None:
        filepath = Path(filepath)
        with np.load(filepath) as loaded:
            for key in self.params:
                self.params[key] = np.array(loaded[key], dtype=self.dtype, copy=True)
                self.grads[key].fill(0.0)
        self.cache.clear()
