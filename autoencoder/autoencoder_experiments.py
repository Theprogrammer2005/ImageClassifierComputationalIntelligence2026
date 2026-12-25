import os
import sys
from pathlib import Path
import numpy as np

# Allow importing config.py / data_pipeline.py from the project root if needed
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from autoencoder.autoencoder_model import Autoencoder, add_noise
from autoencoder.autoencoder_trainer import evaluate_mse, fit_autoencoder, load_weights
from autoencoder.autoencoder_visualization import (
    plot_latent_pca,
    plot_loss_curves,
    plot_reconstructions,
)


def load_data(splits_path=PROJECT_ROOT / "processed_data" / "fashion-mnist_splits.npz"):
    splits_path = Path(splits_path)
    if not splits_path.exists():
        alt = PROJECT_ROOT / "processed_data" / "fashion_mnist_splits.npz"
        if alt.exists():
            splits_path = alt
        else:
            raise FileNotFoundError(
                f"Dataset splits not found at {splits_path}. Run data_pipeline.py first."
            )

    with np.load(splits_path) as data:
        x_train = data["X_train"].astype(np.float64)
        x_val = data["X_val"].astype(np.float64)
        x_test = data["X_test"].astype(np.float64)
        y_test = data["y_test_idx"] if "y_test_idx" in data else None
        mean = data["mean"] if "mean" in data else None
        std = data["std"] if "std" in data else None

    # Convert standardized splits back to [0, 1] to match VAE pipeline and sigmoid output
    if mean is not None and std is not None:
        mean_arr = np.asarray(mean, dtype=np.float64)
        std_arr = np.asarray(std, dtype=np.float64)
        x_train = np.clip(x_train * std_arr + mean_arr, 0.0, 1.0)
        x_val = np.clip(x_val * std_arr + mean_arr, 0.0, 1.0)
        x_test = np.clip(x_test * std_arr + mean_arr, 0.0, 1.0)
        # Already in [0, 1], so downstream visualization should not denormalize again
        mean, std = None, None
    else:
        x_train = np.clip(x_train, 0.0, 1.0)
        x_val = np.clip(x_val, 0.0, 1.0)
        x_test = np.clip(x_test, 0.0, 1.0)

    print(
        f"[load_data] [0,1] check -> train: ({x_train.min():.4f}, {x_train.max():.4f}), "
        f"val: ({x_val.min():.4f}, {x_val.max():.4f}), "
        f"test: ({x_test.min():.4f}, {x_test.max():.4f})"
    )

    return x_train, x_val, x_test, y_test, mean, std


def main():
    seed = 42
    epochs = 20
    batch_size = 128
    lr = 0.01

    latent_dims = [16, 32, 64]
    results_dir = Path(__file__).resolve().parent / "results"
    ckpt_dir = Path(__file__).resolve().parent / "checkpoints"
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    x_train, x_val, x_test, y_test, mean, std = load_data()

    histories = {}
    models = {}
    summary_rows = []

    # 1. Latent dimensionality sweep (16, 32, 64)
    for z_dim in latent_dims:
        label = f"z={z_dim}"
        print(f"\n=== Training Autoencoder ({label}, hidden=128) ===")
        model = Autoencoder(
            input_dim=x_train.shape[1],
            hidden_dim=128,
            latent_dim=z_dim,
            lr=lr,
            seed=seed,
        )
        ckpt_path = ckpt_dir / f"ae_h128_z{z_dim}_best.npz"
        hist = fit_autoencoder(
            model=model,
            x_train=x_train,
            x_val=x_val,
            epochs=epochs,
            batch_size=batch_size,
            checkpoint_path=ckpt_path,
            seed=seed,
        )
        if ckpt_path.exists():
            load_weights(model, ckpt_path)

        test_mse = evaluate_mse(model, x_test)
        histories[label] = hist
        models[label] = model
        summary_rows.append((label, 128, z_dim, hist["train_loss"][-1], hist["val_loss"][-1], test_mse))

    # 2. Hidden-layer capacity comparison (256 vs 128 at z=32)
    print("\n=== Training Autoencoder (z=32, hidden=256) ===")
    model_h256 = Autoencoder(
        input_dim=x_train.shape[1],
        hidden_dim=256,
        latent_dim=32,
        lr=lr,
        seed=seed,
    )
    ckpt_h256 = ckpt_dir / "ae_h256_z32_best.npz"
    hist_h256 = fit_autoencoder(
        model=model_h256,
        x_train=x_train,
        x_val=x_val,
        epochs=epochs,
        batch_size=batch_size,
        checkpoint_path=ckpt_h256,
        seed=seed,
    )
    if ckpt_h256.exists():
        load_weights(model_h256, ckpt_h256)
    test_mse_h256 = evaluate_mse(model_h256, x_test)
    summary_rows.append(("z=32_h256", 256, 32, hist_h256["train_loss"][-1], hist_h256["val_loss"][-1], test_mse_h256))

    # 3. Optional Denoising AE (Gaussian noise)
    print("\n=== Training Denoising Autoencoder (z=32, hidden=128) ===")
    x_train_noisy = np.clip(add_noise(x_train, noise_factor=0.3, seed=seed), 0.0, 1.0)
    x_val_noisy = np.clip(add_noise(x_val, noise_factor=0.3, seed=seed + 1), 0.0, 1.0)
    model_denoise = Autoencoder(
        input_dim=x_train.shape[1],
        hidden_dim=128,
        latent_dim=32,
        lr=lr,
        seed=seed,
    )
    fit_autoencoder(
        model=model_denoise,
        x_train=x_train_noisy,
        x_val=x_val_noisy,
        y_train_target=x_train,
        y_val_target=x_val,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
    )

    # Print comparison table
    print("\nSummary Table:")
    print(f"{'Run':<12} {'Hidden':>6} {'Latent':>6} {'TrainMSE':>10} {'ValMSE':>10} {'TestMSE':>10}")
    print("-" * 60)
    for row in summary_rows:
        run_name, h_dim, z_dim, tr_l, va_l, te_l = row
        print(f"{run_name:<12} {h_dim:>6} {z_dim:>6} {tr_l:>10.4f} {va_l:>10.4f} {te_l:>10.4f}")

    # Plots
    plot_loss_curves(histories, results_dir / "loss_curves.png")
    plot_reconstructions(
        models_dict=models,
        x_samples=x_test,
        save_path=results_dir / "reconstructions.png",
        mean=mean,
        std=std,
        n_samples=6,
    )
    if y_test is not None:
        plot_latent_pca(
            model=models["z=32"],
            x_samples=x_test[:2000],
            labels=y_test[:2000],
            save_path=results_dir / "latent_pca_z32.png",
        )


if __name__ == "__main__":
    main()