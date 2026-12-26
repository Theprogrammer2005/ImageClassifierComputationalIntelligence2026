import os
import numpy as np
import matplotlib.pyplot as plt


def denormalize_images(x, mean=None, std=None):
    imgs = np.asarray(x, dtype=np.float64)
    if mean is not None and std is not None:
        imgs = imgs * std + mean
    return np.clip(imgs, 0.0, 1.0)


def plot_loss_curves(histories, save_path):
    folder = os.path.dirname(save_path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    plt.figure(figsize=(8, 5))
    for label, hist in histories.items():
        epochs = range(1, len(hist["train_loss"]) + 1)
        plt.plot(epochs, hist["train_loss"], label=f"{label} train")
        plt.plot(epochs, hist["val_loss"], linestyle="--", label=f"{label} val")

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Autoencoder Training vs Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_reconstructions(models_dict, x_samples, save_path, mean=None, std=None, n_samples=6):
    folder = os.path.dirname(save_path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    # Samples and reconstructions are already in [0, 1]; avoid redundant denormalization
    orig = np.clip(np.asarray(x_samples[:n_samples], dtype=np.float64), 0.0, 1.0).reshape(
        n_samples, 28, 28
    )
    rows = 1 + len(models_dict)

    fig, axes = plt.subplots(rows, n_samples, figsize=(n_samples * 1.8, rows * 1.9))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    # Row 0: Original
    for col in range(n_samples):
        axes[0, col].imshow(orig[col], cmap="gray")
        axes[0, col].set_title("Orig" if col == 0 else "")
        axes[0, col].axis("off")

    # Subsequent rows: Reconstructions per model
    for row_idx, (name, model) in enumerate(models_dict.items(), start=1):
        recon = model.reconstruct(x_samples[:n_samples])
        recon_imgs = np.clip(np.asarray(recon, dtype=np.float64), 0.0, 1.0).reshape(
            n_samples, 28, 28
        )
        for col in range(n_samples):
            axes[row_idx, col].imshow(recon_imgs[col], cmap="gray")
            if col == 0:
                axes[row_idx, col].set_ylabel(name, rotation=0, labelpad=45, va="center")
            axes[row_idx, col].set_xticks([])
            axes[row_idx, col].set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_latent_pca(model, x_samples, labels, save_path, title="Latent Space (PCA)"):
    folder = os.path.dirname(save_path)
    if folder:
        os.makedirs(folder, exist_ok=True)

    z, _, _ = model.encode(x_samples)
    z_centered = z - np.mean(z, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(z_centered, full_matrices=False)
    proj = z_centered @ vt[:2].T

    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(proj[:, 0], proj[:, 1], c=labels, cmap="tab10", s=12, alpha=0.75)
    plt.colorbar(scatter, label="Class")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()