import os
import numpy as np


def save_weights(model, path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    np.savez(
        path,
        W1=model.W1,
        b1=model.b1,
        W2=model.W2,
        b2=model.b2,
        W3=model.W3,
        b3=model.b3,
        W4=model.W4,
        b4=model.b4,
    )


def load_weights(model, path):
    data = np.load(path)
    model.W1 = data["W1"]
    model.b1 = data["b1"]
    model.W2 = data["W2"]
    model.b2 = data["b2"]
    model.W3 = data["W3"]
    model.b3 = data["b3"]
    model.W4 = data["W4"]
    model.b4 = data["b4"]


def evaluate_mse(model, x, target=None, batch_size=256):
    if target is None:
        target = x
    n = x.shape[0]
    total_loss = 0.0
    batches = 0

    for i in range(0, n, batch_size):
        xb = x[i : i + batch_size]
        yb = target[i : i + batch_size]
        recon = model.reconstruct(xb)
        total_loss += float(np.mean((recon - yb) ** 2))
        batches += 1

    return total_loss / max(batches, 1)


def fit_autoencoder(
    model,
    x_train,
    x_val,
    y_train_target=None,
    y_val_target=None,
    epochs=20,
    batch_size=128,
    checkpoint_path=None,
    seed=42,
):
    if y_train_target is None:
        y_train_target = x_train
    if y_val_target is None:
        y_val_target = x_val

    rng = np.random.default_rng(seed)
    n = x_train.shape[0]

    history = {
        "train_loss": [],
        "val_loss": [],
    }
    best_val_loss = float("inf")

    for epoch in range(epochs):
        perm = rng.permutation(n)
        x_shuf = x_train[perm]
        y_shuf = y_train_target[perm]

        train_loss_sum = 0.0
        batches = 0

        for i in range(0, n, batch_size):
            xb = x_shuf[i : i + batch_size]
            yb = y_shuf[i : i + batch_size]

            out, cache = model.forward(xb)
            loss = float(np.mean((out - yb) ** 2))
            model.backward(yb, cache)

            train_loss_sum += loss
            batches += 1

        train_loss = train_loss_sum / max(batches, 1)
        val_loss = evaluate_mse(model, x_val, y_val_target)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if checkpoint_path is not None and val_loss < best_val_loss:
            best_val_loss = val_loss
            save_weights(model, checkpoint_path)

        print(
            f"Epoch {epoch + 1:02d}/{epochs:02d} | "
            f"train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f}"
        )

    return history
