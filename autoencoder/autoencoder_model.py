import numpy as np


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_deriv(y):
    # y = sigmoid(x)
    return y * (1.0 - y)


def relu(x):
    return np.maximum(0.0, x)


def relu_deriv(x):
    return (x > 0.0).astype(np.float64)


def add_noise(x, noise_factor=0.3, seed=42):
    rng = np.random.default_rng(seed)
    noisy = x + noise_factor * rng.normal(size=x.shape)
    return np.clip(noisy, 0.0, 1.0)


class Autoencoder:
    def __init__(self, input_dim=784, hidden_dim=128, latent_dim=32, lr=0.01, seed=42):
        rng = np.random.default_rng(seed)
        self.lr = lr

        # Encoder weights & biases
        self.W1 = rng.normal(0, 0.1, (input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))

        self.W2 = rng.normal(0, 0.1, (hidden_dim, latent_dim))
        self.b2 = np.zeros((1, latent_dim))

        # Decoder weights & biases
        self.W3 = rng.normal(0, 0.1, (latent_dim, hidden_dim))
        self.b3 = np.zeros((1, hidden_dim))

        self.W4 = rng.normal(0, 0.1, (hidden_dim, input_dim))
        self.b4 = np.zeros((1, input_dim))

    def encode(self, x):
        z1 = x @ self.W1 + self.b1
        a1 = relu(z1)
        z2 = a1 @ self.W2 + self.b2
        return z2, z1, a1

    def decode(self, z):
        z3 = z @ self.W3 + self.b3
        a3 = relu(z3)
        z4 = a3 @ self.W4 + self.b4
        out = sigmoid(z4)
        return out, z3, a3

    def forward(self, x):
        z, z1, a1 = self.encode(x)
        out, z3, a3 = self.decode(z)
        cache = (x, z1, a1, z, z3, a3, out)
        return out, cache

    def backward(self, target, cache):
        x, z1, a1, z, z3, a3, out = cache
        n = x.shape[0]

        # Output layer (MSE + sigmoid)
        d_out = (out - target) * sigmoid_deriv(out)
        dW4 = (a3.T @ d_out) / n
        db4 = np.mean(d_out, axis=0, keepdims=True)

        # Decoder hidden layer
        da3 = d_out @ self.W4.T
        dz3 = da3 * relu_deriv(z3)
        dW3 = (z.T @ dz3) / n
        db3 = np.mean(dz3, axis=0, keepdims=True)

        # Latent layer
        dz = dz3 @ self.W3.T
        dW2 = (a1.T @ dz) / n
        db2 = np.mean(dz, axis=0, keepdims=True)

        # Encoder hidden layer
        da1 = dz @ self.W2.T
        dz1 = da1 * relu_deriv(z1)
        dW1 = (x.T @ dz1) / n
        db1 = np.mean(dz1, axis=0, keepdims=True)

        # Gradient descent update
        self.W4 -= self.lr * dW4
        self.b4 -= self.lr * db4
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, x_train, y_target=None, epochs=20, batch_size=128):
        if y_target is None:
            y_target = x_train

        losses = []
        n = x_train.shape[0]

        for epoch in range(epochs):
            perm = np.random.permutation(n)
            x_shuf = x_train[perm]
            y_shuf = y_target[perm]

            epoch_loss = 0.0
            batches = 0

            for i in range(0, n, batch_size):
                xb = x_shuf[i : i + batch_size]
                yb = y_shuf[i : i + batch_size]

                out, cache = self.forward(xb)
                loss = np.mean((out - yb) ** 2)
                self.backward(yb, cache)

                epoch_loss += loss
                batches += 1

            avg_loss = epoch_loss / batches
            losses.append(avg_loss)
            print(f"Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")

        return losses

    def reconstruct(self, x):
        out, _ = self.forward(x)
        return out