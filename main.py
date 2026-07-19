
"""
A small, general-purpose feed-forward neural network built from scratch
with NumPy (matrix math only — no autograd, no ML framework).

Supports:
  - Any number of layers / neurons per layer
  - Per-layer activation functions (sigmoid, tanh, relu, linear)
  - Batched training (any number of samples at once)
  - Xavier/Glorot weight initialization
  - Early stopping via a loss tolerance
  - Loss-curve plotting

Run this file directly to see it reproduce the original 2-1-1 example,
then solve XOR (something the original single-neuron version could not do).
"""

import numpy as np


# --------------------------------------------------------------------------
# 1. A single fully-connected layer
# --------------------------------------------------------------------------
class Layer:
    def __init__(self, n_inputs, n_neurons, activation="sigmoid", rng=None):
        rng = rng or np.random.default_rng()
        # Xavier/Glorot init keeps activations from saturating early on
        limit = np.sqrt(6 / (n_inputs + n_neurons))
        self.W = rng.uniform(-limit, limit, size=(n_inputs, n_neurons))
        self.b = np.zeros((1, n_neurons))
        self.activation = activation

    def _activate(self, z):
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-z))
        if self.activation == "tanh":
            return np.tanh(z)
        if self.activation == "relu":
            return np.maximum(0.0, z)
        if self.activation == "linear":
            return z
        raise ValueError(f"Unknown activation: {self.activation}")

    def _activate_grad(self, a):
        # derivative expressed in terms of the already-computed activation a
        if self.activation == "sigmoid":
            return a * (1.0 - a)
        if self.activation == "tanh":
            return 1.0 - a ** 2
        if self.activation == "relu":
            return (a > 0).astype(float)
        if self.activation == "linear":
            return np.ones_like(a)
        raise ValueError(f"Unknown activation: {self.activation}")

    def forward(self, x):
        self.x = x                       # cache for backward pass
        self.z = x @ self.W + self.b
        self.a = self._activate(self.z)
        return self.a

    def backward(self, dL_da, learning_rate):
        """dL_da: gradient of the loss w.r.t. this layer's output."""
        delta = dL_da * self._activate_grad(self.a)      # dL/dz
        n = self.x.shape[0]
        dW = self.x.T @ delta / n
        db = delta.mean(axis=0, keepdims=True)
        dL_dx = delta @ self.W.T                          # to pass to previous layer

        self.W -= learning_rate * dW
        self.b -= learning_rate * db
        return dL_dx


# --------------------------------------------------------------------------
# 2. The network itself
# --------------------------------------------------------------------------
class NeuralNetwork:
    def __init__(self, layer_sizes, activations=None, seed=None):
        """
        layer_sizes: e.g. [2, 1, 1]  -> 2 inputs, one hidden neuron, one output
        activations: activation per layer transition, e.g. ["sigmoid", "sigmoid"]
        """
        if activations is None:
            activations = ["sigmoid"] * (len(layer_sizes) - 1)
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError("Need one activation per layer transition")

        rng = np.random.default_rng(seed)
        self.layers = [
            Layer(layer_sizes[i], layer_sizes[i + 1], activations[i], rng)
            for i in range(len(layer_sizes) - 1)
        ]

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, prediction, target, learning_rate):
        dL_da = (prediction - target) / prediction.shape[0]  # dMSE/dprediction
        for layer in reversed(self.layers):
            dL_da = layer.backward(dL_da, learning_rate)

    @staticmethod
    def mse(prediction, target):
        return float(np.mean(0.5 * (prediction - target) ** 2))

    def train(self, X, y, epochs=10_000, learning_rate=0.1,
              tol=1e-8, log_every=1000, verbose=True):
        history = []
        for epoch in range(1, epochs + 1):
            prediction = self.forward(X)
            loss = self.mse(prediction, y)
            history.append(loss)
            self.backward(prediction, y, learning_rate)

            if verbose and (epoch == 1 or epoch % log_every == 0):
                print(f"Epoch {epoch:>8} | Loss: {loss:.8f}")

            if loss < tol:
                if verbose:
                    print(f"Converged at epoch {epoch} (loss {loss:.2e} < tol {tol:.0e})")
                break
        return history

    def predict(self, X):
        return self.forward(X)


# --------------------------------------------------------------------------
# 3. Demo: reproduce the original example, then go further
# --------------------------------------------------------------------------
if __name__ == "__main__":
    # --- Same shape as the original: 2 inputs -> 1 hidden neuron -> 1 output ---
    X = np.array([[0.05, 0.10]])
    y = np.array([[0.01]])

    net = NeuralNetwork(layer_sizes=[2, 1, 1], activations=["sigmoid", "sigmoid"], seed=42)

    print("=== Original-style example (2-1-1 network) ===")
    history = net.train(X, y, epochs=200_000, learning_rate=0.1, tol=1e-8, log_every=20_000)
    print(f"Final prediction: {net.predict(X).item():.6f} | Target: {y.item()}\n")

    # --- Something the original architecture genuinely could not do: XOR ---
    print("=== Next level: XOR with a 2-4-1 network ===")
    X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y_xor = np.array([[0], [1], [1], [0]], dtype=float)

    xor_net = NeuralNetwork(layer_sizes=[2, 4, 1], activations=["tanh", "sigmoid"], seed=1)
    xor_history = xor_net.train(X_xor, y_xor, epochs=20_000, learning_rate=0.5,
                                 tol=1e-6, log_every=2000)

    print("\nPredictions after training:")
    for row, target in zip(X_xor, y_xor):
        pred = xor_net.predict(row.reshape(1, -1)).item()
        print(f"  input={row} -> prediction={pred:.4f} | target={target.item()}")

    # --- Optional: plot the loss curves ---
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(history)
        axes[0].set_title("2-1-1 network loss")
        axes[0].set_xlabel("epoch")
        axes[0].set_ylabel("MSE loss")
        axes[0].set_yscale("log")

        axes[1].plot(xor_history, color="darkorange")
        axes[1].set_title("XOR (2-4-1) network loss")
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel("MSE loss")
        axes[1].set_yscale("log")

        fig.tight_layout()
        fig.savefig("loss_curves.png", dpi=150)
        print("\nSaved loss curves to loss_curves.png")
    except ImportError:
        print("\n(matplotlib not installed — skipping plot)")
