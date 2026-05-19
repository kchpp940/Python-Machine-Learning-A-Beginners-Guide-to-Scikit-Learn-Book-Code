import numpy as np
from typing import Optional, Tuple, List, Dict, Any, Callable
from dataclasses import dataclass, field


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
    return sigmoid(x) * (1 - sigmoid(x))


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


def relu_derivative(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)


def tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def tanh_derivative(x: np.ndarray) -> np.ndarray:
    return 1 - np.tanh(x) ** 2


def softmax(x: np.ndarray) -> np.ndarray:
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean((y_true - y_pred) ** 2)


def mse_derivative(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return 2 * (y_pred - y_true) / len(y_true)


def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def binary_cross_entropy_derivative(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -(y_true / y_pred - (1 - y_true) / (1 - y_pred)) / len(y_true)


@dataclass
class NeuralNetwork:
    layers: List[int]
    activation: str = "sigmoid"
    learning_rate: float = 0.1
    random_state: int = 42

    def __post_init__(self):
        np.random.seed(self.random_state)
        self.weights = []
        self.biases = []
        for i in range(len(self.layers) - 1):
            self.weights.append(np.random.randn(self.layers[i], self.layers[i + 1]) * 0.1)
            self.biases.append(np.zeros((1, self.layers[i + 1])))

        self._set_activation()

    def _set_activation(self):
        activations = {
            "sigmoid": (sigmoid, sigmoid_derivative),
            "relu": (relu, relu_derivative),
            "tanh": (tanh, tanh_derivative),
        }
        if self.activation not in activations:
            raise ValueError(f"Unknown activation: {self.activation}")
        self._activation, self._activation_deriv = activations[self.activation]

    def forward(self, X: np.ndarray) -> List[np.ndarray]:
        activations = [X]
        for i in range(len(self.weights)):
            z = activations[-1] @ self.weights[i] + self.biases[i]
            if i == len(self.weights) - 1:
                a = sigmoid(z) if self.layers[-1] == 1 else z
            else:
                a = self._activation(z)
            activations.append(a)
        return activations

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 1000, verbose: bool = False) -> List[float]:
        losses = []
        for epoch in range(epochs):
            activations = self.forward(X)
            y_pred = activations[-1]

            loss = mean_squared_error(y, y_pred)
            losses.append(loss)

            delta = mse_derivative(y, y_pred)
            for i in range(len(self.weights) - 1, -1, -1):
                if i < len(self.weights) - 1:
                    delta = delta @ self.weights[i + 1].T * self._activation_deriv(activations[i + 1])

                dW = activations[i].T @ delta
                dB = np.sum(delta, axis=0, keepdims=True)

                self.weights[i] -= self.learning_rate * dW
                self.biases[i] -= self.learning_rate * dB

            if verbose and epoch % 100 == 0:
                print(f"Epoch {epoch}, Loss: {loss:.4f}")

        return losses

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[-1]


def generate_dl_regression_data(
    n_samples: int = 1000,
    n_features: int = 3,
    noise: float = 2.0,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(random_state)
    X = np.random.rand(n_samples, n_features) * 10
    y = np.sum(X, axis=1) + np.random.randn(n_samples) * noise
    return X, y


def generate_dl_classification_data(
    n_samples: int = 100,
    n_features: int = 2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(random_state)
    X = np.random.rand(n_samples, n_features)
    y = np.array([1 if x[0] + x[1] > 1 else 0 for x in X])
    return X, y
