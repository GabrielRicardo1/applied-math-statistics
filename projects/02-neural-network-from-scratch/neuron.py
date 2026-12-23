"""A single neuron with sigmoid activation, trained by gradient descent with NumPy only.

Mathematically it is a logistic regression:
    z = X @ w + b          (forward)
    p = sigmoid(z)
    loss = mean log loss + (regularization / 2) * ||w||^2
    dw = X.T @ (p - y) / n + regularization * w    (backward)
    db = mean of (p - y)
"""
import json
from pathlib import Path

import numpy as np


def sigmoid(z):
    # the clip avoids overflow in exp when z is very negative; outside [-500, 500] the result is already 0 or 1
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def log_loss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


class Neuron:
    def __init__(self, learning_rate=0.01, iterations=1000, regularization=0.0):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.regularization = regularization
        self.weights = None
        self.bias = None

    def loss(self, X, y):
        p = sigmoid(X @ self.weights + self.bias)
        return log_loss(y, p) + self.regularization / 2 * self.weights @ self.weights

    def gradients(self, X, y):
        n = X.shape[0]
        p = sigmoid(X @ self.weights + self.bias)
        error = p - y
        dw = X.T @ error / n + self.regularization * self.weights
        db = error.mean()
        return dw, db

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.weights = np.zeros(X.shape[1])
        self.bias = 0.0
        self.history = []
        for _ in range(self.iterations):
            self.history.append(self.loss(X, y))
            dw, db = self.gradients(X, y)
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
        self.history.append(self.loss(X, y))
        return self

    def predict_proba(self, X):
        return sigmoid(np.asarray(X, dtype=float) @ self.weights + self.bias)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def save(self, path, **extras):
        state = {'weights': self.weights.tolist(), 'bias': self.bias,
                 'learning_rate': self.learning_rate, 'iterations': self.iterations,
                 'regularization': self.regularization, **extras}
        Path(path).write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')

    @classmethod
    def load(cls, path):
        state = json.loads(Path(path).read_text(encoding='utf-8'))
        model = cls(state.pop('learning_rate'), state.pop('iterations'), state.pop('regularization'))
        model.weights = np.array(state.pop('weights'))
        model.bias = state.pop('bias')
        return model, state
