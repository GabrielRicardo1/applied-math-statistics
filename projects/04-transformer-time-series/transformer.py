"""Transformer for time series with the building blocks written by hand:
positional encoding, attention, multi-head attention and the encoder layer.
Plus the sliding windows, training with early stopping and multi-step
forecasting."""

import copy
import math

import numpy as np
import torch
import torch.nn as nn


def positional_encoding(n, d):
    """PE(pos, 2i) = sin(pos / 10000^(2i/d)) and PE(pos, 2i+1) = cos(...)."""
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


def attention(q, k, v):
    """softmax(Q K^T / sqrt(d_k)) V. Returns the output and the weights."""
    weights = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(q.size(-1)), dim=-1)
    return weights @ v, weights


class MultiHead(nn.Module):
    """Projects the input into Q, K and V, splits them into h heads of size d/h,
    applies attention to each head and merges them back with a final projection."""

    def __init__(self, d, heads):
        super().__init__()
        assert d % heads == 0
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.weights = None

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # (b, n, d) -> (b, h, n, d/h)
        q, k, v = (t.view(b, n, self.h, d // self.h).transpose(1, 2) for t in (q, k, v))
        z, self.weights = attention(q, k, v)
        return self.out(z.transpose(1, 2).reshape(b, n, d))


class EncoderLayer(nn.Module):
    """Attention and feedforward, each with a residual connection and LayerNorm
    after the sum (the order of the original paper and of PyTorch's default)."""

    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.attention = MultiHead(d, heads)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norm1(x + self.drop1(self.attention(x)))
        return self.norm2(x + self.drop2(self.ff(x)))


class Transformer(nn.Module):
    """Input (batch, window, features) -> one forecast per window.

    Linear embedding scaled by sqrt(d), plus the positional encoding, encoder
    layers, mean over time and a linear output layer."""

    def __init__(self, n_features=1, d=32, heads=2, layers=2, ff=64, dropout=0.1, max_window=512):
        super().__init__()
        self.config = dict(n_features=n_features, d=d, heads=heads, layers=layers, ff=ff,
                           dropout=dropout, max_window=max_window)
        self.d = d
        self.embedding = nn.Linear(n_features, d)
        self.register_buffer('pe', positional_encoding(max_window, d))
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(EncoderLayer(d, heads, ff, dropout) for _ in range(layers))
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        z = self.drop(self.embedding(x) * math.sqrt(self.d) + self.pe[: x.size(1)])
        for layer in self.layers:
            z = layer(z)
        return self.out(z.mean(dim=1)).squeeze(-1)


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


def windows(series, size, target=None):
    """Sliding windows: X[i] = series[i : i + size] and y[i] = target[i + size].

    series may have several columns (features); target is the series to
    forecast, the first column by default."""
    series = np.asarray(series, dtype=np.float32)
    if series.ndim == 1:
        series = series[:, None]
    target = series[:, 0] if target is None else np.asarray(target, dtype=np.float32)
    X = np.lib.stride_tricks.sliding_window_view(series, size, axis=0)[:-1].transpose(0, 2, 1)
    return np.ascontiguousarray(X), target[size:]


def train(model, X, y, X_val, y_val, epochs=100, lr=1e-3, batch_size=32, patience=15, seed=0):
    """Adam with MSE. Keeps the weights of the epoch with the lowest validation
    error and stops if it does not improve for `patience` epochs in a row."""
    torch.manual_seed(seed)
    X, y = torch.as_tensor(X), torch.as_tensor(y)
    X_val, y_val = torch.as_tensor(X_val), torch.as_tensor(y_val)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history = {'train': [], 'val': []}
    best, best_state, no_improvement = math.inf, None, 0
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(X))
        total = 0.0
        for i in range(0, len(X), batch_size):
            idx = order[i : i + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        history['train'].append(total / len(X))
        val = float(((predict(model, X_val) - y_val.numpy()) ** 2).mean())
        history['val'].append(val)
        if val < best:
            best, best_state, no_improvement = val, copy.deepcopy(model.state_dict()), 0
        else:
            no_improvement += 1
            if no_improvement >= patience:
                break
    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict(model, X, batch_size=1024):
    model.eval()
    X = torch.as_tensor(X)
    return torch.cat([model(X[i : i + batch_size]) for i in range(0, len(X), batch_size)]).numpy()


@torch.no_grad()
def forecast_steps(model, window, steps):
    """Recursive forecast of a univariate series: each forecast enters at the
    end of the window and the oldest observation drops out."""
    model.eval()
    current = torch.as_tensor(np.asarray(window, dtype=np.float32).reshape(1, -1, 1))
    output = []
    for _ in range(steps):
        p = model(current)
        output.append(p.item())
        current = torch.cat([current[:, 1:], p.view(1, 1, 1)], dim=1)
    return np.array(output)


def save(model, path, **extras):
    torch.save({'config': model.config, 'weights': model.state_dict(), 'extras': extras}, path)


def load(path):
    package = torch.load(path, weights_only=False)
    model = Transformer(**package['config'])
    model.load_state_dict(package['weights'])
    model.eval()
    return model, package['extras']
