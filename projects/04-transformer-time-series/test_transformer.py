import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import transformer as tf


def test_attention_matches_pytorch():
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 4, 2, 10, 8).unbind(0)
    mine, weights = tf.attention(q, k, v)
    assert torch.allclose(mine, F.scaled_dot_product_attention(q, k, v), atol=1e-6)
    assert torch.allclose(weights.sum(-1), torch.ones(4, 2, 10))


def test_encoder_layer_matches_pytorch():
    torch.manual_seed(0)
    d, h, ff = 16, 4, 32
    ref = nn.TransformerEncoderLayer(d, h, dim_feedforward=ff, dropout=0.0, batch_first=True).eval()
    mine = tf.EncoderLayer(d, h, ff, dropout=0.0).eval()
    with torch.no_grad():
        mine.attention.qkv.weight.copy_(ref.self_attn.in_proj_weight)
        mine.attention.qkv.bias.copy_(ref.self_attn.in_proj_bias)
        mine.attention.out.weight.copy_(ref.self_attn.out_proj.weight)
        mine.attention.out.bias.copy_(ref.self_attn.out_proj.bias)
        mine.ff[0].load_state_dict(ref.linear1.state_dict())
        mine.ff[3].load_state_dict(ref.linear2.state_dict())
        mine.norm1.load_state_dict(ref.norm1.state_dict())
        mine.norm2.load_state_dict(ref.norm2.state_dict())
    x = torch.randn(5, 12, d)
    with torch.no_grad():
        assert torch.allclose(mine(x), ref(x), atol=1e-5)


def test_positional_encoding():
    pe = tf.positional_encoding(50, 8)
    pos = np.arange(50)
    assert np.allclose(pe[:, 0], np.sin(pos), atol=1e-6)
    assert np.allclose(pe[:, 1], np.cos(pos), atol=1e-6)
    assert np.allclose(pe[:, 6], np.sin(pos / 10000 ** (6 / 8)), atol=1e-6)


def test_windows_aligned():
    series = np.arange(10, dtype=float)
    X, y = tf.windows(series, 3)
    assert X.shape == (7, 3, 1)
    assert X[0].ravel().tolist() == [0, 1, 2] and y[0] == 3
    assert X[-1].ravel().tolist() == [6, 7, 8] and y[-1] == 9


def test_windows_with_several_features():
    series = np.c_[np.arange(10), 10 * np.arange(10)]
    X, y = tf.windows(series, 4, target=np.arange(10) + 100)
    assert X.shape == (6, 4, 2)
    assert X[1, :, 1].tolist() == [10, 20, 30, 40] and y[1] == 105


class _LastValue(nn.Module):
    def forward(self, x):
        return x[:, -1, 0]


def test_forecast_steps_uses_the_given_model():
    # in the course material the function ignored its argument and used a global variable
    p = tf.forecast_steps(_LastValue(), [1.0, 2.0, 3.0], steps=4)
    assert p.tolist() == [3.0, 3.0, 3.0, 3.0]


def test_save_and_load(tmp_path):
    torch.manual_seed(0)
    m = tf.Transformer(d=8, heads=2, layers=1, ff=16)
    X = np.random.default_rng(0).normal(size=(4, 10, 1)).astype(np.float32)
    tf.save(m, tmp_path / 'm.pt', window=10)
    m2, extras = tf.load(tmp_path / 'm.pt')
    assert extras == {'window': 10}
    assert np.allclose(tf.predict(m, X), tf.predict(m2, X))
