import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import transformer as tf


def test_atencao_igual_a_do_pytorch():
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 4, 2, 10, 8).unbind(0)
    minha, pesos = tf.atencao(q, k, v)
    assert torch.allclose(minha, F.scaled_dot_product_attention(q, k, v), atol=1e-6)
    assert torch.allclose(pesos.sum(-1), torch.ones(4, 2, 10))


def test_camada_encoder_igual_a_do_pytorch():
    torch.manual_seed(0)
    d, h, ff = 16, 4, 32
    ref = nn.TransformerEncoderLayer(d, h, dim_feedforward=ff, dropout=0.0, batch_first=True).eval()
    minha = tf.CamadaEncoder(d, h, ff, dropout=0.0).eval()
    with torch.no_grad():
        minha.atencao.qkv.weight.copy_(ref.self_attn.in_proj_weight)
        minha.atencao.qkv.bias.copy_(ref.self_attn.in_proj_bias)
        minha.atencao.saida.weight.copy_(ref.self_attn.out_proj.weight)
        minha.atencao.saida.bias.copy_(ref.self_attn.out_proj.bias)
        minha.ff[0].load_state_dict(ref.linear1.state_dict())
        minha.ff[3].load_state_dict(ref.linear2.state_dict())
        minha.norma1.load_state_dict(ref.norm1.state_dict())
        minha.norma2.load_state_dict(ref.norm2.state_dict())
    x = torch.randn(5, 12, d)
    with torch.no_grad():
        assert torch.allclose(minha(x), ref(x), atol=1e-5)


def test_codificacao_posicional():
    pe = tf.codificacao_posicional(50, 8)
    pos = np.arange(50)
    assert np.allclose(pe[:, 0], np.sin(pos), atol=1e-6)
    assert np.allclose(pe[:, 1], np.cos(pos), atol=1e-6)
    assert np.allclose(pe[:, 6], np.sin(pos / 10000 ** (6 / 8)), atol=1e-6)


def test_janelas_alinhadas():
    serie = np.arange(10, dtype=float)
    X, y = tf.janelas(serie, 3)
    assert X.shape == (7, 3, 1)
    assert X[0].ravel().tolist() == [0, 1, 2] and y[0] == 3
    assert X[-1].ravel().tolist() == [6, 7, 8] and y[-1] == 9


def test_janelas_com_varias_variaveis():
    serie = np.c_[np.arange(10), 10 * np.arange(10)]
    X, y = tf.janelas(serie, 4, alvo=np.arange(10) + 100)
    assert X.shape == (6, 4, 2)
    assert X[1, :, 1].tolist() == [10, 20, 30, 40] and y[1] == 105


class _UltimoValor(nn.Module):
    def forward(self, x):
        return x[:, -1, 0]


def test_prever_passos_usa_o_modelo_recebido():
    # no material, a função ignorava o argumento e usava uma variável global
    p = tf.prever_passos(_UltimoValor(), [1.0, 2.0, 3.0], passos=4)
    assert p.tolist() == [3.0, 3.0, 3.0, 3.0]


def test_salvar_e_carregar(tmp_path):
    torch.manual_seed(0)
    m = tf.Transformer(d=8, cabecas=2, camadas=1, ff=16)
    X = np.random.default_rng(0).normal(size=(4, 10, 1)).astype(np.float32)
    tf.salvar(m, tmp_path / 'm.pt', janela=10)
    m2, extras = tf.carregar(tmp_path / 'm.pt')
    assert extras == {'janela': 10}
    assert np.allclose(tf.prever(m, X), tf.prever(m2, X))
