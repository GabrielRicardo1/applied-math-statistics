"""Transformer para séries temporais com as peças escritas à mão: codificação
posicional, atenção, multi-head attention e camada de encoder. Mais as
janelas, o treino com parada antecipada e a previsão de vários passos."""

import copy
import math

import numpy as np
import torch
import torch.nn as nn


def codificacao_posicional(n, d):
    """PE(pos, 2i) = sen(pos / 10000^(2i/d)) e PE(pos, 2i+1) = cos(...)."""
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


def atencao(q, k, v):
    """softmax(Q K^T / sqrt(d_k)) V. Devolve a saída e os pesos."""
    pesos = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(q.size(-1)), dim=-1)
    return pesos @ v, pesos


class MultiHead(nn.Module):
    """Projeta a entrada em Q, K e V, divide em h cabeças de tamanho d/h,
    aplica a atenção em cada uma e junta de volta com uma projeção final."""

    def __init__(self, d, cabecas):
        super().__init__()
        assert d % cabecas == 0
        self.h = cabecas
        self.qkv = nn.Linear(d, 3 * d)
        self.saida = nn.Linear(d, d)
        self.pesos = None

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # (b, n, d) -> (b, h, n, d/h)
        q, k, v = (t.view(b, n, self.h, d // self.h).transpose(1, 2) for t in (q, k, v))
        z, self.pesos = atencao(q, k, v)
        return self.saida(z.transpose(1, 2).reshape(b, n, d))


class CamadaEncoder(nn.Module):
    """Atenção e feedforward, cada um com conexão residual e LayerNorm
    depois da soma (a ordem do artigo original e do PyTorch por padrão)."""

    def __init__(self, d, cabecas, ff, dropout):
        super().__init__()
        self.atencao = MultiHead(d, cabecas)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.norma1 = nn.LayerNorm(d)
        self.norma2 = nn.LayerNorm(d)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.norma1(x + self.drop1(self.atencao(x)))
        return self.norma2(x + self.drop2(self.ff(x)))


class Transformer(nn.Module):
    """Entrada (lote, janela, variáveis) -> uma previsão por janela.

    Embedding linear escalado por sqrt(d), soma da codificação posicional,
    camadas de encoder, média ao longo do tempo e uma camada linear de saída."""

    def __init__(self, variaveis=1, d=32, cabecas=2, camadas=2, ff=64, dropout=0.1, janela_max=512):
        super().__init__()
        self.config = dict(variaveis=variaveis, d=d, cabecas=cabecas, camadas=camadas, ff=ff,
                           dropout=dropout, janela_max=janela_max)
        self.d = d
        self.embedding = nn.Linear(variaveis, d)
        self.register_buffer('pe', codificacao_posicional(janela_max, d))
        self.drop = nn.Dropout(dropout)
        self.camadas = nn.ModuleList(CamadaEncoder(d, cabecas, ff, dropout) for _ in range(camadas))
        self.saida = nn.Linear(d, 1)

    def forward(self, x):
        z = self.drop(self.embedding(x) * math.sqrt(self.d) + self.pe[: x.size(1)])
        for camada in self.camadas:
            z = camada(z)
        return self.saida(z.mean(dim=1)).squeeze(-1)


def n_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


def janelas(serie, tamanho, alvo=None):
    """Janelas deslizantes: X[i] = serie[i : i + tamanho] e y[i] = alvo[i + tamanho].

    serie pode ter várias colunas (variáveis); alvo é a série a prever, por
    padrão a primeira coluna."""
    serie = np.asarray(serie, dtype=np.float32)
    if serie.ndim == 1:
        serie = serie[:, None]
    alvo = serie[:, 0] if alvo is None else np.asarray(alvo, dtype=np.float32)
    X = np.lib.stride_tricks.sliding_window_view(serie, tamanho, axis=0)[:-1].transpose(0, 2, 1)
    return np.ascontiguousarray(X), alvo[tamanho:]


def treinar(modelo, X, y, X_val, y_val, epocas=100, taxa=1e-3, lote=32, paciencia=15, semente=0):
    """Adam com MSE. Guarda os pesos da época com menor erro na validação e
    para se ele não melhorar em `paciencia` épocas seguidas."""
    torch.manual_seed(semente)
    X, y = torch.as_tensor(X), torch.as_tensor(y)
    X_val, y_val = torch.as_tensor(X_val), torch.as_tensor(y_val)
    otimizador = torch.optim.Adam(modelo.parameters(), lr=taxa)
    perda = nn.MSELoss()
    historico = {'treino': [], 'validacao': []}
    melhor, melhor_estado, sem_melhora = math.inf, None, 0
    for _ in range(epocas):
        modelo.train()
        ordem = torch.randperm(len(X))
        total = 0.0
        for i in range(0, len(X), lote):
            idx = ordem[i : i + lote]
            otimizador.zero_grad()
            erro = perda(modelo(X[idx]), y[idx])
            erro.backward()
            otimizador.step()
            total += erro.item() * len(idx)
        historico['treino'].append(total / len(X))
        val = float(((prever(modelo, X_val) - y_val.numpy()) ** 2).mean())
        historico['validacao'].append(val)
        if val < melhor:
            melhor, melhor_estado, sem_melhora = val, copy.deepcopy(modelo.state_dict()), 0
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                break
    modelo.load_state_dict(melhor_estado)
    return historico


@torch.no_grad()
def prever(modelo, X, lote=1024):
    modelo.eval()
    X = torch.as_tensor(X)
    return torch.cat([modelo(X[i : i + lote]) for i in range(0, len(X), lote)]).numpy()


@torch.no_grad()
def prever_passos(modelo, janela, passos):
    """Previsão recursiva de uma série univariada: cada previsão entra no fim
    da janela e a observação mais antiga sai."""
    modelo.eval()
    atual = torch.as_tensor(np.asarray(janela, dtype=np.float32).reshape(1, -1, 1))
    saida = []
    for _ in range(passos):
        p = modelo(atual)
        saida.append(p.item())
        atual = torch.cat([atual[:, 1:], p.view(1, 1, 1)], dim=1)
    return np.array(saida)


def salvar(modelo, caminho, **extras):
    torch.save({'config': modelo.config, 'pesos': modelo.state_dict(), 'extras': extras}, caminho)


def carregar(caminho):
    pacote = torch.load(caminho, weights_only=False)
    modelo = Transformer(**pacote['config'])
    modelo.load_state_dict(pacote['pesos'])
    modelo.eval()
    return modelo, pacote['extras']
