"""Contas de um teste A/B de conversão escritas à mão: teste z de duas
proporções, intervalo de confiança da diferença, tamanho de amostra, efeito
mínimo detectável, checagem da divisão dos grupos e a simulação do erro de
olhar o resultado todo dia."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DADOS = Path(__file__).parent / 'dados'


def carregar():
    return pd.read_csv(DADOS / 'campanha.csv.gz', parse_dates=['timestamp'])


def teste_proporcoes(conv_a, n_a, conv_b, n_b, confianca=0.95):
    """Teste z bicaudal de B contra A. O teste usa a proporção combinada (sob
    H0 as duas são iguais); o intervalo usa a variância de cada grupo."""
    pa, pb = conv_a / n_a, conv_b / n_b
    p = (conv_a + conv_b) / (n_a + n_b)
    z = (pb - pa) / np.sqrt(p * (1 - p) * (1 / n_a + 1 / n_b))
    erro = np.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    q = stats.norm.ppf(0.5 + confianca / 2)
    return {'taxa A': pa, 'taxa B': pb, 'diferença': pb - pa, 'z': z,
            'p-valor': 2 * stats.norm.sf(abs(z)),
            'IC inferior': pb - pa - q * erro, 'IC superior': pb - pa + q * erro}


def tamanho_amostra(p_base, efeito, alfa=0.05, poder=0.8):
    """Usuários por grupo para detectar uma diferença absoluta `efeito` sobre a
    taxa `p_base`, num teste bicaudal."""
    p1, p2 = p_base, p_base + efeito
    media = (p1 + p2) / 2
    za, zb = stats.norm.ppf(1 - alfa / 2), stats.norm.ppf(poder)
    n = (za * np.sqrt(2 * media * (1 - media)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / efeito ** 2
    return int(np.ceil(n))


def efeito_minimo(p_base, n_por_grupo, alfa=0.05, poder=0.8):
    """Menor diferença absoluta que o teste detecta com o poder pedido
    (aproximação com a variância da taxa base nos dois grupos)."""
    za, zb = stats.norm.ppf(1 - alfa / 2), stats.norm.ppf(poder)
    return (za + zb) * np.sqrt(2 * p_base * (1 - p_base) / n_por_grupo)


def divisao_desbalanceada(n_a, n_b, proporcao_a=0.5):
    """p-valor do qui-quadrado da divisão entre os grupos contra a planejada
    (sample ratio mismatch). Valor baixo indica problema na sorteio."""
    total = n_a + n_b
    return stats.chisquare([n_a, n_b], [total * proporcao_a, total * (1 - proporcao_a)]).pvalue


def simular_espiadas(p, usuarios_por_dia, dias, repeticoes=2000, alfa=0.05, semente=0):
    """Teste A/A (as duas versões iguais): fração de experimentos que dão
    'significativo' olhando só no último dia e olhando todo dia e parando no
    primeiro p-valor abaixo de alfa."""
    rng = np.random.default_rng(semente)
    conv = rng.binomial(usuarios_por_dia, p, size=(repeticoes, 2, dias)).cumsum(axis=2)
    n = usuarios_por_dia * np.arange(1, dias + 1)
    pa, pb = conv[:, 0] / n, conv[:, 1] / n
    pc = (pa + pb) / 2
    z = (pb - pa) / np.sqrt(pc * (1 - pc) * 2 / n)
    p_valores = 2 * stats.norm.sf(np.abs(z))
    return {'só no fim': (p_valores[:, -1] < alfa).mean(),
            'todo dia': (p_valores < alfa).any(axis=1).mean()}
