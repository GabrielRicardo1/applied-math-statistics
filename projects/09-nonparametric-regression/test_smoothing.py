import numpy as np
import pytest
from statsmodels.nonparametric.smoothers_lowess import lowess as lowess_sm

import suavizacao as sv


def _serie(n=100, semente=0):
    rng = np.random.default_rng(semente)
    x = np.arange(1, n + 1, dtype=float)
    return x, 5 + 3 * np.sin(x / 10) + rng.normal(0, 1.5, n)


@pytest.mark.parametrize('frac', [0.1, 0.3, 2 / 3])
@pytest.mark.parametrize('iteracoes', [0, 3])
def test_igual_ao_statsmodels(frac, iteracoes):
    x, y = _serie()
    esperado = lowess_sm(y, x, frac=frac, it=iteracoes, return_sorted=False)
    assert np.allclose(sv.lowess(x, y, frac, iteracoes), esperado, atol=1e-8)


def test_reta_perfeita_fica_reta():
    x = np.linspace(0, 10, 50)
    assert np.allclose(sv.lowess(x, 2 * x + 1, frac=0.3), 2 * x + 1)


def test_robustez_ignora_outlier():
    x = np.linspace(0, 10, 60)
    y = x + np.random.default_rng(4).normal(0, 0.05, 60)
    y[30] = 100
    sem = sv.lowess(x, y, frac=0.3, iteracoes=0)
    com = sv.lowess(x, y, frac=0.3, iteracoes=3)
    assert abs(sem[29] - x[29]) > 5 and abs(com[29] - x[29]) < 0.1


def test_avaliar_fora_dos_pontos():
    x = np.linspace(0, 10, 50)
    assert sv.lowess(x, 3 * x, frac=0.4, x_avaliar=[2.5, 7.25]) == pytest.approx([7.5, 21.75])


def test_validacao_prefere_janela_intermediaria():
    x, y = _serie(200, semente=3)
    erros = {f: sv.erro_validacao(x, y, f) for f in (0.03, 0.2, 0.9)}
    assert erros[0.2] < erros[0.03] and erros[0.2] < erros[0.9]
