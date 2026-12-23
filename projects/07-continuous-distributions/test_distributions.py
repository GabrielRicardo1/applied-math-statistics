import numpy as np
import pytest
from scipy import stats
from scipy.integrate import quad

import distribuicoes as ds


def test_simpson_exato_em_polinomio_de_grau_3():
    # Simpson integra cúbicas sem erro
    assert ds.integral(lambda x: x**3 - 2 * x, 0, 3, n=2) == pytest.approx(81 / 4 - 9)


def test_area_da_normal_entre_menos_1_e_1():
    area = ds.integral(stats.norm.pdf, -1, 1)
    assert area == pytest.approx(quad(stats.norm.pdf, -1, 1)[0], abs=1e-12)
    assert area == pytest.approx(stats.norm.cdf(1) - stats.norm.cdf(-1), abs=1e-12)


def test_riemann_converge():
    exato = stats.norm.cdf(1) - stats.norm.cdf(-1)
    erros = [abs(ds.soma_riemann(stats.norm.pdf, -1, 1, n) - exato) for n in (4, 40, 400)]
    assert erros[0] > erros[1] > erros[2] and erros[2] < 1e-6


def test_regra_empirica_numa_amostra_normal():
    x = np.random.default_rng(0).normal(5, 2, 200_000)
    t = ds.regra_empirica(x, ks=(1, 2, 3))
    assert np.allclose(t['dentro (amostra)'], [0.6827, 0.9545, 0.9973], atol=0.003)


def test_quantis_da_normal_batem_na_amostra_normal():
    x = np.random.default_rng(1).normal(0, 0.01, 100_000)
    q = ds.quantis_cauda(x, niveis=(0.05, 0.01))
    assert np.allclose(q['histórico'], q['normal'], rtol=0.03)


def test_esperas():
    assert ds.esperas([0, 1, 0, 0, 1, 1, 0, 1]).tolist() == [3, 1, 2]
