import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize, proportions_ztest

import ab


def test_teste_z_igual_ao_statsmodels_e_ao_qui_quadrado():
    r = ab.teste_proporcoes(1200, 10_000, 1290, 10_000)
    z, p = proportions_ztest([1290, 1200], [10_000, 10_000])
    assert r['z'] == pytest.approx(z) and r['p-valor'] == pytest.approx(p)
    tabela = [[1200, 8800], [1290, 8710]]
    assert r['p-valor'] == pytest.approx(stats.chi2_contingency(tabela, correction=False)[1])


def test_intervalo_igual_ao_de_wald_do_statsmodels():
    r = ab.teste_proporcoes(1200, 10_000, 1290, 10_000)
    lo, hi = confint_proportions_2indep(1290, 10_000, 1200, 10_000, method='wald')
    assert (r['IC inferior'], r['IC superior']) == pytest.approx((lo, hi))


def test_tamanho_de_amostra_perto_do_statsmodels():
    meu = ab.tamanho_amostra(0.10, 0.02)
    deles = NormalIndPower().solve_power(proportion_effectsize(0.12, 0.10), alpha=0.05, power=0.8)
    assert meu == pytest.approx(deles, rel=0.02)


def test_efeito_minimo_e_o_inverso_do_tamanho():
    n = ab.tamanho_amostra(0.12, 0.004)
    assert ab.efeito_minimo(0.12, n) == pytest.approx(0.004, rel=0.02)


def test_divisao_balanceada():
    assert ab.divisao_desbalanceada(50_000, 50_100) > 0.5
    assert ab.divisao_desbalanceada(50_000, 51_500) < 1e-4


def test_espiar_infla_o_falso_positivo():
    r = ab.simular_espiadas(0.12, 2000, 20, repeticoes=3000)
    assert r['só no fim'] == pytest.approx(0.05, abs=0.015)
    assert r['todo dia'] > 0.15
