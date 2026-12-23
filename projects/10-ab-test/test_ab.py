import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_effectsize, proportions_ztest

import ab


def test_z_test_matches_statsmodels_and_chi_square():
    r = ab.two_proportion_test(1200, 10_000, 1290, 10_000)
    z, p = proportions_ztest([1290, 1200], [10_000, 10_000])
    assert r['z'] == pytest.approx(z) and r['p-value'] == pytest.approx(p)
    table = [[1200, 8800], [1290, 8710]]
    assert r['p-value'] == pytest.approx(stats.chi2_contingency(table, correction=False)[1])


def test_interval_matches_statsmodels_wald():
    r = ab.two_proportion_test(1200, 10_000, 1290, 10_000)
    lo, hi = confint_proportions_2indep(1290, 10_000, 1200, 10_000, method='wald')
    assert (r['CI lower'], r['CI upper']) == pytest.approx((lo, hi))


def test_sample_size_close_to_statsmodels():
    mine = ab.sample_size(0.10, 0.02)
    theirs = NormalIndPower().solve_power(proportion_effectsize(0.12, 0.10), alpha=0.05, power=0.8)
    assert mine == pytest.approx(theirs, rel=0.02)


def test_min_detectable_effect_is_the_inverse_of_sample_size():
    n = ab.sample_size(0.12, 0.004)
    assert ab.min_detectable_effect(0.12, n) == pytest.approx(0.004, rel=0.02)


def test_balanced_split():
    assert ab.sample_ratio_mismatch(50_000, 50_100) > 0.5
    assert ab.sample_ratio_mismatch(50_000, 51_500) < 1e-4


def test_peeking_inflates_false_positives():
    r = ab.simulate_peeking(0.12, 2000, 20, reps=3000)
    assert r['last day only'] == pytest.approx(0.05, abs=0.015)
    assert r['every day'] > 0.15
