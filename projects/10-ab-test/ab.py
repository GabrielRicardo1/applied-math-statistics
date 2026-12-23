"""The math of a conversion A/B test written by hand: two-proportion z test,
confidence interval of the difference, sample size, minimum detectable
effect, check of the group split and the simulation of the error of looking
at the result every day."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path(__file__).parent / 'data'


def load():
    return pd.read_csv(DATA_DIR / 'campaign.csv.gz', parse_dates=['timestamp'])


def two_proportion_test(conv_a, n_a, conv_b, n_b, confidence=0.95):
    """Two-sided z test of B against A. The test uses the pooled proportion
    (under H0 both are equal); the interval uses each group's variance."""
    pa, pb = conv_a / n_a, conv_b / n_b
    p = (conv_a + conv_b) / (n_a + n_b)
    z = (pb - pa) / np.sqrt(p * (1 - p) * (1 / n_a + 1 / n_b))
    se = np.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    q = stats.norm.ppf(0.5 + confidence / 2)
    return {'rate A': pa, 'rate B': pb, 'difference': pb - pa, 'z': z,
            'p-value': 2 * stats.norm.sf(abs(z)),
            'CI lower': pb - pa - q * se, 'CI upper': pb - pa + q * se}


def sample_size(base_rate, effect, alpha=0.05, power=0.8):
    """Users per group needed to detect an absolute difference `effect` over
    the rate `base_rate`, in a two-sided test."""
    p1, p2 = base_rate, base_rate + effect
    mean = (p1 + p2) / 2
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    n = (za * np.sqrt(2 * mean * (1 - mean)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / effect ** 2
    return int(np.ceil(n))


def min_detectable_effect(base_rate, n_per_group, alpha=0.05, power=0.8):
    """Smallest absolute difference the test detects with the requested power
    (approximation using the base rate variance in both groups)."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return (za + zb) * np.sqrt(2 * base_rate * (1 - base_rate) / n_per_group)


def sample_ratio_mismatch(n_a, n_b, share_a=0.5):
    """Chi-square p-value of the split between the groups against the planned
    one (sample ratio mismatch). A low value points to a problem in the
    randomization."""
    total = n_a + n_b
    return stats.chisquare([n_a, n_b], [total * share_a, total * (1 - share_a)]).pvalue


def simulate_peeking(p, users_per_day, days, reps=2000, alpha=0.05, seed=0):
    """A/A test (both versions identical): share of experiments that come out
    'significant' when looking only on the last day, and when looking every
    day and stopping at the first p-value below alpha."""
    rng = np.random.default_rng(seed)
    conv = rng.binomial(users_per_day, p, size=(reps, 2, days)).cumsum(axis=2)
    n = users_per_day * np.arange(1, days + 1)
    pa, pb = conv[:, 0] / n, conv[:, 1] / n
    pc = (pa + pb) / 2
    z = (pb - pa) / np.sqrt(pc * (1 - pc) * 2 / n)
    p_values = 2 * stats.norm.sf(np.abs(z))
    return {'last day only': (p_values[:, -1] < alpha).mean(),
            'every day': (p_values < alpha).any(axis=1).mean()}
