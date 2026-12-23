"""Functions for Project 7: numerical integration of a density and comparison of a
real sample with the normal distribution (empirical rule, tails and waiting
times between events)."""

import numpy as np
import pandas as pd
from scipy import stats


def integral(f, a, b, n=1000):
    """Simpson's rule with n subintervals (n is rounded up to an even number)."""
    n += n % 2
    x = np.linspace(a, b, n + 1)
    y = f(x)
    h = (b - a) / n
    return h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())


def riemann_sum(f, a, b, n):
    """Midpoint rectangle sum, the simplest way to approximate the area."""
    width = (b - a) / n
    midpoints = a + width * (np.arange(n) + 0.5)
    return (f(midpoints) * width).sum()


def empirical_rule(x, ks=(1, 2, 3, 4, 5)):
    """Fraction of the sample within k standard deviations of the mean, against what the normal predicts."""
    x = np.asarray(x, dtype=float)
    z = (x - x.mean()) / x.std(ddof=1)
    rows = []
    for k in ks:
        outside = int((np.abs(z) > k).sum())
        rows.append({'k': k,
                     'within (sample)': (np.abs(z) <= k).mean(),
                     'within (normal)': 2 * stats.norm.cdf(k) - 1,
                     'outside (days)': outside,
                     'outside (expected under normal)': len(z) * 2 * stats.norm.sf(k)})
    return pd.DataFrame(rows).set_index('k')


def tail_quantiles(x, levels=(0.05, 0.01, 0.001)):
    """Left tail quantiles: historical, and the normal and Student t fitted to the sample."""
    x = np.asarray(x, dtype=float)
    mean, sd = x.mean(), x.std(ddof=1)
    df, loc, scale = stats.t.fit(x)
    return pd.DataFrame({
        'historical': [np.quantile(x, a) for a in levels],
        'normal': [stats.norm.ppf(a, mean, sd) for a in levels],
        'Student t': [stats.t.ppf(a, df, loc, scale) for a in levels],
    }, index=pd.Index(levels, name='level'))


def waiting_times(events):
    """Number of periods between consecutive events in a boolean series."""
    positions = np.flatnonzero(np.asarray(events, dtype=bool))
    return np.diff(positions)
