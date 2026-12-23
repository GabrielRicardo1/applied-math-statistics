"""Daily volatility from the session's high and low, and the benchmark models
for forecasting it: random walk, EWMA and HAR.

The quotes come from Lastro, the market data platform I built on top of the
official B3 COTAHIST files: https://gabrielricardo1.github.io/lastro/"""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

LASTRO_URL = 'https://gabrielricardo1.github.io/lastro/data/ativos/{}.json'
DATA_DIR = Path(__file__).parent / 'data'
TRADING_DAYS = 252


def download_quotes(ticker='BOVA11', dest=None):
    # the Lastro JSON keeps its own (Portuguese) field names: cotacoes, dados, colunas, data
    with urllib.request.urlopen(LASTRO_URL.format(ticker), timeout=60) as r:
        raw = json.load(r)['cotacoes']
    df = pd.DataFrame(raw['dados'], columns=raw['colunas'])
    df['data'] = pd.to_datetime(df['data'])
    if dest:
        df.to_csv(dest, index=False)
    return df


def load(ticker='BOVA11'):
    return pd.read_csv(DATA_DIR / f'{ticker.lower()}.csv', parse_dates=['data'])


def parkinson_variance(high, low):
    """Parkinson (1980) estimator: ln(H/L)^2 / (4 ln 2).

    It uses the day's range instead of close to close, which makes it much
    less noisy than the squared return."""
    return np.log(np.asarray(high) / np.asarray(low)) ** 2 / (4 * np.log(2))


def build_dataset(quotes):
    """One row per session with the log return and the Parkinson log variance.

    Days with the high equal to the low (zero variance) get the smallest
    positive value in the series, so that the log exists."""
    df = quotes[['data', 'maxima', 'minima', 'fechamento_ajustado']].copy()
    df['log_return'] = np.log(df['fechamento_ajustado']).diff()
    var = parkinson_variance(df['maxima'], df['minima'])
    var = np.where(var > 0, var, var[var > 0].min())
    df['log_var'] = np.log(var)
    return df.dropna().reset_index(drop=True)


def annualized_vol(log_var):
    """Daily log variance -> annualized volatility."""
    return np.sqrt(np.exp(log_var) * TRADING_DAYS)


def har_features(log_var):
    """Means of the log variance over 1, 5 and 22 sessions (day, week, month).

    The HAR model of Corsi (2009) forecasts tomorrow's volatility with these
    three means: traders with different horizons leave their mark on
    different time scales."""
    s = pd.Series(log_var)
    return np.c_[s, s.rolling(5).mean(), s.rolling(22).mean()]


class HAR:
    """log_var[t+1] = b0 + b1 * day + b2 * week + b3 * month, by least squares."""

    def fit(self, A, y):
        self.coef_ = np.linalg.lstsq(np.c_[np.ones(len(A)), A], y, rcond=None)[0]
        return self

    def predict(self, A):
        return np.c_[np.ones(len(A)), A] @ self.coef_


def ewma(log_var, lam=0.94):
    """Exponential moving average of the variance (RiskMetrics), in logs, to compare on the same scale."""
    var = pd.Series(np.exp(log_var)).ewm(alpha=1 - lam, adjust=False).mean()
    return np.log(var.to_numpy())


def qlike(log_var_true, log_var_pred):
    """QLIKE loss: true/forecast - ln(true/forecast) - 1.

    It is the standard loss for comparing variance forecasts: it penalizes
    underestimating risk more than overestimating it, and it is zero when the
    forecast is exact."""
    r = np.exp(np.asarray(log_var_true) - np.asarray(log_var_pred))
    return float(np.mean(r - np.log(r) - 1))
