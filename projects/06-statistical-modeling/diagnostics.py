"""Helper functions for Project 6: loading the life expectancy dataset with the
names used in the course, the course material's outlier filter, the detection of
values out of scale for their own country and the regression of a stock on the
Ibovespa and the dollar."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DATA_DIR = Path(__file__).parent / 'data'

# original name (with the spaces from the file) -> name used in the course
COLUMNS = {
    'Country': 'country', 'Life expectancy ': 'life_expectancy', 'Year': 'year', 'Status': 'status',
    'Adult Mortality': 'adult_mortality', 'infant deaths': 'inf_death', 'Alcohol': 'alcohol',
    'Hepatitis B': 'hepatitisB', 'Measles ': 'measles', ' BMI ': 'bmi', 'Polio': 'polio',
    'Diphtheria ': 'diphtheria', ' HIV/AIDS': 'hiv', 'GDP': 'gdp', 'Total expenditure': 'total_expenditure',
    ' thinness  1-19 years': 'thinness_till19', ' thinness 5-9 years': 'thinness_till9',
    'Schooling': 'school', ' Population': 'population',
}


def load_life_expectancy():
    """The course dataset with only the columns the material uses, renamed."""
    raw = pd.read_csv(DATA_DIR / 'life_expectancy.csv')
    return raw[list(COLUMNS)].rename(columns=COLUMNS)


def iqr_filter(df, columns, k=1.5):
    """True for rows with no value outside [Q1 - k*IQR, Q3 + k*IQR].

    Missing values do not count as outliers, as in the course material."""
    q1, q3 = df[columns].quantile(0.25), df[columns].quantile(0.75)
    iqr = q3 - q1
    outside = (df[columns] < q1 - k * iqr) | (df[columns] > q3 + k * iqr)
    return ~outside.any(axis=1)


def out_of_scale(df, column, group='country', factor=5):
    """True for values more than `factor` times above or below the median of
    their own group. It catches a dropped digit or a misplaced decimal point:
    Brazil's population does not go from 175 million to 1.8 million in a year."""
    ratio = df[column] / df.groupby(group)[column].transform('median')
    return (ratio > factor) | (ratio < 1 / factor)


def sensitivity(returns, ticker, lags=4):
    """Regression of the stock's return on the Ibovespa and the dollar, with
    Newey-West standard errors (robust to autocorrelation and heteroskedasticity).

    The dollar coefficient is the exchange rate sensitivity holding the Ibovespa
    constant, and the Ibovespa coefficient is the beta holding the dollar constant."""
    data = returns[[ticker, 'IBOV', 'USD']].dropna().rename(columns={ticker: 'stock'})
    ols = smf.ols('stock ~ IBOV + USD', data=data).fit()
    hac = smf.ols('stock ~ IBOV + USD', data=data).fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    return {
        'ticker': ticker, 'n': int(hac.nobs),
        'beta_ibov': hac.params['IBOV'], 'beta_usd': hac.params['USD'],
        't_usd_ols': ols.tvalues['USD'], 't_usd_hac': hac.tvalues['USD'],
        'r2': hac.rsquared,
    }


def vif(df):
    """Variance inflation factor of each column: 1 / (1 - R²) of the regression
    of that column on all the others. 1 means no collinearity."""
    X = np.c_[np.ones(len(df)), df.to_numpy(float)]
    out = {}
    for j, c in enumerate(df.columns, start=1):
        others = np.delete(X, j, axis=1)
        coef = np.linalg.lstsq(others, X[:, j], rcond=None)[0]
        resid = X[:, j] - others @ coef
        r2 = 1 - resid.var() / X[:, j].var()
        out[c] = 1 / (1 - r2)
    return pd.Series(out)
