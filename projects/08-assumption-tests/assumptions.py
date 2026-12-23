"""Functions for Project 8: VIF written by hand (with and without a constant),
Durbin-Watson and the battery of tests of the linear regression assumptions,
each test labeled with the assumption it actually tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.stats.api as sms
from scipy import stats

DATA_DIR = Path(__file__).parent / 'data'

# what each column of the course dataset is in the original Boston Housing data
BOSTON_NAMES = {
    'taxa_criminalidade': 'CRIM', 'proporcao_lotes': 'ZN', 'proporcao_empresas': 'INDUS',
    'rio_no_bairro': 'CHAS', 'taxa_poluicao': 'NOX', 'numero_medio_quartos_por_residencia': 'RM',
    'idade_media_residencias': 'AGE', 'distancia_centro': 'DIS', 'index_acessibilidade': 'RAD',
    'imposto_residencial': 'TAX', 'taxa_professores': 'PTRATIO', 'consumo_medio_energia': 'B',
    'taxa_desabrigados': 'LSTAT', 'taxa_ocupacao': 'MEDV',
}


def load():
    return pd.read_csv(DATA_DIR / 'housing.csv')


def vif(X, constant=True):
    """VIF of each column: 1 / (1 - R²) of its regression on the others.

    With constant=False, the auxiliary regression has no intercept and the R²
    is the uncentered one, which is the calculation the course material did
    without noticing."""
    A = np.asarray(X, dtype=float)
    values = []
    for j in range(A.shape[1]):
        target = A[:, j]
        others = np.delete(A, j, axis=1)
        if constant:
            others = np.column_stack([np.ones(len(A)), others])
        coef, *_ = np.linalg.lstsq(others, target, rcond=None)
        residual = target - others @ coef
        total = ((target - target.mean()) ** 2).sum() if constant else (target ** 2).sum()
        values.append(total / (residual ** 2).sum())
    names = X.columns if hasattr(X, 'columns') else range(A.shape[1])
    return pd.Series(values, index=names, name='VIF')


def durbin_watson(residuals):
    """Sum of squared differences over the sum of squares. Close to 2, no
    autocorrelation; close to 0, neighboring residuals are alike."""
    e = np.asarray(residuals, dtype=float)
    return (np.diff(e) ** 2).sum() / (e ** 2).sum()


def diagnose(model):
    """Assumption tests for an OLS model that has already been fitted. Rainbow
    sorts by the distance to the center of the data, which does not depend on
    the row order; Durbin-Watson uses the order the residuals are in. Returns
    the p-value of each test (DW has no p-value, so its statistic is returned)."""
    resid, exog = model.resid, model.model.exog
    return pd.Series({
        'linearity (rainbow), p-value': sms.linear_rainbow(model, use_distance=True)[1],
        'constant variance (Breusch-Pagan), p-value': sms.het_breuschpagan(resid, exog)[1],
        'normality (Jarque-Bera), p-value': stats.jarque_bera(resid).pvalue,
        'independence (Durbin-Watson), value': durbin_watson(resid),
    })


def percent_effect(coef):
    """In a model with a log target, the coefficient b becomes a change of exp(b) - 1."""
    return np.expm1(coef)
