"""Builds the fixed-rate (prefixado) yield curve at constant maturities from Tesouro Direto public data.

Usage:
    python yield_curve.py            downloads the history and writes data/fixed_rate_curve.csv
"""
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = ('https://www.tesourotransparente.gov.br/ckan/dataset/df56aa42-484a-4a59-8184-7676580c81e3/'
       'resource/796d2059-14e9-44e3-80c9-2d9e30b405c1/download/PrecoTaxaTesouroDireto.csv')
DATA_DIR = Path(__file__).parent / 'data'
MATURITIES = [1, 2, 3, 4, 5, 7, 9]   # years
BONDS = ['Tesouro Prefixado', 'Tesouro Prefixado com Juros Semestrais']


def download(destination=DATA_DIR / 'PrecoTaxaTesouroDireto.csv'):
    if not destination.exists():
        urllib.request.urlretrieve(URL, destination)
    return destination


def build_curve(file):
    df = pd.read_csv(file, sep=';', decimal=',')
    df = df[df['Tipo Titulo'].isin(BONDS)].copy()
    # 'data' (date) and the '1a', '2a', ... columns (1 year, 2 years) are the CSV schema the notebook reads
    df['data'] = pd.to_datetime(df['Data Base'], dayfirst=True)
    df['maturity'] = (pd.to_datetime(df['Data Vencimento'], dayfirst=True) - df['data']).dt.days / 365.25
    df = df[(df['maturity'] > 0.05) & (df['Taxa Compra Manha'] > 0)]

    rows = {}
    for day, group in df.groupby('data'):
        group = group.sort_values('maturity')
        # only days with bonds covering 1 to 9 years: interpolate yes, extrapolate no
        if group['maturity'].min() <= MATURITIES[0] and group['maturity'].max() >= MATURITIES[-1]:
            rows[day] = np.interp(MATURITIES, group['maturity'], group['Taxa Compra Manha'])
    curve = pd.DataFrame.from_dict(rows, orient='index', columns=[f'{m}a' for m in MATURITIES])
    curve.index.name = 'data'
    return curve.sort_index()


if __name__ == '__main__':
    curve = build_curve(download())
    curve.to_csv(DATA_DIR / 'fixed_rate_curve.csv', float_format='%.4f')
    print(f'{len(curve)} days, from {curve.index.min():%Y-%m-%d} to {curve.index.max():%Y-%m-%d}')
