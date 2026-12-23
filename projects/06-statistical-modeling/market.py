"""Market data for part 2: adjusted stock prices, the Ibovespa and the dollar,
taken from Lastro (https://gabrielricardo1.github.io/lastro/), the platform I
built on top of the B3 COTAHIST files and the Central Bank series.

    python market.py      # downloads everything and writes the CSVs to data/
"""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = 'https://gabrielricardo1.github.io/lastro/data/'
DATA_DIR = Path(__file__).parent / 'data'


def _json(path):
    with urllib.request.urlopen(URL + path, timeout=60) as r:
        return json.load(r)


def _table(block):
    return pd.DataFrame(block['dados'], columns=block['colunas'])


def download():
    bench = _table(_json('mercado/benchmarks.json'))
    prices = bench[['data', 'IBOV', 'USD']].set_index('data')
    registry = []
    for ticker in _json('indice.json')['ativos']:
        asset = _json(f'ativos/{ticker}.json')
        panel = asset['painel']
        if panel['classe'] != 'acao':
            continue
        quotes = _table(asset['cotacoes']).set_index('data')['fechamento_ajustado']
        prices[ticker] = quotes
        registry.append({k: panel[k] for k in ('ticker', 'nome', 'setor', 'subsetor')})
    prices.index = pd.to_datetime(prices.index)
    prices.sort_index().to_csv(DATA_DIR / 'daily_prices.csv.gz', float_format='%.6g')
    pd.DataFrame(registry).to_csv(DATA_DIR / 'stocks.csv', index=False)


def load():
    prices = pd.read_csv(DATA_DIR / 'daily_prices.csv.gz', index_col='data', parse_dates=['data'])
    return prices, pd.read_csv(DATA_DIR / 'stocks.csv')


def returns(prices, frequency='D'):
    """Simple returns. 'W' uses the last price of each week (Friday or the
    last trading day before it)."""
    if frequency == 'W':
        prices = prices.resample('W-FRI').last()
    return prices.pct_change(fill_method=None).iloc[1:]


if __name__ == '__main__':
    download()
