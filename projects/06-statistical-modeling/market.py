"""Dados de mercado para a parte 2: preços ajustados das ações, Ibovespa e
dólar, tirados do Lastro (https://gabrielricardo1.github.io/lastro/), a
plataforma que montei com o COTAHIST da B3 e as séries do Banco Central.

    python mercado.py      # baixa tudo e grava os CSVs em dados/
"""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = 'https://gabrielricardo1.github.io/lastro/data/'
DADOS = Path(__file__).parent / 'dados'


def _json(caminho):
    with urllib.request.urlopen(URL + caminho, timeout=60) as r:
        return json.load(r)


def _tabela(bloco):
    return pd.DataFrame(bloco['dados'], columns=bloco['colunas'])


def baixar():
    bench = _tabela(_json('mercado/benchmarks.json'))
    precos = bench[['data', 'IBOV', 'USD']].set_index('data')
    cadastro = []
    for ticker in _json('indice.json')['ativos']:
        ativo = _json(f'ativos/{ticker}.json')
        painel = ativo['painel']
        if painel['classe'] != 'acao':
            continue
        cot = _tabela(ativo['cotacoes']).set_index('data')['fechamento_ajustado']
        precos[ticker] = cot
        cadastro.append({k: painel[k] for k in ('ticker', 'nome', 'setor', 'subsetor')})
    precos.index = pd.to_datetime(precos.index)
    precos.sort_index().to_csv(DADOS / 'precos_diarios.csv.gz', float_format='%.6g')
    pd.DataFrame(cadastro).to_csv(DADOS / 'acoes.csv', index=False)


def carregar():
    precos = pd.read_csv(DADOS / 'precos_diarios.csv.gz', index_col='data', parse_dates=['data'])
    return precos, pd.read_csv(DADOS / 'acoes.csv')


def retornos(precos, frequencia='D'):
    """Retornos simples. 'W' usa o último preço de cada semana (sexta ou o
    último pregão antes dela)."""
    if frequencia == 'W':
        precos = precos.resample('W-FRI').last()
    return precos.pct_change(fill_method=None).iloc[1:]


if __name__ == '__main__':
    baixar()
