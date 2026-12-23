"""Monta a curva de juros prefixada em prazos fixos a partir dos dados públicos do Tesouro Direto.

Uso:
    python curva_juros.py            baixa o histórico e grava dados/curva_prefixada.csv
"""
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = ('https://www.tesourotransparente.gov.br/ckan/dataset/df56aa42-484a-4a59-8184-7676580c81e3/'
       'resource/796d2059-14e9-44e3-80c9-2d9e30b405c1/download/PrecoTaxaTesouroDireto.csv')
PASTA = Path(__file__).parent / 'dados'
PRAZOS = [1, 2, 3, 4, 5, 7, 9]   # anos
TITULOS = ['Tesouro Prefixado', 'Tesouro Prefixado com Juros Semestrais']


def baixar(destino=PASTA / 'PrecoTaxaTesouroDireto.csv'):
    if not destino.exists():
        urllib.request.urlretrieve(URL, destino)
    return destino


def montar_curva(arquivo):
    df = pd.read_csv(arquivo, sep=';', decimal=',')
    df = df[df['Tipo Titulo'].isin(TITULOS)].copy()
    df['data'] = pd.to_datetime(df['Data Base'], dayfirst=True)
    df['prazo'] = (pd.to_datetime(df['Data Vencimento'], dayfirst=True) - df['data']).dt.days / 365.25
    df = df[(df['prazo'] > 0.05) & (df['Taxa Compra Manha'] > 0)]

    linhas = {}
    for dia, grupo in df.groupby('data'):
        grupo = grupo.sort_values('prazo')
        # só dias com títulos cobrindo de 1 a 9 anos: interpolar sim, extrapolar não
        if grupo['prazo'].min() <= PRAZOS[0] and grupo['prazo'].max() >= PRAZOS[-1]:
            linhas[dia] = np.interp(PRAZOS, grupo['prazo'], grupo['Taxa Compra Manha'])
    curva = pd.DataFrame.from_dict(linhas, orient='index', columns=[f'{p}a' for p in PRAZOS])
    curva.index.name = 'data'
    return curva.sort_index()


if __name__ == '__main__':
    curva = montar_curva(baixar())
    curva.to_csv(PASTA / 'curva_prefixada.csv', float_format='%.4f')
    print(f'{len(curva)} dias, de {curva.index.min():%d/%m/%Y} a {curva.index.max():%d/%m/%Y}')
