"""Preparo da base German Credit e previsão com o modelo salvo.

Uso no terminal:
    python credito.py exemplos/novos_pedidos.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neuronio import Neuronio

PASTA = Path(__file__).parent
MODELO = PASTA / 'modelo' / 'credito.json'


def carregar_base():
    df = pd.read_csv(PASTA / 'dados' / 'credit-g.csv')
    y = (df.pop('class') == 'bad').astype(int).to_numpy()   # 1 = mau pagador
    return df, y


def ajustar_preparo(df_treino):
    """Guarda tudo que o preparo aprende com o treino: colunas do one-hot, médias e desvios."""
    numericas = df_treino.select_dtypes('number').columns.tolist()
    colunas = _one_hot(df_treino, drop_first=True).columns.tolist()
    return {'numericas': numericas, 'colunas': colunas,
            'media': df_treino[numericas].mean().to_dict(),
            'desvio': df_treino[numericas].std(ddof=0).to_dict()}


def aplicar_preparo(df, preparo):
    # one-hot completo e depois só as colunas do treino. Com drop_first aqui, o pandas tiraria a
    # primeira categoria presente no lote, que num lote pequeno não é a mesma tirada no treino.
    X = _one_hot(df).reindex(columns=preparo['colunas'], fill_value=0.0)
    for c in preparo['numericas']:
        X[c] = (X[c] - preparo['media'][c]) / preparo['desvio'][c]
    return X.to_numpy(dtype=float)


def _one_hot(df, drop_first=False):
    categoricas = df.select_dtypes(exclude='number').columns
    return pd.get_dummies(df, columns=categoricas, drop_first=drop_first, dtype=float)


def prever(df, caminho=MODELO):
    modelo, extras = Neuronio.carregar(caminho)
    p = modelo.predict_proba(aplicar_preparo(df, extras['preparo']))
    return pd.DataFrame({
        'prob_mau_pagador': p.round(3),
        'decisao': np.where(p >= extras['limiar'], 'recusar', 'aprovar'),
    }, index=df.index)


def main():
    parser = argparse.ArgumentParser(description='Classifica pedidos de crédito com o modelo treinado no notebook.')
    parser.add_argument('arquivo', help='CSV com as mesmas colunas da base German Credit, sem a coluna class')
    args = parser.parse_args()
    pedidos = pd.read_csv(args.arquivo).drop(columns='class', errors='ignore')
    print(pd.concat([pedidos[['purpose', 'credit_amount', 'duration']], prever(pedidos)], axis=1).to_string())


if __name__ == '__main__':
    main()
