"""Previsão da volatilidade do BOVA11 para o próximo pregão, com o Transformer
treinado no notebook e o HAR ao lado como referência.

    python prever_volatilidade.py              # usa dados/bova11.csv
    python prever_volatilidade.py --atualizar  # baixa as cotações mais recentes do Lastro
"""

import argparse
from pathlib import Path

import numpy as np

import transformer as tf
import volatilidade as vol

MODELO = Path(__file__).parent / 'modelo' / 'vol_bova11.pt'


def prever(cotacoes):
    modelo, extras = tf.carregar(MODELO)
    base = vol.montar_base(cotacoes)
    lv = base['log_var'].to_numpy()
    w = extras['janela']
    janela = ((lv[-w:] - extras['media']) / extras['desvio']).astype(np.float32).reshape(1, w, 1)
    p_tf = tf.prever(modelo, janela)[0] * extras['desvio'] + extras['media']
    har = vol.HAR()
    har.coef_ = np.array(extras['coef_har'])
    p_har = har.predict(vol.atributos_har(lv)[-1:])[0]
    return {
        'ultimo_pregao': base['data'].iloc[-1].date(),
        'vol_hoje': vol.vol_anual(lv[-1]),
        'vol_ewma': vol.vol_anual(vol.ewma(lv)[-1]),
        'transformer': vol.vol_anual(p_tf),
        'har': vol.vol_anual(p_har),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--atualizar', action='store_true', help='baixa as cotações mais recentes do Lastro')
    args = p.parse_args()
    if args.atualizar:
        cotacoes = vol.baixar_cotacoes('BOVA11', vol.DADOS / 'bova11.csv')
    else:
        cotacoes = vol.carregar('BOVA11')
    r = prever(cotacoes)
    print(f"último pregão: {r['ultimo_pregao']}")
    print(f"volatilidade do dia (Parkinson): {r['vol_hoje']:.1%} ao ano")
    print('previsão para o próximo pregão:')
    print(f"  Transformer {r['transformer']:.1%}")
    print(f"  HAR         {r['har']:.1%}")
    print(f"  EWMA        {r['vol_ewma']:.1%}")


if __name__ == '__main__':
    main()
