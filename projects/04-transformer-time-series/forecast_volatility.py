"""BOVA11 volatility forecast for the next session, with the Transformer
trained in the notebook and the HAR model next to it as a benchmark.

    python forecast_volatility.py           # uses data/bova11.csv
    python forecast_volatility.py --update  # downloads the latest quotes from Lastro
"""

import argparse
from pathlib import Path

import numpy as np

import transformer as tf
import volatility as vol

MODEL_PATH = Path(__file__).parent / 'model' / 'vol_bova11.pt'


def forecast(quotes):
    model, extras = tf.load(MODEL_PATH)
    dataset = vol.build_dataset(quotes)
    lv = dataset['log_var'].to_numpy()
    w = extras['window']
    window = ((lv[-w:] - extras['mean']) / extras['std']).astype(np.float32).reshape(1, w, 1)
    p_tf = tf.predict(model, window)[0] * extras['std'] + extras['mean']
    har = vol.HAR()
    har.coef_ = np.array(extras['har_coef'])
    p_har = har.predict(vol.har_features(lv)[-1:])[0]
    return {
        'last_session': dataset['data'].iloc[-1].date(),
        'vol_today': vol.annualized_vol(lv[-1]),
        'ewma': vol.annualized_vol(vol.ewma(lv)[-1]),
        'transformer': vol.annualized_vol(p_tf),
        'har': vol.annualized_vol(p_har),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--update', action='store_true', help='download the latest quotes from Lastro')
    args = p.parse_args()
    if args.update:
        quotes = vol.download_quotes('BOVA11', vol.DATA_DIR / 'bova11.csv')
    else:
        quotes = vol.load('BOVA11')
    r = forecast(quotes)
    print(f"last session: {r['last_session']}")
    print(f"volatility of the day (Parkinson): {r['vol_today']:.1%} annualized")
    print('forecast for the next session:')
    print(f"  Transformer {r['transformer']:.1%}")
    print(f"  HAR         {r['har']:.1%}")
    print(f"  EWMA        {r['ewma']:.1%}")


if __name__ == '__main__':
    main()
