"""Preprocessing of the German Credit dataset and scoring with the saved model.

Command line:
    python credit.py examples/new_applications.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from neuron import Neuron

PROJECT_DIR = Path(__file__).parent
MODEL_PATH = PROJECT_DIR / 'model' / 'credit.json'


def load_dataset():
    df = pd.read_csv(PROJECT_DIR / 'data' / 'credit-g.csv')
    y = (df.pop('class') == 'bad').astype(int).to_numpy()   # 1 = bad payer
    return df, y


def fit_preprocessing(df_train):
    """Stores everything the preprocessing learns from the training set: one-hot columns, means and standard deviations."""
    numeric = df_train.select_dtypes('number').columns.tolist()
    columns = _one_hot(df_train, drop_first=True).columns.tolist()
    return {'numeric': numeric, 'columns': columns,
            'mean': df_train[numeric].mean().to_dict(),
            'std': df_train[numeric].std(ddof=0).to_dict()}


def apply_preprocessing(df, prep):
    # full one-hot, then keep only the training columns. With drop_first here, pandas would drop the
    # first category present in the batch, which in a small batch is not the one dropped in training.
    X = _one_hot(df).reindex(columns=prep['columns'], fill_value=0.0)
    for c in prep['numeric']:
        X[c] = (X[c] - prep['mean'][c]) / prep['std'][c]
    return X.to_numpy(dtype=float)


def _one_hot(df, drop_first=False):
    categorical = df.select_dtypes(exclude='number').columns
    return pd.get_dummies(df, columns=categorical, drop_first=drop_first, dtype=float)


def predict(df, path=MODEL_PATH):
    model, extras = Neuron.load(path)
    p = model.predict_proba(apply_preprocessing(df, extras['preprocessing']))
    return pd.DataFrame({
        'prob_bad': p.round(3),
        'decision': np.where(p >= extras['threshold'], 'reject', 'approve'),
    }, index=df.index)


def main():
    parser = argparse.ArgumentParser(description='Scores credit applications with the model trained in the notebook.')
    parser.add_argument('file', help='CSV with the same columns as the German Credit dataset, without the class column')
    args = parser.parse_args()
    applications = pd.read_csv(args.file).drop(columns='class', errors='ignore')
    print(pd.concat([applications[['purpose', 'credit_amount', 'duration']], predict(applications)], axis=1).to_string())


if __name__ == '__main__':
    main()
