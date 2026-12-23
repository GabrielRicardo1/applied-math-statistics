"""Categorical encoders written by hand: one-hot, ordinal and target encoding
with internal cross-fitting. Plus Cramér's V to measure the association
between two categorical variables."""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


class OneHot:
    """One 0/1 column per category. With drop_first=True, the first category
    seen in training becomes the reference and gets no column.

    The categories are fixed at fit time: in transform, an unseen category
    becomes all zeros and the column order does not depend on the batch."""

    def __init__(self, drop_first=True):
        self.drop_first = drop_first

    def fit(self, df):
        self.categories_ = {c: sorted(df[c].unique()) for c in df.columns}
        return self

    def feature_names(self):
        names = []
        for c, cats in self.categories_.items():
            kept = cats[1:] if self.drop_first else cats
            names += [f'{c}_{v}' for v in kept]
        return names

    def transform(self, df):
        blocks = []
        for c, cats in self.categories_.items():
            kept = cats[1:] if self.drop_first else cats
            values = df[c].to_numpy()
            blocks.append(np.column_stack([values == v for v in kept]).astype(float))
        return np.hstack(blocks)

    def fit_transform(self, df):
        return self.fit(df).transform(df)


class Ordinal:
    """Replaces each category with its position in a given order.

    Without a given order it uses alphabetical order, which is what
    scikit-learn's OrdinalEncoder does by default. A category outside the
    order becomes NaN."""

    def __init__(self, orders=None):
        self.orders = orders or {}

    def fit(self, df):
        self.orders_ = {c: list(self.orders.get(c, sorted(df[c].unique()))) for c in df.columns}
        return self

    def transform(self, df):
        cols = []
        for c, order in self.orders_.items():
            position = {v: i for i, v in enumerate(order)}
            cols.append(df[c].map(position).astype(float).to_numpy())
        return np.column_stack(cols)

    def fit_transform(self, df):
        return self.fit(df).transform(df)


def _smoothed_means(x, y, global_mean, m):
    """Target mean per category, shrunk toward the global mean.

    (sum + m * global_mean) / (n + m): a category with few rows stays close
    to the global mean, a category with many rows stays close to its own mean."""
    g = pd.DataFrame({'x': x, 'y': y}).groupby('x')['y'].agg(['sum', 'count'])
    return (g['sum'] + m * global_mean) / (g['count'] + m)


class TargetEncoding:
    """Replaces each category with the target mean in that category.

    In fit_transform on the training set, each row gets the mean computed on
    the other folds (cross-fitting), so the row's own target does not enter
    the value that describes it. In transform on new data, it uses the means
    from the whole training set. An unseen category gets the global mean."""

    def __init__(self, smoothing=10, folds=5, seed=0):
        self.smoothing = smoothing
        self.folds = folds
        self.seed = seed

    def fit(self, df, y):
        y = np.asarray(y, dtype=float)
        self.global_mean_ = y.mean()
        self.means_ = {c: _smoothed_means(df[c].to_numpy(), y, self.global_mean_, self.smoothing)
                       for c in df.columns}
        return self

    def transform(self, df):
        return np.column_stack([
            df[c].map(self.means_[c]).astype(float).fillna(self.global_mean_).to_numpy()
            for c in self.means_
        ])

    def fit_transform(self, df, y):
        y = np.asarray(y, dtype=float)
        self.fit(df, y)
        out = np.empty((len(df), df.shape[1]))
        fold = np.random.default_rng(self.seed).permutation(len(df)) % self.folds
        for k in range(self.folds):
            train, held_out = fold != k, fold == k
            mean = y[train].mean()
            for j, c in enumerate(df.columns):
                means = _smoothed_means(df[c].to_numpy()[train], y[train], mean, self.smoothing)
                out[held_out, j] = df[c].iloc[held_out].map(means).astype(float).fillna(mean).to_numpy()
        return out


def naive_target_encoding(df, y, smoothing=10):
    """The leaky version: each category's mean includes the target of the row
    itself. It is here only to show the problem."""
    y = np.asarray(y, dtype=float)
    return TargetEncoding(smoothing).fit(df, y).transform(df)


def cramers_v(a, b):
    """Cramér's V between two categorical variables: 0 for no association, 1 for
    complete association.

    V = sqrt(chi2 / (n * (min(rows, columns) - 1)))"""
    table = pd.crosstab(a, b)
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))
