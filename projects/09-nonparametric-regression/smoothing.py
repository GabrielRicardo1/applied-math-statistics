"""LOWESS written by hand and the choice of the window width by cross-validation.

For each point where the curve is wanted, the idea is: take the k nearest
neighbors (k = frac * n), give more weight to the closest ones (tricube
weight) and fit a straight line with them only. The curve is the union of
these local lines. The robustness iterations redo the fit giving less weight
to points with a large residual, so that an outlier does not pull the curve."""

import numpy as np


def _tricube(u):
    u = np.clip(np.abs(u), 0, 1)
    return (1 - u ** 3) ** 3


def _bisquare(u):
    u = np.clip(np.abs(u), 0, 1)
    return (1 - u ** 2) ** 2


def _local_line(x, y, weights, x0):
    """Weighted least squares of y on (1, x), evaluated at x0."""
    total = weights.sum()
    mx = (weights * x).sum() / total
    my = (weights * y).sum() / total
    var = (weights * (x - mx) ** 2).sum()
    if var <= 1e-12 * total:  # all neighbors at the same x: keep the mean
        return my
    slope = (weights * (x - mx) * (y - my)).sum() / var
    return my + slope * (x0 - mx)


def lowess(x, y, frac=2 / 3, iterations=3, x_eval=None):
    """LOWESS curve of y on x. Returns the fitted values at x_eval
    (by default, at the x values themselves)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    k = max(int(frac * n + 1e-10), 2)
    robustness = np.ones(n)

    def fit(points):
        output = np.empty(len(points))
        for i, x0 in enumerate(points):
            dist = np.abs(x - x0)
            radius = np.partition(dist, k - 1)[k - 1]
            weights = _tricube(dist / radius) * robustness if radius > 0 else (dist == 0) * robustness
            if weights.sum() == 0:  # window too small: plain mean of the k neighbors
                weights = (dist <= radius).astype(float)
            output[i] = _local_line(x, y, weights, x0)
        return output

    for _ in range(iterations):
        residual = y - fit(x)
        scale = np.median(np.abs(residual))
        if scale == 0:
            break
        robustness = _bisquare(residual / (6 * scale))

    return fit(x if x_eval is None else np.asarray(x_eval, dtype=float))


def cv_error(x, y, frac, folds=5, iterations=3):
    """Out-of-sample mean squared error over k interleaved folds: each point
    is predicted by a curve that has not seen it."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x)
    errors = []
    for d in range(folds):
        test = order[d::folds]
        train = np.setdiff1d(order, test)
        predicted = lowess(x[train], y[train], frac, iterations, x_eval=x[test])
        errors.append((y[test] - predicted) ** 2)
    return float(np.concatenate(errors).mean())
