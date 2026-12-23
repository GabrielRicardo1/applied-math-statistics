from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA as PCA_sklearn
from sklearn.preprocessing import StandardScaler

from pca import PCA

data = pd.read_csv(Path(__file__).parent / 'data' / 'lung_cell_lines.csv', index_col=0).to_numpy(dtype=float)


def test_explained_variance_matches_sklearn():
    mine = PCA(standardize=False).fit(data)
    sk = PCA_sklearn().fit(data)
    assert np.allclose(mine.explained_variance[:len(sk.explained_variance_ratio_)], sk.explained_variance_ratio_)


def test_projection_matches_sklearn_up_to_sign():
    # StandardScaler divides by the ddof=0 standard deviation; my class uses ddof=1
    Z = StandardScaler().fit_transform(data) * np.sqrt((len(data) - 1) / len(data))
    mine = PCA(n_components=5).fit_transform(data)
    sk = PCA_sklearn(n_components=5).fit_transform(Z)
    assert np.allclose(np.abs(mine), np.abs(sk))


def test_eigenvectors_are_orthonormal():
    V = PCA().fit(data).components
    assert np.allclose(V.T @ V, np.eye(V.shape[1]))


def test_fewer_samples_than_variables_gives_zero_eigenvalues():
    # 40 rows and 49 columns: rank 39, so 10 eigenvalues are zero
    m = PCA().fit(data)
    assert (m.eigenvalues < 1e-9 * m.eigenvalues[0]).sum() == 10


def test_reconstruction_with_all_components():
    m = PCA().fit(data)
    assert np.allclose(m.inverse_transform(m.transform(data)), data)


def test_n_for():
    m = PCA()
    m.explained_variance = np.array([0.5, 0.3, 0.15, 0.05])
    assert m.n_for(0.8) == 2
    assert m.n_for(0.81) == 3
