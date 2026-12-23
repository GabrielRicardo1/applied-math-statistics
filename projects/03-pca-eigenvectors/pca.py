"""PCA from the covariance matrix, with NumPy eigenvalues and eigenvectors."""
import numpy as np


class PCA:
    def __init__(self, n_components=None, standardize=True):
        self.n_components = n_components
        self.standardize = standardize

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean = X.mean(axis=0)
        self.scale = X.std(axis=0, ddof=1) if self.standardize else np.ones(X.shape[1])
        Z = (X - self.mean) / self.scale
        cov = Z.T @ Z / (len(Z) - 1)
        # eigh: for a symmetric matrix, real eigenvalues and orthonormal eigenvectors (in ascending order)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.clip(eigenvalues[order], 0, None)   # the "zeros" come out as -1e-15
        eigenvectors = eigenvectors[:, order]
        # the sign of an eigenvector is arbitrary; I make the largest entry of each one positive
        signs = np.sign(eigenvectors[np.abs(eigenvectors).argmax(axis=0), range(eigenvectors.shape[1])])
        eigenvectors = eigenvectors * signs
        k = self.n_components or X.shape[1]
        self.covariance = cov
        self.eigenvalues = eigenvalues
        self.explained_variance = eigenvalues / eigenvalues.sum()
        self.components = eigenvectors[:, :k]
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean) / self.scale @ self.components

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, scores):
        return scores @ self.components.T * self.scale + self.mean

    def n_for(self, fraction):
        """How many components are needed to explain the requested fraction of the variance."""
        return int(np.searchsorted(np.cumsum(self.explained_variance), fraction - 1e-12) + 1)
