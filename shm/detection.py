"""Novelty detection - how unusual is a feature vector against the healthy baseline?"""

import numpy as np
from scipy.stats import f as f_dist

class BaselineModel:
    """Gaussian model of the healthy condition, scored by Mahalanobis distance."""

    def __init__(self, columns, ridge=1e-12):
        self.columns = list(columns)
        self.ridge = ridge

    def fit(self, frame):
        X = frame[self.columns].to_numpy(dtype=float)
        self.mean_ = X.mean(axis=0)

        cov = np.atleast_2d(np.cov(X, rowvar=False))
        # features here are strongly correlated, so the covariance can be close
        # to singular - a tiny ridge keeps the inverse well behaved
        cov += self.ridge * np.eye(len(self.columns))

        self.inv_cov_ = np.linalg.inv(cov)
        self.n_ = len(X)
        return self

    def distance(self, frame):
        """Squared Mahalanobis distance of every row from the healthy centre."""
        d = frame[self.columns].to_numpy(dtype=float) - self.mean_
        return np.einsum("ij,jk,ik->i", d, self.inv_cov_, d)

    def threshold(self, alpha=0.01):
        """Limit for a new record scored against an *estimated* baseline.

        The chi-square limit assumes the healthy mean and covariance are known
        exactly. They are not - they come from n records - so the correct
        reference is a scaled F, which is a good deal looser when n is small.
        """
        n, p = self.n_, len(self.columns)
        scale = p * (n + 1) * (n - 1) / (n * (n - p))
        return scale * f_dist.ppf(1 - alpha, p, n - p)