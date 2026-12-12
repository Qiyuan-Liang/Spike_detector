"""Exact circular Pearson correlations for repeated shift-null evaluation."""

import numpy as np
from scipy.fft import rfft, irfft


def circular_pearson_lookup(a, b):
    """Entry k equals corr(a, roll(b, k)), to floating-point precision.

    Inputs are the already pairwise-finite vectors used by the existing null.
    Ranking before this function gives the equivalent Spearman lookup because
    circular shifts preserve ranks, means and variances.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or b.shape != a.shape or not len(a):
        raise ValueError('Circular correlation requires equal nonempty 1-D vectors.')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Apply the existing paired finite mask before lookup.')
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return np.full(len(a), np.nan)
    a, b = a - a.mean(), b - b.mean()
    scale = np.sqrt(np.sum(a*a) * np.sum(b*b))
    return np.clip(irfft(rfft(a) * np.conj(rfft(b)), n=len(a)) / scale, -1, 1)
