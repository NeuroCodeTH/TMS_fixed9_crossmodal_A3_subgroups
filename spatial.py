"""Blockwise singleton Moran spectral randomization (Wagner & Dray, 2015).

Use a shared sign pattern for all participants on a common set of parcels.
Each block keeps its mean and power at every Moran eigenvector. Since the
means are retained, the null distribution need not be centered at zero.
"""
import numpy as np
from scipy.linalg import helmert
from scipy.spatial.distance import cdist
from reference import COORDS


def unit(rows):
    x = np.atleast_2d(np.asarray(rows, float))
    x = x - x.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm <= 1e-12) or not np.isfinite(norm).all():
        raise ValueError("Constant or invalid map on the chosen ROI support.")
    return x / norm


def fisher(r):
    return np.arctanh(np.clip(r, -1 + 1e-12, 1 - 1e-12))


def tails(observed, null):
    """Two-sided equal-tail Monte Carlo p. Works for arbitrary nonzero null centers."""
    null = np.asarray(null, float)
    lo = np.count_nonzero(null <= observed + 1e-12, axis=0)
    hi = np.count_nonzero(null >= observed - 1e-12, axis=0)
    return np.minimum(1., 2. * (1. + np.minimum(lo, hi)) / (len(null) + 1.))


def moran_basis(geometry):
    # Inverse Euclidean distances between 1 mm MNI parcel centroids within each block.
    # Helmert contrasts remove ONLY the constant, even when W has extra zero eigenvalues.
    xyz = geometry[COORDS].to_numpy(float)
    block = geometry.block.to_numpy()
    axes = []
    for name in np.unique(block):
        idx = np.flatnonzero(block == name)
        if len(idx) < 2:
            continue
        d = cdist(xyz[idx], xyz[idx])
        np.fill_diagonal(d, np.inf)
        if np.any(d <= 0):
            raise ValueError("Coincident centroids in Moran weights.")
        q = helmert(len(idx), full=False).T
        _, vectors = np.linalg.eigh(q.T @ (1. / d) @ q)
        sub = np.zeros((len(block), len(idx) - 1))
        sub[idx, :] = q @ vectors
        axes.append(sub)
    return np.column_stack(axes)


def spatial_null(x, y, geometry, draws, rng):
    """Return observed r and B x n null r. Equivalent to randomizing Y in parcel space."""
    x, y = unit(x), unit(y)
    if x.shape != y.shape or x.shape[1] != len(geometry):
        raise ValueError("Spatial arrays must have identical support and ordering.")
    basis = moran_basis(geometry)
    terms = (x @ basis) * (y @ basis)
    observed = np.sum(x * y, axis=1)
    offset = observed - terms.sum(axis=1)  # projection onto block constants
    null = np.empty((draws, len(observed)))
    for start in range(0, draws, 512):
        k = min(512, draws - start)
        signs = rng.integers(0, 2, size=(k, basis.shape[1]), dtype=np.int8) * 2 - 1
        null[start:start + k] = signs.astype(float) @ terms.T + offset
    return np.clip(observed, -1., 1.), np.clip(null, -1., 1.)


def group_spatial(x, y, geometry, draws, rng):
    """Paired map alignment, patient bootstrap and permutation of patient identities."""
    r, null = spatial_null(x, y, geometry, draws, rng)
    n = len(r)
    z = fisher(r)
    zbar = z.mean()
    null_z = fisher(null).mean(axis=1)
    boot = np.empty(draws)
    matched = np.empty(draws)
    matrix = fisher(unit(x) @ unit(y).T)
    for start in range(0, draws, 512):
        k = min(512, draws - start)
        boot[start:start + k] = z[rng.integers(n, size=(k, n))].mean(axis=1)
        order = rng.permuted(np.broadcast_to(np.arange(n), (k, n)), axis=1)
        matched[start:start + k] = matrix[np.arange(n), order].mean(axis=1)
    ci = np.tanh(np.quantile(boot, [.025, .975]))
    offdiag = matrix[~np.eye(n, dtype=bool)].mean()
    result = dict(estimate=np.tanh(zbar), ci95_low=ci[0], ci95_high=ci[1],
                  mean_fisher_z=zbar, median_r=np.median(r), n_positive=int((r > 0).sum()),
                  p_primary=tails(zbar, null_z), spatial_null_mean_z=null_z.mean(),
                  unmatched_mean_z=offdiag, paired_minus_unpaired_z=zbar - offdiag,
                  p_identity_perm=tails(zbar, matched))
    return result, r, tails(r, null)
