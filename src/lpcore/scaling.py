"""Row and column scaling of a standard-form LP.

Badly scaled models (coefficients spanning 10^7 or more, common in Netlib)
make simplex pivots and interior-point systems numerically fragile. Scaling
solves an equivalent problem instead:

    min (C c)'z   s.t.   (R A C) z = R b,   z >= 0,     R = diag(r), C = diag(s)

and maps the answer back:

    x = C z,    y = R y',    reduced costs = s' / C.

The factors come from iterative geometric-mean scaling: alternately divide
each row, then each column, by the geometric mean of its largest and smallest
nonzero magnitudes, until the spread max|a| / min|a| stops improving. A final
pass makes every column's largest entry 1 (equilibration). All factors are
rounded to powers of two, so scaling introduces no rounding error of its own.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _row_extremes(M: sp.csr_array) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row max and min of the stored (positive) entries, and which rows are nonempty."""
    nonempty = np.diff(M.indptr) > 0
    starts = M.indptr[:-1][nonempty]
    hi = np.ones(M.shape[0])
    lo = np.ones(M.shape[0])
    if M.nnz:
        hi[nonempty] = np.maximum.reduceat(M.data, starts)
        lo[nonempty] = np.minimum.reduceat(M.data, starts)
    return hi, lo, nonempty


def _spread(M) -> float:
    return float(M.data.max() / M.data.min()) if M.nnz else 1.0


def geometric_scaling(A, passes: int = 10, improvement: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    """Row factors r and column factors s (powers of two) for the matrix A."""
    M = sp.csr_array(A, dtype=float, copy=True)
    M.data = np.abs(M.data)
    M.eliminate_zeros()
    m, n = M.shape
    r, s = np.ones(m), np.ones(n)
    spread = _spread(M)
    for _ in range(passes):
        hi, lo, rows = _row_extremes(M)
        fr = np.ones(m)
        fr[rows] = 1.0 / np.sqrt(hi[rows] * lo[rows])
        M = sp.csr_array(sp.diags_array(fr) @ M)
        r *= fr
        hi, lo, cols = _row_extremes(sp.csr_array(M.T))
        fc = np.ones(n)
        fc[cols] = 1.0 / np.sqrt(hi[cols] * lo[cols])
        M = sp.csr_array(M @ sp.diags_array(fc))
        s *= fc
        new_spread = _spread(M)
        if new_spread > improvement * spread:
            break
        spread = new_spread
    hi, _, cols = _row_extremes(sp.csr_array(M.T))     # equilibrate columns: max |a_ij| = 1
    s[cols] /= hi[cols]
    return 2.0 ** np.round(np.log2(r)), 2.0 ** np.round(np.log2(s))


def scale_matrix(A, r: np.ndarray, s: np.ndarray):
    """R A C, keeping A's storage type (dense stays dense, sparse stays sparse)."""
    if sp.issparse(A):
        return sp.csr_array(sp.diags_array(r) @ A @ sp.diags_array(s))
    return np.asarray(A) * r[:, None] * s[None, :]
