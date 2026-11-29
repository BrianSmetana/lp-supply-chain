"""Wrapper for the sparse C++ revised simplex (extension module lpcore._cpp).

Build it with an editable install from the project root (needs CMake and a C++
compiler):

    pip install -e .[dev]

The C++ solver works on the same standard form as the Python reference
(``revised_simplex``) and follows the same pivoting rules, but stores A
sparse (CSC) and replaces the explicit basis inverse with a sparse LU
factorisation plus eta updates.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .result import StandardFormSolution, Status

try:
    from . import _cpp
    AVAILABLE = True
    IMPORT_ERROR: Exception | None = None
except ImportError as err:  # extension not built
    _cpp = None
    AVAILABLE = False
    IMPORT_ERROR = err

_STATUS = {
    0: Status.OPTIMAL,
    1: Status.INFEASIBLE,
    2: Status.UNBOUNDED,
    3: Status.ITERATION_LIMIT,
    4: Status.NUMERICAL_ERROR,
}


def _require() -> None:
    if not AVAILABLE:
        raise ImportError(f"lpcore._cpp is not built ({IMPORT_ERROR}); run `pip install -e .` "
                          "with CMake and a C++ compiler available")


def _csc(A) -> sp.csc_array:
    A = sp.csc_array(A, dtype=float)
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    return A


def cpp_simplex(
    c,
    A,
    b,
    *,
    pricing: str = "devex",
    price: str = "auto",
    tol: float = 1e-9,
    feas_tol: float = 1e-7,
    max_iter: int | None = None,
    refactor_every: int = 50,
    bland_after: int = 50,
    algorithm: str = "dual",
) -> StandardFormSolution:
    """Solve min c'x s.t. Ax = b, x >= 0 with the C++ sparse revised simplex.

    pricing: "devex" (default; Devex reference weights with reduced costs
    updated from the pivot row), "dantzig" (fresh duals every iteration,
    identical pivots to the Python reference) or "bland".
    price: how Devex forms the pivot row: "row" (row-wise from a CSR copy of
    A, touching only rows where e_r'B^-1 is nonzero), "column" (one dot
    product per column) or "auto" (per iteration, whichever touches fewer
    matrix entries).
    algorithm: "dual" (default; dual simplex
    with dual steepest-edge pricing and cost shifting, finished by a primal
    clean-up pass on the true costs; ``pricing`` applies to that pass; falls
    back to a fresh primal solve after a numerical failure) or "primal"
    (two-phase primal simplex).
    """
    _require()
    if pricing not in ("dantzig", "bland", "devex"):
        raise ValueError("pricing must be 'dantzig', 'bland' or 'devex'")
    if price not in ("auto", "column", "row"):
        raise ValueError("price must be 'auto', 'column' or 'row'")
    if algorithm not in ("primal", "dual"):
        raise ValueError("algorithm must be 'primal' or 'dual'")
    A = _csc(A)
    m, n = A.shape
    out = _cpp.simplex(
        m, n, A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data,
        np.asarray(b, dtype=float), np.asarray(c, dtype=float),
        pricing=pricing, price=price, tol=tol, feas_tol=feas_tol,
        max_iter=-1 if max_iter is None else int(max_iter),
        refactor_every=refactor_every, bland_after=bland_after, algorithm=algorithm,
    )
    stats = {k: out[k] for k in ("refactorizations", "basis_repairs", "restarts", "perturbations", "pivot_mismatches", "pricing_fallbacks",
                                 "dual_iterations", "cost_shifts", "dual_fallback", "time_factor", "time_solve",
                                 "time_pricing", "time_total",
                                 "price_rowwise", "price_columnwise", "avg_rho_density")}
    return StandardFormSolution(
        _STATUS[out["status"]],
        x=out["x"],
        y=out["y"],
        s=out["s"],
        iterations=int(out["iterations"]),
        message=out["message"],
        basis=out["basis"],
        ray=out["ray"] if out["ray"].size else None,
        stats=stats,
    )


def lu_solve(B, rhs) -> tuple[np.ndarray, np.ndarray, int]:
    """Factor square B with the C++ sparse LU; return (B^-1 rhs, B^-T rhs, nnz(L)+nnz(U))."""
    _require()
    B = _csc(B)
    x, y, nnz = _cpp.lu_solve(B.shape[0], B.indptr.astype(np.int32), B.indices.astype(np.int32),
                              B.data, np.asarray(rhs, dtype=float))
    return x, y, nnz
