"""Single entry point: solve a LinearProgram with any of the available methods."""

from __future__ import annotations

import time

import scipy.sparse as sp

from .ipm import mehrotra_ipm
from .problem import LinearProgram, StandardForm
from .reference import solve_highs
from .result import LPResult, StandardFormSolution, Status
from .scaling import geometric_scaling, scale_matrix
from .simplex import revised_simplex

METHODS = ("simplex", "cpp", "ipm", "highs")
MAX_DENSE_ENTRIES = 50_000_000   # ~400 MB of float64
# Scaling is on by default where it helped on Netlib: the C++ simplex (with
# its Harris ratio test) and the interior-point method. The dense Python
# simplex, a textbook reference with an explicit inverse, did better unscaled.
DEFAULT_SCALE = {"simplex": False, "cpp": True, "ipm": True, "interior-point": True}


def solve(lp: LinearProgram, method: str = "simplex", *, scale: bool | None = None, **options) -> LPResult:
    """Solve ``lp``.

    method : "simplex" (dense Python revised simplex), "cpp" (sparse C++
             revised simplex), "ipm" (Mehrotra predictor-corrector) or
             "highs" (reference solver).
    scale  : solve a row- and column-scaled copy of the standard form and map
             the answer back (see ``lpcore.scaling``). None (default) uses
             ``DEFAULT_SCALE``: on for "cpp" and "ipm", off for "simplex".
             Ignored for HiGHS, which scales internally. Turn it off to study
             the textbook behaviour of a pivoting rule on the problem as written.
    options: passed to the underlying solver, e.g. ``pricing="bland"``.
    """
    method = method.lower()
    if method.startswith("highs"):
        return solve_highs(lp, method=method, **options)

    if method not in ("simplex", "cpp", "ipm", "interior-point"):
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    if scale is None:
        scale = DEFAULT_SCALE[method]
    t0 = time.perf_counter()
    sf = lp.to_standard_form()
    c, A, b = sf.c, sf.A, sf.b
    row_scale = col_scale = None
    if scale and A.shape[0] and A.shape[1]:
        row_scale, col_scale = geometric_scaling(A)
        A, b, c = scale_matrix(A, row_scale, col_scale), row_scale * b, col_scale * c
    if method == "cpp":
        from .cpp import cpp_simplex  # sparse all the way: no densifying
        raw = cpp_simplex(c, A, b, **options)
    else:
        raw = _dense_solve(method, c, A, b, options)
    if row_scale is not None:
        _unscale(raw, row_scale, col_scale)
    return _to_original(lp, sf, raw, method, time.perf_counter() - t0)


def _unscale(raw: StandardFormSolution, r, s) -> None:
    """Map a solution of the scaled problem (R A C, R b, C c) back to the original."""
    if raw.x is not None:
        raw.x = s * raw.x
    if raw.y is not None and len(raw.y) == len(r):
        raw.y = r * raw.y
    if raw.s is not None:
        raw.s = raw.s / s
    if raw.ray is not None:
        raw.ray = s * raw.ray


def _dense_solve(method: str, c, A, b, options) -> StandardFormSolution:
    if sp.issparse(A):
        # The reference solvers are dense; refuse sizes that would exhaust memory.
        if A.shape[0] * A.shape[1] > MAX_DENSE_ENTRIES:
            raise MemoryError(
                f"standard form is {A.shape[0]} x {A.shape[1]}; too large for the dense "
                f"'{method}' solver (limit {MAX_DENSE_ENTRIES:,} entries). Use method='highs'."
            )
        A = A.toarray()
    if method == "simplex":
        return revised_simplex(c, A, b, **options)
    return mehrotra_ipm(c, A, b, **options)


def _to_original(lp: LinearProgram, sf: StandardForm, raw: StandardFormSolution,
                 method: str, elapsed: float) -> LPResult:
    res = LPResult(
        status=raw.status,
        method=method,
        iterations=raw.iterations,
        solve_time=elapsed,
        message=raw.message,
        raw=raw,
    )
    if raw.status is not Status.OPTIMAL:
        return res
    res.x = sf.recover_x(raw.x)
    res.objective = lp.objective(res.x)
    # Standard-form duals are derivatives of the (minimised) objective w.r.t. b;
    # rows keep their order (inequalities first, then equalities).
    y = sf.sign * raw.y
    res.duals_ub = y[: lp.n_ub]
    res.duals_eq = y[lp.n_ub : lp.n_ub + lp.n_eq]
    res.reduced_costs = lp.c - lp.A_ub.T @ res.duals_ub - lp.A_eq.T @ res.duals_eq
    return res
