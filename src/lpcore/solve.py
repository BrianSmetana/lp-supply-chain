"""Single entry point: solve a LinearProgram with any of the available methods."""

from __future__ import annotations

import time

import scipy.sparse as sp

from .ipm import mehrotra_ipm
from .problem import LinearProgram, StandardForm
from .reference import solve_highs
from .result import LPResult, StandardFormSolution, Status
from .simplex import revised_simplex

METHODS = ("simplex", "cpp", "ipm", "highs")
MAX_DENSE_ENTRIES = 50_000_000   # ~400 MB of float64


def solve(lp: LinearProgram, method: str = "simplex", **options) -> LPResult:
    """Solve ``lp``.

    method : "simplex" (dense Python revised simplex), "cpp" (sparse C++
             revised simplex), "ipm" (Mehrotra predictor-corrector) or
             "highs" (reference solver).
    options: passed to the underlying solver, e.g. ``pricing="bland"``.
    """
    method = method.lower()
    if method.startswith("highs"):
        return solve_highs(lp, method=method, **options)

    if method not in ("simplex", "cpp", "ipm", "interior-point"):
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    t0 = time.perf_counter()
    sf = lp.to_standard_form()
    if method == "cpp":
        from .cpp import cpp_simplex  # sparse all the way: no densifying
        raw = cpp_simplex(sf.c, sf.A, sf.b, **options)
        return _to_original(lp, sf, raw, method, time.perf_counter() - t0)
    A = sf.A
    if sp.issparse(A):
        # The reference solvers are dense; refuse sizes that would exhaust memory.
        if A.shape[0] * A.shape[1] > MAX_DENSE_ENTRIES:
            raise MemoryError(
                f"standard form is {A.shape[0]} x {A.shape[1]}; too large for the dense "
                f"'{method}' solver (limit {MAX_DENSE_ENTRIES:,} entries). Use method='highs'."
            )
        A = A.toarray()
    if method == "simplex":
        raw = revised_simplex(sf.c, A, sf.b, **options)
    else:
        raw = mehrotra_ipm(sf.c, A, sf.b, **options)
    return _to_original(lp, sf, raw, method, time.perf_counter() - t0)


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
