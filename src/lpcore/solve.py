"""Single entry point: solve a LinearProgram with any of the available methods."""

from __future__ import annotations

import time

from .ipm import mehrotra_ipm
from .problem import LinearProgram, StandardForm
from .reference import solve_highs
from .result import LPResult, StandardFormSolution, Status
from .simplex import revised_simplex

METHODS = ("simplex", "ipm", "highs")


def solve(lp: LinearProgram, method: str = "simplex", **options) -> LPResult:
    """Solve ``lp``.

    method : "simplex" (two-phase revised simplex), "ipm" (Mehrotra
             predictor-corrector) or "highs" (reference solver).
    options: passed to the underlying solver, e.g. ``pricing="bland"``.
    """
    method = method.lower()
    if method.startswith("highs"):
        return solve_highs(lp, method=method, **options)

    t0 = time.perf_counter()
    sf = lp.to_standard_form()
    if method == "simplex":
        raw = revised_simplex(sf.c, sf.A, sf.b, **options)
    elif method in ("ipm", "interior-point"):
        raw = mehrotra_ipm(sf.c, sf.A, sf.b, **options)
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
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
