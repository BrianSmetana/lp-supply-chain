"""Reference solutions from HiGHS (through scipy.optimize.linprog)."""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import linprog

from .problem import LinearProgram
from .result import LPResult, Status

_STATUS = {
    0: Status.OPTIMAL,
    1: Status.ITERATION_LIMIT,
    2: Status.INFEASIBLE,
    3: Status.UNBOUNDED,
    4: Status.NUMERICAL_ERROR,
}


def solve_highs(lp: LinearProgram, method: str = "highs", **options) -> LPResult:
    """Solve with HiGHS; ``method`` may be "highs", "highs-ds" (dual simplex) or "highs-ipm"."""
    sign = -1.0 if lp.maximize else 1.0
    t0 = time.perf_counter()
    res = linprog(
        sign * lp.c,
        A_ub=lp.A_ub if lp.n_ub else None,
        b_ub=lp.b_ub if lp.n_ub else None,
        A_eq=lp.A_eq if lp.n_eq else None,
        b_eq=lp.b_eq if lp.n_eq else None,
        bounds=lp.bounds,
        method=method,
        options=options or None,
    )
    elapsed = time.perf_counter() - t0
    out = LPResult(
        status=_STATUS.get(res.status, Status.NUMERICAL_ERROR),
        method=method,
        iterations=int(getattr(res, "nit", 0) or 0),
        solve_time=elapsed,
        message=str(res.message),
    )
    if out.status is Status.OPTIMAL:
        out.x = np.asarray(res.x, dtype=float)
        out.objective = lp.objective(out.x)
        out.duals_ub = sign * np.asarray(res.ineqlin.marginals, dtype=float) if lp.n_ub else np.zeros(0)
        out.duals_eq = sign * np.asarray(res.eqlin.marginals, dtype=float) if lp.n_eq else np.zeros(0)
        out.reduced_costs = sign * (np.asarray(res.lower.marginals) + np.asarray(res.upper.marginals))
    return out
