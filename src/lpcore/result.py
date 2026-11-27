"""Result containers shared by every solver."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class Status(str, Enum):
    OPTIMAL = "optimal"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    ITERATION_LIMIT = "iteration_limit"
    NUMERICAL_ERROR = "numerical_error"


@dataclass
class StandardFormSolution:
    """Raw output of a solver working on  min c'x  s.t.  Ax = b, x >= 0.

    x : primal point (length N)
    y : equality-row duals (length m), so that s = c - A'y
    s : reduced costs (length N)
    ray : for UNBOUNDED, a direction d >= 0 with Ad = 0 and c'd < 0 (simplex only)
    """

    status: Status
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    s: np.ndarray | None = None
    iterations: int = 0
    message: str = ""
    basis: np.ndarray | None = None
    ray: np.ndarray | None = None
    stats: dict | None = None   # solver-specific timings and counters


@dataclass
class LPResult:
    """Solution of a LinearProgram, expressed in the user's original variables.

    Sign conventions match scipy.optimize.linprog / HiGHS: each dual is the
    derivative of the optimal objective with respect to the matching
    right-hand side, so for a minimisation duals_ub <= 0.
    """

    status: Status
    method: str
    x: np.ndarray | None = None
    objective: float | None = None
    duals_ub: np.ndarray | None = None
    duals_eq: np.ndarray | None = None
    reduced_costs: np.ndarray | None = None
    iterations: int = 0
    solve_time: float = 0.0
    message: str = ""
    raw: StandardFormSolution | None = field(default=None, repr=False)

    @property
    def success(self) -> bool:
        return self.status is Status.OPTIMAL

    def summary(self) -> str:
        lines = [
            f"method      : {self.method}",
            f"status      : {self.status.value}",
            f"iterations  : {self.iterations}",
            f"time        : {self.solve_time * 1e3:.2f} ms",
        ]
        if self.objective is not None:
            lines.append(f"objective   : {self.objective:.10g}")
        if self.x is not None:
            lines.append(f"x           : {np.array2string(self.x, precision=6)}")
        if self.duals_ub is not None and self.duals_ub.size:
            lines.append(f"duals (<=)  : {np.array2string(self.duals_ub, precision=6)}")
        if self.duals_eq is not None and self.duals_eq.size:
            lines.append(f"duals (==)  : {np.array2string(self.duals_eq, precision=6)}")
        if self.message:
            lines.append(f"message     : {self.message}")
        return "\n".join(lines)
