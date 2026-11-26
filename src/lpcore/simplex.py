"""Two-phase revised simplex method for  min c'x  s.t.  Ax = b, x >= 0.

This is the dense Python reference implementation. Design choices:

* Basis inverse kept explicitly and updated in product form (one rank-one
  update per pivot, O(m^2)), refactorised from scratch every
  ``refactor_every`` pivots to limit round-off drift.
* Crash basis: any column with a single positive entry (typically a slack)
  starts in the basis, so artificials are only added for the rows that need
  them. For a pure "<= with b >= 0" problem Phase 1 is skipped.
* Pricing: Dantzig's rule (most negative reduced cost) by default. After
  ``bland_after`` consecutive degenerate pivots the method switches to Bland's
  rule, which provably cannot cycle; ``pricing="bland"`` uses it throughout.
* Artificials left in the basis at level zero after Phase 1 mark redundant
  rows; they are barred from re-entering and stay at zero in Phase 2.
"""

from __future__ import annotations

import numpy as np

from .result import StandardFormSolution, Status


class _RevisedSimplex:
    def __init__(self, A: np.ndarray, b: np.ndarray, basis: np.ndarray, tol: float, refactor_every: int):
        self.A = A
        self.b = b
        self.basis = basis.astype(int).copy()
        self.tol = tol
        self.refactor_every = refactor_every
        self.iterations = 0
        self.ray: np.ndarray | None = None
        self._refactor()

    # ------------------------------------------------------------ linear algebra
    def _refactor(self) -> None:
        self.Binv = np.linalg.inv(self.A[:, self.basis])
        self.xB = self.Binv @ self.b
        self._clip()
        self.since_refactor = 0

    def _clip(self) -> None:
        # Round-off can push basic values slightly below zero.
        small = (self.xB < 0) & (self.xB > -1e-7 * (1.0 + np.abs(self.xB).max()))
        self.xB[small] = 0.0

    def _pivot(self, r: int, q: int, u: np.ndarray) -> None:
        """Column q enters, the basic variable in row r leaves; u = B^-1 A_q."""
        theta = self.xB[r] / u[r]
        self.xB -= theta * u
        self.xB[r] = theta
        pivot_row = self.Binv[r] / u[r]
        self.Binv -= np.outer(u, pivot_row)
        self.Binv[r] = pivot_row
        self.basis[r] = q
        self.since_refactor += 1
        if self.since_refactor >= self.refactor_every:
            self._refactor()
        else:
            self._clip()

    # ---------------------------------------------------------------- queries
    def primal(self) -> np.ndarray:
        x = np.zeros(self.A.shape[1])
        x[self.basis] = self.xB
        return x

    def duals(self, cost: np.ndarray) -> np.ndarray:
        return cost[self.basis] @ self.Binv

    def objective(self, cost: np.ndarray) -> float:
        return float(cost[self.basis] @ self.xB)

    # -------------------------------------------------------------- main loop
    def run(self, cost: np.ndarray, allowed: np.ndarray, budget: int, pricing: str, bland_after: int) -> Status:
        opt_tol = self.tol * (1.0 + np.abs(cost).max())
        degenerate_streak = 0
        while True:
            y = self.duals(cost)
            d = cost - y @ self.A
            d[self.basis] = 0.0
            candidates = np.flatnonzero(allowed & (d < -opt_tol))
            if candidates.size == 0:
                return Status.OPTIMAL
            if budget <= 0:
                return Status.ITERATION_LIMIT

            bland = pricing == "bland" or degenerate_streak >= bland_after
            q = candidates[0] if bland else candidates[np.argmin(d[candidates])]

            u = self.Binv @ self.A[:, q]
            rows = np.flatnonzero(u > self.tol)
            if rows.size == 0:
                ray = np.zeros(self.A.shape[1])
                ray[q] = 1.0
                ray[self.basis] = -u
                self.ray = ray
                return Status.UNBOUNDED

            ratios = self.xB[rows] / u[rows]
            ties = rows[ratios <= ratios.min() + self.tol]
            # Bland: smallest variable index leaves. Otherwise prefer the
            # largest pivot element among ties for numerical stability.
            r = ties[np.argmin(self.basis[ties])] if bland else ties[np.argmax(u[ties])]

            degenerate_streak = degenerate_streak + 1 if self.xB[r] / u[r] <= self.tol else 0
            try:
                self._pivot(r, q, u)
            except np.linalg.LinAlgError:
                return Status.NUMERICAL_ERROR
            self.iterations += 1
            budget -= 1

    def drive_out_artificials(self, n_real: int) -> None:
        """Pivot zero-level artificials out of the basis where possible."""
        for r in range(self.basis.size):
            if self.basis[r] < n_real:
                continue
            row = self.Binv[r] @ self.A[:, :n_real]
            j = int(np.argmax(np.abs(row)))
            if abs(row[j]) > 1e-7:
                self._pivot(r, j, self.Binv @ self.A[:, j])
            # else: the row is redundant; its artificial stays basic at zero.


def _crash_basis(A: np.ndarray) -> np.ndarray:
    """Pick, per row, a column whose only nonzero is a positive entry in that row."""
    m = A.shape[0]
    basis = np.full(m, -1)
    nonzero = A != 0
    singletons = np.flatnonzero(nonzero.sum(axis=0) == 1)
    for j in singletons[::-1]:  # prefer later columns, i.e. slacks
        r = int(np.argmax(nonzero[:, j]))
        if basis[r] < 0 and A[r, j] > 0:
            basis[r] = j
    return basis


def revised_simplex(
    c,
    A,
    b,
    *,
    pricing: str = "dantzig",
    tol: float = 1e-9,
    feas_tol: float = 1e-7,
    max_iter: int | None = None,
    refactor_every: int = 50,
    bland_after: int = 50,
) -> StandardFormSolution:
    """Solve min c'x s.t. Ax = b, x >= 0 with the two-phase revised simplex method."""
    if pricing not in ("dantzig", "bland"):
        raise ValueError("pricing must be 'dantzig' or 'bland'")
    c = np.asarray(c, dtype=float)
    A = np.array(A, dtype=float)  # copies: rows get sign-flipped below
    b = np.array(b, dtype=float)
    m, n = A.shape
    if max_iter is None:
        max_iter = max(10_000, 50 * (m + n))

    if m == 0:
        if np.any(c < -tol):
            ray = (c < -tol).astype(float)
            return StandardFormSolution(Status.UNBOUNDED, x=np.zeros(n), ray=ray,
                                        message="no constraints and a negative cost")
        return StandardFormSolution(Status.OPTIMAL, x=np.zeros(n), y=np.zeros(0), s=c.copy())

    flip = b < 0
    A[flip] *= -1.0
    b[flip] *= -1.0

    basis = _crash_basis(A)
    uncovered = np.flatnonzero(basis < 0)
    n_art = uncovered.size
    A1 = np.hstack([A, np.eye(m)[:, uncovered]])
    basis[uncovered] = n + np.arange(n_art)

    try:
        engine = _RevisedSimplex(A1, b, basis, tol, refactor_every)
    except np.linalg.LinAlgError:
        return StandardFormSolution(Status.NUMERICAL_ERROR, message="singular starting basis")

    allowed = np.ones(n + n_art, dtype=bool)

    def finish(status: Status, cost: np.ndarray, message: str = "") -> StandardFormSolution:
        x = engine.primal()
        y = engine.duals(cost)
        s = cost - y @ A1
        y[flip] *= -1.0
        return StandardFormSolution(
            status,
            x=x[:n],
            y=y,
            s=s[:n],
            iterations=engine.iterations,
            message=message,
            basis=engine.basis.copy(),
            ray=None if engine.ray is None else engine.ray[:n],
        )

    # ---------------------------------------------------------------- Phase 1
    if n_art:
        cost1 = np.concatenate([np.zeros(n), np.ones(n_art)])
        status = engine.run(cost1, allowed, max_iter, pricing, bland_after)
        if status is not Status.OPTIMAL:
            return finish(status, cost1, "stopped during phase 1")
        infeasibility = engine.objective(cost1)
        if infeasibility > feas_tol * (1.0 + np.abs(b).max()):
            return finish(Status.INFEASIBLE, cost1,
                          f"phase 1 ended with total infeasibility {infeasibility:.3e}")
        engine.drive_out_artificials(n)
        allowed[n:] = False

    # ---------------------------------------------------------------- Phase 2
    cost2 = np.concatenate([c, np.zeros(n_art)])
    status = engine.run(cost2, allowed, max_iter - engine.iterations, pricing, bland_after)
    message = {Status.UNBOUNDED: "found an improving ray with no blocking constraint"}.get(status, "")
    return finish(status, cost2, message)
