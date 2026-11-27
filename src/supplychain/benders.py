"""Multi-cut L-shaped (Benders) decomposition of the two-stage planning model.

The extensive form grows linearly with the number of scenarios. Benders keeps
a small master problem over the first-stage variables, plus one variable
theta_s per scenario that under-estimates that scenario's recourse cost:

    master:  min  c1'(x, o, f) + sum_s p_s theta_s
             s.t. capacity, plant_flow            (first-stage rows)
                  theta_s >= Q_s(a_hat) + pi_s'(a(f) - a_hat)   for every cut generated
                  theta_s >= 0                    (recourse costs are non-negative)

Here a(f) = sum_p f[p, :, :, :] is the arrival vector at the DCs. Q_s(a) is
the scenario's recourse cost, which is convex and piecewise linear in a
because a is a right-hand side. Its dual on the balance rows, pi_s, is a
subgradient, so every cut is a valid supporting hyperplane.

Each iteration solves the master, giving a lower bound on the optimum. It then
solves each scenario's recourse problem at the master's plan, giving an upper
bound, and adds a cut for every scenario whose theta_s was too optimistic. The
recourse is complete (lost sales and disposal), so feasibility cuts are never
needed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from lpcore import LinearProgram, solve

from .model import PlanningData, _Blocks
from .stochastic import FirstStage, _Triplets, default_disposal_cost, solve_recourse, solve_two_stage


@dataclass
class BendersResult:
    first: FirstStage
    objective: float
    lower_bounds: list[float] = field(default_factory=list)
    upper_bounds: list[float] = field(default_factory=list)
    n_cuts: int = 0
    iterations: int = 0
    solve_time: float = 0.0
    converged: bool = False

    @property
    def gap(self) -> float:
        return (self.upper_bounds[-1] - self.lower_bounds[-1]) / max(abs(self.upper_bounds[-1]), 1e-9)


def solve_benders(
    data: PlanningData,
    scenarios: np.ndarray,
    probs: np.ndarray | None = None,
    disposal_cost: np.ndarray | None = None,
    tol: float = 1e-6,
    max_iter: int = 200,
    warm_start: bool = True,
    verbose: bool = False,
) -> BendersResult:
    P, W, R, K, T = data.sizes
    scenarios = np.asarray(scenarios, dtype=float)
    S = scenarios.shape[0]
    probs = np.full(S, 1.0 / S) if probs is None else np.asarray(probs, dtype=float)
    disp = default_disposal_cost(data) if disposal_cost is None else disposal_cost

    var = _Blocks()
    x = var.add("produce", (P, K, T))
    o = var.add("overtime", (P, T))
    f = var.add("ship_pw", (P, W, K, T))
    theta = var.add("theta", (S,))
    n = var.n
    c = np.zeros(n)
    c[x] = np.broadcast_to(data.prod_cost[:, :, None], x.shape)
    c[o] = np.broadcast_to(data.overtime_cost[:, None], o.shape)
    c[f] = np.broadcast_to(data.ship_pw[..., None], f.shape)
    c[theta] = probs
    upper = np.full(n, np.inf)
    upper[o] = data.overtime_cap
    bounds = [(0.0, None if np.isinf(hi) else hi) for hi in upper]

    base_ub, eq = _Triplets(), _Triplets()
    cap = base_ub.add("capacity", (P, T))
    base_ub.coef(cap[:, None, :], x, 1.0)
    base_ub.coef(cap, o, -1.0)
    base_ub.rhs(cap, data.capacity)
    flow = eq.add("plant_flow", (P, K, T))
    eq.coef(flow, x, 1.0)
    eq.coef(flow[:, None], f, -1.0)
    A_eq, b_eq = eq.build(n)
    A_cap, b_cap = base_ub.build(n)

    # Cuts as dense rows: theta_s >= Q_s(a_hat) + pi_s'(a(f) - a_hat)
    cut_rows: list[np.ndarray] = []
    cut_rhs: list[float] = []

    def add_cut(s: int, first: FirstStage, rec) -> None:
        row = np.zeros(n)
        row[f] = np.broadcast_to(rec.balance_duals[None], f.shape)   # d a / d f[p,w,k,t] = 1 for every p
        row[theta[s]] = -1.0
        cut_rows.append(row)
        cut_rhs.append(-(rec.cost - float((rec.balance_duals * first.inflow).sum())))

    result = BendersResult(first=None, objective=np.inf)
    best_ub, best_first = np.inf, None
    t0 = time.perf_counter()
    if warm_start:
        # Cuts at the mean-demand (EV) plan give the first master a sensible model
        # of recourse, instead of the "produce nothing" plan an empty master picks.
        ev = solve_two_stage(data, scenarios.mean(axis=0), disposal_cost=disp).first
        recourse = [solve_recourse(data, ev, scenarios[s], disp) for s in range(S)]
        best_ub = ev.cost(data) + float(probs @ np.array([r.cost for r in recourse]))
        best_first = ev
        for s, rec in enumerate(recourse):
            add_cut(s, ev, rec)
        result.n_cuts += S

    for it in range(1, max_iter + 1):
        if cut_rows:
            A_ub = sp.vstack([A_cap, sp.csr_array(np.vstack(cut_rows))]).tocsr()
            b_ub = np.concatenate([b_cap, cut_rhs])
        else:
            A_ub, b_ub = A_cap, b_cap
        master = solve(LinearProgram(c, A_ub, b_ub, A_eq, b_eq, bounds, name="benders master"), "highs")
        if not master.success:
            raise RuntimeError(f"master problem failed: {master.status} {master.message}")
        lower = master.objective
        first = FirstStage(master.x[x], master.x[o], master.x[f])
        th = master.x[theta]

        recourse = [solve_recourse(data, first, scenarios[s], disp) for s in range(S)]
        q = np.array([r.cost for r in recourse])
        upper_val = first.cost(data) + float(probs @ q)
        if upper_val < best_ub:
            best_ub, best_first = upper_val, first

        result.lower_bounds.append(lower)
        result.upper_bounds.append(best_ub)
        if verbose:
            print(f"  iter {it:3d}  LB {lower:,.2f}  UB {best_ub:,.2f}  gap {(best_ub - lower) / best_ub:.2e}")
        if best_ub - lower <= tol * abs(best_ub):
            result.converged = True
            break

        for s in range(S):
            if th[s] < q[s] - tol * max(abs(q[s]), 1.0):     # theta_s was too optimistic
                add_cut(s, first, recourse[s])
                result.n_cuts += 1

    result.first = best_first
    result.objective = best_ub
    result.iterations = len(result.lower_bounds)
    result.solve_time = time.perf_counter() - t0
    return result
