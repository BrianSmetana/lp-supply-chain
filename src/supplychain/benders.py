"""Multi-cut L-shaped (Benders) decomposition of the two-stage planning model,
with optional trust-region or level-bundle stabilisation.

The extensive form grows linearly with the number of scenarios. Benders keeps
a small master problem over the first-stage variables, plus one variable
theta_s per scenario that under-estimates that scenario's recourse cost:

    master:  min  c1'(x, o, f) + sum_s p_s theta_s
             s.t. capacity, plant_flow                 (first-stage rows)
                  theta_s >= alpha_j + beta_j' a(f)    for every cut j of scenario s
                  theta_s >= 0

Here a(f) = sum_p f[p, :, :, :] is the arrival vector at the DCs, the only way
the first stage enters the recourse. Q_s(a) is convex and piecewise linear in
a because a is a right-hand side. With pi the recourse duals on the DC
balance rows at a_hat, the cut theta_s >= Q_s(a_hat) + pi'(a - a_hat) is
therefore a supporting hyperplane. The recourse is complete (lost sales and
disposal), so feasibility cuts are never needed.

Every iteration solves the unrestricted master, giving a valid lower bound
LB. Each scenario's recourse is solved at a candidate plan, giving the true
cost F(candidate) and the incumbent upper bound UB. The method stops when
(UB - LB) / UB <= tol. The modes differ only in where the candidate is taken:

    none          the unrestricted master's solution. Plain cutting planes
                  zig-zag because early cuts are a poor model far from where
                  they were made.
    trust_region  the master restricted to an L-inf box |a - a_inc| <= Delta*s
                  around the incumbent (Linderoth & Wright, 2003). The box
                  doubles after a good step that reaches its edge, and shrinks
                  when candidates keep doing worse than predicted.
    level         the point closest to the incumbent (in L-inf) whose modelled
                  cost is below the level LB + lam*(UB - LB) (Lemarechal,
                  Nemirovskii & Nesterov, 1995).

The scale s is the average weekly arrivals per (DC, category), so Delta and the
level distance are relative to typical flows. All master problems stay LPs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from lpcore import LinearProgram, solve

from .model import PlanningData, _Blocks
from .stochastic import FirstStage, _Triplets, default_disposal_cost, solve_recourse, solve_two_stage

MODES = ("none", "trust_region", "level")


@dataclass
class BendersResult:
    first: FirstStage
    objective: float
    mode: str = "none"
    lower_bounds: list[float] = field(default_factory=list)
    upper_bounds: list[float] = field(default_factory=list)
    serious_steps: int = 0
    n_cuts: int = 0
    iterations: int = 0
    solve_time: float = 0.0
    converged: bool = False

    @property
    def gap(self) -> float:
        return (self.upper_bounds[-1] - self.lower_bounds[-1]) / max(abs(self.upper_bounds[-1]), 1e-9)


class _Master:
    """The master LP: first stage, theta per scenario, and an auxiliary t for the level mode."""

    def __init__(self, data: PlanningData, probs: np.ndarray):
        P, W, R, K, T = data.sizes
        S = probs.size
        var = _Blocks()
        self.x = var.add("produce", (P, K, T))
        self.o = var.add("overtime", (P, T))
        self.f = var.add("ship_pw", (P, W, K, T))
        self.theta = var.add("theta", (S,))
        self.t = var.add("t", (1,))
        self.n = n = var.n
        self.shape_a = (W, K, T)

        c = np.zeros(n)
        c[self.x] = np.broadcast_to(data.prod_cost[:, :, None], self.x.shape)
        c[self.o] = np.broadcast_to(data.overtime_cost[:, None], self.o.shape)
        c[self.f] = np.broadcast_to(data.ship_pw[..., None], self.f.shape)
        c[self.theta] = probs
        self.cost = c
        upper = np.full(n, np.inf)
        upper[self.o] = data.overtime_cap
        self.bounds = [(0.0, None if np.isinf(hi) else hi) for hi in upper]

        ub, eq = _Triplets(), _Triplets()
        cap = ub.add("capacity", (P, T))
        ub.coef(cap[:, None, :], self.x, 1.0)
        ub.coef(cap, self.o, -1.0)
        ub.rhs(cap, data.capacity)
        flow = eq.add("plant_flow", (P, K, T))
        eq.coef(flow, self.x, 1.0)
        eq.coef(flow[:, None], self.f, -1.0)
        self.A_cap, self.b_cap = ub.build(n)
        self.A_eq, self.b_eq = eq.build(n)

        # Arrival map: a = Arr @ z, one row per (w, k, t), summing f over plants.
        rows = np.broadcast_to(np.arange(W * K * T).reshape(1, W, K, T), self.f.shape)
        self.Arr = sp.csr_array((np.ones(self.f.size), (rows.ravel(), self.f.ravel())), shape=(W * K * T, n))
        self.cut_rows: list[sp.csr_array] = []
        self.cut_rhs: list[float] = []

    def add_cut(self, s: int, alpha: float, beta: np.ndarray) -> None:
        """theta_s >= alpha + beta' a   <=>   beta' Arr z - theta_s <= -alpha."""
        row = sp.csr_array(beta.reshape(1, -1)) @ self.Arr
        row = row + sp.csr_array(([-1.0], ([0], [self.theta[s]])), shape=(1, self.n))
        self.cut_rows.append(row)
        self.cut_rhs.append(-alpha)

    def solve(self, objective: np.ndarray, extra_A=None, extra_b=None):
        blocks, rhs = [self.A_cap, *self.cut_rows], [self.b_cap, np.array(self.cut_rhs)]
        if extra_A is not None:
            blocks.append(extra_A)
            rhs.append(extra_b)
        A_ub = sp.vstack(blocks).tocsr()
        lp = LinearProgram(objective, A_ub, np.concatenate(rhs), self.A_eq, self.b_eq, self.bounds,
                           name="benders master")
        res = solve(lp, "highs")
        if not res.success:
            raise RuntimeError(f"master problem failed: {res.status} {res.message}")
        return res

    def first_stage(self, z: np.ndarray) -> FirstStage:
        return FirstStage(z[self.x], z[self.o], z[self.f])

    def box_rows(self, center: np.ndarray, radius: np.ndarray, t_scaled: bool):
        """Rows for |a - center| <= radius, or <= t * radius when ``t_scaled``."""
        c = center.ravel()
        if t_scaled:
            tcol = sp.csr_array((radius.ravel(), (np.arange(c.size), np.full(c.size, self.t[0]))),
                                shape=(c.size, self.n))
            return sp.vstack([self.Arr - tcol, -self.Arr - tcol]), np.concatenate([c, -c])
        return sp.vstack([self.Arr, -self.Arr]), np.concatenate([c + radius.ravel(), -(c - radius.ravel())])


def solve_benders(
    data: PlanningData,
    scenarios: np.ndarray,
    probs: np.ndarray | None = None,
    disposal_cost: np.ndarray | None = None,
    mode: str = "none",
    tol: float = 1e-6,
    max_iter: int = 300,
    warm_start: bool = True,
    delta0: float = 0.5,
    delta_max: float = 50.0,
    level_lambda: float = 0.3,
    verbose: bool = False,
) -> BendersResult:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    scenarios = np.asarray(scenarios, dtype=float)
    S = scenarios.shape[0]
    probs = np.full(S, 1.0 / S) if probs is None else np.asarray(probs, dtype=float)
    disp = default_disposal_cost(data) if disposal_cost is None else disposal_cost
    m = _Master(data, probs)
    cuts: list[list[tuple[float, np.ndarray]]] = [[] for _ in range(S)]
    result = BendersResult(first=None, objective=np.inf, mode=mode)
    t0 = time.perf_counter()

    def evaluate(first: FirstStage) -> float:
        """True expected cost of a plan; adds a cut for every scenario the model under-rates."""
        a = first.inflow
        q = np.empty(S)
        for s in range(S):
            rec = solve_recourse(data, first, scenarios[s], disp)
            q[s] = rec.cost
            model_s = max((al + float((be * a).sum()) for al, be in cuts[s]), default=0.0)
            if q[s] - model_s > tol * max(abs(q[s]), 1.0):
                alpha = rec.cost - float((rec.balance_duals * a).sum())
                cuts[s].append((alpha, rec.balance_duals))
                m.add_cut(s, alpha, rec.balance_duals)
                result.n_cuts += 1
        return first.cost(data) + float(probs @ q)

    # ------------------------------------------------------------- incumbent
    if warm_start:
        # Cuts at the mean-demand (EV) plan give the first master a sensible
        # model of recourse, instead of the "produce nothing" plan an empty
        # master would pick.
        incumbent = solve_two_stage(data, scenarios.mean(axis=0), disposal_cost=disp).first
    else:
        incumbent = m.first_stage(m.solve(m.cost).x)
    ub = evaluate(incumbent)
    scale = np.full(m.shape_a, max(float(incumbent.inflow.mean()), float(scenarios.mean()), 1.0))
    delta, null_streak = delta0, 0

    for it in range(1, max_iter + 1):
        full = m.solve(m.cost)                          # unrestricted master: valid lower bound
        lb = full.objective
        result.lower_bounds.append(lb)
        result.upper_bounds.append(ub)
        if verbose:
            extra = f"  delta {delta:.3g}" if mode == "trust_region" else ""
            print(f"  iter {it:3d}  LB {lb:,.2f}  UB {ub:,.2f}  gap {(ub - lb) / ub:.2e}{extra}")
        if ub - lb <= tol * abs(ub):
            result.converged = True
            break

        if mode == "none":
            candidate = m.first_stage(full.x)
        elif mode == "trust_region":
            A, b = m.box_rows(incumbent.inflow, delta * scale, t_scaled=False)
            cand_res = m.solve(m.cost, A, b)
            candidate = m.first_stage(cand_res.x)
            predicted = ub - cand_res.objective
        else:  # level
            level = lb + level_lambda * (ub - lb)
            A, b = m.box_rows(incumbent.inflow, scale, t_scaled=True)
            A = sp.vstack([A, sp.csr_array(m.cost.reshape(1, -1))])
            b = np.concatenate([b, [level]])
            objective = np.zeros(m.n)
            objective[m.t] = 1.0
            candidate = m.first_stage(m.solve(objective, A, b).x)

        value = evaluate(candidate)
        if mode == "trust_region":
            step = np.abs(candidate.inflow - incumbent.inflow) / scale
            on_edge = step.max() >= 0.99 * delta
            if value <= ub - 1e-4 * predicted:                      # serious step
                if ub - value >= 0.5 * predicted and on_edge:
                    delta = min(2.0 * delta, delta_max)
                null_streak = 0
            else:                                                   # null step
                rho = (value - ub) / max(predicted, 1e-12)
                null_streak += rho > 0
                if rho > 3 or (null_streak >= 3 and rho > 1):
                    delta /= min(max(rho, 1.0), 4.0)
                    null_streak = 0
        if value < ub:
            ub, incumbent = value, candidate
            result.serious_steps += 1

    result.first = incumbent
    result.objective = ub
    result.iterations = len(result.lower_bounds)
    result.solve_time = time.perf_counter() - t0
    return result
