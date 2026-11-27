"""Two-stage stochastic production-distribution planning.

First stage (decided now, before demand is known)
    x[p,k,t]      production
    o[p,t]        overtime
    f[p,w,k,t]    plant -> DC shipments

Second stage (per demand scenario s, after demand is revealed)
    g[s,w,r,k,t]  DC -> store shipments
    I[s,w,k,t]    DC inventory
    u[s,r,k,t]    lost sales
    e[s,w,k,t]    disposal of excess stock. This gives complete recourse: every
                  first-stage plan is feasible in every scenario, even if more
                  arrives at a DC than it can store.

    min  c1'(x, o, f) + sum_s p_s q'(g_s, I_s, u_s, e_s)

    capacity   (p,t)      sum_k x[p,k,t] - o[p,t]                               <= C[p,t]
    plant_flow (p,k,t)    x[p,k,t] - sum_w f[p,w,k,t]                            = 0
    balance    (s,w,k,t)  I[t] - I[t-1] + sum_r g + e - sum_p f[p,w,k,t]         = I0 if t = 0 else 0
    storage    (s,w,t)    sum_k I[s,w,k,t]                                      <= S[w]
    demand     (s,r,k,t)  sum_w g[s,w,r,k,t] + u[s,r,k,t]                        = d_s[r,k,t]

Modelling simplification: the second stage sees a scenario's whole 13 weeks
at once, so recourse is slightly optimistic. A rolling-horizon simulation
would remove that.

Evaluation follows Birge & Louveaux:
    RP   optimal expected cost of the stochastic program
    EV   plan from the deterministic model on mean demand
    EEV  expected cost of the EV plan when demand is uncertain
    WS   wait-and-see: expected cost with perfect foresight
    VSS  = EEV - RP   value of the stochastic solution
    EVPI = RP - WS    expected value of perfect information
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from lpcore import LinearProgram, Status, solve

from .model import PlanningData, _Blocks

DISPOSAL_SHARE = 0.10   # disposal cost per unit, as a share of unit production cost


def default_disposal_cost(data: PlanningData) -> np.ndarray:
    """(W, K) handling cost to dispose of one unit at a DC."""
    return np.tile(DISPOSAL_SHARE * data.prod_cost.mean(axis=0), (len(data.dcs), 1))


class _Triplets(_Blocks):
    """Row blocks plus sparse (row, col, value) triplets, built with numpy broadcasting."""

    def __init__(self) -> None:
        super().__init__()
        self.r: list[np.ndarray] = []
        self.c: list[np.ndarray] = []
        self.v: list[np.ndarray] = []
        self.rhs_parts: list[tuple[np.ndarray, np.ndarray]] = []

    def coef(self, rows, cols, val: float) -> None:
        r, c = np.broadcast_arrays(rows, cols)
        self.r.append(r.ravel())
        self.c.append(c.ravel())
        self.v.append(np.full(r.size, float(val)))

    def rhs(self, rows, values) -> None:
        r, v = np.broadcast_arrays(rows, values)
        self.rhs_parts.append((r.ravel(), v.ravel().astype(float)))

    def build(self, n_cols: int) -> tuple[sp.csr_array, np.ndarray]:
        A = sp.csr_array(
            (np.concatenate(self.v or [np.zeros(0)]),
             (np.concatenate(self.r or [np.zeros(0, int)]), np.concatenate(self.c or [np.zeros(0, int)]))),
            shape=(self.n, n_cols),
        )
        b = np.zeros(self.n)
        for r, v in self.rhs_parts:
            b[r] = v
        return A, b


@dataclass
class FirstStage:
    produce: np.ndarray    # (P, K, T)
    overtime: np.ndarray   # (P, T)
    ship_pw: np.ndarray    # (P, W, K, T)

    @property
    def inflow(self) -> np.ndarray:
        """Arrivals at each DC, (W, K, T)."""
        return self.ship_pw.sum(axis=0)

    def cost(self, data: PlanningData) -> float:
        return float(
            (data.prod_cost[:, :, None] * self.produce).sum()
            + (data.overtime_cost[:, None] * self.overtime).sum()
            + (data.ship_pw[..., None] * self.ship_pw).sum()
        )


# ------------------------------------------------------------------ builders

def build_two_stage(
    data: PlanningData,
    scenarios: np.ndarray,
    probs: np.ndarray | None = None,
    disposal_cost: np.ndarray | None = None,
    first_stage: FirstStage | None = None,
):
    """Extensive form, sparse. With ``first_stage`` given, only the recourse part is
    built and the fixed plant->DC arrivals move to the right-hand side.

    Returns (lp, variable blocks, row blocks {name: (kind, index array)}).
    """
    P, W, R, K, T = data.sizes
    scenarios = np.asarray(scenarios, dtype=float)
    if scenarios.ndim == 3:
        scenarios = scenarios[None]
    S = scenarios.shape[0]
    if scenarios.shape[1:] != (R, K, T):
        raise ValueError(f"scenarios have shape {scenarios.shape}, expected (S, {R}, {K}, {T})")
    probs = np.full(S, 1.0 / S) if probs is None else np.asarray(probs, dtype=float)
    disp = default_disposal_cost(data) if disposal_cost is None else np.asarray(disposal_cost, float)

    var = _Blocks()
    fixed = first_stage is not None
    if not fixed:
        x = var.add("produce", (P, K, T))
        o = var.add("overtime", (P, T))
        f = var.add("ship_pw", (P, W, K, T))
    g = var.add("ship_wr", (S, W, R, K, T))
    I = var.add("inventory", (S, W, K, T))
    u = var.add("shortage", (S, R, K, T))
    e = var.add("dispose", (S, W, K, T))
    n = var.n

    c = np.zeros(n)
    ps = probs.reshape(S, 1, 1, 1)
    if not fixed:
        c[x] = np.broadcast_to(data.prod_cost[:, :, None], x.shape)
        c[o] = np.broadcast_to(data.overtime_cost[:, None], o.shape)
        c[f] = np.broadcast_to(data.ship_pw[..., None], f.shape)
    c[g] = probs.reshape(S, 1, 1, 1, 1) * data.ship_wr[None, ..., None]
    c[I] = ps * data.hold_cost[None, :, :, None]
    c[u] = ps * data.shortage_cost[None, :, :, None]
    c[e] = ps * disp[None, :, :, None]

    ub, eq = _Triplets(), _Triplets()
    if not fixed:
        cap = ub.add("capacity", (P, T))
        ub.coef(cap[:, None, :], x, 1.0)
        ub.coef(cap, o, -1.0)
        ub.rhs(cap, data.capacity)
    sto = ub.add("storage", (S, W, T))
    ub.coef(sto[:, :, None, :], I, 1.0)
    ub.rhs(sto, data.storage_cap[None, :, None])

    if not fixed:
        flow = eq.add("plant_flow", (P, K, T))
        eq.coef(flow, x, 1.0)
        eq.coef(flow[:, None], f, -1.0)
    bal = eq.add("balance", (S, W, K, T))
    eq.coef(bal, I, 1.0)
    eq.coef(bal[..., 1:], I[..., :-1], -1.0)
    eq.coef(bal[:, :, None], g, 1.0)
    eq.coef(bal, e, 1.0)
    rhs_bal = np.zeros((S, W, K, T))
    rhs_bal[..., 0] = data.init_inv[None]
    if fixed:
        rhs_bal += first_stage.inflow[None]
    else:
        eq.coef(bal[:, None], f[None], -1.0)
    eq.rhs(bal, rhs_bal)
    dem = eq.add("demand", (S, R, K, T))
    eq.coef(dem[:, None], g, 1.0)
    eq.coef(dem, u, 1.0)
    eq.rhs(dem, scenarios)

    A_ub, b_ub = ub.build(n)
    A_eq, b_eq = eq.build(n)
    upper = np.full(n, np.inf)
    if not fixed:
        upper[o] = data.overtime_cap
    bounds = [(0.0, None if np.isinf(hi) else hi) for hi in upper]
    lp = LinearProgram(c, A_ub, b_ub, A_eq, b_eq, bounds, name=f"two-stage plan, {S} scenarios")
    rows = {name: ("ub", idx) for name, idx in ub.blocks.items()}
    rows.update({name: ("eq", idx) for name, idx in eq.blocks.items()})
    return lp, var.blocks, rows


# ----------------------------------------------------------------- solutions

@dataclass
class TwoStageSolution:
    data: PlanningData
    status: Status
    objective: float | None
    first: FirstStage | None = None
    first_cost: float = 0.0
    recourse_costs: np.ndarray | None = None   # (S,) cost of each scenario's recourse
    fill_rates: np.ndarray | None = None       # (S,)
    duals: dict[str, np.ndarray] = field(default_factory=dict)
    values: dict[str, np.ndarray] = field(default_factory=dict)
    solve_time: float = 0.0
    n_vars: int = 0

    @property
    def capacity_value(self) -> np.ndarray:
        """Expected $ saved per extra unit of regular capacity, (P, T)."""
        return -self.duals["capacity"]

    @property
    def expected_fill_rate(self) -> float:
        return float(self.fill_rates.mean())


def _unpack(lp, var, rows, res):
    values = {name: res.x[idx] for name, idx in var.items()}
    duals = {name: (res.duals_ub if kind == "ub" else res.duals_eq)[idx] for name, (kind, idx) in rows.items()}
    return values, duals


def _recourse_parts(data, values, scenarios, disp):
    """Per-scenario recourse cost and fill rate from solved second-stage values."""
    cost = (
        (data.ship_wr[None, ..., None] * values["ship_wr"]).sum(axis=(1, 2, 3, 4))
        + (data.hold_cost[None, :, :, None] * values["inventory"]).sum(axis=(1, 2, 3))
        + (data.shortage_cost[None, :, :, None] * values["shortage"]).sum(axis=(1, 2, 3))
        + (disp[None, :, :, None] * values["dispose"]).sum(axis=(1, 2, 3))
    )
    fill = 1.0 - values["shortage"].sum(axis=(1, 2, 3)) / np.maximum(scenarios.sum(axis=(1, 2, 3)), 1e-9)
    return cost, fill


def solve_two_stage(data: PlanningData, scenarios: np.ndarray, probs=None, disposal_cost=None,
                    method: str = "highs", **options) -> TwoStageSolution:
    """Solve the extensive form directly."""
    scenarios = np.asarray(scenarios, dtype=float)
    if scenarios.ndim == 3:
        scenarios = scenarios[None]
    disp = default_disposal_cost(data) if disposal_cost is None else np.asarray(disposal_cost, float)
    t0 = time.perf_counter()
    lp, var, rows = build_two_stage(data, scenarios, probs, disp)
    res = solve(lp, method, **options)
    sol = TwoStageSolution(data, res.status, res.objective, solve_time=time.perf_counter() - t0, n_vars=lp.n_vars)
    if not res.success:
        return sol
    sol.values, sol.duals = _unpack(lp, var, rows, res)
    sol.first = FirstStage(sol.values["produce"], sol.values["overtime"], sol.values["ship_pw"])
    sol.first_cost = sol.first.cost(data)
    sol.recourse_costs, sol.fill_rates = _recourse_parts(data, sol.values, scenarios, disp)
    return sol


@dataclass
class Recourse:
    cost: float
    fill_rate: float
    balance_duals: np.ndarray   # (W, K, T): d(recourse cost) / d(arrivals)
    values: dict[str, np.ndarray]


def solve_recourse(data: PlanningData, first: FirstStage, demand: np.ndarray, disposal_cost=None,
                   method: str = "highs") -> Recourse:
    """Second-stage problem for one demand realisation with the first stage fixed."""
    disp = default_disposal_cost(data) if disposal_cost is None else np.asarray(disposal_cost, float)
    demand = np.asarray(demand, dtype=float)
    lp, var, rows = build_two_stage(data, demand[None], None, disp, first_stage=first)
    res = solve(lp, method)
    if not res.success:
        raise RuntimeError(f"recourse problem not solved: {res.status} {res.message}")
    values, duals = _unpack(lp, var, rows, res)
    cost, fill = _recourse_parts(data, values, demand[None], disp)
    return Recourse(float(cost[0]), float(fill[0]), duals["balance"][0], {k: v[0] for k, v in values.items()})


def evaluate_plan(data: PlanningData, first: FirstStage, demands: np.ndarray, disposal_cost=None) -> dict:
    """Total cost and fill rate of a fixed first-stage plan under each demand realisation."""
    demands = np.asarray(demands, dtype=float)
    if demands.ndim == 3:
        demands = demands[None]
    rec = [solve_recourse(data, first, d, disposal_cost) for d in demands]
    first_cost = first.cost(data)
    return {
        "total_cost": np.array([first_cost + r.cost for r in rec]),
        "fill_rate": np.array([r.fill_rate for r in rec]),
        "first_cost": first_cost,
    }


def stochastic_metrics(data: PlanningData, scenarios: np.ndarray, disposal_cost=None,
                       wait_and_see: bool = True) -> dict:
    """RP, EV, EEV, VSS and (optionally) WS and EVPI for equally likely scenarios."""
    rp = solve_two_stage(data, scenarios, disposal_cost=disposal_cost)
    ev = solve_two_stage(data, scenarios.mean(axis=0), disposal_cost=disposal_cost)
    eev = evaluate_plan(data, ev.first, scenarios, disposal_cost)
    out = {
        "RP": rp.objective,
        "EV": ev.objective,
        "EEV": float(eev["total_cost"].mean()),
        "rp_solution": rp,
        "ev_solution": ev,
        "rp_fill_rate": rp.expected_fill_rate,
        "ev_fill_rate": float(eev["fill_rate"].mean()),
    }
    out["VSS"] = out["EEV"] - out["RP"]
    if wait_and_see:
        out["WS"] = float(np.mean([solve_two_stage(data, s, disposal_cost=disposal_cost).objective
                                   for s in scenarios]))
        out["EVPI"] = out["RP"] - out["WS"]
    return out
