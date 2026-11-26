"""Multi-period production-distribution planning LP.

Index sets: plants p, distribution centres w, regions (stores) r, product
categories k, weeks t.

Decision variables (all >= 0)
    x[p,k,t]    production
    o[p,t]      overtime capacity used            (o <= overtime_cap)
    f[p,w,k,t]  shipments plant -> DC
    g[w,r,k,t]  shipments DC -> store
    I[w,k,t]    end-of-week DC inventory
    u[r,k,t]    unmet demand (lost sales)

minimise   sum prod_cost*x + overtime_cost*o + ship_pw*f + ship_wr*g
         + hold_cost*I + shortage_cost*u

subject to
    capacity   (p,t)    sum_k x[p,k,t] - o[p,t]                     <= C[p,t]
    plant_flow (p,k,t)  x[p,k,t] - sum_w f[p,w,k,t]                  = 0
    balance    (w,k,t)  I[w,k,t] - I[w,k,t-1] - sum_p f + sum_r g    = I0[w,k] if t = 0 else 0
    storage    (w,t)    sum_k I[w,k,t]                              <= S[w]
    demand     (r,k,t)  sum_w g[w,r,k,t] + u[r,k,t]                  = d[r,k,t]

Shadow prices (duals) answer the planner's questions directly:
    -dual(capacity)  value of one more unit of plant capacity in week t
    -dual(storage)   value of one more unit of DC space in week t
     dual(demand)    marginal cost of serving one more unit at store r in week t
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix

from lpcore import LinearProgram, Status, solve

from .network import DCS, PLANTS, STORES, CATEGORIES, CostAssumptions, distance_matrix


# --------------------------------------------------------------------------- data

@dataclass
class PlanningData:
    plants: list[str]
    dcs: list[str]
    regions: list[str]
    products: list[str]
    periods: list
    demand: np.ndarray          # (R, K, T)
    prod_cost: np.ndarray       # (P, K)
    capacity: np.ndarray        # (P, T)
    overtime_cap: np.ndarray    # (P, T)
    overtime_cost: np.ndarray   # (P,)
    ship_pw: np.ndarray         # (P, W, K)
    ship_wr: np.ndarray         # (W, R, K)
    hold_cost: np.ndarray       # (W, K)
    storage_cap: np.ndarray     # (W,)
    init_inv: np.ndarray        # (W, K)
    shortage_cost: np.ndarray   # (R, K)

    def __post_init__(self) -> None:
        P, W, R, K, T = self.sizes
        expected = {
            "demand": (R, K, T), "prod_cost": (P, K), "capacity": (P, T),
            "overtime_cap": (P, T), "overtime_cost": (P,), "ship_pw": (P, W, K),
            "ship_wr": (W, R, K), "hold_cost": (W, K), "storage_cap": (W,),
            "init_inv": (W, K), "shortage_cost": (R, K),
        }
        for name, shape in expected.items():
            arr = np.asarray(getattr(self, name), dtype=float)
            if arr.shape != shape:
                raise ValueError(f"{name} has shape {arr.shape}, expected {shape}")
            setattr(self, name, arr)

    @property
    def sizes(self) -> tuple[int, int, int, int, int]:
        return len(self.plants), len(self.dcs), len(self.regions), len(self.products), len(self.periods)


def build_planning_data(
    demand: np.ndarray,
    regions: list[str],
    products: list[str] = CATEGORIES,
    periods: list | None = None,
    prices: np.ndarray | None = None,
    assumptions: CostAssumptions | None = None,
    plants: list[str] | None = None,
    dcs: list[str] | None = None,
) -> PlanningData:
    """Turn a demand array d[r, k, t] plus the documented assumptions into model data.

    prices : optional (R, K) average shelf price per unit (e.g. from M5 sell_prices).
    """
    a = assumptions or CostAssumptions()
    demand = np.asarray(demand, dtype=float)
    R, K, T = demand.shape
    products = list(products)
    plants = list(plants or PLANTS)
    dcs = list(dcs or DCS)
    periods = list(periods) if periods is not None else list(range(T))
    P, W = len(plants), len(dcs)

    if prices is None:
        prices = np.tile([a.default_price[k] for k in products], (R, 1))
    prices = np.asarray(prices, dtype=float)
    category_price = (prices * demand.sum(axis=2)).sum(axis=0) / np.maximum(demand.sum(axis=(0, 2)), 1e-9)
    unit_cost = a.production_cost_share * category_price                      # (K,)

    store_sites = [STORES[r] for r in regions]
    dc_sites = [DCS[w] for w in dcs]
    plant_sites = [PLANTS[p] for p in plants]
    miles_pw = distance_matrix(plant_sites, dc_sites)                          # (P, W)
    miles_wr = distance_matrix(dc_sites, store_sites)                          # (W, R)
    ship_pw = np.stack([a.freight_per_unit(miles_pw, k) for k in products], axis=-1)
    ship_wr = np.stack([a.freight_per_unit(miles_wr, k) for k in products], axis=-1)

    avg_week = demand.mean(axis=2)                                             # (R, K)
    total_avg = avg_week.sum()
    share = np.array([a.plant_capacity_share[p] for p in plants])
    share = share / share.sum()
    capacity = np.outer(share * a.capacity_ratio * total_avg, np.ones(T))
    overtime_cap = a.overtime_ratio * capacity
    mix_price = float((category_price * avg_week.sum(axis=0)).sum() / max(total_avg, 1e-9))
    overtime_cost = np.full(P, a.overtime_premium * mix_price)

    prod_cost = np.outer([a.plant_cost_factor[p] for p in plants], unit_cost)
    hold_cost = np.tile(a.annual_holding_rate / 52.0 * unit_cost, (W, 1))

    nearest_dc = np.argmin(miles_wr, axis=0)                                   # (R,)
    natural = np.zeros((W, K))
    np.add.at(natural, nearest_dc, avg_week)
    storage_cap = a.storage_weeks * natural.sum(axis=1)
    init_inv = a.initial_inventory_weeks * natural

    return PlanningData(
        plants=plants, dcs=dcs, regions=list(regions), products=products, periods=periods,
        demand=demand, prod_cost=prod_cost, capacity=capacity, overtime_cap=overtime_cap,
        overtime_cost=overtime_cost, ship_pw=ship_pw, ship_wr=ship_wr, hold_cost=hold_cost,
        storage_cap=storage_cap, init_inv=init_inv, shortage_cost=a.shortage_multiple * prices,
    )


# ------------------------------------------------------------------------ the LP

class _Blocks:
    """Allocates contiguous index ranges for named, shaped blocks."""

    def __init__(self) -> None:
        self.n = 0
        self.blocks: dict[str, np.ndarray] = {}

    def add(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
        size = int(np.prod(shape))
        idx = np.arange(self.n, self.n + size).reshape(shape)
        self.blocks[name] = idx
        self.n += size
        return idx


class _Rows(_Blocks):
    def __init__(self) -> None:
        super().__init__()
        self.r: list[int] = []
        self.c: list[int] = []
        self.v: list[float] = []
        self.rhs: dict[int, float] = {}

    def coef(self, row: int, cols, val: float) -> None:
        cols = np.atleast_1d(cols).ravel()
        self.r.extend([int(row)] * cols.size)
        self.c.extend(int(j) for j in cols)
        self.v.extend([float(val)] * cols.size)

    def matrix(self, n_cols: int) -> tuple[np.ndarray, np.ndarray]:
        A = coo_matrix((self.v, (self.r, self.c)), shape=(self.n, n_cols)).toarray()
        b = np.zeros(self.n)
        for i, val in self.rhs.items():
            b[i] = val
        return A, b


def build_lp(d: PlanningData) -> tuple[LinearProgram, dict[str, np.ndarray], dict[str, tuple[str, np.ndarray]]]:
    """Assemble the LP. Returns (lp, variable index blocks, constraint index blocks)."""
    P, W, R, K, T = d.sizes
    var = _Blocks()
    x = var.add("produce", (P, K, T))
    o = var.add("overtime", (P, T))
    f = var.add("ship_pw", (P, W, K, T))
    g = var.add("ship_wr", (W, R, K, T))
    I = var.add("inventory", (W, K, T))
    u = var.add("shortage", (R, K, T))
    n = var.n

    c = np.zeros(n)
    c[x] = np.broadcast_to(d.prod_cost[:, :, None], x.shape)
    c[o] = np.broadcast_to(d.overtime_cost[:, None], o.shape)
    c[f] = np.broadcast_to(d.ship_pw[..., None], f.shape)
    c[g] = np.broadcast_to(d.ship_wr[..., None], g.shape)
    c[I] = np.broadcast_to(d.hold_cost[:, :, None], I.shape)
    c[u] = np.broadcast_to(d.shortage_cost[:, :, None], u.shape)

    ub, eq = _Rows(), _Rows()
    cap = ub.add("capacity", (P, T))
    sto = ub.add("storage", (W, T))
    flow = eq.add("plant_flow", (P, K, T))
    bal = eq.add("balance", (W, K, T))
    dem = eq.add("demand", (R, K, T))

    for p in range(P):
        for t in range(T):
            ub.coef(cap[p, t], x[p, :, t], 1.0)
            ub.coef(cap[p, t], o[p, t], -1.0)
            ub.rhs[cap[p, t]] = d.capacity[p, t]
            for k in range(K):
                eq.coef(flow[p, k, t], x[p, k, t], 1.0)
                eq.coef(flow[p, k, t], f[p, :, k, t], -1.0)
    for w in range(W):
        for t in range(T):
            ub.coef(sto[w, t], I[w, :, t], 1.0)
            ub.rhs[sto[w, t]] = d.storage_cap[w]
            for k in range(K):
                row = bal[w, k, t]
                eq.coef(row, I[w, k, t], 1.0)
                if t > 0:
                    eq.coef(row, I[w, k, t - 1], -1.0)
                else:
                    eq.rhs[row] = d.init_inv[w, k]
                eq.coef(row, f[:, w, k, t], -1.0)
                eq.coef(row, g[w, :, k, t], 1.0)
    for r in range(R):
        for k in range(K):
            for t in range(T):
                eq.coef(dem[r, k, t], g[:, r, k, t], 1.0)
                eq.coef(dem[r, k, t], u[r, k, t], 1.0)
                eq.rhs[dem[r, k, t]] = d.demand[r, k, t]

    A_ub, b_ub = ub.matrix(n)
    A_eq, b_eq = eq.matrix(n)
    upper = np.full(n, np.inf)
    upper[o] = d.overtime_cap
    bounds = [(0.0, None if np.isinf(hi) else hi) for hi in upper]

    lp = LinearProgram(c, A_ub, b_ub, A_eq, b_eq, bounds, name="production-distribution plan")
    rows = {name: ("ub", idx) for name, idx in ub.blocks.items()}
    rows.update({name: ("eq", idx) for name, idx in eq.blocks.items()})
    return lp, var.blocks, rows


# ----------------------------------------------------------------------- results

COST_TERMS = {
    "production": "produce",
    "overtime": "overtime",
    "freight_inbound": "ship_pw",
    "freight_outbound": "ship_wr",
    "holding": "inventory",
    "lost_sales": "shortage",
}


@dataclass
class PlanSolution:
    data: PlanningData
    method: str
    status: Status
    objective: float | None
    values: dict[str, np.ndarray] = field(default_factory=dict)
    duals: dict[str, np.ndarray] = field(default_factory=dict)
    costs: dict[str, float] = field(default_factory=dict)
    iterations: int = 0
    solve_time: float = 0.0

    @property
    def capacity_value(self) -> np.ndarray:
        """$ saved per extra unit of regular plant capacity, (P, T)."""
        return -self.duals["capacity"]

    @property
    def storage_value(self) -> np.ndarray:
        """$ saved per extra unit of DC storage, (W, T)."""
        return -self.duals["storage"]

    @property
    def marginal_cost_to_serve(self) -> np.ndarray:
        """$ cost of one more unit of demand at store r, category k, week t, (R, K, T)."""
        return self.duals["demand"]

    @property
    def fill_rate(self) -> float:
        return 1.0 - self.values["shortage"].sum() / max(self.data.demand.sum(), 1e-9)

    def summary(self) -> str:
        d = self.data
        lines = [
            f"{self.method}: {self.status.value}, {self.iterations} iterations, {self.solve_time:.2f} s",
            f"total cost          : ${self.objective:,.0f}",
        ]
        lines += [f"  {name:<18}: ${val:,.0f}" for name, val in self.costs.items()]
        lines.append(f"fill rate           : {self.fill_rate:.2%}")
        cv = np.maximum(self.capacity_value, 0.0)   # clip round-off noise like -1e-13
        p, t = np.unravel_index(np.argmax(cv), cv.shape)
        lines.append(f"top capacity value : ${cv[p, t]:.2f}/unit at {d.plants[p]} in week {d.periods[t]}")
        sv = np.maximum(self.storage_value, 0.0)
        w, t = np.unravel_index(np.argmax(sv), sv.shape)
        lines.append(f"top storage value  : ${sv[w, t]:.2f}/unit at {d.dcs[w]} in week {d.periods[t]}")
        mc = self.marginal_cost_to_serve.mean(axis=2)
        for k, prod in enumerate(d.products):
            r = int(np.argmax(mc[:, k]))
            lines.append(f"costliest store to serve, {prod:<9}: {d.regions[r]} (${mc[r, k]:.2f}/unit avg)")
        return "\n".join(lines)


def solve_plan(data: PlanningData, method: str = "highs", **options) -> PlanSolution:
    lp, var, rows = build_lp(data)
    res = solve(lp, method, **options)
    sol = PlanSolution(data, method, res.status, res.objective,
                       iterations=res.iterations, solve_time=res.solve_time)
    if not res.success:
        return sol
    sol.values = {name: res.x[idx] for name, idx in var.items()}
    sol.duals = {name: (res.duals_ub if kind == "ub" else res.duals_eq)[idx] for name, (kind, idx) in rows.items()}
    sol.costs = {term: float(lp.c[var[block]].ravel() @ sol.values[block].ravel())
                 for term, block in COST_TERMS.items()}
    return sol
