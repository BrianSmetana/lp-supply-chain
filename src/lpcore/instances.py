"""Test and benchmark problems with known answers."""

from __future__ import annotations

import numpy as np

from .problem import LinearProgram


def wyndor() -> LinearProgram:
    """Hillier & Lieberman's Wyndor Glass problem. Optimum 36 at x = (2, 6), duals (0, 1.5, 1)."""
    return LinearProgram(
        c=[3, 5],
        A_ub=[[1, 0], [0, 2], [3, 2]],
        b_ub=[4, 12, 18],
        maximize=True,
        name="wyndor",
    )


def klee_minty(n: int) -> LinearProgram:
    """Klee-Minty cube. Optimum 5**n at x = (0, ..., 0, 5**n).

    Dantzig's rule started at the origin visits all 2**n vertices, showing that
    the simplex method has exponential worst-case complexity.
    """
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            A[i, j] = 2.0 ** (i - j + 1)
        A[i, i] = 1.0
    c = 2.0 ** np.arange(n - 1, -1, -1)
    b = 5.0 ** np.arange(1, n + 1)
    return LinearProgram(c=c, A_ub=A, b_ub=b, maximize=True, name=f"klee-minty-{n}")


def beale() -> LinearProgram:
    """Beale's example, on which Dantzig's rule with naive tie-breaking cycles. Optimum -0.05."""
    return LinearProgram(
        c=[-0.75, 150, -0.02, 6],
        A_ub=[[0.25, -60, -0.04, 9], [0.5, -90, -0.02, 3], [0, 0, 1, 0]],
        b_ub=[0, 0, 1],
        name="beale",
    )


def transport() -> LinearProgram:
    """Dantzig's classic two-plant, three-market transportation problem. Optimum 153.675.

    Variables x[i, j] (cases shipped from plant i to market j), flattened row-major.
    Freight is $90 per case per thousand miles; costs are in thousands of dollars.
    """
    supply = np.array([350.0, 600.0])            # Seattle, San Diego
    demand = np.array([325.0, 300.0, 275.0])     # New York, Chicago, Topeka
    miles = np.array([[2.5, 1.7, 1.8], [2.5, 1.8, 1.4]])  # thousands of miles
    cost = 90.0 * miles / 1000.0
    n_p, n_m = miles.shape
    A_supply = np.kron(np.eye(n_p), np.ones(n_m))     # sum_j x_ij <= a_i
    A_demand = -np.kron(np.ones(n_p), np.eye(n_m))    # sum_i x_ij >= b_j
    return LinearProgram(
        c=cost.ravel(),
        A_ub=np.vstack([A_supply, A_demand]),
        b_ub=np.concatenate([supply, -demand]),
        name="transport",
    )


def random_lp(
    n: int,
    m_ub: int,
    m_eq: int,
    seed: int = 0,
    *,
    mixed_bounds: bool = True,
    maximize: bool = False,
) -> LinearProgram:
    """Random LP that is feasible and bounded by construction.

    Feasibility: pick x0 inside the bounds and set the right-hand sides so x0
    satisfies every row. Boundedness: build c from a dual-feasible point, so
    the dual is feasible and weak duality bounds the objective.
    """
    if m_eq >= n:
        raise ValueError("need m_eq < n")
    rng = np.random.default_rng(seed)
    A_ub = rng.normal(size=(m_ub, n))
    A_eq = rng.normal(size=(m_eq, n))

    kind = rng.integers(0, 4, size=n) if mixed_bounds else np.zeros(n, dtype=int)
    # 0: x >= lo   1: lo <= x <= hi   2: x <= hi   3: free
    lb = np.where(np.isin(kind, [0, 1]), rng.uniform(-2, 0, n), -np.inf)
    ub = np.where(np.isin(kind, [1, 2]), rng.uniform(1, 3, n), np.inf)
    lb[kind == 0] = np.where(rng.random(np.sum(kind == 0)) < 0.5, 0.0, lb[kind == 0])
    x0 = rng.uniform(0.0, 1.0, n)

    b_ub = A_ub @ x0 + rng.uniform(0.1, 1.0, m_ub)
    b_eq = A_eq @ x0

    w = -rng.uniform(0.1, 1.0, m_ub)        # duals of <= rows (nonpositive for min)
    v = rng.normal(size=m_eq)               # duals of == rows (free)
    r = np.zeros(n)                         # reduced costs with the right signs
    r[kind == 0] = rng.uniform(0.0, 1.0, np.sum(kind == 0))
    r[kind == 1] = rng.normal(size=np.sum(kind == 1))
    r[kind == 2] = -rng.uniform(0.0, 1.0, np.sum(kind == 2))
    c = A_ub.T @ w + A_eq.T @ v + r

    bounds = [(None if np.isinf(lo) else lo, None if np.isinf(hi) else hi) for lo, hi in zip(lb, ub)]
    return LinearProgram(
        c=-c if maximize else c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        maximize=maximize,
        name=f"random-{n}x{m_ub}+{m_eq}-s{seed}",
    )
