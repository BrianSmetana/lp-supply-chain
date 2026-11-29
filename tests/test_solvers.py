"""Correctness tests for the from-scratch solvers, using HiGHS as the reference."""

import numpy as np
import pytest

from lpcore import LinearProgram, Status, instances, solve
from lpcore.reference import solve_highs

METHODS = ["simplex", "simplex-bland", "ipm"]


def run(lp, method):
    if method == "simplex-bland":
        return solve(lp, "simplex", pricing="bland")
    return solve(lp, method)


def assert_kkt(res, lp, tol=1e-6):
    """Check optimality directly: primal/dual feasibility and zero duality gap."""
    sf = lp.to_standard_form()
    z, y, s = res.raw.x, res.raw.y, res.raw.s
    scale = 1.0 + np.abs(sf.b).max() + np.abs(sf.c).max()
    assert np.abs(sf.A @ z - sf.b).max() <= tol * scale, "primal infeasible"
    assert z.min() >= -tol * scale, "negative primal variable"
    assert np.abs(sf.c - sf.A.T @ y - s).max() <= tol * scale, "dual residual"
    assert s.min() >= -tol * scale, "dual infeasible"
    assert abs(sf.c @ z - sf.b @ y) <= tol * scale * (1 + abs(sf.c @ z)), "duality gap"
    assert lp.violation(res.x) <= tol * scale


# ---------------------------------------------------------------- textbook

@pytest.mark.parametrize("method", METHODS)
def test_wyndor(method):
    lp = instances.wyndor()
    res = run(lp, method)
    assert res.status is Status.OPTIMAL
    assert res.objective == pytest.approx(36.0)
    assert res.x == pytest.approx([2.0, 6.0], abs=1e-6)
    assert res.duals_ub == pytest.approx([0.0, 1.5, 1.0], abs=1e-6)
    assert_kkt(res, lp)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [2, 4, 7])
def test_klee_minty(method, n):
    lp = instances.klee_minty(n)
    res = run(lp, method)
    assert res.status is Status.OPTIMAL
    assert res.objective == pytest.approx(5.0**n, rel=1e-8)


@pytest.mark.parametrize("n", [3, 5, 8])
def test_klee_minty_dantzig_visits_every_vertex(n):
    res = solve(instances.klee_minty(n), "simplex", pricing="dantzig", scale=False)
    assert res.iterations == 2**n - 1


@pytest.mark.parametrize("method", METHODS)
def test_beale_degenerate(method):
    lp = instances.beale()
    res = run(lp, method)
    assert res.status is Status.OPTIMAL
    assert res.objective == pytest.approx(-0.05, abs=1e-7)


def test_beale_without_anticycling_still_terminates():
    # Even with the Bland fallback effectively off, the stable tie-breaking
    # should not cycle forever; the iteration cap guarantees termination.
    res = solve(instances.beale(), "simplex", bland_after=10**9, max_iter=200)
    assert res.status in (Status.OPTIMAL, Status.ITERATION_LIMIT)


@pytest.mark.parametrize("method", METHODS)
def test_transportation(method):
    lp = instances.transport()
    res = run(lp, method)
    assert res.status is Status.OPTIMAL
    assert res.objective == pytest.approx(153.675, rel=1e-8)
    assert_kkt(res, lp)


# ---------------------------------------------------- infeasible / unbounded

INFEASIBLE = LinearProgram(c=[1, 1], A_ub=[[1, 1], [-1, -1]], b_ub=[1, -3])
INFEASIBLE_EQ = LinearProgram(c=[1, 1], A_eq=[[1, 1], [2, 2]], b_eq=[1, 3])
UNBOUNDED = LinearProgram(c=[-1, -1], A_ub=[[1, -1]], b_ub=[1])


@pytest.mark.parametrize("lp", [INFEASIBLE, INFEASIBLE_EQ], ids=["ineq", "eq"])
def test_simplex_detects_infeasible(lp):
    assert solve(lp, "simplex").status is Status.INFEASIBLE


def test_simplex_detects_unbounded_with_ray():
    res = solve(UNBOUNDED, "simplex")
    assert res.status is Status.UNBOUNDED
    sf = UNBOUNDED.to_standard_form()
    ray = res.raw.ray
    assert np.allclose(sf.A @ ray, 0) and ray.min() >= 0 and sf.c @ ray < 0


@pytest.mark.parametrize("lp", [INFEASIBLE, INFEASIBLE_EQ, UNBOUNDED], ids=["ineq", "eq", "unbounded"])
def test_ipm_never_claims_optimal_on_bad_problems(lp):
    assert solve(lp, "ipm").status is not Status.OPTIMAL


# ------------------------------------------------------------ special cases

@pytest.mark.parametrize("method", METHODS)
def test_redundant_equalities(method):
    lp = LinearProgram(
        c=[1, 2, 3],
        A_eq=[[1, 1, 1], [2, 2, 2], [1, -1, 0]],
        b_eq=[1, 2, 0],
    )
    res = run(lp, method)
    assert res.status is Status.OPTIMAL
    assert res.objective == pytest.approx(1.5, abs=1e-7)
    assert res.x == pytest.approx([0.5, 0.5, 0.0], abs=1e-6)


@pytest.mark.parametrize("method", METHODS)
def test_free_and_negative_variables(method):
    # min |x1 - 3| + |x2 + 2| written as an LP with free x and epigraph t
    lp = LinearProgram(
        c=[0, 0, 1, 1],
        A_ub=[[1, 0, -1, 0], [-1, 0, -1, 0], [0, 1, 0, -1], [0, -1, 0, -1]],
        b_ub=[3, -3, -2, 2],
        bounds=[(None, None), (None, None), (0, None), (0, None)],
    )
    res = run(lp, method)
    assert res.status is Status.OPTIMAL
    assert res.objective == pytest.approx(0.0, abs=1e-7)
    assert res.x[:2] == pytest.approx([3.0, -2.0], abs=1e-6)


# --------------------------------------------------------- random vs HiGHS

@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", range(12))
def test_random_against_highs(method, seed):
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(5, 40))
    m_ub = int(rng.integers(1, 30))
    m_eq = int(rng.integers(0, n // 2))
    lp = instances.random_lp(n, m_ub, m_eq, seed=seed, maximize=bool(seed % 2))
    ref = solve_highs(lp)
    res = run(lp, method)

    assert ref.status is Status.OPTIMAL
    assert res.status is Status.OPTIMAL, res.message
    assert res.objective == pytest.approx(ref.objective, rel=1e-7, abs=1e-7)
    assert_kkt(res, lp)

    # With random data the optimum is unique (with probability 1) exactly when
    # the polyhedron has a vertex, i.e. the constraint rows plus the active-able
    # bound rows span R^n. Otherwise free variables leave a whole line of optima.
    has_bound = np.isfinite(lp.lb) | np.isfinite(lp.ub)
    rows = np.vstack([lp.A_ub, lp.A_eq, np.eye(lp.n_vars)[has_bound]])
    if np.linalg.matrix_rank(rows) < lp.n_vars:
        return
    assert res.x == pytest.approx(ref.x, abs=1e-5)
    assert res.duals_ub == pytest.approx(ref.duals_ub, abs=1e-5)
    assert res.duals_eq == pytest.approx(ref.duals_eq, abs=1e-5)
    assert res.reduced_costs == pytest.approx(ref.reduced_costs, abs=1e-5)
