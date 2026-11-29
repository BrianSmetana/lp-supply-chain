"""Row/column scaling: it must not change answers, and it must tame bad scaling."""

import numpy as np
import pytest
import scipy.sparse as sp

from lpcore import LinearProgram, Status, instances, solve
from lpcore.cpp import AVAILABLE as CPP
from lpcore.scaling import geometric_scaling, scale_matrix

METHODS = ["simplex", "ipm"] + (["cpp"] if CPP else [])


def badly_scaled(seed=0, m=25, n=40):
    """An exact rescaling of a well-scaled random LP, with coefficients spanning about 10^12
    (Netlib's worst, pilotnov, spans 3e12). Returns (bad LP, its true optimum)."""
    rng = np.random.default_rng(seed)
    base = instances.random_lp(n, m, 0, seed=seed, mixed_bounds=False)
    rs = 10.0 ** rng.uniform(-3, 3, m)
    cs = 10.0 ** rng.uniform(-3, 3, n)
    # x_bad = x_base / cs, so the lower bounds scale too
    bounds = [(lo / c, None) for lo, c in zip(base.lb, cs)]
    bad = LinearProgram(base.c * cs, base.A_ub * rs[:, None] * cs[None, :], base.b_ub * rs, bounds=bounds)
    return bad, solve(base, "highs").objective


def test_factors_are_powers_of_two_and_reduce_spread():
    lp, _ = badly_scaled()
    A = sp.csr_array(lp.A_ub)
    r, s = geometric_scaling(A)
    assert np.all(np.log2(r) == np.round(np.log2(r))) and np.all(np.log2(s) == np.round(np.log2(s)))
    before = np.abs(A.data).max() / np.abs(A.data).min()
    scaled = np.abs(sp.csr_array(scale_matrix(A, r, s)).data)
    after = scaled.max() / scaled.min()
    assert before > 1e10 and after < before * 1e-6
    col_max = np.abs(scale_matrix(A, r, s)).max(axis=0).toarray()
    assert np.all((col_max >= 0.25) & (col_max <= 2.0))   # equilibrated, up to power-of-two rounding
    dense = scale_matrix(A.toarray(), r, s)
    assert np.allclose(dense, scale_matrix(A, r, s).toarray())


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", range(5))
def test_scaling_does_not_change_the_answer(method, seed):
    lp = instances.random_lp(30, 20, 8, seed=seed, maximize=bool(seed % 2))
    plain = solve(lp, method, scale=False)
    scaled = solve(lp, method, scale=True)
    assert scaled.status is Status.OPTIMAL
    # simplex methods land on the same vertex; the IPM stops at a 1e-8 tolerance in each run
    rel = 1e-6 if method == "ipm" else 1e-8
    assert scaled.objective == pytest.approx(plain.objective, rel=rel, abs=rel)
    assert scaled.x == pytest.approx(plain.x, abs=1e-5)
    assert scaled.duals_ub == pytest.approx(plain.duals_ub, abs=1e-5)
    assert scaled.duals_eq == pytest.approx(plain.duals_eq, abs=1e-5)
    assert scaled.reduced_costs == pytest.approx(plain.reduced_costs, abs=1e-5)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", range(3))
def test_badly_scaled_problem_solved_correctly(method, seed):
    lp, truth = badly_scaled(seed=seed)
    res = solve(lp, method)
    assert res.status is Status.OPTIMAL, res.message
    assert res.objective == pytest.approx(truth, rel=1e-7)


@pytest.mark.parametrize("seed", range(3))
def test_scaling_rescues_the_interior_point_method(seed):
    """Unscaled, the IPM's normal equations break down on these problems; scaled, it solves them."""
    lp, truth = badly_scaled(seed=seed)
    assert solve(lp, "ipm", scale=False).status is not Status.OPTIMAL
    assert solve(lp, "ipm").objective == pytest.approx(truth, rel=1e-7)


def test_unscaled_certificates_stay_valid():
    """The unbounded ray and the KKT quantities come back in original units."""
    lp = LinearProgram([-1, -1e-4], A_ub=[[1e4, -1]], b_ub=[1])
    res = solve(lp, "cpp" if CPP else "simplex")
    assert res.status is Status.UNBOUNDED
    sf = lp.to_standard_form()
    ray = res.raw.ray
    assert np.allclose(sf.A @ ray, 0, atol=1e-9) and ray.min() >= 0 and sf.c @ ray < 0
