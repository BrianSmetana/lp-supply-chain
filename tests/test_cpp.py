"""Sparse C++ simplex and LU: checked against numpy, the Python simplex, and HiGHS."""

import numpy as np
import pytest
import scipy.sparse as sp

from lpcore import LinearProgram, Status, instances, solve
from lpcore.cpp import AVAILABLE

pytestmark = pytest.mark.skipif(not AVAILABLE, reason="C++ extension lpcore._cpp not built")


# ----------------------------------------------------------------- sparse LU

def _random_sparse_nonsingular(m, density, seed):
    rng = np.random.default_rng(seed)
    B = sp.random_array((m, m), density=density, rng=rng, format="lil")
    B.setdiag(rng.uniform(0.5, 2.0, m) * rng.choice([-1, 1], m))   # keep it well conditioned
    perm = rng.permutation(m)                                       # ...but not diagonal in order
    return sp.csc_array(B.tocsc()[:, perm])


@pytest.mark.parametrize("m,density,seed", [(1, 1.0, 0), (5, 0.4, 1), (40, 0.1, 2), (300, 0.01, 3)])
def test_lu_solves_match_numpy(m, density, seed):
    from lpcore.cpp import lu_solve
    B = _random_sparse_nonsingular(m, density, seed)
    rhs = np.random.default_rng(seed).normal(size=m)
    x, y, nnz = lu_solve(B, rhs)
    dense = B.toarray()
    assert np.allclose(dense @ x, rhs, atol=1e-9)
    assert np.allclose(dense.T @ y, rhs, atol=1e-9)
    assert nnz >= B.nnz - m  # sanity: factors are at least as dense as B minus the unit diagonal of L


def test_lu_detects_singular():
    from lpcore.cpp import lu_solve
    B = sp.csc_array(np.array([[1.0, 2.0], [2.0, 4.0]]))
    with pytest.raises(RuntimeError, match="singular"):
        lu_solve(B, np.ones(2))


def test_lu_identity_has_no_fill():
    from lpcore.cpp import lu_solve
    m = 50
    x, y, nnz = lu_solve(sp.identity(m, format="csc"), np.arange(m, dtype=float))
    assert np.array_equal(x, np.arange(m)) and np.array_equal(y, np.arange(m))
    assert nnz == 2 * m   # unit L diagonal + U diagonal


@pytest.mark.parametrize("seed", range(5))
def test_lu_permuted_triangular_has_no_fill(seed):
    """The symbolic pass finds the triangular structure under any row and column
    permutation: nnz(L) + nnz(U) = nnz(B) + m (the unit diagonal of L)."""
    from lpcore.cpp import lu_solve
    rng = np.random.default_rng(seed)
    m = 200
    T = sp.random(m, m, density=0.02, random_state=rng, format="csc")
    T = sp.tril(T, k=-1) + sp.diags(rng.uniform(1, 2, m))
    B = sp.csc_array(T.tocsr()[rng.permutation(m)][:, rng.permutation(m)])
    rhs = rng.normal(size=m)
    x, y, nnz = lu_solve(B, rhs)
    assert nnz == B.nnz + m
    assert np.allclose(B @ x, rhs) and np.allclose(B.T @ y, rhs)


# ------------------------------------------------------------------ simplex

@pytest.mark.parametrize("name,expected", [
    ("wyndor", 36.0), ("beale", -0.05), ("transport", 153.675),
])
def test_textbook(name, expected):
    lp = getattr(instances, name)()
    res = solve(lp, "cpp")
    assert res.status is Status.OPTIMAL
    assert res.objective == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("n", [3, 6, 9])
def test_klee_minty_same_pivots_as_python(n):
    lp = instances.klee_minty(n)
    res = solve(lp, "cpp", pricing="dantzig", scale=False)
    assert res.objective == pytest.approx(5.0**n, rel=1e-10)
    assert res.iterations == 2**n - 1 == solve(lp, "simplex", scale=False).iterations


@pytest.mark.parametrize("n", [6, 9, 12])
def test_devex_escapes_klee_minty(n):
    """Normalised pricing is not fooled by the cube's scaling: far fewer than 2^n - 1 pivots."""
    res = solve(instances.klee_minty(n), "cpp", pricing="devex")
    assert res.objective == pytest.approx(5.0**n, rel=1e-10)
    assert res.iterations < 2**n - 1


@pytest.mark.parametrize("pricing", ["dantzig", "bland", "devex"])
def test_pricing_rules_on_degenerate_problem(pricing):
    res = solve(instances.beale(), "cpp", pricing=pricing)
    assert res.objective == pytest.approx(-0.05, abs=1e-9)


def test_unknown_pricing_rejected():
    with pytest.raises(ValueError):
        solve(instances.wyndor(), "cpp", pricing="steepest")


def test_infeasible_and_unbounded():
    assert solve(LinearProgram([1, 1], A_ub=[[1, 1], [-1, -1]], b_ub=[1, -3]), "cpp").status is Status.INFEASIBLE
    assert solve(LinearProgram([1, 1], A_eq=[[1, 1], [2, 2]], b_eq=[1, 3]), "cpp").status is Status.INFEASIBLE
    lp = LinearProgram([-1, -1], A_ub=[[1, -1]], b_ub=[1])
    res = solve(lp, "cpp")
    assert res.status is Status.UNBOUNDED
    sf = lp.to_standard_form()
    ray = res.raw.ray
    assert np.allclose(sf.A @ ray, 0) and ray.min() >= 0 and sf.c @ ray < 0


def test_redundant_rows():
    lp = LinearProgram(c=[1, 2, 3], A_eq=[[1, 1, 1], [2, 2, 2], [1, -1, 0]], b_eq=[1, 2, 0])
    res = solve(lp, "cpp")
    assert res.objective == pytest.approx(1.5) and res.x == pytest.approx([0.5, 0.5, 0.0])


@pytest.mark.parametrize("pricing", ["dantzig", "devex"])
@pytest.mark.parametrize("seed", range(15))
def test_random_against_python_and_highs(seed, pricing):
    rng = np.random.default_rng(2000 + seed)
    n = int(rng.integers(5, 60))
    lp = instances.random_lp(n, int(rng.integers(1, 40)), int(rng.integers(0, n // 2)),
                             seed=seed, maximize=bool(seed % 2))
    ref = solve(lp, "highs")
    res = solve(lp, "cpp", pricing=pricing)
    py = solve(lp, "simplex")
    assert res.status is Status.OPTIMAL
    assert res.objective == pytest.approx(ref.objective, rel=1e-8, abs=1e-8)
    assert res.objective == pytest.approx(py.objective, rel=1e-9, abs=1e-9)
    sf = lp.to_standard_form()
    z, y, s = res.raw.x, res.raw.y, res.raw.s
    assert np.abs(sf.A @ z - sf.b).max() <= 1e-7 * (1 + np.abs(sf.b).max())
    assert z.min() >= -1e-9 and s.min() >= -1e-7
    assert np.allclose(sf.c - sf.A.T @ y, s, atol=1e-8)


@pytest.mark.parametrize("pricing", ["dantzig", "devex"])
@pytest.mark.parametrize("refactor_every", [1, 3, 1000])
def test_refactor_frequency_does_not_change_answer(refactor_every, pricing):
    lp = instances.random_lp(40, 30, 10, seed=7)
    ref = solve(lp, "highs").objective
    res = solve(lp, "cpp", refactor_every=refactor_every, pricing=pricing)
    assert res.objective == pytest.approx(ref, rel=1e-8)


@pytest.mark.parametrize("seed", range(10))
def test_row_and_column_price_agree(seed):
    """Row-wise and column-wise PRICE form the same pivot row (up to summation order)."""
    rng = np.random.default_rng(3000 + seed)
    n = int(rng.integers(10, 60))
    lp = instances.random_lp(n, int(rng.integers(5, 40)), int(rng.integers(0, n // 2)), seed=seed)
    ref = solve(lp, "highs").objective
    by_row = solve(lp, "cpp", pricing="devex", price="row")
    by_col = solve(lp, "cpp", pricing="devex", price="column")
    assert by_row.objective == pytest.approx(ref, rel=1e-9, abs=1e-9)
    assert by_col.objective == pytest.approx(ref, rel=1e-9, abs=1e-9)
    assert abs(by_row.iterations - by_col.iterations) <= max(2, by_col.iterations // 20)
    assert by_row.raw.stats["price_columnwise"] == 0 and by_col.raw.stats["price_rowwise"] == 0


def test_price_stats_and_validation():
    lp = instances.random_lp(40, 30, 10, seed=1)
    st = solve(lp, "cpp").raw.stats
    assert st["price_rowwise"] + st["price_columnwise"] > 0
    assert 0.0 < st["avg_rho_density"] <= 1.0
    with pytest.raises(ValueError):
        solve(lp, "cpp", price="diagonal")


def test_devex_on_planning_lp_matches_highs():
    from supplychain import STORES, build_planning_data
    from supplychain.stochastic import build_two_stage
    rng = np.random.default_rng(0)
    demand = np.array([20000.0, 3000.0, 7000.0])[None, :, None] * rng.uniform(0.6, 1.4, (10, 3, 6))
    data = build_planning_data(demand, list(STORES))
    scen = demand[None] * np.exp(rng.normal(0, 0.1, (4, *demand.shape)))
    lp = build_two_stage(data, scen)[0]
    ref = solve(lp, "highs").objective
    dantzig = solve(lp, "cpp", pricing="dantzig", algorithm="primal")   # primal pricing rules
    devex = solve(lp, "cpp", pricing="devex", algorithm="primal")
    assert dantzig.objective == pytest.approx(ref, rel=1e-9)
    assert devex.objective == pytest.approx(ref, rel=1e-9)
    assert devex.iterations < dantzig.iterations
    for price in ("row", "column"):
        assert solve(lp, "cpp", price=price).objective == pytest.approx(ref, rel=1e-9)


def test_sparse_input_and_stats():
    lp = instances.random_lp(30, 20, 5, seed=3)
    sparse = LinearProgram(lp.c, sp.csr_array(lp.A_ub), lp.b_ub, sp.csr_array(lp.A_eq), lp.b_eq, lp.bounds)
    res = solve(sparse, "cpp")
    assert res.objective == pytest.approx(solve(lp, "highs").objective, rel=1e-8)
    stats = res.raw.stats
    assert stats["refactorizations"] >= 1 and stats["time_total"] > 0


# ------------------------------------------------- degeneracy and diagnostics

def _degenerate_lp(seed=0, m=150, n=30):
    """Many constraints tight at the origin (b = 0) plus a few real ones: a highly
    degenerate vertex where zero-length pivots pile up."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(m, n))
    b = np.zeros(m)
    b[:10] = rng.uniform(1, 2, 10)
    c = -rng.uniform(0.1, 1.0, n)
    return LinearProgram(c, A, b, bounds=(0, 1))


@pytest.mark.parametrize("seed", range(4))
def test_perturbation_breaks_degenerate_stalls(seed):
    lp = _degenerate_lp(seed)
    ref = solve(lp, "highs").objective
    res = solve(lp, "cpp", bland_after=3)          # perturb after 3 zero-length pivots
    assert res.status is Status.OPTIMAL, res.message
    assert res.objective == pytest.approx(ref, rel=1e-8, abs=1e-8)
    assert res.raw.stats["perturbations"] >= 1
    assert lp.violation(res.x) <= 1e-9              # the perturbation is removed again


def test_pivot_trace():
    from lpcore import _cpp
    from lpcore.cpp import _csc
    sf = instances.klee_minty(4).to_standard_form()
    A = _csc(sf.A)
    out = _cpp.simplex(A.shape[0], A.shape[1], A.indptr.astype(np.int32), A.indices.astype(np.int32), A.data,
                       sf.b, sf.c, pricing="dantzig", trace_from=0, trace_count=5)
    trace = out["trace"].reshape(-1, 8)
    assert trace.shape == (5, 8)
    assert np.array_equal(trace[:, 0], np.arange(5))   # iteration numbers
    assert np.all(trace[:, 5] > 0)                     # positive pivot elements


# ------------------------------------------------------------------ dual simplex

@pytest.mark.parametrize("name,expected", [
    ("wyndor", 36.0), ("beale", -0.05), ("transport", 153.675),
])
def test_dual_textbook(name, expected):
    res = solve(getattr(instances, name)(), "cpp", algorithm="dual")
    assert res.status is Status.OPTIMAL
    assert res.objective == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", range(20))
def test_dual_random_against_highs(seed):
    rng = np.random.default_rng(3000 + seed)
    n = int(rng.integers(5, 60))
    lp = instances.random_lp(n, int(rng.integers(1, 40)), int(rng.integers(0, n // 2)),
                             seed=seed, maximize=bool(seed % 2))
    ref = solve(lp, "highs")
    res = solve(lp, "cpp", algorithm="dual")
    assert res.status is Status.OPTIMAL
    assert res.objective == pytest.approx(ref.objective, rel=1e-8, abs=1e-8)
    sf = lp.to_standard_form()
    z, y, s = res.raw.x, res.raw.y, res.raw.s
    assert np.abs(sf.A @ z - sf.b).max() <= 1e-7 * (1 + np.abs(sf.b).max())
    assert z.min() >= -1e-9 and s.min() >= -1e-7
    assert np.allclose(sf.c - sf.A.T @ y, s, atol=1e-8)


def test_dual_does_the_work_when_costs_are_dual_feasible():
    """Nonnegative costs make the slack basis dual feasible: no cost shifts are
    needed and the dual simplex alone reaches the optimum (no primal pivots)."""
    rng = np.random.default_rng(7)
    m, n = 30, 50
    A = rng.random((m, n))
    lp = LinearProgram(c=rng.random(n), A_ub=-A, b_ub=-rng.random(m) * n / 4)   # covering: A x >= b
    res = solve(lp, "cpp", algorithm="dual", scale=False)
    st = res.raw.stats
    assert res.status is Status.OPTIMAL
    assert res.objective == pytest.approx(solve(lp, "highs").objective, rel=1e-8)
    assert st["cost_shifts"] == 0 and not st["dual_fallback"]
    assert st["dual_iterations"] > 0 and res.iterations - st["dual_iterations"] <= 2


def test_dual_infeasible_and_unbounded():
    assert solve(LinearProgram([1, 1], A_ub=[[1, 1], [-1, -1]], b_ub=[1, -3]), "cpp",
                 algorithm="dual").status is Status.INFEASIBLE
    assert solve(LinearProgram([-1, -1], A_ub=[[1, -1]], b_ub=[1]), "cpp",
                 algorithm="dual").status is Status.UNBOUNDED


def test_unknown_algorithm_rejected():
    with pytest.raises(ValueError):
        solve(instances.wyndor(), "cpp", algorithm="barrier")


@pytest.mark.parametrize("seed", range(10))
def test_dual_keeps_large_solutions_feasible(seed):
    """With basic values ~1e5, the primal's relative round-off clip would zero
    genuine dual-simplex infeasibilities of ~1e-2 and return a point off Ax = b."""
    rng = np.random.default_rng(4000 + seed)
    m, n = 40, 90
    A = sp.random(m, n, density=0.15, random_state=rng, format="csc").toarray() + np.eye(m, n)
    b = A @ (rng.random(n) * 1e5)
    c = rng.random(n)
    ref = solve(LinearProgram(c, A_eq=A, b_eq=b), "highs")
    res = solve(LinearProgram(c, A_eq=A, b_eq=b), "cpp", algorithm="dual", scale=False)
    assert res.status is Status.OPTIMAL
    assert np.abs(A @ res.x - b).max() <= 1e-7 * (1 + np.abs(b).max())
    assert res.objective == pytest.approx(ref.objective, rel=1e-8)
