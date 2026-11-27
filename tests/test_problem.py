import numpy as np
import pytest

from lpcore import LinearProgram, instances
from lpcore.reference import solve_highs


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("maximize", [False, True])
def test_standard_form_round_trip(seed, maximize):
    lp = instances.random_lp(n=8, m_ub=5, m_eq=3, seed=seed, maximize=maximize)
    x = solve_highs(lp).x  # any feasible point will do
    sf = lp.to_standard_form()
    z = sf.lift(x)

    assert np.allclose(sf.A @ z, sf.b, atol=1e-7)
    assert z.min() >= -1e-7
    assert np.allclose(sf.recover_x(z), x)
    assert sf.sign * (sf.c @ z + sf.obj_offset) == pytest.approx(lp.objective(x), abs=1e-8)


def test_bound_handling():
    lp = LinearProgram(c=[1, 1, 1, 1], bounds=[(0, None), (-1, 2), (None, 3), (None, None)])
    sf = lp.to_standard_form()
    # shift, shift (+ one bound row), mirror, free (two columns) -> 5 structural columns
    assert sf.n_struct == 5
    assert sf.A.shape == (1, 6)  # one upper-bound row with its slack
    x = np.array([0.5, 1.0, -4.0, -2.5])
    z = sf.lift(x)
    assert np.all(z >= 0)
    assert np.allclose(sf.recover_x(z), x)


def test_scalar_bounds_broadcast():
    lp = LinearProgram(c=[1, 2, 3], bounds=(-1, 1))
    assert np.all(lp.lb == -1) and np.all(lp.ub == 1)


@pytest.mark.parametrize("seed", range(4))
def test_sparse_input_matches_dense(seed):
    import scipy.sparse as sp
    from lpcore import solve
    dense = instances.random_lp(n=12, m_ub=6, m_eq=3, seed=seed, maximize=bool(seed % 2))
    sparse = LinearProgram(dense.c, sp.csr_array(dense.A_ub), dense.b_ub, sp.csr_array(dense.A_eq),
                           dense.b_eq, dense.bounds, maximize=dense.maximize)
    sd, ss = dense.to_standard_form(), sparse.to_standard_form()
    assert not sp.issparse(sd.A) and sp.issparse(ss.A)
    assert np.allclose(sd.A, ss.A.toarray()) and np.allclose(sd.b, ss.b) and np.allclose(sd.c, ss.c)
    for method in ("highs", "simplex", "ipm"):
        rd, rs = solve(dense, method), solve(sparse, method)
        assert rs.objective == pytest.approx(rd.objective, rel=1e-8)
        assert rs.duals_ub == pytest.approx(rd.duals_ub, abs=1e-6)
        assert rs.reduced_costs == pytest.approx(rd.reduced_costs, abs=1e-6)


def test_bad_inputs():
    with pytest.raises(ValueError):
        LinearProgram(c=[1, 2], A_ub=[[1, 2, 3]], b_ub=[1])
    with pytest.raises(ValueError):
        LinearProgram(c=[1, 2], bounds=[(2, 1), (0, 1)])
    with pytest.raises(ValueError):
        LinearProgram(c=[1, 2], A_eq=[[1, 1]])


def test_violation():
    lp = instances.wyndor()
    assert lp.violation(np.array([2.0, 6.0])) == pytest.approx(0.0)
    assert lp.violation(np.array([5.0, 0.0])) == pytest.approx(1.0)
