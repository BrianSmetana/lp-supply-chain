"""Phase 3: scenarios, two-stage stochastic program, Benders decomposition."""

import numpy as np
import pytest

from lpcore import Status
from supplychain import CostAssumptions, build_planning_data, solve_plan
from supplychain.benders import solve_benders
from supplychain.forecast import GBMForecaster, Panel
from supplychain.m5 import synthetic_weekly
from supplychain.scenarios import (
    bootstrap_scenarios, forecast_errors, independent_scenarios, scenario_diagnostics, series_to_rkt,
)
from supplychain.stochastic import (
    FirstStage, evaluate_plan, solve_recourse, solve_two_stage, stochastic_metrics,
)

REGIONS = ["CA_1", "CA_3", "TX_2", "WI_1"]


def make_data(T=3, seed=0, **overrides):
    rng = np.random.default_rng(seed)
    base = np.array([20000.0, 3000.0, 7000.0])
    demand = base[None, :, None] * rng.uniform(0.6, 1.4, (len(REGIONS), 3, T))
    return build_planning_data(demand, REGIONS, assumptions=CostAssumptions(**overrides))


def make_scenarios(data, n=8, seed=1):
    """Correlated scenarios: a common network-wide shock plus small cell noise."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 0.12, (n, 1, 1, 1))
    cell = rng.normal(0, 0.05, (n, *data.demand.shape))
    return data.demand[None] * np.exp(common + cell)


@pytest.fixture(scope="module")
def setup():
    data = make_data()
    scen = make_scenarios(data)
    return data, scen, stochastic_metrics(data, scen)


# ------------------------------------------------------------- two-stage

def test_one_scenario_equals_deterministic_model():
    data = make_data(T=4)
    assert solve_two_stage(data, data.demand).objective == pytest.approx(
        solve_plan(data, "highs").objective, rel=1e-9)


def test_textbook_inequalities(setup):
    """EV <= WS <= RP <= EEV (Birge & Louveaux), so VSS >= 0 and EVPI >= 0."""
    _, _, m = setup
    tol = 1e-7 * m["RP"]
    assert m["EV"] <= m["WS"] + tol
    assert m["WS"] <= m["RP"] + tol
    assert m["RP"] <= m["EEV"] + tol
    assert m["VSS"] >= -tol and m["EVPI"] >= -tol


def test_rp_plan_reevaluates_to_rp(setup):
    data, scen, m = setup
    rp = m["rp_solution"]
    ev = evaluate_plan(data, rp.first, scen)
    assert ev["total_cost"].mean() == pytest.approx(rp.objective, rel=1e-8)
    assert ev["total_cost"] - ev["first_cost"] == pytest.approx(rp.recourse_costs, rel=1e-6)
    assert ev["fill_rate"] == pytest.approx(rp.fill_rates, abs=1e-8)


def test_cost_decomposition(setup):
    data, scen, m = setup
    rp = m["rp_solution"]
    assert rp.first_cost + rp.recourse_costs.mean() == pytest.approx(rp.objective, rel=1e-9)
    assert np.all(rp.capacity_value >= -1e-9)


def test_complete_recourse_absorbs_any_plan():
    """Even an absurd plan (10x arrivals, beyond DC storage) has a feasible recourse."""
    data = make_data()
    sol = solve_two_stage(data, data.demand)
    huge = FirstStage(sol.first.produce * 10, sol.first.overtime, sol.first.ship_pw * 10)
    rec = solve_recourse(data, huge, data.demand)
    assert rec.values["dispose"].sum() > 0
    assert rec.fill_rate == pytest.approx(1.0)


def test_recourse_duals_are_subgradients():
    data = make_data()
    sol = solve_two_stage(data, data.demand * 0.9)
    first = sol.first
    rec = solve_recourse(data, first, data.demand)
    for (p, w, k, t) in [(0, 0, 0, 0), (1, 2, 1, 1), (2, 1, 2, 2)]:
        for delta in (+50.0, -50.0):
            ship = first.ship_pw.copy()
            ship[p, w, k, t] = max(ship[p, w, k, t] + delta, 0.0)
            step = ship[p, w, k, t] - first.ship_pw[p, w, k, t]
            if step == 0:
                continue
            moved = solve_recourse(data, FirstStage(first.produce, first.overtime, ship), data.demand)
            # convexity: Q(a + step) >= Q(a) + pi * step
            assert moved.cost >= rec.cost + rec.balance_duals[w, k, t] * step - 1e-6 * rec.cost


# ---------------------------------------------------------------- Benders

@pytest.mark.parametrize("mode", ["none", "trust_region", "level"])
def test_benders_matches_extensive_form(setup, mode):
    data, scen, m = setup
    b = solve_benders(data, scen, mode=mode, tol=1e-7)
    assert b.converged
    assert b.objective == pytest.approx(m["RP"], rel=1e-6)
    # the lower bound is valid in every mode, and never above the optimum
    assert all(lb <= m["RP"] * (1 + 1e-7) for lb in b.lower_bounds)
    assert np.all(np.diff(b.lower_bounds) >= -1e-6 * m["RP"])   # cuts only accumulate
    assert np.all(np.diff(b.upper_bounds) <= 1e-9)              # incumbent never gets worse
    reeval = evaluate_plan(data, b.first, scen)["total_cost"].mean()
    assert reeval == pytest.approx(b.objective, rel=1e-8)


def test_stabilisation_reduces_iterations(setup):
    data, scen, _ = setup
    plain = solve_benders(data, scen, mode="none").iterations
    assert solve_benders(data, scen, mode="trust_region").iterations < plain
    assert solve_benders(data, scen, mode="level").iterations < plain


@pytest.mark.parametrize("mode", ["none", "trust_region", "level"])
def test_benders_without_warm_start(mode):
    data = make_data(T=2)
    scen = make_scenarios(data, n=4)
    b = solve_benders(data, scen, mode=mode, warm_start=False, tol=1e-7)
    assert b.converged
    assert b.objective == pytest.approx(solve_two_stage(data, scen).objective, rel=1e-6)


def test_benders_rejects_unknown_mode(setup):
    data, scen, _ = setup
    with pytest.raises(ValueError):
        solve_benders(data, scen, mode="bundle")


# -------------------------------------------------------------- scenarios

def test_bootstrap_applies_whole_error_matrices():
    rng = np.random.default_rng(0)
    median = rng.uniform(100, 200, (5, 4))
    errors = rng.uniform(0.8, 1.2, (7, 5, 4))
    sc = bootstrap_scenarios(median, errors, n=7, seed=3)
    ratios = sc / median
    assert all(any(np.allclose(r, e) for e in errors) for r in ratios)
    assert len({tuple(np.round(r.ravel(), 12)) for r in ratios}) == 7   # no repeats when n <= O


def test_independent_scenarios_match_quantiles():
    q50 = np.full((3, 2), 1000.0)
    sc = independent_scenarios(q50 * 0.8, q50, q50 * 1.3, n=40000, seed=0)
    lo, mid, hi = np.percentile(sc, [10, 50, 90], axis=0)
    assert lo == pytest.approx(800, rel=0.02)
    assert mid == pytest.approx(1000, rel=0.02)
    assert hi == pytest.approx(1300, rel=0.02)


def test_correlation_widens_the_total():
    """Same per-cell spread, but correlated cells give a far wider network total."""
    rng = np.random.default_rng(0)
    median = np.full((30, 13), 1000.0)
    common = np.exp(rng.normal(0, 0.1, (200, 1, 1))) * np.ones((200, 30, 13))
    indep = np.exp(rng.normal(0, 0.1, (200, 30, 13)))
    actual = median * 1.15
    d_corr = scenario_diagnostics(median * common, actual)
    d_ind = scenario_diagnostics(median * indep, actual)
    assert d_corr["total_cv"] > 10 * d_ind["total_cv"]
    assert d_ind["actual_total_percentile"] == 1.0          # independent: "impossible" outcome
    assert d_corr["actual_total_percentile"] < 1.0


def test_series_to_rkt():
    keys = [("WI_1", "HOBBIES"), ("CA_1", "FOODS"), ("CA_1", "HOBBIES"), ("WI_1", "FOODS")]
    arr = np.arange(2 * 4 * 3).reshape(2, 4, 3)
    out = series_to_rkt(arr, keys, ["CA_1", "WI_1"], ["FOODS", "HOBBIES"])
    assert out.shape == (2, 2, 2, 3)
    assert np.array_equal(out[:, 1, 0], arr[:, 3])          # WI_1 FOODS
    assert np.array_equal(out[:, 0, 1], arr[:, 2])          # CA_1 HOBBIES


def test_forecast_errors_are_out_of_sample():
    panel = Panel.from_weekly(synthetic_weekly(n_weeks=160))
    plan_origin, H = 150, 13
    factory = lambda: GBMForecaster(quantiles=(0.5,), max_iter=30)  # noqa: E731
    err, origins = forecast_errors(panel, plan_origin, H, lookback=6, refit_every=3, model_factory=factory)
    assert err.shape == (6, panel.n_series, H)
    assert origins.max() + H <= plan_origin
    tampered = Panel(panel.keys, panel.week_start, panel.y.copy(), panel.price, panel.snap, panel.events)
    tampered.y[:, plan_origin + 1 :] *= 5.0
    err2, _ = forecast_errors(tampered, plan_origin, H, lookback=6, refit_every=3, model_factory=factory)
    assert np.allclose(err, err2)
