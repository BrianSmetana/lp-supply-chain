import numpy as np
import pandas as pd
import pytest

from lpcore import Status
from supplychain import STORES, CostAssumptions, build_planning_data, haversine_miles, solve_plan
from supplychain.forecast import GBMForecaster, MovingAverage, Panel, SeasonalNaive, backtest
from supplychain.m5 import load_weekly, synthetic_weekly, to_array
from supplychain.model import build_lp

REGIONS = ["CA_1", "CA_3", "TX_2", "WI_1"]


def small_data(T=4, seed=0, **assumption_overrides):
    rng = np.random.default_rng(seed)
    base = np.array([20000.0, 3000.0, 7000.0])
    demand = base[None, :, None] * rng.uniform(0.6, 1.4, (len(REGIONS), 3, T))
    return build_planning_data(demand, REGIONS, assumptions=CostAssumptions(**assumption_overrides))


# ----------------------------------------------------------------- network

def test_haversine_known_distance():
    # Los Angeles - San Francisco is about 347 miles great-circle.
    assert haversine_miles(STORES["CA_1"], STORES["CA_3"]) == pytest.approx(347, abs=5)


# ------------------------------------------------------------------- model

@pytest.mark.parametrize("method", ["simplex", "ipm"])
def test_plan_matches_highs(method):
    data = small_data()
    ref = solve_plan(data, "highs")
    sol = solve_plan(data, method)
    assert sol.status is Status.OPTIMAL
    assert sol.objective == pytest.approx(ref.objective, rel=1e-7)
    assert sum(sol.costs.values()) == pytest.approx(sol.objective, rel=1e-9)


def test_plan_is_physically_consistent():
    data = small_data()
    s = solve_plan(data, "highs")
    v = s.values
    tol = 1e-6 * data.demand.max()
    # production leaves the plants, demand is met or recorded as lost
    assert np.allclose(v["produce"], v["ship_pw"].sum(axis=1), atol=tol)
    assert np.allclose(v["ship_wr"].sum(axis=0) + v["shortage"], data.demand, atol=tol)
    # DC inventory balance
    inflow = v["ship_pw"].sum(axis=0)          # (W, K, T)
    outflow = v["ship_wr"].sum(axis=1)         # (W, K, T)
    prev = np.concatenate([data.init_inv[:, :, None], v["inventory"][:, :, :-1]], axis=2)
    assert np.allclose(prev + inflow - outflow, v["inventory"], atol=tol)
    # capacity and storage limits
    assert np.all(v["produce"].sum(axis=1) <= data.capacity + v["overtime"] + tol)
    assert np.all(v["overtime"] <= data.overtime_cap + tol)
    assert np.all(v["inventory"].sum(axis=1) <= data.storage_cap[:, None] + tol)


def test_tight_capacity_creates_shortage_and_capacity_value():
    data = small_data(capacity_ratio=0.7, overtime_ratio=0.05)
    s = solve_plan(data, "highs")
    assert s.fill_rate < 1.0
    assert s.capacity_value.max() > 0
    assert np.all(s.capacity_value >= -1e-9)
    assert np.all(s.marginal_cost_to_serve >= -1e-9)


def _objective(data):
    return solve_plan(data, "highs").objective


@pytest.mark.parametrize("capacity_ratio", [1.05, 0.75])
def test_demand_duals_are_subgradients(capacity_ratio):
    """The optimal cost is convex in demand, and every dual is a subgradient:
    left difference <= dual <= right difference."""
    data = small_data(capacity_ratio=capacity_ratio)
    duals = solve_plan(data, "highs").marginal_cost_to_serve
    base = _objective(data)
    delta = 1.0
    for (r, k, t) in [(0, 0, 0), (1, 1, 2), (3, 2, 3), (2, 0, 1)]:
        up, down = data.demand.copy(), data.demand.copy()
        up[r, k, t] += delta
        down[r, k, t] -= delta
        right = (_objective(_with(data, demand=up)) - base) / delta
        left = (base - _objective(_with(data, demand=down))) / delta
        assert left - 1e-6 <= duals[r, k, t] <= right + 1e-6


def test_capacity_duals_are_subgradients():
    data = small_data(capacity_ratio=0.8)
    value = solve_plan(data, "highs").capacity_value
    base = _objective(data)
    for (p, t) in [(0, 0), (1, 2), (2, 3)]:
        more = data.capacity.copy()
        more[p, t] += 1.0
        saving = base - _objective(_with(data, capacity=more))
        less = data.capacity.copy()
        less[p, t] -= 1.0
        loss = _objective(_with(data, capacity=less)) - base
        assert saving - 1e-6 <= value[p, t] <= loss + 1e-6


def _with(data, **changes):
    from dataclasses import replace
    return replace(data, **changes)


def test_lp_size():
    data = small_data(T=4)
    lp, var, rows = build_lp(data)
    P, W, R, K, T = data.sizes
    assert lp.n_vars == P*K*T + P*T + P*W*K*T + W*R*K*T + W*K*T + R*K*T
    assert lp.n_ub == P*T + W*T
    assert lp.n_eq == P*K*T + W*K*T + R*K*T


# --------------------------------------------------------------------- M5

def _write_fake_m5(path):
    """Two stores, two items, 17 days: two full Walmart weeks plus a partial one."""
    days = pd.date_range("2011-01-29", periods=17)          # M5 starts on Saturday 2011-01-29
    cal = pd.DataFrame({
        "date": days.strftime("%Y-%m-%d"),
        "wm_yr_wk": [11101] * 7 + [11102] * 7 + [11103] * 3,
        "d": [f"d_{i}" for i in range(1, 18)],
        "event_name_1": [None] * 9 + ["SuperBowl"] + [None] * 7,
        "snap_CA": [1, 1, 0, 0, 0, 0, 0] + [0] * 10,
        "snap_TX": [0] * 7 + [1, 1, 1, 0, 0, 0, 0] + [0] * 3,
        "snap_WI": [0] * 17,
    })
    cal.to_csv(path / "calendar.csv", index=False)
    sales = pd.DataFrame({
        "id": ["FOODS_1_001_CA_1", "HOBBIES_1_001_CA_1", "FOODS_1_001_TX_1", "FOODS_1_002_TX_1"],
        "item_id": ["FOODS_1_001", "HOBBIES_1_001", "FOODS_1_001", "FOODS_1_002"],
        "dept_id": ["FOODS_1", "HOBBIES_1", "FOODS_1", "FOODS_1"],
        "cat_id": ["FOODS", "HOBBIES", "FOODS", "FOODS"],
        "store_id": ["CA_1", "CA_1", "TX_1", "TX_1"],
        "state_id": ["CA", "CA", "TX", "TX"],
    })
    for i in range(1, 18):
        sales[f"d_{i}"] = [i, 1, 2, 3]
    sales.to_csv(path / "sales_train_evaluation.csv", index=False)
    pd.DataFrame({
        "store_id": ["CA_1", "CA_1", "TX_1", "TX_1", "TX_1", "CA_1"],
        "item_id": ["FOODS_1_001", "HOBBIES_1_001", "FOODS_1_001", "FOODS_1_002", "FOODS_1_001", "FOODS_1_001"],
        "wm_yr_wk": [11101, 11101, 11101, 11101, 11102, 11102],
        "sell_price": [2.0, 5.0, 2.0, 4.0, 2.5, 2.2],
    }).to_csv(path / "sell_prices.csv", index=False)


def test_load_weekly_from_raw_files(tmp_path):
    _write_fake_m5(tmp_path)
    cache = tmp_path / "weekly.csv"
    w = load_weekly(tmp_path, cache=cache)
    assert cache.exists()
    assert sorted(w["wm_yr_wk"].unique()) == [11101, 11102]           # partial week dropped
    row = w.set_index(["store_id", "cat_id", "week"])
    assert row.loc[("CA_1", "FOODS", 0), "units"] == sum(range(1, 8))
    assert row.loc[("CA_1", "FOODS", 1), "units"] == sum(range(8, 15))
    assert row.loc[("TX_1", "FOODS", 0), "units"] == 7 * (2 + 3)
    assert row.loc[("CA_1", "FOODS", 0), "snap_days"] == 2             # CA flags for a CA store
    assert row.loc[("TX_1", "FOODS", 1), "snap_days"] == 3             # TX flags for a TX store
    assert row.loc[("CA_1", "HOBBIES", 1), "event_days"] == 1
    assert row.loc[("TX_1", "FOODS", 0), "price"] == pytest.approx(3.0)  # mean of 2.0 and 4.0
    assert row.loc[("CA_1", "HOBBIES", 1), "price"] == pytest.approx(5.0)  # forward-filled
    assert row.loc[("CA_1", "FOODS", 0), "week_start"] == pd.Timestamp("2011-01-29")
    # the second call reads the cache
    pd.testing.assert_frame_equal(load_weekly(tmp_path / "nowhere", cache=cache), w, check_dtype=False)


def test_missing_files_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="kaggle"):
        load_weekly(tmp_path, cache=None)


def test_to_array():
    w = synthetic_weekly(n_weeks=10)
    arr = to_array(w, "units", ["CA_1", "WI_3"], ["FOODS", "HOBBIES"], range(3, 6))
    assert arr.shape == (2, 2, 3)
    expected = w.query("store_id == 'WI_3' and cat_id == 'HOBBIES' and week == 4")["units"].item()
    assert arr[1, 1, 1] == expected


# --------------------------------------------------------------- forecasts

@pytest.fixture(scope="module")
def panel():
    return Panel.from_weekly(synthetic_weekly())


def test_seasonal_naive_is_last_year(panel):
    pred = SeasonalNaive().predict(panel, origin=200, horizon=13)[0.5]
    assert np.array_equal(pred, panel.y[:, 149:162])


def test_gbm_quantiles_ordered_and_beats_moving_average(panel):
    origin, horizon = panel.n_weeks - 14, 13
    gbm = GBMForecaster(max_iter=150).fit(panel, origin, horizon)
    pred = gbm.predict(panel, origin, horizon)
    assert pred[0.1].shape == (panel.n_series, horizon)
    assert np.all(pred[0.1] <= pred[0.5]) and np.all(pred[0.5] <= pred[0.9])
    res = backtest(panel, [MovingAverage(8), GBMForecaster(max_iter=150)], [origin], horizon)
    wape = res.set_index("model")["wape"]
    assert wape["gbm"] < wape["moving_average_8"]
    assert 0.5 <= res.set_index("model").loc["gbm", "coverage"] <= 1.0


def test_trend_base_projects_growth():
    """On a series growing exactly 10 % a year, the trend base is level * 1.1^(h/52)."""
    from supplychain.forecast import _features, LEVEL_WEEKS
    n = 200
    y = 1000.0 * 1.1 ** (np.arange(n) / 52)
    weeks = pd.date_range("2011-01-29", periods=n, freq="7D")
    p = Panel(keys=[("CA_1", "FOODS")], week_start=pd.DatetimeIndex(weeks), y=y[None, :],
              price=np.ones((1, n)), snap=np.zeros((1, n)), events=np.zeros((1, n)))
    origin, H = 150, 13
    _, flat, _ = _features(p, origin, H, trend=False)
    _, trend, _ = _features(p, origin, H, trend=True)
    level = y[origin - LEVEL_WEEKS + 1 : origin + 1].mean()
    assert np.allclose(flat, level)
    assert np.allclose(trend, level * 1.1 ** (np.arange(1, H + 1) / 52), rtol=1e-9)


def test_calibrated_gbm(panel):
    origin, H = panel.n_weeks - 14, 13
    m = GBMForecaster(max_iter=60, trend=True, half_life=52, calibrate=True, calib_origins=4)
    pred = m.fit(panel, origin, H).predict(panel, origin, H)
    assert m.bias_factor.shape == (H,) and np.all(m.bias_factor > 0)
    assert np.isfinite(m.widen)
    assert np.all(pred[0.1] <= pred[0.5]) and np.all(pred[0.5] <= pred[0.9])
    assert np.all(pred[0.1] >= 0)


def test_calibration_only_uses_observed_data(panel):
    """Changing anything after the origin must not change a calibrated forecast."""
    origin, H = panel.n_weeks - 30, 13
    m = GBMForecaster(max_iter=40, calibrate=True, calib_origins=3)
    before = m.fit(panel, origin, H).predict(panel, origin, H)[0.5]
    tampered = Panel(panel.keys, panel.week_start, panel.y.copy(), panel.price, panel.snap, panel.events)
    tampered.y[:, origin + 1 :] *= 10.0
    after = m.fit(tampered, origin, H).predict(tampered, origin, H)[0.5]
    assert np.allclose(before, after)


def test_gbm_can_forecast_past_the_data(panel):
    origin = panel.n_weeks - 1
    pred = GBMForecaster(max_iter=50).fit(panel, origin, 13).predict(panel, origin, 13)
    assert np.all(np.isfinite(pred[0.5])) and np.all(pred[0.5] > 0)
