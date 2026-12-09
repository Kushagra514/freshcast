import numpy as np
import pytest

from freshcast.calibrate import ConformalQuantiles
from freshcast.metrics import mase, pinball, wape, wpe
from freshcast.recovery import local_level, recover_hours
from freshcast.simulate import Economics, simulate


def test_wape_wpe():
    a = np.array([10.0, 0.0, 10.0])
    p = np.array([8.0, 1.0, 13.0])
    assert wape(a, p) == pytest.approx(6 / 20)
    assert wpe(a, p) == pytest.approx(2 / 20)


def test_mase_perfect_is_zero():
    hist = np.tile(np.arange(14.0), (3, 1))
    a = np.ones((3, 7))
    assert mase(a, a, hist) == 0


def test_pinball_asymmetry():
    a = np.array([10.0])
    assert pinball(a, np.array([8.0]), 0.9) == pytest.approx(0.9 * 2 / 10)
    assert pinball(a, np.array([12.0]), 0.9) == pytest.approx(0.1 * 2 / 10)


def _profile():
    share = np.full((1, 24), 1 / 24, dtype=np.float32)
    return share, share * 24, np.array([24.0], dtype=np.float32)


@pytest.mark.parametrize("method", ["observed", "hour_mean", "profile_scale"])
def test_recovery_is_identity_without_stockouts(method):
    share, hm, lvl = _profile()
    y = np.random.default_rng(0).random((1, 24)).astype(np.float32)
    s = np.zeros((1, 24), dtype=np.int8)
    np.testing.assert_allclose(recover_hours(y, s, share, hm, lvl, method), y)


def test_recovery_never_below_observed_and_fills_hidden_hours():
    share, hm, lvl = _profile()
    y = np.ones((1, 24), dtype=np.float32)
    s = np.zeros((1, 24), dtype=np.int8)
    s[0, 18:] = 1
    y[0, 18:] = 0.1
    rec = recover_hours(y, s, share, hm, lvl, "profile_scale")
    assert (rec >= y).all()
    # flat profile, 1 unit/hour in stock and a prior of 24/day -> hidden hours recovered to ~1
    np.testing.assert_allclose(rec[0, 18:], 1.0, atol=1e-5)


def test_local_level_is_leave_one_out():
    sales = np.array([[1.0, 100.0, 1.0]])
    clean = np.ones_like(sales)
    lvl = local_level(sales * clean, clean, np.array([1.0]), 3, window=1, prior_days=0.0)
    assert lvl[0, 1] == pytest.approx(1.0)  # day 1's own 100 is excluded


def test_simulator_perfect_foresight_l1():
    d = np.array([[3.0, 5.0, 2.0]])
    r = simulate(d, d, Economics(shelf_life=1))
    assert r.fill_rate == 1 and r.wasted == 0 and r.lost == 0
    assert r.profit == pytest.approx(10 * (1 - 0.7))


def test_simulator_expiry_and_fifo():
    # order 10 on day 0 with 2-day life, demand 4 then 4: 2 units expire at end of day 1
    d = np.array([[4.0, 4.0]])
    up_to = np.array([[10.0, 0.0]])
    r = simulate(d, up_to, Economics(shelf_life=2))
    assert r.ordered == 10 and r.sold == 8 and r.wasted == 2 and r.end_inventory == 0


def test_simulator_lost_sales():
    r = simulate(np.array([[5.0]]), np.array([[3.0]]), Economics(shelf_life=1))
    assert r.lost == 2 and r.sold == 3


def test_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(1)
    scale = rng.uniform(0.5, 5, 20000)
    pred = scale * 2
    actual = pred + scale * rng.normal(0, 1, 20000)
    cq = ConformalQuantiles.fit(actual[:10000], pred[:10000], scale[:10000])
    q = cq.quantile(pred[10000:], scale[10000:], 0.8)
    assert abs((actual[10000:] <= np.maximum(q, 0)).mean() - 0.8) < 0.02


def test_mip_cuts_the_cheap_sku_when_capacity_binds():
    from freshcast.optimize import StoreProblem, expected_profit, prorata_cut, solve_store

    rng = np.random.default_rng(0)
    # SKU 0 sells ~10 reliably; SKU 1 sells ~1. Truck fits only 10 units, but the wish is 10 + 5.
    sc = np.column_stack([rng.normal(10, 1, 40).clip(0), rng.normal(1, 0.5, 40).clip(0)])
    pb = StoreProblem(sc, np.zeros(2), np.ones(2), np.zeros(2, bool), truck_cap=10, cold_cap=1e9)
    econ = Economics(shelf_life=1)
    sol = solve_store(pb, econ)
    assert sol.order.sum() <= 10 + 1e-9
    assert sol.order[0] >= 8  # keeps the fast seller
    pr = prorata_cut(np.array([10.0, 5.0]), pb)
    assert expected_profit(sol.order, pb, econ) >= expected_profit(pr, pb, econ)


def test_simulate_order_fn_matches_default():
    d = np.array([[3.0, 5.0, 2.0], [1.0, 0.0, 4.0]])
    up = np.full_like(d, 4.0)
    a = simulate(d, up, Economics(shelf_life=2))
    b = simulate(d, None, Economics(shelf_life=2), order_fn=lambda t, inv: np.maximum(up[:, t] - inv.sum(1), 0))
    assert a.profit == pytest.approx(b.profit)
