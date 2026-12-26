import numpy as np
import pandas as pd
import pytest

from agora import Costs, Panel, allocate, run, run_many, synthetic, to_targets
from agora.optimize import METHODS
from agora.strategies import sma_cross


def tiny(opens, closes, volume=1e6):
    T = len(opens)
    o, c = np.array(opens, float).reshape(T, -1), np.array(closes, float).reshape(T, -1)
    return Panel(pd.bdate_range("2024-01-01", periods=T), tuple(f"A{i}" for i in range(o.shape[1])),
                 o, np.fmax(o, c), np.fmin(o, c), c, np.full(o.shape, float(volume)))


@pytest.fixture(scope="module")
def panel():
    return synthetic(700, 10, seed=3)


def test_long_by_hand():
    p = tiny([100, 100, 110], [100, 105, 120])
    r = run(p, np.array([[0.0], [1.0], [1.0]]), cash=1000, costs=Costs.zero(), rebalance=False)
    assert r.equity == pytest.approx([1000, 1050, 1200])


def test_short_by_hand():
    p = tiny([100, 100, 90], [100, 95, 80])
    r = run(p, np.array([[0.0], [-1.0], [-1.0]]), cash=1000, costs=Costs.zero(), rebalance=False)
    assert r.equity == pytest.approx([1000, 1050, 1200])


def test_costs_by_hand():
    p = tiny([100, 100, 100], [100, 100, 100])
    c = Costs(slippage_bps=10, commission_bps=5, impact_coef=0, borrow_bps_year=0)
    r = run(p, np.array([[0.5], [0.0], [0.0]]), cash=100_000, costs=c)
    q = r.fills().quantity.iloc[0]
    buy, sell = 100 * 1.001, 100 * 0.999
    assert r.equity[-1] == pytest.approx(100_000 - q * (buy - sell) - q * (buy + sell) * 5e-4)
    m = r.metrics()
    assert 100_000 - r.equity[-1] == pytest.approx(m["total_costs"])


def test_signal_executes_next_open():
    p = tiny([100, 200, 300], [150, 250, 350])
    w = to_targets(p, np.array([[1.0], [0.0], [0.0]]))
    assert w.ravel().tolist() == [0, 1, 0]
    assert run(p, w, costs=Costs.zero()).fills().price.tolist() == [200, 300]


def test_pnl_reconciles_with_ledger(panel):
    rng = np.random.default_rng(1)
    w = to_targets(panel, rng.choice([-1, 0, 1], panel.shape, p=[.3, .3, .4]))
    c = Costs(borrow_bps_year=0)
    r = run(panel, w, costs=c, band=0.1)
    f, t = r.fills(), r.trades()
    flow = -(f.quantity * f.price).sum() - f.commission.sum()
    assert r.equity[-1] == pytest.approx(r.cash0 + flow, rel=1e-10)
    assert r.equity[-1] == pytest.approx(r.cash0 + t.pnl.sum() - t.commission.sum(), rel=1e-10)
    assert f.groupby("asset").quantity.sum().abs().max() < 1e-6


def test_no_lookahead_in_engine(panel):
    w = allocate(panel, to_targets(panel, sma_cross(panel, 5, 20)), "risk_parity")
    full = run(panel, w).equity
    n = 400
    cut = panel.head(n)
    w2 = allocate(cut, to_targets(cut, sma_cross(cut, 5, 20)), "risk_parity")
    np.testing.assert_allclose(w2, w[:n])
    np.testing.assert_allclose(run(cut, w2).equity[:-1], full[:n - 1])


def test_run_many_matches_run(panel):
    w = np.stack([to_targets(panel, sma_cross(panel, f, 50)) for f in (5, 10, 20)])
    many = run_many(panel, w, band=0.05)
    for k in range(3):
        np.testing.assert_array_equal(many[k], run(panel, w[k], band=0.05).equity)


def test_never_overspends_and_new_names_get_funded(panel):
    w = to_targets(panel, sma_cross(panel, 5, 30))
    r = run(panel, w, band=0.2)
    f = r.fills()
    cash = r.cash0 - (f.quantity * f.price + f.commission).cumsum()
    assert cash.min() > -1e-4 * r.cash0
    assert r.metrics()["rejected"] == 0


def test_band_reduces_turnover(panel):
    w = to_targets(panel, sma_cross(panel, 5, 30))
    assert run(panel, w, band=0.2).metrics()["traded"] < run(panel, w).metrics()["traded"]


def test_missing_bars_and_zero_volume_do_not_trade():
    p = tiny([100, np.nan, 100, 100], [100, np.nan, 110, 120])
    r = run(p, np.array([[0.0], [1], [1], [1]]), cash=1000, costs=Costs.zero())
    assert r.fills().date.iloc[0] == p.dates[2]
    q = tiny([100, 100], [100, 200], volume=0)
    assert run(q, np.ones((2, 1)), costs=Costs.zero()).fills().empty


def test_halted_position_keeps_last_price():
    p = tiny([100, 100, np.nan, np.nan, 100], [100, 120, np.nan, np.nan, 100])
    r = run(p, np.array([[0.0], [1], [1], [1], [1]]), cash=1000, costs=Costs.zero(), rebalance=False)
    assert r.equity[2] == r.equity[3] == pytest.approx(1200)


def test_ruin_stops_trading():
    p = tiny([100, 100, 500, 100, 100], [100, 100, 500, 100, 100])
    r = run(p, np.array([[0.0], [-1], [-1], [1], [1]]), cash=1000, costs=Costs.zero())
    assert r.stats["ruin_bar"] == 2
    assert r.equity[-1] == pytest.approx(-3000)
    assert np.isfinite(r.returns).all()


def test_impact_grows_with_capital(panel):
    w = to_targets(panel, sma_cross(panel, 5, 30))
    small, big = (run(panel, w, cash=c).metrics() for c in (1e5, 1e8))
    assert big["total_return"] < small["total_return"]


@pytest.mark.parametrize("method", [*METHODS, "minimax"])
def test_weights_are_valid(panel, method):
    rng = np.random.default_rng(0)
    base = to_targets(panel, rng.choice([-1, 0, 1], panel.shape))
    w = allocate(panel, base, method, every=20)
    assert np.isfinite(w).all()
    np.testing.assert_array_equal(np.sign(np.where(abs(w) > 1e-9, w, 0)) * np.sign(base) >= 0, True)
    live = np.abs(base[130:]).sum(1) > 0
    np.testing.assert_allclose(np.abs(w[130:][live]).sum(1), 1, atol=1e-9)


def reference(panel, method, t, lookback):
    from scipy.optimize import minimize
    x = panel.returns[t - lookback:t]
    S = np.cov(x, rowvar=False) * 1e4
    mu, vol, n = x.mean(0) * 1e2, np.sqrt(np.diag(S)), S.shape[0]
    f = {"max_sharpe": lambda w: -(w @ mu) / np.sqrt(w @ S @ w), "min_variance": lambda w: w @ S @ w,
         "max_diversification": lambda w: -(w @ vol) / np.sqrt(w @ S @ w)}[method]
    best = min((minimize(f, s, method="SLSQP", bounds=[(0, 1)] * n, options={"ftol": 1e-14, "maxiter": 1000},
                         constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
                for s in (np.ones(n) / n, (1 / vol) / (1 / vol).sum())), key=lambda r: r.fun)
    return f, best.fun


@pytest.mark.parametrize("method", ["max_sharpe", "min_variance", "max_diversification"])
def test_optimizer_is_at_least_as_good_as_scipy(panel, method):
    w = allocate(panel, np.full(panel.shape, 0.1), method)
    for t in (100, 300, 600):
        if method == "max_sharpe" and panel.returns[t - 60:t].mean(0).max() <= 0:
            continue
        f, best = reference(panel, method, t, 60)
        assert f(w[t]) <= best + 1e-6 * abs(best)


def test_risk_parity_equalises_risk(panel):
    w = allocate(panel, np.full(panel.shape, 0.1), "risk_parity")
    for t in (60, 300, 699):
        S = np.cov(panel.returns[t - 60:t], rowvar=False)
        rc = w[t] * (S @ w[t])
        np.testing.assert_allclose(rc / rc.sum(), 0.1, atol=1e-7)


def test_bad_input_is_rejected(panel, tmp_path):
    with pytest.raises(ValueError, match="no positivo"):
        tiny([100, -1], [100, 100])
    with pytest.raises(ValueError, match="forma"):
        to_targets(panel, np.ones((3, 3)))
    with pytest.raises(ValueError):
        Costs(slippage_bps=-1)
    with pytest.raises(ValueError):
        run(panel, np.zeros(panel.shape), cash=0)
    (tmp_path / "X.csv").write_text("date,open\n2024-01-01,1\n")
    with pytest.raises(ValueError, match="close"):
        Panel.from_csv(tmp_path)


def test_csv_round_trip(panel, tmp_path):
    for s, f in panel.frames().items():
        f.rename_axis("Date").to_csv(tmp_path / f"{s}.csv")
    q = Panel.from_csv(tmp_path)
    np.testing.assert_allclose(q.close, panel.close)
    long = pd.concat(f.assign(symbol=s) for s, f in panel.frames().items()).rename_axis("date")
    long.to_csv(tmp_path / "all.csv")
    np.testing.assert_allclose(Panel.from_csv(tmp_path / "all.csv").open, panel.open)
