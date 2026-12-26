import math

import numpy as np
import pytest

from agora.games import (adahedge, minimax_portfolio, nash_execution, regret_bound, shapley_sharpe,
                         shapley_values)
from agora.games.minimax import rolling_minimax
from agora.games.regret import regret


@pytest.mark.parametrize("kind", ["azar", "alterna", "ganador", "adaptativo"])
@pytest.mark.parametrize("K", [2, 5, 20])
def test_regret_never_exceeds_bound(kind, K):
    rng, T = np.random.default_rng(K), 1500
    r = rng.normal(0, 0.01, (T, K))
    if kind == "alterna":
        r[:] = 0
        r[np.arange(T), np.arange(T) % K] = 0.01
        r[0, 0] = 0.005
    elif kind == "ganador":
        r[:, -1] += 0.01
    elif kind == "adaptativo":                    # castiga siempre a la estrategia más ponderada
        r[:] = 0
        for t in range(T):
            r[t, adahedge(r[: t + 1])[t].argmax()] = -0.01
    assert regret(r, adahedge(r)) <= regret_bound(r)


def test_adahedge_is_causal():
    r = np.random.default_rng(0).normal(0, 0.01, (300, 4))
    np.testing.assert_array_equal(adahedge(r)[:200], adahedge(r[:200]))
    assert np.allclose(adahedge(r).sum(1), 1)


def test_minimax_known_game():
    s = minimax_portfolio(np.array([[3.0, -1.0], [-2.0, 2.0]]))     # equilibrio mixto a mano
    assert s.weights == pytest.approx([3 / 8, 5 / 8])
    assert s.adversary == pytest.approx([1 / 2, 1 / 2])
    assert s.value == pytest.approx(1 / 2)


@pytest.mark.parametrize("alpha,cap", [(0, 1), (0.1, 1), (0.1, 0.3), (0.25, 0.15), (1, 0.4)])
def test_minimax_is_equilibrium(alpha, cap):
    A = np.random.default_rng(1).normal(0, 0.02, (90, 12))
    s = minimax_portfolio(A, alpha=alpha, cap=cap)
    assert s.exploitability < 1e-9
    assert s.weights.max() <= cap + 1e-9
    k = alpha * 90
    if k == int(k) and k > 0:
        assert s.value == pytest.approx(np.sort(A @ s.weights)[: int(k)].mean())


def test_rolling_minimax_is_causal():
    r = np.random.default_rng(2).normal(0, 0.01, (400, 5))
    w = np.full(r.shape, 0.2)
    np.testing.assert_allclose(rolling_minimax(r, w)[:300], rolling_minimax(r[:300], w[:300]))


def test_execution_is_nash_equilibrium():
    g = nash_execution([1e5, 4e4, -2e4], 12, eta=2.5e-6, gamma=2.5e-7, sigma=0.95, risk_aversion=1e-6)
    assert g.trades.sum(1) == pytest.approx([1e5, 4e4, -2e4])
    assert g.max_deviation_gain < 1e-6 * abs(g.costs).max()
    assert g.costs[0] <= g.twap_cost


def test_single_trader_matches_almgren_chriss():
    X, T, eta, sigma, lam = 1e5, 10, 2.5e-6, 0.95, 1e-6
    g = nash_execution([X], T, eta=eta, gamma=0, sigma=sigma, risk_aversion=lam)
    k = math.acosh(1 + lam * sigma**2 / eta / 2)                  # solución cerrada discreta
    held = X * np.sinh(k * (T - np.arange(T + 1))) / math.sinh(k * T)
    np.testing.assert_allclose(g.trades[0], -np.diff(held), rtol=1e-8)
    assert g.price_of_anarchy == pytest.approx(1)


def test_competition_costs_and_speeds_up():
    kw = dict(eta=2.5e-6, gamma=1e-6, sigma=0.95, risk_aversion=0)
    g = nash_execution([1e5, 1e5], 10, **kw)
    assert g.price_of_anarchy > 1
    assert g.trades[0, 0] > 1e5 / 10                              # solo, vendería uniforme


def test_shapley_axioms():
    # guante izquierdo {0}, derechos {1, 2}: valores conocidos 2/3, 1/6, 1/6
    phi, _ = shapley_values(lambda m: (m[:, 0] & (m[:, 1] | m[:, 2])).astype(float), 3)
    assert phi == pytest.approx([2 / 3, 1 / 6, 1 / 6])
    r = np.random.default_rng(4).normal(0.0005, 0.01, (800, 6))
    phi, _ = shapley_sharpe(r)
    mix = r.mean(1)
    assert phi.sum() == pytest.approx(mix.mean() / mix.std(ddof=1) * math.sqrt(252))


def test_shapley_sampling_agrees_with_exact():
    w = np.arange(1, 21, dtype=float)                             # juego cuadrático: φ = w·Σw
    phi, se = shapley_values(lambda m: (m @ w) ** 2, 20, samples=2000)
    np.testing.assert_allclose(phi, w * w.sum(), rtol=1e-9, atol=1e-6 + 5 * se.max())
