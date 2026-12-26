"""Cartera minimax: juego de suma cero contra el escenario de mercado.

El inversor elige pesos ``w`` (suma 1, cada uno <= ``cap``); la naturaleza elige una
distribución ``q`` sobre escenarios con cada probabilidad <= 1/(alpha·S). Con
``alpha <= 1/S`` la naturaleza puede jugar el peor escenario puro; con ``alpha`` mayor, el
valor del juego es la media de la peor fracción ``alpha`` (CVaR). Se resuelve como programa
lineal; su dual es la estrategia óptima de la naturaleza.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class MinimaxSolution:
    weights: np.ndarray        # estrategia del inversor
    adversary: np.ndarray      # distribución de peor caso sobre escenarios
    value: float               # rendimiento garantizado sobre esos escenarios
    exploitability: float      # ganancia total por desviarse; 0 = equilibrio exacto


def _greedy(score: np.ndarray, cap: float) -> float:
    """max score'x con suma 1 y 0 <= x <= cap."""
    s = np.sort(score)[::-1]
    full = min(int(1 / cap + 1e-9), len(s))
    rest = max(1 - full * cap, 0.0)
    return float(cap * s[:full].sum() + (rest * s[full] if full < len(s) else 0.0))


def minimax_portfolio(scenarios: np.ndarray, *, alpha: float = 0.0, cap: float = 1.0) -> MinimaxSolution:
    """``scenarios``: matriz S x N con el rendimiento de cada activo en cada escenario."""
    A = np.asarray(scenarios, float)
    if A.ndim != 2 or 0 in A.shape or not np.isfinite(A).all():
        raise ValueError("scenarios debe ser una matriz finita y no vacía")
    if not 0 <= alpha <= 1 or not 0 < cap <= 1:
        raise ValueError("se requiere alpha en [0, 1] y cap en (0, 1]")
    S, N = A.shape
    cap = max(cap, 1 / N)
    qcap = min(1.0, 1 / (alpha * S)) if alpha > 0 else 1.0
    scale = max(np.abs(A).max(), 1e-12)
    B = A / scale
    # variables: w (N), v, u (S) · min -v + qcap·Σu  s.a.  v - u_s - B_s w <= 0
    res = linprog(np.concatenate([np.zeros(N), [-1.0], np.full(S, qcap)]),
                  A_ub=np.hstack([-B, np.ones((S, 1)), -np.eye(S)]), b_ub=np.zeros(S),
                  A_eq=np.concatenate([np.ones(N), np.zeros(S + 1)])[None], b_eq=[1.0],
                  bounds=[(0, cap)] * N + [(None, None)] + [(0, None)] * S, method="highs")
    if res.status != 0:
        raise RuntimeError(f"el programa lineal no se resolvió: {res.message}")
    w = np.clip(res.x[:N], 0, None)
    w /= w.sum()
    q = np.clip(-res.ineqlin.marginals, 0, None)
    q /= q.sum()
    floor = -_greedy(-(A @ w), qcap)         # mejor respuesta de la naturaleza
    ceiling = _greedy(q @ A, cap)            # mejor respuesta del inversor
    return MinimaxSolution(w, q, floor, max(ceiling - floor, 0.0))


def block_scenarios(returns: np.ndarray, horizon: int = 5) -> np.ndarray:
    """Escenarios = rendimiento compuesto de cada ventana solapada de ``horizon`` barras."""
    logs = np.vstack([np.zeros(returns.shape[1]), np.cumsum(np.log1p(np.maximum(returns, -0.999)), axis=0)])
    return np.expm1(logs[horizon:] - logs[:-horizon])


def rolling_minimax(returns: np.ndarray, targets: np.ndarray, *, lookback: int = 126, every: int = 21,
                    horizon: int = 5, alpha: float = 0.1, cap: float = 0.5) -> np.ndarray:
    """Reaplica el juego en el tiempo usando solo rendimientos anteriores a cada barra."""
    if lookback <= horizon:
        raise ValueError("lookback debe ser mayor que horizon")
    out = np.array(targets, float)
    signs = np.sign(np.where(np.abs(out) > 1e-9, out, 0.0))
    since = every
    for t in range(lookback, len(out)):
        active = np.flatnonzero(signs[t])
        since += 1
        if not len(active):
            continue
        same = np.array_equal(signs[t], signs[t - 1])
        if same and since < every:
            out[t] = out[t - 1]
            continue
        since = 0
        signed = returns[t - lookback:t, active] * signs[t, active]
        sol = minimax_portfolio(block_scenarios(signed, horizon), alpha=alpha, cap=cap)
        out[t] = 0.0
        out[t, active] = sol.weights * signs[t, active]
    return out
