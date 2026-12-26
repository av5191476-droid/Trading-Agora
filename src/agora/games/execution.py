"""Ejecución óptima cuando otros operadores negocian lo mismo (equilibrio de Nash).

Extensión a varios jugadores del modelo de Almgren-Chriss, en tiempo discreto y lazo
abierto. El jugador ``i`` vende ``X_i`` acciones (negativo = compra) en ``T`` periodos::

    coste_i = Σ_t u_it · (eta·U_t + gamma·(Σ_{s<t} U_s + U_t/2)) + lam·sigma²·Σ_t x_it²

con ``U_t`` el volumen total de todos y ``x_it`` lo que le queda por vender. Cada problema es
convexo, así que las condiciones de primer orden conjuntas son un sistema lineal y su
solución es un equilibrio: nadie mejora cambiando solo su calendario.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExecutionGame:
    trades: np.ndarray           # jugadores x periodos
    costs: np.ndarray            # coste esperado + penalización de riesgo por jugador
    cooperative: np.ndarray      # calendario que minimiza el coste conjunto
    cooperative_cost: float
    twap_cost: float             # coste del jugador 0 si usa TWAP y los demás no cambian
    max_deviation_gain: float    # mejora posible desviándose en solitario (≈ 0)

    @property
    def price_of_anarchy(self) -> float | None:
        """Coste total en equilibrio / coste cooperativo; None si no es interpretable."""
        return float(self.costs.sum() / self.cooperative_cost) if self.cooperative_cost > 0 else None


def nash_execution(shares, periods: int, *, eta: float, gamma: float, sigma: float,
                   risk_aversion: float = 0.0) -> ExecutionGame:
    X = np.atleast_1d(np.asarray(shares, float))
    n, T = len(X), int(periods)
    if T < 1 or not np.isfinite(X).all():
        raise ValueError("periods debe ser >= 1 y shares finito")
    if eta <= 0 or min(gamma, sigma, risk_aversion) < 0:
        raise ValueError("se requiere eta > 0 y gamma, sigma, risk_aversion >= 0")
    I, C = np.eye(T), np.tril(np.ones((T, T)))
    M = eta * I + gamma * (C - 0.5 * I)               # precio pagado = M U
    risk = risk_aversion * sigma**2
    R = 2 * risk * C.T @ C
    r0 = 2 * risk * C.sum(axis=0)

    def cost(i, u):
        x = X[i] - np.cumsum(u[i])
        return float(u[i] @ M @ u.sum(axis=0) + risk * x @ x)

    def solve(cross, own):
        """Condiciones de primer orden de todos los jugadores más sus restricciones Σu = X."""
        H = np.kron(np.ones((n, n)), cross) + np.kron(np.eye(n), own)
        E = np.kron(np.eye(n), np.ones((1, T)))
        K = np.block([[H, -E.T], [E, np.zeros((n, n))]])
        rhs = np.concatenate([np.kron(X, r0), X])
        # sin riesgo, el reparto cooperativo entre jugadores no es único
        return np.linalg.lstsq(K, rhs, rcond=None)[0][: n * T].reshape(n, T)

    u = solve(M, M.T + R)
    coop = solve(M + M.T, R)

    gain = 0.0
    for i in range(n):                                # mejor respuesta de cada jugador
        others = u.sum(axis=0) - u[i]
        K = np.block([[M + M.T + R, -np.ones((T, 1))], [np.ones((1, T)), np.zeros((1, 1))]])
        best = np.linalg.solve(K, np.concatenate([X[i] * r0 - M @ others, [X[i]]]))[:T]
        dev = u.copy()
        dev[i] = best
        gain = max(gain, cost(i, u) - cost(i, dev))
    twap = u.copy()
    twap[0] = X[0] / T
    return ExecutionGame(u, np.array([cost(i, u) for i in range(n)]), coop,
                         sum(cost(i, coop) for i in range(n)), cost(0, twap), gain)
