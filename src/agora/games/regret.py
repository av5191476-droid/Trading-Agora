"""Asignación en línea sin arrepentimiento (AdaHedge).

El inversor juega contra una naturaleza arbitraria: en cada barra reparte capital entre K
estrategias y después observa sus rendimientos. AdaHedge ajusta sola su tasa de aprendizaje.
Sea cual sea la secuencia, la suma de rendimientos queda por debajo de la de la MEJOR
estrategia individual, elegida a posteriori, en no más que ``regret_bound``.

De Rooij, van Erven, Grünwald y Koolen (2014), "Follow the Leader If You Can, Hedge If You
Must", JMLR 15.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True)
def _adahedge(gains):
    T, K = gains.shape
    weights = np.empty((T, K))
    loss = np.zeros(K)
    delta = 0.0
    lnk = np.log(K)
    for t in range(T):
        low = loss.min()
        if delta <= 0.0:                     # tasa infinita: sigue al líder
            w = (loss == low).astype(np.float64)
            w /= w.sum()
        else:
            eta = lnk / delta
            w = np.exp(-eta * (loss - low))
            w /= w.sum()
        weights[t] = w
        l = -gains[t]
        h = (w * l).sum()                    # pérdida del inversor
        base = l.min()
        if delta <= 0.0:
            mix = np.inf
            for k in range(K):
                if w[k] > 0:
                    mix = min(mix, l[k])
        else:
            mix = base - np.log((w * np.exp(-eta * (l - base))).sum()) / eta
        delta += max(0.0, h - mix)
        loss += l
    return weights


def adahedge(returns: np.ndarray) -> np.ndarray:
    """Pesos (barras x K). La fila ``t`` usa solo rendimientos anteriores a ``t``."""
    g = np.ascontiguousarray(returns, dtype=float)
    if g.ndim != 2 or g.shape[1] < 1 or not np.isfinite(g).all():
        raise ValueError("returns debe ser una matriz finita barras x estrategias")
    if g.shape[1] == 1:
        return np.ones_like(g)
    return _adahedge(g)


def regret(returns: np.ndarray, weights: np.ndarray) -> float:
    """Arrepentimiento realizado frente a la mejor estrategia fija (suma de rendimientos)."""
    return float(returns.sum(axis=0).max() - (weights * returns).sum())


def regret_bound(returns: np.ndarray) -> float:
    """Cota de AdaHedge en el peor caso: S·sqrt(T ln K) + S(16/3 ln K + 2)."""
    T, K = returns.shape
    S = float((returns.max(axis=1) - returns.min(axis=1)).max())
    return S * math.sqrt(T * math.log(K)) + S * (16 / 3 * math.log(K) + 2)
