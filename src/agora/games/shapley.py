"""Valor de Shapley: cuánto aporta cada estrategia al conjunto."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

EXACT_LIMIT = 16


def shapley_values(value: Callable[[np.ndarray], np.ndarray], players: int, *,
                   samples: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (valores, error estándar).

    ``value`` recibe una matriz booleana (coaliciones x jugadores) y da el valor de cada una.
    Exacto hasta 16 jugadores; después, muestreo de permutaciones con pares antitéticos.
    """
    if players < 1:
        raise ValueError("se necesita al menos un jugador")
    if players <= EXACT_LIMIT:
        codes = np.arange(1 << players)
        member = (codes[:, None] >> np.arange(players) & 1).astype(bool)
        v = np.asarray(value(member), float)
        size = member.sum(axis=1)
        weight = np.array([math.factorial(s) * math.factorial(players - s - 1) / math.factorial(players)
                           for s in range(players)])
        phi = np.empty(players)
        for i in range(players):
            without = codes[~member[:, i]]
            phi[i] = weight[size[without]] @ (v[without | (1 << i)] - v[without])
        return phi, np.zeros(players)

    rng = np.random.default_rng(seed)
    pairs = max(samples // 2, 2)
    draws = np.empty((pairs, players))
    for p in range(pairs):
        order = rng.permutation(players)
        total = np.zeros(players)
        for o in (order, order[::-1]):
            chain = np.zeros((players + 1, players), bool)
            for k, i in enumerate(o):
                chain[k + 1:, i] = True
            total[o] += np.diff(np.asarray(value(chain), float))
        draws[p] = total / 2
    return draws.mean(axis=0), draws.std(axis=0, ddof=1) / math.sqrt(pairs)


def shapley_sharpe(returns: np.ndarray, periods: int = 252, **kw) -> tuple[np.ndarray, np.ndarray]:
    """Reparte el Sharpe de la cartera equiponderada entre sus K estrategias.

    Los valores suman el Sharpe del conjunto completo. Es una descripción del pasado, no una
    predicción.
    """
    r = np.asarray(returns, float)
    mu = r.mean(axis=0)
    cov = np.atleast_2d(np.cov(r, rowvar=False))

    def value(member):
        m = member.astype(float)
        var = np.einsum("ij,ij->i", m @ cov, m)
        ok = var > 1e-24
        return np.where(ok, m @ mu / np.sqrt(np.where(ok, var, 1)) * math.sqrt(periods), 0.0)

    return shapley_values(value, r.shape[1], **kw)
