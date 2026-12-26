"""Validación: ¿el resultado sobrevive fuera de muestra y a haber probado muchas variantes?"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.stats import kurtosis, norm, skew

from .costs import Costs
from .data import Panel
from .engine import Result, equity_returns, run, run_many, to_targets
from .metrics import sharpe
from .optimize import allocate

EULER = 0.5772156649015329


def check_causality(panel: Panel, strategy, cuts: int = 6, **params) -> None:
    """Recalcula la estrategia con el futuro borrado y exige las mismas señales pasadas.

    Detecta la mayoría de fugas de información; no es una demostración formal.
    """
    T = len(panel.dates)
    full = np.nan_to_num(np.asarray(strategy(panel, **params), float))
    for n in np.unique(np.linspace(T // 3, T - 1, cuts).astype(int)):
        part = np.nan_to_num(np.asarray(strategy(panel.head(int(n)), **params), float))
        bad = np.abs(part - full[:n]) > 1e-9
        if bad.any():
            t = int(np.argwhere(bad)[0][0])
            raise ValueError(f"la estrategia usa información futura: la señal del "
                             f"{panel.dates[t]:%Y-%m-%d} cambia al conocer datos posteriores al "
                             f"{panel.dates[n - 1]:%Y-%m-%d}")


def expand_grid(grid: dict[str, list]) -> list[dict]:
    return [dict(zip(grid, v)) for v in itertools.product(*grid.values())] if grid else [{}]


def deflated_sharpe(r: np.ndarray, trial_sharpes: np.ndarray, periods: int = 252) -> dict:
    """Probabilidad de que el Sharpe real supere el que daría el azar tras N pruebas.

    Bailey y López de Prado (2014). ``trial_sharpes``: Sharpe anualizado de TODAS las pruebas.
    """
    trials = np.asarray(trial_sharpes, float) / math.sqrt(periods)
    sr, n, T = sharpe(r, 1), len(trials), len(r)
    if n > 1:
        z = (1 - EULER) * norm.ppf(1 - 1 / n) + EULER * norm.ppf(1 - 1 / (n * math.e))
        luck = float(trials.std(ddof=1) * z)
    else:
        luck = 0.0
    if np.std(r) < 1e-12:
        return {"trials": n, "sharpe_by_luck": luck * math.sqrt(periods), "probability": 0.0}
    var = 1 - skew(r) * sr + (kurtosis(r, fisher=False) - 1) / 4 * sr**2
    return {"trials": n, "sharpe_by_luck": luck * math.sqrt(periods),
            "probability": float(norm.cdf((sr - luck) * math.sqrt(T - 1) / math.sqrt(max(var, 1e-12))))}


def overfit_probability(returns: np.ndarray, blocks: int = 12) -> float | None:
    """PBO por validación cruzada combinatoria simétrica (K variantes x barras).

    Fracción de particiones en que la mejor variante dentro de muestra queda por debajo de la
    mediana fuera de muestra. ~0,5 equivale a elegir al azar.
    """
    K, T = returns.shape
    if K < 2 or T < 2 * blocks:
        return None
    L = T // blocks
    b = returns[:, :L * blocks].reshape(K, blocks, L)
    s1, s2 = b.sum(-1), (b**2).sum(-1)
    half = blocks // 2
    masks = np.zeros((math.comb(blocks, half), blocks))
    for i, c in enumerate(itertools.combinations(range(blocks), half)):
        masks[i, list(c)] = 1

    def sr(m):
        n = half * L
        mean = s1 @ m.T / n
        return mean / np.sqrt(np.maximum(s2 @ m.T / n - mean**2, 1e-24))

    ins, out = sr(masks), sr(1 - masks)
    chosen = out[ins.argmax(0), np.arange(len(masks))]
    rank = ((out < chosen).sum(0) + 0.5 * ((out == chosen).sum(0) - 1)) / (K - 1)
    return float(np.mean(rank < 0.5) + 0.5 * np.mean(rank == 0.5))


@njit(cache=True)
def _bootstrap(r, draws, block, seed):
    np.random.seed(seed)
    T = len(r)
    out = np.empty(draws)
    for b in range(draws):
        i = np.random.randint(T)
        s = q = 0.0
        for _ in range(T):
            s += r[i]
            q += r[i] * r[i]
            i = np.random.randint(T) if np.random.random() < 1 / block else (i + 1) % T
        v = (q - s * s / T) / (T - 1)
        out[b] = s / T / np.sqrt(v) if v > 1e-24 else 0.0
    return out


def sharpe_interval(r: np.ndarray, level: float = 0.95, draws: int = 5000, block: float = 10,
                    seed: int = 0, periods: int = 252) -> tuple[float, float]:
    """Intervalo por bootstrap estacionario: conserva la dependencia temporal por bloques."""
    s = _bootstrap(np.ascontiguousarray(r, dtype=float), draws, block, seed) * math.sqrt(periods)
    a = (1 - level) / 2
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))


@dataclass
class WalkForward:
    result: Result                # cartera cosida, simulada de una vez con sus costes
    start: int                    # primera barra fuera de muestra
    folds: list[dict]
    in_sample_sharpe: float       # media de los Sharpe de entrenamiento elegidos
    trials: np.ndarray            # rendimientos de todas las variantes (K x barras)

    @property
    def returns(self) -> np.ndarray:
        return self.result.returns[self.start:]


def grid_targets(panel: Panel, strategy, combos: list[dict], optimizer: str | None = None,
                 **opt) -> np.ndarray:
    out = np.empty((len(combos), *panel.shape))
    for k, params in enumerate(combos):
        w = to_targets(panel, strategy(panel, **params))
        out[k] = allocate(panel, w, optimizer, **opt) if optimizer else w
    return out


def walk_forward(panel: Panel, strategy, grid: dict[str, list], *, train: int = 504, test: int = 126,
                 embargo: int = 5, optimizer: str | None = None, costs: Costs | None = None,
                 cash: float = 1_000_000.0, band: float = 0.0, **opt) -> WalkForward:
    """Elige parámetros en cada ventana de entrenamiento y los opera en la siguiente.

    ``embargo`` descarta barras entre ambas. Las señales pueden usar historia previa a la
    prueba (es información disponible); la elección de parámetros solo usa el entrenamiento.
    """
    T = len(panel.dates)
    if min(train, test) < 20 or embargo < 0:
        raise ValueError("train y test deben ser >= 20 y embargo >= 0")
    if T < train + embargo + 20:
        raise ValueError(f"hay {T} barras; se necesitan al menos {train + embargo + 20}")
    combos = expand_grid(grid)
    targets = grid_targets(panel, strategy, combos, optimizer, **opt)
    trials = equity_returns(run_many(panel, targets, cash=cash, costs=costs, band=band), cash)
    stitched = np.zeros(panel.shape)
    folds = []
    start = train + embargo
    for a in range(start, T, test):
        b = min(a + test, T)
        fit = slice(a - embargo - train, a - embargo)
        sr = sharpe(trials[:, fit])
        k = int(np.argmax(sr))
        stitched[a:b] = targets[k, a:b]
        folds.append({"from": panel.dates[a], "to": panel.dates[b - 1], "params": combos[k],
                      "train_sharpe": float(sr[k]), "_slice": (a, b)})
    res = run(panel, stitched, cash=cash, costs=costs, band=band)
    for f in folds:
        a, b = f.pop("_slice")
        f["test_sharpe"] = sharpe(res.returns[a:b])
    return WalkForward(res, start, folds, float(np.mean([f["train_sharpe"] for f in folds])), trials)
