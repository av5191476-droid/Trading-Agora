"""Estrategias. Una estrategia es ``f(panel, **parametros) -> señales`` (barras x activos).

La fila ``t`` se decide al cierre de ``t`` y se ejecuta en la apertura siguiente; solo puede
usar datos hasta ``t``. Señal: 1 largo, -1 corto, 0 fuera; se admiten fracciones.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable

import numpy as np

from .data import Panel
from .kernel import ffill, rolling_mean, rolling_std

Strategy = Callable[..., np.ndarray]


def sma_cross(panel: Panel, fast: int = 20, slow: int = 100, short: bool = False) -> np.ndarray:
    """Largo si la media rápida supera a la lenta; opcionalmente corto en caso contrario."""
    if not 1 <= fast < slow:
        raise ValueError("se requiere 1 <= fast < slow")
    d = rolling_mean(panel.mark, int(fast)) - rolling_mean(panel.mark, int(slow))
    s = np.nan_to_num(np.sign(d))
    return s if short else np.maximum(s, 0)


def momentum(panel: Panel, lookback: int = 126, skip: int = 21, top: float = 0.3,
             hold: int = 21) -> np.ndarray:
    """Compra la fracción ``top`` con mayor rendimiento pasado; revisa cada ``hold`` barras."""
    if not 0 <= skip < lookback or not 0 < top <= 1 or hold < 1:
        raise ValueError("se requiere 0 <= skip < lookback, 0 < top <= 1 y hold >= 1")
    m, T, N = panel.mark, *panel.shape
    score = np.full((T, N), -np.inf)
    past = m[skip and slice(None, -skip) or slice(None)]
    score[lookback:] = past[lookback - skip:] / m[:-lookback] - 1
    score = np.where(np.isfinite(score), score, -np.inf)
    k = max(1, round(top * N))
    order = np.argsort(-score, axis=1, kind="stable")[:, :k]
    out = np.zeros((T, N))
    np.put_along_axis(out, order, 1.0, axis=1)
    out[~np.isfinite(score)] = 0
    return out[(np.arange(T) // hold) * hold]


def mean_reversion(panel: Panel, lookback: int = 20, entry: float = 1.5, exit: float = 0.25,
                   short: bool = False) -> np.ndarray:
    """Entra cuando el precio se aleja ``entry`` desviaciones de su media; sale al volver."""
    if not 0 <= exit < entry:
        raise ValueError("se requiere 0 <= exit < entry")
    m = panel.mark
    sd = rolling_std(np.nan_to_num(m), int(lookback))
    z = (m - rolling_mean(m, int(lookback))) / np.where(sd > 0, sd, np.nan)
    e = np.where(z < -entry, 1.0, np.where((z > entry) & short, -1.0, np.nan))
    e = np.where(np.abs(z) <= exit, 0.0, e)
    return np.nan_to_num(ffill(e, len(e)))


def breakout(panel: Panel, lookback: int = 55, exit: int = 20) -> np.ndarray:
    """Canal de Donchian: compra al superar el máximo previo; sale al perder el mínimo."""
    from numpy.lib.stride_tricks import sliding_window_view as win
    if lookback < 1 or exit < 1:
        raise ValueError("lookback y exit deben ser >= 1")
    m, T = panel.mark, len(panel.dates)
    e = np.full(m.shape, np.nan)
    if T > lookback:
        e[lookback:][m[lookback:] > win(m, lookback, axis=0)[:-1].max(axis=-1)] = 1
    if T > exit:
        e[exit:][m[exit:] < win(m, exit, axis=0)[:-1].min(axis=-1)] = 0
    return np.nan_to_num(ffill(e, T))


def buy_hold(panel: Panel) -> np.ndarray:
    """Todos los activos a partes iguales. Sirve de referencia."""
    return np.isfinite(panel.mark).astype(float)


BUILTIN: dict[str, Strategy] = {f.__name__: f for f in
                                (sma_cross, momentum, mean_reversion, breakout, buy_hold)}

GRIDS: dict[str, dict[str, list]] = {
    "sma_cross": {"fast": [10, 20, 40], "slow": [60, 100, 150, 200]},
    "momentum": {"lookback": [63, 126, 252], "top": [0.2, 0.3, 0.5]},
    "mean_reversion": {"lookback": [10, 20, 40], "entry": [1.0, 1.5, 2.0]},
    "breakout": {"lookback": [20, 55, 100], "exit": [10, 20]},
}


def load(name: str) -> tuple[Strategy, dict[str, list]]:
    """Estrategia incluida, o archivo ``.py`` propio con ``signals`` y, opcional, ``GRID``.

    Cargar un archivo ejecuta su código: use solo archivos de confianza.
    """
    if name in BUILTIN:
        return BUILTIN[name], GRIDS.get(name, {})
    path = Path(name)
    if path.suffix != ".py" or not path.is_file():
        raise ValueError(f"estrategia desconocida: {name}. Incluidas: {', '.join(BUILTIN)}")
    spec = importlib.util.spec_from_file_location(f"agora_user_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "signals", None)):
        raise ValueError(f"{path.name} debe definir signals(panel, **parametros)")
    return module.signals, dict(getattr(module, "GRID", {}))
