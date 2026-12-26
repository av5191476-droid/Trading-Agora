"""Reparto de capital entre los activos que tienen señal."""
from __future__ import annotations

import numpy as np

from .data import Panel
from .engine import cap_gross
from .kernel import rolling_weights

METHODS = {"inverse_vol": 0, "risk_parity": 1, "max_sharpe": 2, "min_variance": 3,
           "max_diversification": 4}


def allocate(panel: Panel, targets: np.ndarray, method: str = "risk_parity", *,
             lookback: int = 60, every: int = 1, shrink: float = 0.0,
             tol: float = 1e-8, sweeps: int = 2000) -> np.ndarray:
    """Sustituye el tamaño de cada objetivo por el del optimizador, conservando su signo.

    ``every``: barras entre reoptimizaciones (también reoptimiza si cambian las señales).
    ``shrink``: contracción de correlaciones hacia 0, entre 0 y 1.
    Antes de tener ``lookback`` observaciones se mantienen los objetivos originales.
    """
    if method == "minimax":
        from .games.minimax import rolling_minimax
        return rolling_minimax(panel.returns, targets, lookback=lookback, every=max(every, 1))
    if method not in METHODS:
        raise ValueError(f"método desconocido: {method}. Opciones: {', '.join([*METHODS, 'minimax'])}")
    if lookback < 5 or every < 1 or not 0 <= shrink <= 1:
        raise ValueError("se requiere lookback >= 5, every >= 1 y shrink en [0, 1]")
    w = rolling_weights(panel.returns, np.ascontiguousarray(targets, dtype=float), lookback, every,
                        METHODS[method], shrink, tol, sweeps)
    return cap_gross(w)
