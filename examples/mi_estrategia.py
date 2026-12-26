"""Plantilla de estrategia propia.

    agora run --strategy examples/mi_estrategia.py --param window=50
    agora validate --strategy examples/mi_estrategia.py
"""
import numpy as np

from agora.kernel import rolling_mean, rolling_std

GRID = {"window": [30, 60, 90], "max_vol": [0.012, 0.018]}      # la usa `agora validate`


def signals(panel, window=60, max_vol=0.018):
    """Largo sobre la media móvil, solo mientras la volatilidad diaria sea moderada."""
    trend = panel.mark > rolling_mean(panel.mark, window)       # NaN compara como False
    calm = rolling_std(panel.returns, 20) < max_vol
    return np.where(trend & calm, 1.0, 0.0)
