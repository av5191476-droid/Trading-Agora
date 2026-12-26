"""Métricas de rendimiento."""
from __future__ import annotations

import math

import numpy as np

TINY = 1e-12


def sharpe(r: np.ndarray, periods: int = 252) -> np.ndarray | float:
    """Sharpe anualizado sobre el último eje; 0 si no hay dispersión."""
    r = np.asarray(r, float)
    if r.shape[-1] < 2:
        return np.zeros(r.shape[:-1]) if r.ndim > 1 else 0.0
    sd = r.std(axis=-1, ddof=1)
    out = np.where(sd > TINY, r.mean(axis=-1) / np.where(sd > TINY, sd, 1) * math.sqrt(periods), 0.0)
    return out if r.ndim > 1 else float(out)


def drawdown(equity: np.ndarray, cash0: float) -> np.ndarray:
    peak = np.maximum(np.maximum.accumulate(equity), cash0)
    return equity / peak - 1


def performance(r: np.ndarray, equity: np.ndarray, cash0: float, periods: int = 252) -> dict:
    total = float(equity[-1] / cash0 - 1)
    annual = (1 + total) ** (periods / len(r)) - 1 if total > -1 else -1.0
    mdd = float(drawdown(equity, cash0).min())
    down = math.sqrt(float(np.mean(np.minimum(r, 0) ** 2)))
    k = max(1, int(math.ceil(0.05 * len(r))))
    return {
        "final_value": float(equity[-1]),
        "total_return": total,
        "annual_return": float(annual),
        "annual_vol": float(r.std(ddof=1) * math.sqrt(periods)) if len(r) > 1 else 0.0,
        "sharpe": sharpe(r, periods),
        "sortino": float(r.mean() / down * math.sqrt(periods)) if down > TINY else None,
        "max_drawdown": mdd,
        "calmar": float(annual / -mdd) if mdd < -TINY else None,
        "cvar_95": float(np.sort(r)[:k].mean()),
    }


def trade_stats(trades: np.ndarray) -> dict:
    """Estadísticas de cierres. ``pnl`` es bruto de comisiones, como en el original."""
    pnl = trades[:, 7]
    win, loss = pnl[pnl > 0], pnl[pnl < 0]
    return {
        "trade_count": len(pnl),
        "win_rate": len(win) / len(pnl) if len(pnl) else 0.0,
        "profit_factor": float(win.sum() / -loss.sum()) if len(loss) else None,
    }
