"""Interfaz del simulador."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import kernel
from .costs import Costs
from .data import FFILL_LIMIT, Panel
from .metrics import performance, trade_stats


def to_targets(panel: Panel, signals) -> np.ndarray:
    """Convierte señales decididas al cierre de ``t`` en objetivos para la apertura siguiente.

    Recorta a [-1, 1], desplaza una barra (en el calendario de cada activo) y limita la
    exposición bruta a 1.
    """
    if isinstance(signals, pd.DataFrame):
        signals = signals.reindex(index=panel.dates, columns=list(panel.symbols)).to_numpy(float)
    s = np.asarray(signals, float)
    if s.shape != panel.shape:
        raise ValueError(f"las señales tienen forma {s.shape}; se esperaba {panel.shape}")
    s = np.clip(np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0), -1, 1)
    has_bar = np.isfinite(panel.close)
    if has_bar.all():
        out = np.vstack([np.zeros(s.shape[1]), s[:-1]])
    else:
        out = np.full(s.shape, np.nan)
        for j in range(s.shape[1]):
            rows = np.flatnonzero(has_bar[:, j])
            if len(rows):
                out[rows, j] = np.concatenate([[0.0], s[rows[:-1], j]])
        out = np.nan_to_num(kernel.ffill(out, FFILL_LIMIT))
    return cap_gross(out)


def cap_gross(w: np.ndarray, limit: float = 1.0) -> np.ndarray:
    gross = np.abs(w).sum(axis=-1, keepdims=True)
    return w / np.maximum(gross / limit, 1.0)


@dataclass
class Result:
    panel: Panel
    targets: np.ndarray
    equity: np.ndarray
    cash0: float
    stats: dict
    _fills: np.ndarray = field(repr=False)
    _trades: np.ndarray = field(repr=False)

    @property
    def returns(self) -> np.ndarray:
        return equity_returns(self.equity, self.cash0)

    def equity_series(self) -> pd.Series:
        return pd.Series(self.equity, index=self.panel.dates, name="equity")

    def fills(self) -> pd.DataFrame:
        return self._table(self._fills, kernel.FILL_COLS, ["bar"])

    def trades(self) -> pd.DataFrame:
        return self._table(self._trades, kernel.TRADE_COLS, ["entry_bar", "exit_bar"])

    def _table(self, raw, cols, bars) -> pd.DataFrame:
        df = pd.DataFrame(raw, columns=list(cols))
        df["asset"] = np.asarray(self.panel.symbols)[df["asset"].astype(int)]
        for b in bars:
            df[b.replace("bar", "date")] = self.panel.dates[df[b].astype(int)]
        return df.drop(columns=bars)

    def metrics(self) -> dict:
        m = performance(self.returns, self.equity, self.cash0)
        m |= trade_stats(self._trades)
        s = self.stats
        years = len(self.equity) / 252
        m["annual_turnover"] = s["traded"] / float(np.mean(self.equity)) / years
        m["total_costs"] = s["commission"] + s["slippage"] + s["impact"] + s["borrow"]
        return m | s


def equity_returns(equity: np.ndarray, cash0: float) -> np.ndarray:
    """Rendimiento por barra. Eje temporal: el último. Tras una quiebra vale 0."""
    prev = np.concatenate([np.full(equity.shape[:-1] + (1,), cash0), equity[..., :-1]], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(prev > 0, equity / prev - 1, 0.0)


def _args(panel: Panel, costs: Costs):
    return panel.open, panel.mark, panel.tradable, panel.adv, panel.sigma, costs.vector()


def run(panel: Panel, targets: np.ndarray, *, cash: float = 1_000_000.0,
        costs: Costs | None = None, rebalance: bool = True, band: float = 0.0) -> Result:
    """Simula una cartera a partir de objetivos (ver ``to_targets``).

    ``rebalance=False`` reproduce el modo "hold" de Vibe-Trading: solo abre, cierra o gira.
    ``band`` evita ajustes menores que esa fracción del tamaño objetivo.
    """
    targets = _check(panel, targets, cash, band)
    o, m, tr, adv, sig, c = _args(panel, costs or Costs())
    eq, fills, trades, stats, _ = kernel.simulate(o, m, tr, targets, adv, sig, c, float(cash),
                                                  rebalance, float(band), True)
    return Result(panel, targets, eq, cash, dict(zip(kernel.STATS, stats.tolist())), fills, trades)


def run_many(panel: Panel, targets: np.ndarray, *, cash: float = 1_000_000.0,
             costs: Costs | None = None, rebalance: bool = True, band: float = 0.0) -> np.ndarray:
    """Simula ``K`` carteras en paralelo (matriz K x barras x activos) y da sus curvas."""
    targets = np.asarray(targets, float)
    if targets.ndim != 3:
        raise ValueError("se esperaba una matriz K x barras x activos")
    targets = np.ascontiguousarray(targets)
    _check(panel, targets[0], cash, band)
    o, m, tr, adv, sig, c = _args(panel, costs or Costs())
    return kernel.simulate_many(o, m, tr, targets, adv, sig, c, float(cash), rebalance, float(band))[0]


def _check(panel, targets, cash, band):
    targets = np.ascontiguousarray(targets, dtype=float)
    if targets.shape != panel.shape:
        raise ValueError(f"los objetivos tienen forma {targets.shape}; se esperaba {panel.shape}")
    if not (np.isfinite(cash) and cash > 0):
        raise ValueError("el capital inicial debe ser positivo")
    if not 0 <= band < 1:
        raise ValueError("band debe estar en [0, 1)")
    return targets
