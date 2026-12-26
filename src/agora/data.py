"""Datos de mercado como matrices densas (barras x activos)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from .kernel import ffill, rolling_mean, rolling_std

FIELDS = ("open", "high", "low", "close", "volume")
FFILL_LIMIT = 5


@dataclass(frozen=True)
class Panel:
    """Precios OHLCV alineados. ``NaN`` significa que el activo no cotizó en esa barra."""

    dates: pd.DatetimeIndex
    symbols: tuple[str, ...]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.symbols))
        if 0 in shape:
            raise ValueError("el panel está vacío")
        for f in FIELDS:
            arr = np.ascontiguousarray(getattr(self, f), dtype=np.float64)
            if arr.shape != shape:
                raise ValueError(f"{f}: forma {arr.shape}, se esperaba {shape}")
            object.__setattr__(self, f, arr)
        if len(set(self.symbols)) != len(self.symbols):
            raise ValueError("hay símbolos repetidos")
        if not self.dates.is_monotonic_increasing or self.dates.has_duplicates:
            raise ValueError("las fechas deben ser crecientes y únicas")
        for f in ("open", "high", "low", "close"):
            arr = getattr(self, f)
            bad = np.isinf(arr) | (arr <= 0)
            if bad.any():
                t, j = np.argwhere(bad)[0]
                raise ValueError(f"precio no positivo o infinito en {self.symbols[j]}, "
                                 f"{self.dates[t]:%Y-%m-%d} ({f}={arr[t, j]})")
        bad = self.high < self.low
        if bad.any():
            t, j = np.argwhere(bad)[0]
            raise ValueError(f"máximo < mínimo en {self.symbols[j]}, {self.dates[t]:%Y-%m-%d}")

    # ---- construcción -------------------------------------------------
    @classmethod
    def from_frames(cls, frames: dict[str, pd.DataFrame]) -> "Panel":
        symbols = tuple(sorted(frames))
        if not symbols:
            raise ValueError("no hay datos")
        clean = {}
        for s in symbols:
            f = frames[s].copy()
            f.columns = [str(c).strip().lower() for c in f.columns]
            missing = {"open", "close"} - set(f.columns)
            if missing:
                raise ValueError(f"{s}: faltan las columnas {sorted(missing)}")
            if "high" not in f:
                f["high"] = f[["open", "close"]].max(axis=1)
            if "low" not in f:
                f["low"] = f[["open", "close"]].min(axis=1)
            if "volume" not in f:
                f["volume"] = np.nan
            if f.index.has_duplicates:
                raise ValueError(f"{s}: hay fechas repetidas")
            clean[s] = f.sort_index()
        dates = pd.DatetimeIndex(sorted(set().union(*(f.index for f in clean.values()))))
        arrays = {
            k: np.column_stack([clean[s][k].reindex(dates).to_numpy(float) for s in symbols])
            for k in FIELDS
        }
        return cls(dates, symbols, **arrays)

    @classmethod
    def from_csv(cls, path: str | Path) -> "Panel":
        """Carpeta con un CSV por activo, o un único CSV largo con columna ``symbol``."""
        path = Path(path)
        if path.is_dir():
            files = sorted(path.glob("*.csv"))
            if not files:
                raise FileNotFoundError(f"no hay archivos .csv en {path}")
            return cls.from_frames({f.stem: _read(f) for f in files})
        if not path.exists():
            raise FileNotFoundError(f"no existe {path}")
        table = _read(path)
        if "symbol" not in table:
            return cls.from_frames({path.stem: table})
        return cls.from_frames({str(s): g.drop(columns="symbol") for s, g in table.groupby("symbol")})

    # ---- vistas derivadas ---------------------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        return self.close.shape

    @cached_property
    def mark(self) -> np.ndarray:
        """Último cierre conocido, para valorar posiciones durante una suspensión."""
        return ffill(self.close, len(self.dates))

    @cached_property
    def tradable(self) -> np.ndarray:
        """Barras con apertura válida y volumen distinto de cero."""
        return np.isfinite(self.open) & ~(self.volume <= 0)

    @cached_property
    def returns(self) -> np.ndarray:
        """Rendimientos cierre a cierre; 0 donde no hay cierre."""
        c = ffill(self.close, FFILL_LIMIT)
        r = np.zeros_like(c)
        r[1:] = c[1:] / self.mark[:-1] - 1
        return np.where(np.isfinite(r), r, 0.0)

    @cached_property
    def adv(self) -> np.ndarray:
        """Volumen medio de las 20 barras previas (0 si se desconoce)."""
        return _lag(rolling_mean(np.nan_to_num(self.volume), 20))

    @cached_property
    def sigma(self) -> np.ndarray:
        """Volatilidad diaria de las 20 barras previas (0 si se desconoce)."""
        return _lag(rolling_std(self.returns, 20))

    def head(self, n: int) -> "Panel":
        return Panel(self.dates[:n], self.symbols, *(getattr(self, f)[:n] for f in FIELDS))

    def frames(self) -> dict[str, pd.DataFrame]:
        return {
            s: pd.DataFrame({f: getattr(self, f)[:, j] for f in FIELDS}, index=self.dates)
            .dropna(subset=["open", "close"])
            for j, s in enumerate(self.symbols)
        }


def _lag(x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x)
    out[1:] = x[:-1]
    return np.nan_to_num(out)


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    key = next((c for c in ("date", "datetime", "timestamp", "fecha") if c in df), None)
    if key is None:
        raise ValueError(f"{path.name}: falta la columna 'date'")
    df[key] = pd.to_datetime(df[key])
    return df.set_index(key)


def synthetic(bars: int = 1500, assets: int = 12, seed: int = 7) -> Panel:
    """Mercado SIMULADO: factor común, volatilidad con regímenes y tendencias débiles."""
    rng = np.random.default_rng(seed)
    stress = np.zeros(bars, bool)
    for t in range(1, bars):
        stress[t] = rng.random() < (0.96 if stress[t - 1] else 0.01)
    vol = np.where(stress, 0.02, 0.008)
    beta = rng.uniform(0.6, 1.4, assets)
    trend = np.zeros((bars, assets))
    for t in range(1, bars):
        trend[t] = 0.985 * trend[t - 1] + rng.normal(0, 0.00012, assets)
    r = (0.0003 + rng.normal(size=bars) * vol)[:, None] * beta
    r = r + trend + rng.normal(size=(bars, assets)) * 0.009
    close = 100 * np.exp(np.cumsum(r, axis=0))
    prev = np.vstack([np.full(assets, 100.0), close[:-1]])
    open_ = prev * np.exp(rng.normal(0, 0.002, (bars, assets)))
    spread = np.abs(rng.normal(0, 0.004, (bars, assets)))
    volume = np.round(rng.lognormal(14, 0.4, (bars, assets)))
    return Panel(pd.bdate_range("2019-01-01", periods=bars),
                 tuple(f"SIM{i:02d}" for i in range(assets)), open_,
                 np.maximum(open_, close) * (1 + spread),
                 np.minimum(open_, close) * (1 - spread), close, volume)
