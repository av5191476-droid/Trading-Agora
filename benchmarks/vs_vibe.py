"""Compara Agora con Vibe-Trading: mismas señales, mismos precios, mismas reglas.

    python benchmarks/vs_vibe.py RUTA/Vibe-Trading-main/agent

Si faltan los conectores de datos del original (yfinance), se sustituyen por módulos vacíos:
no intervienen en la simulación. Los tiempos incluyen todo ``run_backtest`` del original
(simulación, métricas y artefactos en disco) y, en Agora, objetivos, simulación y métricas.
"""
import contextlib
import importlib.util
import io
import json
import logging
import sys
import tempfile
import time
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agora import Costs, Panel, allocate, run, to_targets  # noqa: E402

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)


def market(T, N, gaps=False, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=T)
    out = {}
    for i in range(N):
        c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, T)))
        o = c * np.exp(rng.normal(0, 0.003, T))
        f = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.004,
                          "low": np.minimum(o, c) * 0.996, "close": c, "volume": 1e6}, index=dates)
        if gaps:
            keep = rng.random(T) > 0.02
            a = rng.integers(100, T - 100)
            keep[a:a + 15] = False
            f = f[keep]
        out[f"S{i:03d}.US"] = f
    return out


def signals(f):
    c = f["close"]
    return np.sign(c.rolling(10).mean() - c.rolling(40).mean()).fillna(0)


class Loader:
    name = "synthetic"

    def __init__(self, data):
        self.data = data

    def fetch(self, *a, **k):
        return self.data


class Signals:
    def generate(self, data):
        return {k: signals(v) for k, v in data.items()}


def original(Engine, data, mode, optimizer):
    cfg = {"codes": list(data), "initial_cash": 1e6, "interval": "1D", "source": "local",
           "position_adjustment": mode}
    if optimizer:
        cfg["optimizer"] = {"max_sharpe": "mean_variance"}.get(optimizer, optimizer)
    engine = Engine(cfg)
    t = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        m = engine.run_backtest(cfg, Loader(data), Signals(), Path(tempfile.mkdtemp()), bars_per_year=252)
    return np.array([s.equity for s in engine.equity_snapshots]), m, time.perf_counter() - t


def agora(data, mode, optimizer):
    t = time.perf_counter()
    panel = Panel.from_frames(data)
    w = to_targets(panel, pd.DataFrame({k: signals(v) for k, v in data.items()}))
    if optimizer:
        w = allocate(panel, w, optimizer)
    r = run(panel, w, costs=Costs.vibe_us(), rebalance=mode == "rebalance")
    m = r.metrics()
    return r.equity, m, time.perf_counter() - t


def main(root):
    if importlib.util.find_spec("yfinance") is None:
        sys.modules["yfinance"] = types.ModuleType("yfinance")
    sys.path.insert(0, root)
    from backtest.engines.global_equity import GlobalEquityEngine
    agora(market(300, 3), "rebalance", "risk_parity")          # compilación, fuera del tiempo
    cases = [(1250, 20, "hold", None, False), (1250, 20, "rebalance", None, False),
             (1250, 20, "hold", None, True), (1250, 20, "rebalance", None, True),
             (2500, 50, "hold", None, False), (2500, 50, "rebalance", None, False),
             (750, 20, "rebalance", "risk_parity", False), (750, 20, "rebalance", "max_sharpe", False)]
    rows = []
    for T, N, mode, opt, gaps in cases:
        data = market(T, N, gaps)
        e0, m0, t0 = original(GlobalEquityEngine, data, mode, opt)
        runs = [agora(data, mode, opt) for _ in range(5)]
        e1, m1, _ = runs[0]
        t1 = float(np.median([r[2] for r in runs]))
        rows.append({"bars": T, "assets": N, "mode": mode, "optimizer": opt, "gaps": gaps,
                     "vibe_s": round(t0, 3), "agora_s": round(t1, 4), "speedup": round(t0 / t1),
                     "max_equity_gap": float(np.abs(e1 / e0 - 1).max()),
                     "sharpe": [m0["sharpe"], m1["sharpe"]],
                     "max_drawdown": [m0["max_drawdown"], m1["max_drawdown"]],
                     "trades": [m0["trade_count"], m1["trade_count"]]})
        print(json.dumps(rows[-1]), flush=True)
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    result = main(sys.argv[1])
    Path(__file__).with_name("results.json").write_text(json.dumps(result, indent=1))
