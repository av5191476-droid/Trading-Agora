"""Línea de comandos de Agora."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import __version__, report, validation
from .costs import Costs
from .data import Panel, synthetic
from .engine import equity_returns, run, run_many, to_targets
from .games import adahedge, nash_execution, regret_bound, rolling_minimax, shapley_sharpe
from .games.regret import regret
from .metrics import sharpe
from .optimize import METHODS, allocate
from .strategies import BUILTIN, load

DISCLAIMER = "Resultados simulados; no predicen rendimientos futuros ni son asesoría financiera."
KEYS = ("total_return", "annual_return", "sharpe", "max_drawdown", "annual_turnover", "total_costs")


def value(text: str):
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def params(items: list[str]) -> dict:
    out = {}
    for item in items:
        key, sep, val = item.partition("=")
        if not sep or not key:
            raise ValueError(f"parámetro no válido: {item!r}; use nombre=valor")
        out[key] = value(val)
    return out


def market(a) -> tuple[Panel, str]:
    if a.data:
        return Panel.from_csv(a.data), f"Datos: {Path(a.data).name}"
    return synthetic(), "Datos SIMULADOS de ejemplo"


def options(a) -> tuple[Costs, dict, dict]:
    costs = Costs(a.slippage_bps, a.commission_bps, 0.0, 0.0, a.impact, a.borrow_bps)
    opt = {"lookback": a.lookback, "every": a.every} if a.optimizer else {}
    return costs, {"cash": a.cash, "band": a.band}, opt


def note(panel: Panel, source: str) -> str:
    T, N = panel.shape
    return (f"{source} · {N} activos · {T} barras · {panel.dates[0]:%Y-%m-%d} a "
            f"{panel.dates[-1]:%Y-%m-%d}. {DISCLAIMER}")


def show(rows: list[tuple[str, str]]) -> None:
    width = max(len(k) for k, _ in rows)
    for k, v in rows:
        print(f"  {k:<{width}}  {v:>14}")


def metric_rows(m: dict) -> list[tuple[str, str]]:
    return [(report.NAMES[k], report.fmt(k, v)) for k, v in report.visible(m).items()]


def warn(panel: Panel, costs: Costs) -> None:
    if costs.impact_coef and not (panel.adv > 0).any():
        print("Aviso: no hay volumen en los datos; el impacto de mercado se cuenta como cero.")


def cmd_run(a) -> Path:
    panel, source = market(a)
    costs, sim, opt = options(a)
    warn(panel, costs)
    strategy, _ = load(a.strategy)
    p = params(a.param)
    validation.check_causality(panel, strategy, **p)
    w = to_targets(panel, strategy(panel, **p))
    if a.optimizer:
        w = allocate(panel, w, a.optimizer, **opt)
    res = run(panel, w, costs=costs, rebalance=not a.hold, **sim)
    m = res.metrics()
    lo, hi = validation.sharpe_interval(res.returns)
    rows = metric_rows(m) + [("Sharpe, intervalo del 95 %", f"{lo:.2f} a {hi:.2f}")]
    show(rows)
    if m["ruin_bar"] >= 0:
        print(f"Aviso: el capital se agotó el {panel.dates[int(m['ruin_bar'])]:%Y-%m-%d}.")
    return report.write(a.out, f"Agora: {Path(a.strategy).stem}", note(panel, source), {Path(a.strategy).stem: res},
                        [("Métricas", report.table(["Métrica", "Valor"], rows))],
                        {"strategy": a.strategy, "params": p, "optimizer": a.optimizer, "metrics": m,
                         "sharpe_ci95": [lo, hi]})


def cmd_compare(a) -> Path:
    panel, source = market(a)
    costs, sim, opt = options(a)
    warn(panel, costs)
    names = [s.strip() for s in a.strategies.split(",") if s.strip()]
    labels = [Path(s).stem for s in names]
    if not 2 <= len(names) <= 5 or len(set(labels)) != len(labels):
        raise ValueError("indique entre 2 y 5 estrategias distintas, separadas por comas")
    targets = []
    for s in names:
        f, _ = load(s)
        validation.check_causality(panel, f)
        w = to_targets(panel, f(panel))
        targets.append(allocate(panel, w, a.optimizer, **opt) if a.optimizer else w)
    targets = np.stack(targets)
    K = len(names)
    r = equity_returns(run_many(panel, targets, costs=costs, **sim), a.cash).T     # barras x K

    equal = np.full_like(r, 1 / K)
    mixes = {"Partes iguales": equal, "AdaHedge": adahedge(r),
             "Minimax": rolling_minimax(r, equal)}
    results = {lab: run(panel, targets[k], costs=costs, **sim) for k, lab in enumerate(labels)}
    for name, w in mixes.items():
        results[name] = run(panel, np.einsum("tk,ktn->tn", w, targets), costs=costs, **sim)

    met = {k: v.metrics() for k, v in results.items()}
    rows = [[k] + [report.fmt(q, m[q]) for q in KEYS] for k, m in met.items()]
    head = ["Estrategia", "Rend. total", "Rend. anual", "Sharpe", "Caída máx.", "Rotación anual", "Costes"]
    phi, _ = shapley_sharpe(r)
    hedge = mixes["AdaHedge"]
    real, bound = regret(r, hedge), regret_bound(r)
    sr = sharpe(r.T)
    best = int(np.argmax(sr))
    dsr = validation.deflated_sharpe(r[:, best], sr)

    for line in [head, *rows]:
        print(f"  {line[0]:<16}" + "".join(f"{c:>16}" for c in line[1:]))
    print("\nAportación de Shapley al Sharpe conjunto:")
    show([(l, f"{v:+.2f}") for l, v in zip(labels, phi)])
    print(f"\nAdaHedge: arrepentimiento {real:.3f} (garantía: no más de {bound:.3f})")
    print(f"Probabilidad de que '{labels[best]}' supere al azar tras {K} pruebas: {100 * dsr['probability']:.0f} %")
    sections = [
        ("Comparación", report.table(head, rows)),
        ("Aportación de Shapley", "<p>Parte del Sharpe de la mezcla a partes iguales que corresponde a cada "
         "estrategia. Negativo: el conjunto habría ido mejor sin ella.</p>"
         + report.table(["Estrategia", "Aportación", "Peso final AdaHedge", "Peso final minimax"],
                        [[l, f"{phi[k]:+.2f}", f"{100 * hedge[-1, k]:.0f} %",
                          f"{100 * mixes['Minimax'][-1, k]:.0f} %"] for k, l in enumerate(labels)])),
        ("Garantía de AdaHedge", f"<p>Arrepentimiento realizado: {real:.3f}. Cota en el peor caso: {bound:.3f}. "
         "Ambos en suma de rendimientos frente a la mejor estrategia elegida a posteriori, antes del coste de "
         "cambiar de una a otra.</p>"),
        ("¿Habilidad o azar?", f"<p>La mejor estrategia individual es {report.html.escape(labels[best])}. "
         f"Probabilidad de que su Sharpe real supere el que daría el azar tras {K} pruebas: "
         f"{100 * dsr['probability']:.0f} %. Si probó más variantes por su cuenta, la cifra real es menor.</p>")]
    return report.write(a.out, "Agora: comparación de estrategias", note(panel, source), results, sections,
                        {"metrics": met, "shapley": dict(zip(labels, phi)), "regret": real,
                         "regret_bound": bound, "deflated_sharpe": dsr})


def cmd_validate(a) -> Path:
    panel, source = market(a)
    costs, sim, opt = options(a)
    warn(panel, costs)
    strategy, grid = load(a.strategy)
    for item in a.grid:
        key, sep, vals = item.partition("=")
        if not sep:
            raise ValueError(f"rejilla no válida: {item!r}; use nombre=v1,v2,v3")
        grid = grid | {key: [value(v) for v in vals.split(",")]}
    for combo in validation.expand_grid(grid)[:3]:
        validation.check_causality(panel, strategy, **combo)
    wf = validation.walk_forward(panel, strategy, grid, train=a.train, test=a.test, embargo=a.embargo,
                                 optimizer=a.optimizer, costs=costs, **sim, **opt)
    oos = wf.returns
    trial_sr = sharpe(wf.trials)
    best = int(np.argmax(trial_sr))
    dsr = validation.deflated_sharpe(wf.trials[best], trial_sr)
    pbo = validation.overfit_probability(wf.trials)
    lo, hi = validation.sharpe_interval(oos)
    rows = [("Variantes probadas", str(len(wf.trials))),
            ("Sharpe medio en entrenamiento", f"{wf.in_sample_sharpe:.2f}"),
            ("Sharpe fuera de muestra", f"{sharpe(oos):.2f}"),
            ("Intervalo del 95 %", f"{lo:.2f} a {hi:.2f}"),
            ("Mejor Sharpe, todo el periodo", f"{trial_sr[best]:.2f}"),
            ("Sharpe esperable por azar", f"{dsr['sharpe_by_luck']:.2f}"),
            ("Prob. de superar al azar", f"{100 * dsr['probability']:.0f} %"),
            ("Prob. de sobreajuste (PBO)", "—" if pbo is None else f"{100 * pbo:.0f} %")]
    show(rows)
    verdict = ("Supera las tres pruebas: intervalo sobre cero, azar y sobreajuste."
               if lo > 0 and dsr["probability"] > 0.95 and pbo is not None and pbo < 0.2
               else "No hay evidencia suficiente de que la estrategia funcione fuera de muestra.")
    print("\n" + verdict)
    folds = [[f"{f['from']:%Y-%m-%d} a {f['to']:%Y-%m-%d}", ", ".join(f"{k}={v}" for k, v in f["params"].items()),
              f"{f['train_sharpe']:.2f}", f"{f['test_sharpe']:.2f}"] for f in wf.folds]
    return report.write(a.out, f"Agora: validación de {Path(a.strategy).stem}", note(panel, source),
                        {"Fuera de muestra": wf.result},
                        [("Veredicto", f"<p>{verdict}</p>" + report.table(["Prueba", "Resultado"], rows)),
                         ("Ventanas", report.table(["Periodo de prueba", "Parámetros elegidos", "Sharpe entrenamiento",
                                                    "Sharpe prueba"], folds))],
                        {"tests": dict(rows), "deflated_sharpe": dsr, "pbo": pbo, "sharpe_ci95": [lo, hi],
                         "folds": wf.folds, "verdict": verdict})


def cmd_execute(a) -> None:
    shares = [float(x) for x in a.shares.split(",")]
    g = nash_execution(shares, a.periods, eta=a.eta, gamma=a.gamma, sigma=a.sigma,
                       risk_aversion=a.risk_aversion)
    print("Calendario de equilibrio (acciones por periodo; usted es el jugador 1)")
    print("  periodo" + "".join(f"{'jugador ' + str(i + 1):>14}" for i in range(len(shares))))
    for t in range(a.periods):
        print(f"  {t + 1:>7}" + "".join(f"{g.trades[i, t]:>14,.0f}" for i in range(len(shares))))
    print(f"\nSu coste en equilibrio: {g.costs[0]:,.0f} · con reparto uniforme (TWAP): {g.twap_cost:,.0f}")
    if g.price_of_anarchy is not None and len(shares) > 1:
        print(f"Coste conjunto frente a coordinarse: {g.price_of_anarchy:.3f} veces")
    print("Supone que los demás tienen esos tamaños, conocen el juego y no cambian de plan.")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agora", description="Simula, compara y valida estrategias de inversión.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--data", help="carpeta de CSV o CSV único; sin esto usa datos simulados")
    base.add_argument("--out", default="resultados", help="carpeta de salida")
    base.add_argument("--cash", type=float, default=1_000_000)
    base.add_argument("--optimizer", choices=[*METHODS, "minimax"])
    base.add_argument("--lookback", type=int, default=60, help="barras para la covarianza")
    base.add_argument("--every", type=int, default=5, help="barras entre reoptimizaciones")
    base.add_argument("--band", type=float, default=0.1, help="ignora ajustes menores que esta fracción")
    c = Costs()
    base.add_argument("--slippage-bps", type=float, default=c.slippage_bps)
    base.add_argument("--commission-bps", type=float, default=c.commission_bps)
    base.add_argument("--impact", type=float, default=c.impact_coef, help="coeficiente de impacto; 0 lo desactiva")
    base.add_argument("--borrow-bps", type=float, default=c.borrow_bps_year, help="coste anual de los cortos")

    q = sub.add_parser("run", parents=[base], help="simula una estrategia")
    q.add_argument("--strategy", default="sma_cross", help=f"{', '.join(BUILTIN)} o un archivo .py")
    q.add_argument("--param", action="append", default=[], metavar="NOMBRE=VALOR")
    q.add_argument("--hold", action="store_true", help="no ajusta posiciones abiertas (modo por defecto de Vibe-Trading)")
    q.set_defaults(func=cmd_run)
    q = sub.add_parser("compare", parents=[base], help="compara y combina estrategias")
    q.add_argument("--strategies", default="sma_cross,momentum,mean_reversion,breakout")
    q.set_defaults(func=cmd_compare)
    q = sub.add_parser("validate", parents=[base], help="prueba fuera de muestra y sobreajuste")
    q.add_argument("--strategy", default="sma_cross")
    q.add_argument("--grid", action="append", default=[], metavar="NOMBRE=V1,V2")
    q.add_argument("--train", type=int, default=504)
    q.add_argument("--test", type=int, default=126)
    q.add_argument("--embargo", type=int, default=5)
    q.set_defaults(func=cmd_validate)
    q = sub.add_parser("execute", help="calendario de ejecución en equilibrio de Nash")
    q.add_argument("--shares", required=True, help="acciones a vender por jugador: la suya primero, p. ej. 100000,50000")
    q.add_argument("--periods", type=int, default=10)
    q.add_argument("--eta", type=float, default=2.5e-6, help="impacto temporal, $/acción por acción")
    q.add_argument("--gamma", type=float, default=2.5e-7, help="impacto permanente, $/acción por acción")
    q.add_argument("--sigma", type=float, default=0.95, help="volatilidad por periodo, $/acción")
    q.add_argument("--risk-aversion", type=float, default=1e-6)
    q.set_defaults(func=cmd_execute)
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        path = a.func(a)
    except (ValueError, OSError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if path:
        print(f"\nInforme: {path}\n{DISCLAIMER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
