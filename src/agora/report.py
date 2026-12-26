"""Informe HTML autónomo, JSON y CSV."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import Result
from .metrics import drawdown

LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]

PCT = {"total_return", "annual_return", "annual_vol", "max_drawdown", "cvar_95", "win_rate",
       "max_participation"}
NAMES = {
    "final_value": "Capital final", "total_return": "Rendimiento total",
    "annual_return": "Rendimiento anual", "annual_vol": "Volatilidad anual", "sharpe": "Sharpe",
    "sortino": "Sortino", "max_drawdown": "Caída máxima", "calmar": "Calmar",
    "cvar_95": "Pérdida media del peor 5 % de barras", "trade_count": "Cierres (totales y parciales)",
    "win_rate": "Cierres con ganancia", "profit_factor": "Ganancia bruta / pérdida bruta",
    "annual_turnover": "Rotación anual (veces el capital)", "total_costs": "Costes totales",
    "commission": "Comisiones", "slippage": "Deslizamiento", "impact": "Impacto de mercado",
    "borrow": "Préstamo de títulos", "traded": "Volumen negociado",
    "rejected": "Órdenes no ejecutables", "scaled_bars": "Barras con cesta reducida por falta de caja",
    "skipped_resizes": "Ajustes de peso ignorados (modo hold)",
    "max_participation": "Mayor orden / volumen medio diario",
}


def fmt(key: str, v) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    if key in PCT:
        return f"{100 * v:.2f} %"
    if key in ("sharpe", "sortino", "calmar", "profit_factor", "annual_turnover"):
        return f"{v:.2f}"
    return f"{v:,.0f}".replace(",", ".")


def visible(metrics: dict) -> dict:
    return {k: metrics[k] for k in NAMES if k in metrics}


def clean(x):
    """Convierte a tipos JSON; los no finitos pasan a null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, pd.Timestamp):
        return x.strftime("%Y-%m-%d")
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def table(headers: list[str], rows: list[list[str]]) -> str:
    esc = lambda v: html.escape(str(v))
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def write(out: Path, title: str, note: str, curves: dict[str, Result], sections: list[tuple[str, str]],
          data: dict) -> Path:
    """Escribe ``informe.html`` y ``resultado.json``; con una sola curva, también sus CSV."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if len(curves) > len(LIGHT):
        raise ValueError(f"el gráfico admite hasta {len(LIGHT)} curvas")
    first = next(iter(curves.values()))
    n = len(first.equity)
    pick = np.unique(np.linspace(0, n - 1, min(n, 1200)).astype(int))
    payload = {"dates": [d.strftime("%Y-%m-%d") for d in first.panel.dates[pick]],
               "names": list(curves),
               "equity": [np.round(100 * r.equity[pick] / r.cash0, 3).tolist() for r in curves.values()],
               "dd": [np.round(100 * drawdown(r.equity, r.cash0)[pick], 3).tolist() for r in curves.values()]}
    script = json.dumps(payload).replace("<", "\\u003c")
    css = lambda pal: "".join(f"--s{i}:{c};" for i, c in enumerate(pal))
    legend = "" if len(curves) == 1 else '<div class="legend">' + "".join(
        f'<span><i style="background:var(--s{i})"></i>{html.escape(k)}</span>'
        for i, k in enumerate(curves)) + "</div>"
    body = "".join(f"<h2>{html.escape(h)}</h2>{b}" for h, b in sections)
    page = (_PAGE.replace("@LIGHT@", css(LIGHT)).replace("@DARK@", css(DARK))
            .replace("@TITLE@", html.escape(title)).replace("@NOTE@", html.escape(note))
            .replace("@LEGEND@", legend).replace("@BODY@", body).replace("@DATA@", script))
    (out / "informe.html").write_text(page, encoding="utf-8")
    (out / "resultado.json").write_text(json.dumps(clean(data), indent=2, ensure_ascii=False), encoding="utf-8")
    if len(curves) == 1:
        first.equity_series().rename_axis("date").to_csv(out / "capital.csv")
        first.trades().to_csv(out / "cierres.csv", index=False)
        first.fills().to_csv(out / "ejecuciones.csv", index=False)
    return out / "informe.html"


_PAGE = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>@TITLE@</title><style>
:root{color-scheme:light;--bg:#fff;--ink:#191919;--mute:#666;--line:#e4e4e4;@LIGHT@}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--mute:#9c9c9c;--line:#363636;@DARK@}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{max-width:960px;margin:auto;padding:32px 20px 64px}h1{font-size:26px;margin:0 0 4px}
h2{font-size:18px;margin:36px 0 10px}p{max-width:70ch}.note{color:var(--mute);margin:0 0 20px}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;margin:8px 0}
.legend i,.tip i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px}
.plot{position:relative}svg{display:block;width:100%;height:auto;overflow:visible}
svg text{fill:var(--mute);font-size:12px}.tip{position:absolute;top:4px;pointer-events:none;display:none;
background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:6px 10px;font-size:12px;white-space:nowrap;z-index:2}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:6px 18px 6px 0;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--mute);font-weight:500}th:first-child,td:first-child{text-align:left}
</style></head><body><main><h1>@TITLE@</h1><p class="note">@NOTE@</p>@LEGEND@
<h2>Capital (inicio = 100)</h2><div class="plot" data-key="equity"></div>
<h2>Caída desde el máximo (%)</h2><div class="plot" data-key="dd"></div>@BODY@</main>
<script id="d" type="application/json">@DATA@</script><script>
const D=JSON.parse(document.getElementById('d').textContent),W=920,L=52,R=10,T=8,B=24,n=D.dates.length;
const esc=s=>s.replace(/[&<>"]/g,c=>'&#'+c.charCodeAt(0)+';'),x=i=>L+(W-L-R)*i/Math.max(n-1,1);
document.querySelectorAll('.plot').forEach(el=>{const S=D[el.dataset.key],H=el.dataset.key=='dd'?170:320;
let lo=Math.min(...S.flat()),hi=Math.max(...S.flat());if(hi-lo<1e-9){hi+=1;lo-=1}
const raw=(hi-lo)/5,p=10**Math.floor(Math.log10(raw)),st=[1,2,5,10].map(k=>k*p).find(k=>k>=raw);
lo=Math.floor(lo/st)*st;hi=Math.ceil(hi/st)*st;const y=v=>T+(H-T-B)*(hi-v)/(hi-lo);let g='';
for(let v=lo;v<=hi+st/2;v+=st)g+=`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--line)"/><text x="${L-8}" y="${y(v)+4}" text-anchor="end">${+v.toFixed(6)}</text>`;
for(let k=0;k<5;k++){const i=Math.round((n-1)*k/4);g+=`<text x="${x(i)}" y="${H-4}" text-anchor="${k==0?'start':k==4?'end':'middle'}">${D.dates[i].slice(0,7)}</text>`}
S.forEach((s,k)=>g+=`<path fill="none" stroke="var(--s${k})" stroke-width="2" stroke-linejoin="round" d="M${s.map((v,i)=>x(i).toFixed(1)+' '+y(v).toFixed(1)).join('L')}"/>`);
el.innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${el.previousElementSibling.textContent}">${g}<line class="c" y1="${T}" y2="${H-B}" stroke="var(--mute)" visibility="hidden"/></svg><div class="tip"></div>`;
const c=el.querySelector('.c'),tip=el.querySelector('.tip');
el.onpointermove=e=>{const b=el.getBoundingClientRect(),u=(e.clientX-b.left)/b.width*W,i=Math.max(0,Math.min(n-1,Math.round((u-L)/(W-L-R)*(n-1))));
c.setAttribute('x1',x(i));c.setAttribute('x2',x(i));c.setAttribute('visibility','visible');
tip.innerHTML=D.dates[i]+S.map((s,k)=>`<br><i style="background:var(--s${k})"></i>${esc(D.names[k])}: ${s[i].toFixed(1)}`).join('');
tip.style.display='block';const px=x(i)/W*b.width;tip.style.left=Math.max(0,px+12+tip.offsetWidth>b.width?px-12-tip.offsetWidth:px+12)+'px'};
el.onpointerleave=()=>{c.setAttribute('visibility','hidden');tip.style.display='none'}});
</script></body></html>"""
