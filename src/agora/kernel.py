"""Núcleo numérico compilado con Numba. Solo matrices; sin pandas ni objetos."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

EPS = 1e-9
# columnas del libro de operaciones
FILL_COLS = ("bar", "asset", "quantity", "price", "commission", "slippage", "impact")
TRADE_COLS = ("asset", "direction", "entry_bar", "exit_bar", "entry_price", "exit_price",
              "size", "pnl", "commission", "final")
# índices de los contadores
STATS = ("commission", "slippage", "impact", "borrow", "traded", "rejected", "scaled_bars",
         "skipped_resizes", "max_participation", "ruin_bar")


@njit(cache=True)
def ffill(x, limit):
    out = x.copy()
    for j in range(x.shape[1]):
        gap = 0
        for t in range(1, x.shape[0]):
            if np.isnan(out[t, j]):
                gap += 1
                if gap <= limit:
                    out[t, j] = out[t - 1, j]
            else:
                gap = 0
    return out


@njit(cache=True)
def rolling_mean(x, n):
    """Media móvil causal; NaN hasta tener ``n`` observaciones válidas seguidas."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    for j in range(N):
        s, c, k = 0.0, 0.0, 0       # suma compensada de Kahan
        for t in range(T):
            v = x[t, j]
            if np.isnan(v):
                s, c, k = 0.0, 0.0, 0
                continue
            y = v - c
            z = s + y
            c = (z - s) - y
            s = z
            k += 1
            if k > n:
                y = -x[t - n, j] - c
                z = s + y
                c = (z - s) - y
                s = z
                k = n
            if k == n:
                out[t, j] = s / n
    return out


@njit(cache=True)
def rolling_std(x, n):
    """Desviación típica muestral móvil causal (ddof=1)."""
    T, N = x.shape
    out = np.full((T, N), np.nan)
    if n < 2:
        return out
    for j in range(N):
        for t in range(n - 1, T):
            m = 0.0
            for i in range(t - n + 1, t + 1):
                m += x[i, j]
            m /= n
            v = 0.0
            for i in range(t - n + 1, t + 1):
                v += (x[i, j] - m) ** 2
            out[t, j] = np.sqrt(v / (n - 1))
    return out


@njit(cache=True)
def _round2(x):
    return np.floor(x * 100.0 + 0.5) / 100.0 if x > 0 else 0.0


@njit(cache=True)
def _commission(size, price, c):
    if size <= 0:
        return 0.0
    return max(size * price * c[1] + size * c[2], c[3])


@njit(cache=True)
def _impact(size, sigma, adv, c):
    if c[4] == 0.0 or adv <= 0.0 or size <= 0.0:
        return 0.0
    return c[4] * sigma * np.sqrt(size / adv)


@njit(cache=True)
def _push(buf, n, row):
    if n == buf.shape[0]:
        bigger = np.empty((2 * n, buf.shape[1]))
        bigger[:n] = buf
        buf = bigger
    buf[n] = row
    return buf, n + 1


@njit(cache=True)
def simulate(open_, mark, tradable, target, adv, sigma, cost, cash0, rebalance, band, record):
    """Simula una cartera barra a barra.

    ``target[t]`` se fija con datos hasta ``t-1`` y se ejecuta en la apertura de ``t``.
    Los cortos inmovilizan como garantía su nominal de entrada (apalancamiento 1).
    """
    T, N = target.shape
    equity = np.empty(T)
    size = np.zeros(N)
    side = np.zeros(N)
    entry = np.zeros(N)
    entry_fee = np.zeros(N)
    entry_bar = np.zeros(N, np.int64)
    last_target = np.zeros(N)
    stats = np.zeros(10)
    stats[9] = -1
    fills = np.empty((256 if record else 1, 7))
    trades = np.empty((128 if record else 1, 10))
    nf = nt = 0
    n_trades = 0
    cash = cash0
    slip = cost[0]
    # plan de la barra: nuevo tamaño reducido y cantidad a abrir
    cut = np.zeros(N)
    buy = np.zeros(N)
    raw = np.zeros(N)
    trial = np.zeros(N)
    fit = np.zeros(N)
    newside = np.zeros(N)
    alive = True

    for t in range(T):
        # valoración con precios observables en la apertura
        eq = cash
        for j in range(N):
            if size[j] > 0:
                px = open_[t, j]
                if not np.isfinite(px):
                    px = mark[t - 1, j] if t > 0 and np.isfinite(mark[t - 1, j]) else entry[j]
                eq += size[j] * entry[j] + side[j] * size[j] * (px - entry[j])
        if alive and eq <= 0:
            alive = False
            stats[9] = t

        # --- 1. planificar reducciones y aperturas ---
        # Si la banda de tolerancia deja sin caja a las posiciones nuevas, se repite el
        # plan de esa barra sin banda para que las antiguas cedan su exceso.
        tol = band
        rejected0, skipped0 = stats[5], stats[7]
        while True:
            stats[5], stats[7] = rejected0, skipped0
            need = 0.0
            free = cash
            for j in range(N):
                cut[j] = 0.0
                buy[j] = 0.0
                w = target[t, j] if alive else 0.0
                if not np.isfinite(w):
                    w = 0.0
                d = 1.0 if w > EPS else (-1.0 if w < -EPS else 0.0)
                newside[j] = d
                prev_w = last_target[j]
                if d == 0 and size[j] == 0:
                    continue
                if not tradable[t, j]:
                    if size[j] == 0 or d != side[j]:
                        stats[5] += 1
                    continue
                px = open_[t, j]
                notional = abs(w) * max(eq, 0.0)
                if size[j] > 0 and d == side[j]:
                    if not rebalance:
                        if abs(w - prev_w) > 1e-6:
                            stats[7] += 1
                        continue
                    if tol > 0:
                        ref = _round2(notional / px)
                        if abs(size[j] - ref) <= tol * ref:
                            continue
                    up = _round2(notional / (px * (1 + d * slip)))
                    dn = _round2(notional / (px * (1 - d * slip)))
                    inc = up > size[j] + EPS
                    dec = dn < size[j] - EPS
                    if inc and not dec:
                        buy[j] = up - size[j]
                        raw[j] = buy[j]
                    elif dec and not inc:
                        cut[j] = size[j] - dn
                    continue
                if size[j] > 0:
                    cut[j] = size[j]
                if d != 0:
                    raw[j] = notional / (px * (1 + d * slip))
                    q = _round2(raw[j])
                    if rebalance:
                        raw[j] = q
                    if q > 0:
                        buy[j] = q
                    else:
                        stats[5] += 1
            if tol <= 0:
                break
            opening = False
            for j in range(N):
                if buy[j] > 0:
                    opening = opening or size[j] == 0 or newside[j] != side[j]
                    need += buy[j] * open_[t, j] * (1 + newside[j] * slip)
                if cut[j] > 0:
                    free += cut[j] * (entry[j] + side[j] * (open_[t, j] - entry[j]))
            if not opening or need - free <= 0.02 * need:
                break
            tol = 0.0
        for j in range(N):
            last_target[j] = target[t, j] if alive and np.isfinite(target[t, j]) else 0.0

        # --- 2. ejecutar reducciones: liberan caja antes de abrir ---
        for j in range(N):
            q = cut[j]
            if q <= 0:
                continue
            px = open_[t, j]
            imp = _impact(q, sigma[t, j], adv[t, j], cost)
            fpx = px * max(1 - side[j] * (slip + imp), 1e-6)
            fee = _commission(q, fpx, cost)
            pnl = side[j] * q * (fpx - entry[j])
            cash += q * entry[j] + pnl - fee
            share = entry_fee[j] * q / size[j]
            stats[0] += fee
            stats[1] += q * px * slip
            stats[2] += q * px * imp
            stats[4] += q * fpx
            if adv[t, j] > 0:
                stats[8] = max(stats[8], q / adv[t, j])
            n_trades += 1
            if record:
                fills, nf = _push(fills, nf, np.array([t, j, -side[j] * q, fpx, fee, q * px * slip, q * px * imp]))
                trades, nt = _push(trades, nt, np.array([
                    j, side[j], entry_bar[j], t, entry[j], fpx, q, pnl, share + fee, 0.0]))
            entry_fee[j] -= share
            size[j] = size[j] - q
            if size[j] <= EPS:
                size[j] = 0.0
                side[j] = 0.0
                entry_fee[j] = 0.0

        # --- 3. aperturas: si no caben, un único factor común para toda la cesta ---
        need = 0.0
        for j in range(N):
            if buy[j] > 0:
                imp = _impact(buy[j], sigma[t, j], adv[t, j], cost)
                fpx = open_[t, j] * max(1 + newside[j] * (slip + imp), 1e-6)
                need += buy[j] * fpx + _commission(buy[j], fpx, cost)
        if need > cash + EPS:
            stats[6] += 1
            lo, hi = 0.0, 1.0
            fit[:] = 0.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                need = 0.0
                for j in range(N):
                    trial[j] = 0.0
                    if buy[j] > 0:
                        q = _round2(raw[j] * mid)
                        trial[j] = q
                        if q > 0:
                            imp = _impact(q, sigma[t, j], adv[t, j], cost)
                            fpx = open_[t, j] * max(1 + newside[j] * (slip + imp), 1e-6)
                            need += q * fpx + _commission(q, fpx, cost)
                if need <= cash + EPS:
                    lo = mid
                    fit[:] = trial
                else:
                    hi = mid
            for j in range(N):
                if buy[j] > 0 and fit[j] <= 0 and size[j] == 0:
                    stats[5] += 1
                buy[j] = fit[j]
        for j in range(N):
            q = buy[j]
            if q <= 0:
                continue
            px = open_[t, j]
            imp = _impact(q, sigma[t, j], adv[t, j], cost)
            fpx = px * max(1 + newside[j] * (slip + imp), 1e-6)
            fee = _commission(q, fpx, cost)
            cash -= q * fpx + fee
            if size[j] == 0:
                side[j] = newside[j]
                entry[j] = fpx
                entry_bar[j] = t
                entry_fee[j] = fee
                size[j] = q
            else:
                entry[j] = (size[j] * entry[j] + q * fpx) / (size[j] + q)
                size[j] += q
                entry_fee[j] += fee
            stats[0] += fee
            stats[1] += q * px * slip
            stats[2] += q * px * imp
            stats[4] += q * fpx
            if adv[t, j] > 0:
                stats[8] = max(stats[8], q / adv[t, j])
            if record:
                fills, nf = _push(fills, nf, np.array([t, j, side[j] * q, fpx, fee, q * px * slip, q * px * imp]))

        # --- 4. préstamo de títulos y valoración al cierre ---
        eq = 0.0
        for j in range(N):
            if size[j] > 0:
                px = mark[t, j] if np.isfinite(mark[t, j]) else entry[j]
                if side[j] < 0 and cost[5] > 0:
                    b = size[j] * px * cost[5] / 252.0
                    cash -= b
                    stats[3] += b
                eq += size[j] * entry[j] + side[j] * size[j] * (px - entry[j])
        equity[t] = cash + eq

    # liquidación final al último cierre, con costes
    for j in range(N):
        if size[j] > 0:
            px = mark[T - 1, j] if np.isfinite(mark[T - 1, j]) else entry[j]
            q = size[j]
            imp = _impact(q, sigma[T - 1, j], adv[T - 1, j], cost)
            fpx = px * max(1 - side[j] * (slip + imp), 1e-6)
            fee = _commission(q, fpx, cost)
            pnl = side[j] * q * (fpx - entry[j])
            cash += q * entry[j] + pnl - fee
            stats[0] += fee
            stats[1] += q * px * slip
            stats[2] += q * px * imp
            stats[4] += q * fpx
            n_trades += 1
            if record:
                fills, nf = _push(fills, nf, np.array([T - 1, j, -side[j] * q, fpx, fee, q * px * slip, q * px * imp]))
                trades, nt = _push(trades, nt, np.array([
                    j, side[j], entry_bar[j], T - 1, entry[j], fpx, q, pnl, entry_fee[j] + fee, 1.0]))
    equity[T - 1] = cash
    return equity, fills[:nf], trades[:nt], stats, n_trades


@njit(parallel=True, cache=True)
def simulate_many(open_, mark, tradable, targets, adv, sigma, cost, cash0, rebalance, band):
    """Simula ``K`` carteras en paralelo; devuelve sus curvas de capital y contadores."""
    K, T, _ = targets.shape
    equity = np.empty((K, T))
    stats = np.empty((K, 10))
    for k in prange(K):
        e, _, _, s, _ = simulate(open_, mark, tradable, targets[k], adv, sigma, cost,
                                 cash0, rebalance, band, False)
        equity[k] = e
        stats[k] = s
    return equity, stats


# ---------------------------------------------------------------- optimización
@njit(cache=True)
def _qp_nonneg(cov, b, y, tol, sweeps):
    """min ½y'Σy − b'y con y >= 0, por descenso coordinado (convexo)."""
    n = len(b)
    g = cov @ y
    for _ in range(sweeps):
        change = 0.0
        scale = 1e-300
        for i in range(n):
            new = max(y[i] - (g[i] - b[i]) / cov[i, i], 0.0)
            step = new - y[i]
            if step != 0.0:
                for k in range(n):
                    g[k] += step * cov[k, i]
                y[i] = new
            change = max(change, abs(step))
            scale = max(scale, abs(new))
        if change <= tol * scale:
            break
    return y


@njit(cache=True)
def _risk_parity(cov, y, tol, sweeps):
    """Contribuciones de riesgo iguales: min ½y'Σy − Σ log(y)/n (convexo)."""
    n = cov.shape[0]
    b = 1.0 / n
    g = cov @ y
    for _ in range(sweeps):
        change = 0.0
        for i in range(n):
            a = cov[i, i]
            r = g[i] - a * y[i]
            new = (-r + np.sqrt(r * r + 4 * a * b)) / (2 * a)
            step = new - y[i]
            for k in range(n):
                g[k] += step * cov[k, i]
            y[i] = new
            change = max(change, abs(step) / new)
        if change <= tol:
            break
    return y


@njit(cache=True)
def rolling_weights(ret, target, lookback, every, method, shrink, tol, sweeps):
    """Reparte el capital entre los activos con señal, con covarianza móvil incremental.

    method: 0 volatilidad inversa · 1 paridad de riesgo · 2 máx. Sharpe ·
            3 mín. varianza · 4 máx. diversificación
    La fila ``t`` usa solo rendimientos anteriores a ``t``.
    """
    T, N = target.shape
    out = target.copy()
    S = np.zeros((N, N))
    m = np.zeros(N)
    warm = np.zeros(N)
    signs_prev = np.zeros(N)
    signs = np.zeros(N)
    since = every
    for t in range(1, T):
        new = ret[t - 1]
        if t > lookback and t % 256 != 0:
            old = ret[t - 1 - lookback]
            for i in range(N):
                m[i] += new[i] - old[i]
                for k in range(i + 1):
                    S[i, k] += new[i] * new[k] - old[i] * old[k]
        elif t <= lookback:
            for i in range(N):
                m[i] += new[i]
                for k in range(i + 1):
                    S[i, k] += new[i] * new[k]
        else:                               # recálculo periódico: evita deriva numérica
            m[:] = 0.0
            S[:] = 0.0
            for s in range(t - lookback, t):
                for i in range(N):
                    m[i] += ret[s, i]
                    for k in range(i + 1):
                        S[i, k] += ret[s, i] * ret[s, k]
        if t < lookback:
            continue
        n = 0
        same = True
        for i in range(N):
            v = target[t, i]
            signs[i] = 1.0 if v > EPS else (-1.0 if v < -EPS else 0.0)
            n += signs[i] != 0
            same = same and signs[i] == signs_prev[i]
        since += 1
        if n == 0:
            signs_prev[:] = signs
            continue
        if same and since < every:
            out[t] = out[t - 1]
            continue
        signs_prev[:] = signs
        since = 0
        idx = np.empty(n, np.int64)
        a = 0
        for i in range(N):
            if signs[i] != 0:
                idx[a] = i
                a += 1
        cov = np.empty((n, n))
        mu = np.empty(n)
        for a in range(n):
            i = idx[a]
            mu[a] = signs[i] * m[i] / lookback
            for b in range(a + 1):
                k = idx[b]
                c = (S[i, k] - m[i] * m[k] / lookback) / (lookback - 1)
                c *= signs[i] * signs[k]
                if a != b:
                    c *= 1.0 - shrink
                cov[a, b] = c
                cov[b, a] = c
        ok = True
        scale = 0.0
        for a in range(n):
            ok = ok and cov[a, a] > 1e-14
            scale += cov[a, a] / n
        if not ok:                          # activo sin volatilidad medible
            for a in range(n):
                out[t, idx[a]] = signs[idx[a]] / n
            continue
        cov /= scale                        # mejora el condicionamiento
        vol = np.sqrt(np.diag(cov))
        y = np.empty(n)
        for a in range(n):
            y[a] = warm[idx[a]] if warm[idx[a]] > 0 else 1.0 / vol[a] / n
        if method == 0:
            y = 1.0 / vol
        elif method == 1:
            y = _risk_parity(cov, y, tol, sweeps)
        else:
            if method == 2 and mu.max() > 0:
                b_ = mu / np.abs(mu).max()
            elif method == 4:
                b_ = vol
            else:                           # mín. varianza (y máx. Sharpe sin medias positivas)
                b_ = np.ones(n)
            y = _qp_nonneg(cov, b_, y, tol, sweeps)
        tot = y.sum()
        for a in range(n):
            w = y[a] / tot if tot > 0 else 1.0 / n
            out[t, idx[a]] = signs[idx[a]] * w
            if method != 0:
                warm[idx[a]] = y[a]
    return out
