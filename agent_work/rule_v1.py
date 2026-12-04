"""rule_v1: value-of-information screening with a robust Bayesian model.

Model for drug i on the new cell line:
    theta_i = a + b * prior_i + d_i     d_i ~ Student-t(4) with variance lam * tau2_i
    reading = theta_i + e               e   ~ Student-t(6) with variance (s * plate_sd_i)^2
a, b, lam, s are line-level parameters, fitted to all readings so far by penalised marginal
likelihood (still valid when the choice of wells depends on earlier readings). Posteriors are
computed numerically on a grid for each drug.

plan: the value of one more reading of a drug is the expected drop in its posterior variance,
which is the expected drop in its squared error against the held-out plate. All remaining wells
are budgeted to the most valuable readings: first tests, repeats of drugs read once, and, for
drugs not read yet, the expected value of a later repeat. First tests go on the current plate
before repeats, so every repeat decision uses the newest readings.
predict: posterior mean; the calibrated prior a + b * prior for drugs never read.
"""
import math

import numpy as np

NU_T = 4.0      # tail weight of the true effect around the calibrated prior
NU_E = 6.0      # tail weight of plate-to-plate noise
NG = 801        # grid points per drug for posteriors and value of information
NG_FIT = 301    # grid points per drug while fitting line-level parameters
# prior SDs of the line-level parameters x = (a, log b, log lam, log s), all centred on 0
PEN = np.array([0.25, 0.3, 0.7, 0.5])
LO_X = np.array([-1.0, math.log(0.25), math.log(0.1), math.log(0.3)])
HI_X = np.array([1.0, math.log(3.0), math.log(10.0), math.log(3.0)])


def _tconst(nu):
    return math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)


C_T, C_E = _tconst(NU_T), _tconst(NU_E)


def _tlog(z, nu, c):
    """Log density of a standard Student-t at z."""
    return c - 0.5 * (nu + 1) * np.log1p(z * z / nu)


def _data(state):
    prior = np.nan_to_num(np.asarray(state.prior, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(prior)
    psd = np.asarray(state.plate_sd, dtype=float)
    ok = np.isfinite(psd) & (psd > 0)
    psd = np.where(ok, psd, np.median(psd[ok]) if ok.any() else 0.3)
    psd = np.maximum(psd, 0.05)
    tau2 = np.asarray(state.tau2(), dtype=float)
    tau2 = np.maximum(np.where(np.isfinite(tau2), tau2, 0.05), 0.05)
    Y = np.full((n, 2), np.nan)      # finite readings so far
    att = np.zeros(n, dtype=int)     # tests used so far
    for i in range(n):
        r = state.seen[i]
        r = [] if r is None else list(r)
        att[i] = len(r)
        vals = []
        for v in r:
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                vals.append(v)
        for k, v in enumerate(vals[:2]):
            Y[i, k] = v
    return prior, psd, tau2, Y, att


def _model(x, prior, psd, tau2):
    a, logb, loglam, logs = x
    lam, s = math.exp(loglam), math.exp(logs)
    m = a + math.exp(logb) * prior
    ct = np.sqrt(lam * tau2 * (NU_T - 2) / NU_T)        # t scale giving variance lam * tau2
    ce = s * psd * math.sqrt((NU_E - 2) / NU_E)         # t scale giving variance (s * psd)^2
    return m, ct, ce, lam * tau2, (s * psd) ** 2


def _grid(m, ct, ce, Y, ng, wt, we):
    lo = np.minimum(np.maximum(m - wt * ct, -16.0), m - 4.0 * ct)
    hi = np.maximum(np.minimum(m + wt * ct, 10.0), m + 4.0 * ct)
    fin = np.isfinite(Y)
    ymin = np.where(fin, Y, np.inf).min(axis=1)
    ymax = np.where(fin, Y, -np.inf).max(axis=1)
    has = fin.any(axis=1)
    lo = np.where(has, np.minimum(lo, ymin - we * ce), lo)
    hi = np.where(has, np.maximum(hi, ymax + we * ce), hi)
    u = np.linspace(0.0, 1.0, ng)
    return lo[:, None] + (hi - lo)[:, None] * u[None, :]


def _logjoint(G, m, ct, ce, Y):
    L = _tlog((G - m[:, None]) / ct[:, None], NU_T, C_T) - np.log(ct)[:, None]
    for k in range(Y.shape[1]):
        ok = np.isfinite(Y[:, k])
        if ok.any():
            z = (Y[ok, k][:, None] - G[ok]) / ce[ok][:, None]
            L[ok] += _tlog(z, NU_E, C_E) - np.log(ce[ok])[:, None]
    return L


def _posterior(m, ct, ce, Y):
    G = _grid(m, ct, ce, Y, NG, 14.0, 12.0)
    L = _logjoint(G, m, ct, ce, Y)
    w = np.exp(L - L.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    mean = (w * G).sum(axis=1)
    var = (w * (G - mean[:, None]) ** 2).sum(axis=1)
    return G, w, mean, var


def _nll(x, prior, psd, tau2, Y):
    m, ct, ce, _, _ = _model(x, prior, psd, tau2)
    G = _grid(m, ct, ce, Y, NG_FIT, 12.0, 10.0)
    L = _logjoint(G, m, ct, ce, Y)
    mx = L.max(axis=1)
    ll = mx + np.log(np.exp(L - mx[:, None]).sum(axis=1) * (G[:, 1] - G[:, 0]))
    return float(-ll.sum() + 0.5 * np.sum((np.asarray(x) / PEN) ** 2))


def _nelder_mead(f, x0, step, iters):
    pts = [np.array(x0, dtype=float)]
    for k in range(len(x0)):
        x = np.array(x0, dtype=float)
        x[k] += step[k]
        pts.append(x)
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts = [pts[k] for k in order]
        vals = [vals[k] for k in order]
        if vals[-1] - vals[0] < 1e-7:
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = c + 2.0 * (c - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for k in range(1, len(pts)):
                    pts[k] = pts[0] + 0.5 * (pts[k] - pts[0])
                    vals[k] = f(pts[k])
    return pts[int(np.argmin(vals))]


def _fit(prior, psd, tau2, Y):
    """Line-level parameters (a, log b, log lam, log s); the prior centre (0) until there is data."""
    x0 = np.zeros(4)
    t = np.isfinite(Y[:, 0])
    if t.sum() < 10:
        return x0
    args = (prior[t], psd[t], tau2[t], Y[t])
    x = _nelder_mead(lambda z: _nll(np.clip(z, LO_X, HI_X), *args), x0,
                     np.array([0.1, 0.1, 0.3, 0.2]), 300)
    return np.clip(x, LO_X, HI_X)


def _voi(m, ct, ce, Y):
    """Expected drop in posterior variance from one more reading, per drug."""
    G, w, mean, var = _posterior(m, ct, ce, Y)
    out = np.zeros(len(m))
    for r in range(len(m)):
        h = G[r, 1] - G[r, 0]
        K = int(min(math.ceil(12.0 * ce[r] / h), 3 * NG))
        q = np.exp(_tlog(np.arange(-K, K + 1) * (h / ce[r]), NU_E, C_E))
        q /= q.sum()
        P = np.convolve(w[r], q)                          # predictive distribution of the reading
        A = np.convolve(w[r] * (G[r] - mean[r]), q)
        ok = P > 1e-250
        out[r] = np.sum(A[ok] ** 2 / P[ok])               # variance of the updated posterior mean
    return np.minimum(np.maximum(out, 0.0), var)


def _g2(te2, se2):
    """Expected value of a second reading (Gaussian approximation) for a drug not read yet."""
    return te2 * te2 * se2 / ((te2 + se2) * (2.0 * te2 + se2))


def plan(state):
    prior, psd, tau2, Y, att = _data(state)
    S, R, rnd = int(state.round_size), int(state.rounds), int(state.round)
    x = _fit(prior, psd, tau2, Y)
    m, ct, ce, te2, se2 = _model(x, prior, psd, tau2)
    cand = np.flatnonzero(att < 2)
    if cand.size == 0:
        return []
    val = _voi(m[cand], ct[cand], ce[cand], Y[cand])
    later = rnd < R - 1
    wells = S * max(R - rnd, 1)
    g2 = _g2(te2, se2)
    items = []      # (value, kind, drug): kind 0 first test, 1 later repeat of it, 2 repeat now
    for j, i in enumerate(cand):
        i = int(i)
        if att[i] == 0:
            items.append((float(val[j]), 0, i))
            if later:
                items.append((min(float(g2[i]), 0.999 * float(val[j])), 1, i))
        else:
            items.append((float(val[j]), 2, i))
    items.sort(key=lambda t: -t[0])
    first, second, pot = {}, {}, set()
    used = 0
    for v, kind, i in items:
        if used >= wells:
            break
        if kind == 1:
            if i not in first:
                continue
            pot.add(i)
        elif kind == 0:
            first[i] = v
        else:
            second[i] = v
        used += 1
    order = sorted((i for i in first if i in pot), key=lambda i: -first[i])
    order += sorted((i for i in first if i not in pot), key=lambda i: -first[i])
    order += sorted(second, key=lambda i: -second[i])
    if len(order) < S:
        have = set(order)
        for v, kind, i in items:
            if kind != 1 and i not in have:
                order.append(i)
                have.add(i)
    return [int(i) for i in order[:S]]


def predict(state):
    prior, psd, tau2, Y, att = _data(state)
    x = _fit(prior, psd, tau2, Y)
    m, ct, ce, _, _ = _model(x, prior, psd, tau2)
    pred = m.copy()
    t = np.isfinite(Y[:, 0])
    if t.any():
        pred[t] = _posterior(m[t], ct[t], ce[t], Y[t])[2]
    bad = ~np.isfinite(pred)
    pred[bad] = prior[bad]
    return [float(v) for v in pred]
