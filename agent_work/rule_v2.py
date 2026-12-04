"""rule_v2: value-of-information screening with an empirical-Bayes model refitted to each line,
and predictions that pool drugs sharing a mechanism-of-action annotation.

Model for drug i on the new cell line (p = prior, L = line_sd, P = plate_sd):
    theta_i = b * p + a + kappa * sqrt(T_i) + d_i,   T_i = max(L^2 - beta * P^2, FLOOR)
    d_i     ~ Student-t(4) with variance lam * T_i
    reading = theta_i + e,  e ~ Normal(0, (s * P)^2)
Line-level x = (a, log b, kappa, log lam, log s, beta) is fitted to all readings so far by penalised
marginal likelihood (valid under adaptive designs); s and beta stay at their prior means until 20
drugs have been read twice, because single readings cannot tell them apart. The t prior is a
scale mixture of normals, so likelihoods, posteriors and values of information are exact sums
over mixture nodes.
Changes from rule_v1 (see lessons.md): Gaussian plate noise; T uses a fitted beta (about 0.67-0.9)
instead of 1/3; the line shift scales with sqrt(T); s and beta held early; MOA pooling in predict.

plan (no MOA pooling): value of a reading = expected drop in posterior variance (= expected drop
in squared error against the held-out plate), with the uncertainty in the line's scale b added to
each drug's prior variance. All remaining wells go to the most valuable readings (first tests,
repeats, and the expected value of a later repeat for drugs not read yet); first tests go on the
current plate before repeats, so each repeat decision uses the newest readings.

predict: posterior mean. For drugs in an MOA group (same annotation; same name when the annotation
is empty) d_i = u_g + d'_i, with a shared u_g ~ t(4) of variance rho * mean(lam * T) over the group
and d'_i ~ t(4) of variance (1 - rho) * lam * T_i; rho is chosen per line on the grouped likelihood.
"""
import math

import numpy as np

NU = 4.0                      # tail weight of true effects (drug-specific and shared)
FLOOR = 0.03                  # floor on the across-line variance left after removing plate noise
X0 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.67])     # prior means of (a, log b, kappa, log lam, log s, beta)
XSD = np.array([0.2, 0.2, 0.3, 0.6, 0.4, 0.25])     # prior SDs
LO = np.array([-1.0, math.log(0.3), -1.5, math.log(0.05), math.log(0.4), 0.0])
HI = np.array([1.0, math.log(2.0), 1.5, math.log(10.0), math.log(3.0), 1.3])
# Readings of drugs tested once cannot separate plate noise (s) from the noise share of line_sd
# (beta), so both stay at their prior means until N_REP_FREE drugs have been read twice.
N_REP_FREE = 20
XSD_EARLY = np.array([0.2, 0.2, 0.3, 0.6, 0.01, 0.01])
RHOS = np.linspace(0.0, 0.8, 9)                     # candidate shared fractions within an MOA group
RHO0, RHOSD = 0.4, 0.2                              # prior on rho
NY = 201                      # reading-grid points for the value of information
UZ = np.linspace(-8.0, 8.0, 121)                    # shared-effect grid, in units of its SD


def _wnodes(nu, j=48):
    """Scale-mixture nodes: d | w ~ N(0, var * (nu-2)/nu / w), w ~ Gamma(nu/2, rate nu/2)."""
    a = nu / 2.0
    lw = np.linspace(math.log(1e-3), math.log(10.0), j)
    lp = a * math.log(a) - math.lgamma(a) + a * lw - a * np.exp(lw)   # density of log w
    pi = np.exp(lp - lp.max())
    return (nu - 2.0) / nu / np.exp(lw), pi / pi.sum()


INVW, PI = _wnodes(NU)
LOGPI = np.log(PI)
_TC = math.lgamma((NU + 1) / 2) - math.lgamma(NU / 2) - 0.5 * math.log(NU * math.pi)
_UZS = math.sqrt((NU - 2) / NU)
# log density of the unit-variance t on the shared-effect grid, including the grid step
LPU = _TC - 0.5 * (NU + 1) * np.log1p((UZ / _UZS) ** 2 / NU) - math.log(_UZS) + math.log(UZ[1] - UZ[0])


def _lse(x, axis):
    mx = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(mx, axis=axis) + np.log(np.sum(np.exp(x - mx), axis=axis))


def _data(state):
    prior = np.nan_to_num(np.asarray(state.prior, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(prior)
    psd = np.asarray(state.plate_sd, dtype=float)
    ok = np.isfinite(psd) & (psd > 0)
    psd = np.where(ok, psd, np.median(psd[ok]) if ok.any() else 0.5)
    psd = np.maximum(psd, 0.05)
    lsd = np.asarray(state.line_sd, dtype=float)
    lsd = np.where(np.isfinite(lsd) & (lsd >= 0), lsd, psd)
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
    return prior, lsd, psd, Y, att


def _groups(state, n):
    """MOA groups (exact annotation; drugs without one are grouped by identical name)."""
    keys = {}
    moa = list(state.moa) if getattr(state, "moa", None) is not None else [""] * n
    names = list(state.drug_names) if getattr(state, "drug_names", None) is not None else [""] * n
    for i in range(n):
        mm = "" if i >= len(moa) or moa[i] is None else str(moa[i]).strip().lower()
        if mm in ("", "nan", "none"):
            nm = "" if i >= len(names) or names[i] is None else str(names[i]).strip().lower()
            if nm in ("", "nan", "none"):
                continue
            key = "name:" + nm
        else:
            key = "moa:" + mm
        keys.setdefault(key, []).append(i)
    return [np.array(v) for v in keys.values() if len(v) >= 2]


def _model(x, prior, lsd, psd):
    a, logb, kap, loglam, logs, beta = x
    T = np.maximum(lsd ** 2 - beta * psd ** 2, FLOOR)
    m = prior * math.exp(logb) + a + kap * np.sqrt(T)
    return m, math.exp(loglam) * T, (math.exp(logs) * psd) ** 2


def _suff(Y):
    k = np.isfinite(Y).sum(axis=1)
    ybar = np.where(k > 0, np.nansum(np.where(np.isfinite(Y), Y, 0.0), axis=1) / np.maximum(k, 1), 0.0)
    diff = np.where(k == 2, Y[:, 0] - Y[:, 1], 0.0)
    return k, ybar, diff


def _nll(x, prior, lsd, psd, k, ybar, diff, xsd=None):
    xsd = XSD if xsd is None else xsd
    m, V, v = _model(x, prior, lsd, psd)
    S = V[:, None] * INVW[None, :] + (v / k)[:, None]
    lp = LOGPI[None, :] - 0.5 * np.log(2 * math.pi * S) - 0.5 * ((ybar - m) ** 2)[:, None] / S
    ll = _lse(lp, 1)
    two = k == 2
    ll = ll.sum() - np.sum(0.5 * np.log(4 * math.pi * v[two]) + diff[two] ** 2 / (4 * v[two]))
    return float(-ll + 0.5 * np.sum(((np.asarray(x) - X0) / xsd) ** 2))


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
        if vals[-1] - vals[0] < 1e-8:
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


def _fit(prior, lsd, psd, k, ybar, diff):
    """Line-level parameters; their prior means until there is enough data."""
    t = k > 0
    if t.sum() < 10:
        return X0.copy()
    xsd = XSD if (k == 2).sum() >= N_REP_FREE else XSD_EARLY
    args = (prior[t], lsd[t], psd[t], k[t], ybar[t], diff[t], xsd)
    f = lambda z: _nll(np.clip(z, LO, HI), *args)
    x = X0.copy()
    for _ in range(2):          # restart once from the optimum
        x = np.clip(_nelder_mead(f, x, np.array([0.1, 0.1, 0.15, 0.3, 0.2, 0.15]), 600), LO, HI)
    return x


def _var_b(x, prior, V, v, k):
    """Approximate posterior variance of the line's scale b (Gaussian approximation)."""
    t = k > 0
    info = 1.0 / XSD[1] ** 2 + np.sum(prior[t] ** 2 / (V[t] + v[t] / k[t]))
    return math.exp(2 * x[1]) / info


def _line(state):
    prior, lsd, psd, Y, att = _data(state)
    k, ybar, diff = _suff(Y)
    x = _fit(prior, lsd, psd, k, ybar, diff)
    m, V, v = _model(x, prior, lsd, psd)
    vb = _var_b(x, prior, V, v, k) * prior ** 2          # unknown line scale b: extra prior variance
    return prior, att, k, ybar, m, V, v, vb


def _posterior(c, Vt, extra, v, k, ybar):
    """Mixture posterior per drug (t part Vt, Gaussian part extra): weights, means, variances."""
    Vj = Vt[:, None] * INVW[None, :] + extra[:, None]
    kk = np.maximum(k, 1)[:, None]
    S = Vj + v[:, None] / kk
    lw = LOGPI[None, :] - 0.5 * np.log(S) - 0.5 * ((ybar - c) ** 2)[:, None] / S
    lw = np.where(k[:, None] > 0, lw, LOGPI[None, :])
    w = np.exp(lw - lw.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    g = np.where(k[:, None] > 0, Vj / S, 0.0)
    mu = c[:, None] + g * (ybar - c)[:, None]
    var = Vj * (1.0 - g)
    return w, mu, var


def _voi(c, Vt, extra, v, k, ybar):
    """Expected drop in the drug's posterior variance from one more reading."""
    out = np.zeros(len(c))
    for s0 in range(0, len(c), 64):
        sl = slice(s0, s0 + 64)
        w, mu, var = _posterior(c[sl], Vt[sl], extra[sl], v[sl], k[sl], ybar[sl])
        vv = v[sl]
        mean = (w * mu).sum(axis=1)
        pv = (w * (var + mu ** 2)).sum(axis=1) - mean ** 2
        sd = np.sqrt(np.maximum(pv, 0.0) + vv)
        z = np.linspace(-9.0, 9.0, NY)
        y = mean[:, None] + sd[:, None] * z[None, :]                       # reading grid
        S = var + vv[:, None]
        r = y[:, None, :] - mu[:, :, None]                                 # (drugs, nodes, readings)
        lp = np.log(w + 1e-300)[:, :, None] - 0.5 * np.log(S)[:, :, None] - 0.5 * r ** 2 / S[:, :, None]
        mx = lp.max(axis=1, keepdims=True)
        q = np.exp(lp - mx)
        qs = q.sum(axis=1)
        py = qs * np.exp(mx[:, 0, :])                                      # predictive density
        pm = (q * (mu[:, :, None] + (var / S)[:, :, None] * r)).sum(axis=1) / qs
        py = py / py.sum(axis=1, keepdims=True)
        out[sl] = np.clip((py * (pm - mean[:, None]) ** 2).sum(axis=1), 0.0, np.maximum(pv, 0.0))
    return out


def _g2(V, v):
    """Expected value of a second reading (Gaussian approximation) for a drug not read yet."""
    return V * V * v / ((V + v) * (2.0 * V + v))


def plan(state):
    prior, att, k, ybar, m, V, v, vb = _line(state)
    V = V + vb
    S, R, rnd = int(state.round_size), int(state.rounds), int(state.round)
    cand = np.flatnonzero(att < 2)
    if cand.size == 0:
        return []
    val = _voi(m[cand], V[cand], np.zeros(cand.size), v[cand], k[cand], ybar[cand])
    later = rnd < R - 1
    wells = S * max(R - rnd, 1)
    g2 = _g2(V, v)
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
    for value, kind, i in items:
        if used >= wells:
            break
        if kind == 1:
            if i not in first:
                continue
            pot.add(i)
        elif kind == 0:
            first[i] = value
        else:
            second[i] = value
        used += 1
    order = sorted((i for i in first if i in pot), key=lambda i: -first[i])
    order += sorted((i for i in first if i not in pot), key=lambda i: -first[i])
    order += sorted(second, key=lambda i: -second[i])
    if len(order) < S:
        have = set(order)
        for value, kind, i in items:
            if kind != 1 and i not in have:
                order.append(i)
                have.add(i)
    return [int(i) for i in order[:S]]


def _member_ll(m, Vown, v, k, ybar, u):
    """log p(ybar_j | u) for tested drugs j on the shared-effect grid u (rows: drugs)."""
    S = Vown[:, None] * INVW[None, :] + (v / np.maximum(k, 1))[:, None]          # (n, J)
    r = ybar[:, None] - m[:, None] - u                                           # (n, U)
    lp = LOGPI[None, :, None] - 0.5 * np.log(2 * math.pi * S)[:, :, None] - 0.5 * r[:, None, :] ** 2 / S[:, :, None]
    return _lse(lp, 1)                                                           # (n, U)


def _group_terms(groups, rho, m, V, v, k, ybar):
    """Per group: shared-effect grid, member t variances and member log-likelihoods (0 if untested)."""
    out = []
    for idx in groups:
        su = math.sqrt(max(rho * V[idx].mean(), 1e-12))
        u = UZ * su
        Vown = (1.0 - rho) * V[idx]
        LL = np.zeros((len(idx), len(u)))
        t = k[idx] > 0
        if t.any():
            LL[t] = _member_ll(m[idx][t], Vown[t], v[idx][t], k[idx][t], ybar[idx][t], u[None, :])
        out.append((idx, u, Vown, LL))
    return out


def _fit_rho(groups, m, V, v, k, ybar):
    """Shared fraction rho maximising the grouped marginal likelihood plus its prior."""
    if not groups or (k > 0).sum() < 10:
        return RHO0
    best, rho_best = -np.inf, RHO0
    for rho in RHOS:
        tot = -0.5 * ((rho - RHO0) / RHOSD) ** 2
        if rho > 0:
            for idx, u, Vown, LL in _group_terms(groups, rho, m, V, v, k, ybar):
                t = k[idx] > 0
                if t.sum() == 0:
                    continue
                tot += _lse(LPU + LL.sum(0), 0)
                tot -= _member_ll(m[idx][t], V[idx][t], v[idx][t], k[idx][t], ybar[idx][t], np.zeros((1, 1)))[:, 0].sum()
        if tot > best:
            best, rho_best = tot, rho
    return rho_best


def predict(state):
    prior, att, k, ybar, m, V, v, vb = _line(state)
    w, mu, var = _posterior(m, V, vb, v, k, ybar)
    pred = (w * mu).sum(axis=1)
    groups = _groups(state, len(prior))
    rho = _fit_rho(groups, m, V, v, k, ybar)
    if rho > 0:
        for idx, u, Vo, LL in _group_terms(groups, rho, m, V, v, k, ybar):
            tot = LPU + LL.sum(0)
            wall = np.exp(tot - tot.max())
            wall /= wall.sum()                            # posterior of the group's shared effect
            mu_all = (wall * u).sum()
            for a, j in enumerate(idx):
                if k[j] == 0:
                    pred[j] = m[j] + mu_all
                    continue
                # average the drug's own posterior mean over the shared-effect posterior
                S = Vo[a] * INVW[None, :] + v[j] / k[j]                       # (1, J)
                res = ybar[j] - m[j] - u[:, None]                              # (U, 1)
                lp = LOGPI[None, :] - 0.5 * np.log(S) - 0.5 * res ** 2 / S     # (U, J)
                wj = np.exp(lp - lp.max(axis=1, keepdims=True))
                wj /= wj.sum(axis=1, keepdims=True)
                cond = m[j] + u + (wj * (Vo[a] * INVW[None, :] / S)).sum(axis=1) * res[:, 0]
                pred[j] = (wall * cond).sum()
    bad = ~np.isfinite(pred)
    pred[bad] = prior[bad]
    return [float(q) for q in pred]
