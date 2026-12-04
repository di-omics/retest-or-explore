"""Learned well-picking policy: a small neural scorer over candidate wells, trained by policy gradient.

On each plate every drug read fewer than 2 times is a candidate: a new measurement (never read) or an
independent repeat (read once). The policy scores each candidate from features computed only from the
campaign state that every rule sees (priors, noise levels, readings so far, mechanism labels, plate
number) and fills the plate with the 96 highest-scoring candidates. During training it instead samples
96 candidates without replacement (Plackett-Luce, via Gumbel noise), which gives the log-probability
needed for REINFORCE. The policy only picks wells: its final estimates come from rule v2's estimator,
unchanged, so a comparison with rule v2 isolates the well choices.
"""
import numpy as np

FEATURES = [
    "repeat",                 # 1 if this well would be a repeat (drug read once), 0 if a new measurement
    "log_between_line_sd",    # log sqrt(tau2): how much the drug varies between lines, beyond plate noise
    "log_plate_sd",           # log plate-to-plate noise SD
    "prior",                  # median effect on the other lines
    "z",                      # repeats: (first reading - prior) / plate noise SD, clipped to +-6
    "abs_z",
    "zt",                     # repeats: (first reading - prior) / predictive SD, clipped to +-4
    "abs_zt",
    "moa_reads",              # log(1 + other drugs with the same mechanism already read)
    "moa_mean_zt",            # their mean zt (shared evidence)
    "zt_x_moa",               # repeats: agreement between this reading and its mechanism mates
    "line_mean_zt",           # mean zt over every drug read so far (how sensitive the line looks)
    "plate_index",            # 0 for the first plate, 1 for the last
    "fraction_read",          # fraction of the library read at least once
]


def features(st):
    """Candidate drug indices and their feature rows, from the State alone."""
    n = len(st.seen)
    att = np.array([len(v) for v in st.seen])
    cand = np.flatnonzero(att < 2)
    prior = np.asarray(st.prior, dtype=float)
    psd = np.maximum(np.asarray(st.plate_sd, dtype=float), 0.05)
    t2 = np.asarray(st.tau2(), dtype=float)
    read = att > 0
    y1 = np.array([v[0] if v else 0.0 for v in st.seen], dtype=float)
    ybar = np.array([np.mean(v) if v else 0.0 for v in st.seen], dtype=float)
    rep = (att == 1).astype(float)
    z = np.where(att == 1, np.clip((y1 - prior) / psd, -6, 6), 0.0)
    zt_all = np.where(read, np.clip((ybar - prior) / np.sqrt(t2 + psd ** 2 / np.maximum(att, 1)), -4, 4), 0.0)
    zt = np.where(att == 1, zt_all, 0.0)
    g_n, g_z = np.zeros(n), np.zeros(n)
    groups = {}
    for i, mo in enumerate(st.moa):
        key = str(mo).strip().lower()
        if key not in ("", "nan", "none"):
            groups.setdefault(key, []).append(i)
    for idx in groups.values():
        if len(idx) < 2:
            continue
        idx = np.array(idx)
        r = read[idx].astype(float)
        s = zt_all[idx]
        others = r.sum() - r
        mean_others = np.where(others > 0, (s.sum() - s * r) / np.maximum(others, 1), 0.0)
        g_n[idx], g_z[idx] = others, mean_others
    line_mean = float(zt_all[read].mean()) if read.any() else 0.0
    X = np.column_stack([
        rep,
        np.log(np.sqrt(t2)) + 0.5,
        np.log(psd) + 0.7,
        prior / 2,
        z / 3, np.abs(z) / 3,
        zt / 2, np.abs(zt) / 2,
        np.log1p(g_n) / 2,
        g_z / 2,
        np.clip(zt * g_z / 4, -2, 2),
        np.full(n, line_mean / 2),
        np.full(n, st.round / max(st.rounds - 1, 1)),
        np.full(n, read.mean()),
    ])
    return cand, X[cand]


class MLPPolicy:
    """score = w2 . tanh(W1 x + b1), one score per candidate well."""

    def __init__(self, hidden=16, seed=0):
        rng = np.random.default_rng(seed)
        f = len(FEATURES)
        self.p = dict(W1=rng.normal(0, 1 / np.sqrt(f), (f, hidden)), b1=np.zeros(hidden),
                      w2=rng.normal(0, 0.1 / np.sqrt(hidden), hidden))

    @property
    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def forward(self, X):
        H = np.tanh(X @ self.p["W1"] + self.p["b1"])
        return H @ self.p["w2"], H

    def backward(self, X, H, g):
        """Gradient of sum_i g_i * score_i with respect to the parameters."""
        dpre = (g[:, None] * self.p["w2"][None, :]) * (1 - H ** 2)
        return dict(W1=X.T @ dpre, b1=dpre.sum(0), w2=H.T @ g)

    def plan(self, st):
        """Frozen policy: the round_size highest-scoring candidates (ties by drug order)."""
        cand, X = features(st)
        if cand.size == 0:
            return []
        s, _ = self.forward(X)
        k = min(int(st.round_size), cand.size)
        return [int(i) for i in cand[np.argsort(-s, kind="stable")[:k]]]

    def save(self, path):
        np.savez(path, **self.p)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        pol = cls.__new__(cls)
        pol.p = {k: z[k].astype(float) for k in ("W1", "b1", "w2")}
        return pol


def pl_sample(s, k, rng):
    """Sample an ordered list of k candidates without replacement (Plackett-Luce, Gumbel-top-k)."""
    return np.argsort(-(s + rng.gumbel(size=s.shape)), kind="stable")[:k]


def pl_logp_grad(s, order):
    """log P(order) under Plackett-Luce with scores s, and its gradient with respect to s."""
    n, k = len(s), len(order)
    chosen = np.zeros(n, bool)
    chosen[order] = True
    so = s[order]
    un = np.flatnonzero(~chosen)
    l_un = np.logaddexp.reduce(s[un]) if un.size else -np.inf
    log_z = np.logaddexp(l_un, np.logaddexp.accumulate(so[::-1])[::-1])   # log normaliser at each pick
    grad = np.zeros(n)
    if un.size:
        grad[un] = -np.exp(s[un][:, None] - log_z[None, :]).sum(1)
    tri = np.tril(np.ones((k, k), bool))
    grad[order] = 1.0 - np.where(tri, np.exp(np.minimum(so[:, None] - log_z[None, :], 0.0)), 0.0).sum(1)
    return float(np.sum(so - log_z)), grad


class LearnedRule:
    """A frozen checkpoint as a v0 rule: plan = the policy's wells, predict = rule v2's estimator.
    Deterministic by default (top scores); sampled=True draws wells as in training, from a generator
    seeded by the campaign, so every checkpoint sees the same random stream."""

    def __init__(self, weights, estimator, sampled=False):
        self.pol = MLPPolicy.load(weights)
        self.est = estimator
        self.sampled = sampled
        self.rng = None

    def reset(self, campaign_seed, line):
        self.rng = np.random.default_rng([campaign_seed, line, 99])

    def plan(self, st):
        if not self.sampled:
            return self.pol.plan(st)
        cand, X = features(st)
        if cand.size == 0:
            return []
        s, _ = self.pol.forward(X)
        return [int(i) for i in cand[pl_sample(s, min(int(st.round_size), cand.size), self.rng)]]

    def predict(self, st):
        return self.est.predict(st)
