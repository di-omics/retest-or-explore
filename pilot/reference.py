"""Reference rules that show headroom over the baseline. Not shown to the agent."""
import numpy as np
from pilot.env import TAU2_FLOOR


class StaticVOI:
    """Reference planner (shows headroom; not the benchmark's answer): spend each well where the
    estimator's expected squared error drops most, assuming Gaussian noise. Ignores the readings."""
    name = "expected-gain planner (reference)"
    def plan(self, st):
        t2, s2, n = st.tau2(), st.plate_sd ** 2, np.array([len(v) for v in st.seen])
        post = lambda k: 1 / (1 / t2 + k / s2)
        gain = np.where(n >= 2, -np.inf, post(n) - post(n + 1))
        return list(np.argsort(-gain)[: st.round_size])


class AdaptiveVOI(StaticVOI):
    """Reference planner that also reacts to readings: a reading far from the prior raises the chance
    the drug has a real line-specific effect (bigger tau) or a bad plate, so its repeat gains weight."""
    name = "adaptive expected-gain planner (reference)"
    def plan(self, st):
        t2, s2 = st.tau2(), st.plate_sd ** 2
        n = np.array([len(v) for v in st.seen])
        post = lambda t, k: 1 / (1 / t + k / s2)
        z2 = np.array([(v[0] - p) ** 2 / (t + s) if len(v) == 1 else 1.0
                       for v, p, t, s in zip(st.seen, st.prior, t2, s2)])
        t_eff = np.where(n == 1, np.maximum(t2, t2 * z2), t2)
        gain = np.where(n >= 2, -np.inf, post(t_eff, n) - post(t_eff, n + 1))
        return list(np.argsort(-gain)[: st.round_size])


def moa_pooled_estimate(st, rho=0.4):
    """Reference model (not the baseline's): drugs sharing a mechanism share part of their
    line-specific deviation (correlation rho), so reading one informs the others."""
    t = np.sqrt(st.tau2()); s2 = st.plate_sd ** 2
    est = st.prior.copy()
    groups = {}
    for i, mo in enumerate(st.moa):
        groups.setdefault(mo if mo else f"_solo{i}", []).append(i)
    for g in groups.values():
        g = np.array(g)
        obs = np.array([i for i in g if st.seen[i]])
        if len(obs) == 0:
            continue
        C = rho * np.outer(t[g], t[g]); np.fill_diagonal(C, t[g] ** 2)
        pos = {i: k for k, i in enumerate(g)}
        io = [pos[i] for i in obs]
        S = C[np.ix_(io, io)] + np.diag([s2[i] / len(st.seen[i]) for i in obs])
        r = np.array([np.mean(st.seen[i]) - st.prior[i] for i in obs])
        est[g] = st.prior[g] + C[:, io] @ np.linalg.solve(S, r)
    return est
