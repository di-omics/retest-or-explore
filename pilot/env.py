"""Replay environment: a lab agent screens drugs on one cell line under a fixed well budget.

Every (cell line, drug) pair in the PRISM Repurposing primary screen (19Q4, 2.5 uM) was read on 3
independent replicate plates. In a campaign each drug's 3 plates are shuffled into reveal order:
  plate A = what the agent sees the first time it tests the drug,
  plate B = what it sees if it repeats the drug,
  plate C = held out; never shown; used only for scoring.
So both "repeat" and "test something new" replay real measurements.
"""
from dataclasses import dataclass, field
import numpy as np

TAU2_FLOOR = 0.05


class Data:
    def __init__(self, path="data/prism_reps.npz"):
        z = np.load(path)
        self.R = z["R"].astype(np.float64)
        self.broad_id, self.name, self.moa = z["broad_id"], z["name"], z["moa"]
        self.depmap_id, self.ccle_name, self.tissue = z["depmap_id"], z["ccle_name"], z["tissue"]
        self.complete = np.isfinite(self.R).all(2)
        with np.errstate(all="ignore"):
            self.m = np.where(self.complete, self.R.mean(2), np.nan)              # 3-plate mean
            self.v = np.where(self.complete, self.R.var(2, ddof=1), np.nan)       # plate-to-plate variance

    def prior(self, line):
        """What is known before this line is screened, from the other 577 lines only:
        prior = median effect; line_sd = how much the drug varies between lines;
        plate_sd = the drug's plate-to-plate noise; q05 = effect on the most sensitive 5% of lines."""
        keep = np.arange(self.R.shape[0]) != line
        m, v = self.m[keep], self.v[keep]
        with np.errstate(all="ignore"):
            return dict(prior=np.nanmedian(m, 0), line_sd=np.nanstd(m, 0),
                        plate_sd=np.sqrt(np.nanmean(v, 0)), q05=np.nanquantile(m, 0.05, axis=0))


@dataclass
class State:
    """Everything the agent may see."""
    tissue: str
    drug_ids: np.ndarray
    drug_names: np.ndarray
    moa: np.ndarray
    prior: np.ndarray
    line_sd: np.ndarray
    plate_sd: np.ndarray
    round_size: int
    rounds: int
    round: int = 0
    seen: list = field(default_factory=list)  # seen[i] = plate readings revealed so far for drug i

    @property
    def wells_left(self):
        return (self.rounds - self.round) * self.round_size

    def tau2(self):
        return np.maximum(self.line_sd ** 2 - self.plate_sd ** 2 / 3, TAU2_FLOOR)


def shrink(prior, tau2, plate_var, readings):
    """The one fixed estimator used for every rule: normal-normal shrinkage toward the prior."""
    if not readings:
        return prior
    w = tau2 / (tau2 + plate_var / len(readings))
    return prior + w * (np.mean(readings) - prior)


class Campaign:
    def __init__(self, data, line, pool_size=384, rounds=4, round_size=96, seed=0, library="active"):
        """library="active": drugs that strongly kill (LFC < -1) at least 5% of the OTHER lines;
        "all": any drug in the screen."""
        rng = np.random.default_rng([seed, line])
        pr = data.prior(line)
        ok = data.complete[line] & ((pr["q05"] < -1) if library == "active" else True)
        self.pool = np.sort(rng.choice(np.flatnonzero(ok), pool_size, replace=False))
        order = np.array([rng.permutation(3) for _ in self.pool])
        vals = data.R[line, self.pool]
        self.plates = vals[np.arange(pool_size)[:, None], order]  # columns A (first), B (repeat), C (held out)
        self.line = line
        P = {k: v[self.pool] for k, v in pr.items()}
        self.state = State(tissue=str(data.tissue[line]), drug_ids=data.broad_id[self.pool],
                           drug_names=data.name[self.pool], moa=data.moa[self.pool], prior=P["prior"],
                           line_sd=P["line_sd"], plate_sd=P["plate_sd"], round_size=round_size,
                           rounds=rounds, seen=[[] for _ in self.pool])
        self.log = []

    def run_round(self, requests):
        """Fill one plate of `round_size` wells. A request is a drug index; asking for a drug already
        read once repeats it (at most 2 plates per drug). Invalid or extra requests are dropped."""
        st = self.state
        assert st.round < st.rounds, "no plates left"
        out = []
        for i in requests:
            i = int(i)
            if len(out) == st.round_size or not 0 <= i < len(self.pool) or len(st.seen[i]) >= 2:
                continue
            v = float(self.plates[i, len(st.seen[i])])
            out.append((i, "repeat" if st.seen[i] else "new", v))
            st.seen[i].append(v)
        self.log.append(out)
        st.round += 1
        return out

    def estimate(self):
        st = self.state
        t2, pv = st.tau2(), st.plate_sd ** 2
        return np.array([shrink(st.prior[i], t2[i], pv[i], st.seen[i]) for i in range(len(st.seen))])

    def score(self, pred=None):
        """Judge: skill on held-out plate C = 1 - MSE(pred) / MSE(prior), where MSE(prior) is the
        error of not screening at all. Higher is better; the ceiling is below 1 because plate C is noisy.
        pred=None scores the fixed estimator (what the baseline reports)."""
        y = self.plates[:, 2]
        est = self.estimate() if pred is None else np.asarray(pred, dtype=float)
        if est.shape != y.shape or not np.all(np.isfinite(est)):
            raise ValueError("predictions must be finite, one per drug")
        mse, mse_prior = np.mean((est - y) ** 2), np.mean((self.state.prior - y) ** 2)
        return dict(skill=1 - mse / mse_prior, mse=mse, mse_prior=mse_prior)


def play(campaign, rule):
    """Run all plates with `rule.plan`; score `rule.predict` if the rule has one, else the fixed estimator."""
    st = campaign.state
    while st.round < st.rounds:
        campaign.run_round(rule.plan(st))
    return campaign.score(rule.predict(st) if hasattr(rule, "predict") else None)

