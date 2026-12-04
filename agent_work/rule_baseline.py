"""Baseline: standard screening practice."""
import numpy as np

K = 2.0  # retest threshold, in plate-noise SDs


def plan(state):
    surprise = [i for i, v in enumerate(state.seen)
                if len(v) == 1 and abs(v[0] - state.prior[i]) > K * state.plate_sd[i]]
    new = [i for i in range(len(state.seen)) if not state.seen[i]]
    return (surprise + new)[: state.round_size]


def predict(state):
    tau2 = state.tau2()
    out = state.prior.astype(float).copy()
    for i, v in enumerate(state.seen):
        if v:
            w = tau2[i] / (tau2[i] + state.plate_sd[i] ** 2 / len(v))
            out[i] = state.prior[i] + w * (np.mean(v) - state.prior[i])
    return out
