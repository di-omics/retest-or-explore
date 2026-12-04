"""Never repeat: test drugs once in library order; same per-drug shrinkage as the baseline."""
import numpy as np
def plan(state):
    return [i for i in range(len(state.seen)) if not state.seen[i]][: state.round_size]
def predict(state):
    t2 = state.tau2(); out = state.prior.astype(float).copy()
    for i, v in enumerate(state.seen):
        if v:
            w = t2[i] / (t2[i] + state.plate_sd[i] ** 2 / len(v)); out[i] = state.prior[i] + w * (np.mean(v) - state.prior[i])
    return out
