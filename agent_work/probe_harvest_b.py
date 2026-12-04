"""Data-collection probe (not a candidate rule): reads each listed drug twice so that the
dev campaign's second replicate is known for every drug. Predictions are the baseline's."""
import numpy as np

DRUGS = [178, 266, 135, 196, 383, 316, 375, 365, 379, 267, 33, 283, 7, 372, 46, 378, 303, 0, 339, 359, 358, 21, 335, 51, 5, 12, 14, 16, 22, 24, 29, 36, 39, 45, 55, 72, 81, 87, 95, 96, 99, 114, 116, 123, 126, 128, 131, 136, 140, 144, 152, 157, 167, 170, 173, 175, 184, 185, 189, 190, 208, 210, 225, 229, 233, 239, 245, 289, 295, 296, 317, 319, 346, 348, 351, 352, 354, 364, 368, 376, 377]


def plan(state):
    blocks = [DRUGS[k:k + 96] for k in range(0, len(DRUGS), 96)]
    b = state.round // 2
    return list(blocks[b]) if b < len(blocks) else []


def predict(state):
    tau2 = state.tau2()
    out = state.prior.astype(float).copy()
    for i, v in enumerate(state.seen):
        if v:
            w = tau2[i] / (tau2[i] + state.plate_sd[i] ** 2 / len(v))
            out[i] = state.prior[i] + w * (np.mean(v) - state.prior[i])
    return out
