"""Data-collection probe (not a candidate rule): reads each listed drug twice so that the
dev campaign's second replicate is known for every drug. Predictions are the baseline's."""
import numpy as np

DRUGS = [106, 191, 58, 77, 343, 248, 79, 20, 163, 15, 177, 311, 148, 237, 275, 8, 249, 158, 331, 264, 159, 211, 67, 286, 100, 125, 160, 181, 198, 171, 111, 73, 64, 10, 176, 38, 69, 101, 109, 338, 41, 172, 71, 219, 284, 30, 199, 23, 281, 305, 349, 103, 139, 329, 337, 345, 28, 355, 332, 292, 1, 356, 204, 291, 107, 70, 278, 183, 255, 300, 97, 333, 232, 273, 92, 361, 246, 231, 370, 127, 205, 340, 304, 113, 89, 308, 272, 13, 307, 37, 162, 258, 61, 220, 282, 271, 63, 94, 362, 27, 202, 227, 247, 216, 195, 142, 382, 293, 118, 298, 174, 261, 168, 328, 115, 26, 294, 327, 105, 50, 350, 62, 260, 262, 179, 314, 212, 117, 367, 269, 156, 215, 321, 40, 347, 193, 309, 44, 88, 138, 2, 34, 313, 374, 48, 274, 166, 47, 98, 323, 31, 4, 363, 241, 290, 104, 6, 324, 188, 306, 133, 326, 119, 68, 180, 207, 134, 17, 243, 213, 75, 254, 86, 54, 236, 322, 52, 253, 214, 129, 122, 110, 279, 35, 141, 120, 121, 256, 84, 221, 60, 224]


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
