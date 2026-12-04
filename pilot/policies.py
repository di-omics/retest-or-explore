"""Measurement rules: plan(state) -> drug indices for the next plate. Predictions always come from the
Judge's fixed estimator, so rules differ only in which wells they spend."""
import numpy as np


class PriorOnly:
    name = "prior only (screen nothing)"
    def plan(self, st): return []


class ScreenOnce:
    """Test drugs once in library order; never repeat."""
    name = "screen once, never repeat"
    def plan(self, st):
        return [i for i in range(len(st.seen)) if not st.seen[i]][: st.round_size]


class RetestSurprises:
    """Fixed baseline, standard screening practice: before adding new drugs to a plate, repeat every
    drug whose single reading is more than k plate-noise SDs from its prior; fill the rest of the
    plate with untested drugs in library order."""
    def __init__(self, k=2.0):
        self.k = k
        self.name = f"retest if > {k:g} SD from prior (baseline)" if k == 2 else f"retest if > {k:g} SD"
    def plan(self, st):
        surprise = [i for i, v in enumerate(st.seen)
                    if len(v) == 1 and abs(v[0] - st.prior[i]) > self.k * st.plate_sd[i]]
        new = [i for i in range(len(st.seen)) if not st.seen[i]]
        return (surprise + new)[: st.round_size]

