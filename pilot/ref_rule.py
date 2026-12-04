"""Reference rule as a rule file: expected-gain well allocation + mechanism-pooled predictions."""
from pilot.reference import StaticVOI, moa_pooled_estimate
_p = StaticVOI()
def plan(state): return _p.plan(state)
def predict(state): return moa_pooled_estimate(state)
