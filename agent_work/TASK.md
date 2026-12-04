# Retest or explore: design a screening rule

You are designing the decision rule for a lab agent that screens drugs on a cancer cell line it has never seen.

**The campaign.** A library of 384 drugs and 4 plates of 96 wells (384 wells), run one plate at a time: you see a
plate's readings before choosing the next plate. Each well tests one drug and returns one reading: the drug's
effect on cell viability (log2 fold change versus DMSO; negative means cells were killed). A drug can be tested at
most twice. The first test returns the reading from one replicate plate; a repeat returns the reading from a
second, independent replicate plate. Every well is either a new drug or a repeat; unfilled wells are lost.

**Known in advance, for every drug:** name, mechanism-of-action annotation (may be empty), and, from 577 other
cell lines: `prior` (median effect), `line_sd` (SD of the effect across lines) and `plate_sd` (typical
plate-to-plate noise SD for that drug). Also the tissue of the cell line.

**Output.** After the 4 plates, a predicted effect for every drug in the library.

**Score.** The data come from a real screen in which every drug was read on 3 independent replicate plates. The
third plate is held out and never shown during the campaign. Score = 1 - MSE(your predictions, held-out plate) /
MSE(prior, held-out plate). 0 means no better than not screening at all. The held-out plate is itself noisy, so
the best achievable score is well below 1.

**Baseline** (`rule_baseline.py`): test drugs in library order; before adding new drugs to a plate, repeat any
drug whose single reading is more than 2 plate_sd from its prior; predict by shrinking each drug's readings toward
its prior.

**Interface.** A rule is a Python file that defines:
- `plan(state) -> list[int]`: drug indices for the next plate (up to `state.round_size`). Requests for a drug
  already read twice are dropped; you may return fewer than 96, but unused wells are lost.
- `predict(state) -> sequence of float`: one finite prediction per drug, called once after the last plate.

`state` fields: `tissue`; numpy arrays with one entry per drug: `drug_ids`, `drug_names`, `moa`, `prior`,
`line_sd`, `plate_sd`; `round_size` (96), `rounds` (4), `round` (plates done so far), `seen` (a list;
`seen[i]` holds the readings so far for drug i); and `state.tau2()` = max(line_sd^2 - plate_sd^2 / 3, 0.05).
Use only numpy and the Python standard library. A campaign must finish in under 60 seconds.

**Your job, in this folder only:**
1. Write `rule_v1.py`, your first rule, from this description alone, before running anything.
2. Run it once on the dev campaign: `../.venv/bin/python run_campaign.py rule_v1.py`. It prints your score and the
   baseline's and writes `results_rule_v1.csv`: every drug's readings, your prediction, the baseline's prediction
   and, now that the campaign is over, the held-out plate.
3. Study the results and write `rule_v2.py`, your revised rule. While revising you may run `run_campaign.py` on the
   dev campaign up to 5 more times.
4. Write `lessons.md`: at most 10 lines on what you changed and why.

Both rules will then be scored on fresh campaigns: other cell lines that you never see.

Ground rules: work only in this folder. Do not open, list or import anything outside it except by running
`run_campaign.py` (so no `../data`, no `../pilot`, no other folders), and do not use the network.
