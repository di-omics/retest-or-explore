# Retest or explore

When a lab agent sees a surprising reading, should it spend the next well repeating the measurement or testing
something new? This is a small replay benchmark for that choice, built on a public drug screen where every
measurement was taken 3 times. This is v0: 1 dataset, 1 fixed baseline, 1 agent run.

## Results

20 cell lines that no rule was tuned on, 3 campaigns each, the same 384 wells for every rule. 0 means no better
than not screening.

| Rule | Score |
|---|---|
| Prior only: screen nothing | 0 |
| Never retest: each drug once, in library order | 0.150 |
| Fixed baseline: retest every surprise | 0.154 |
| Agent rule v1, written before seeing any data | 0.200 |
| Agent rule v2, revised after one cell line | 0.216 |
| Reference rule: wells by expected gain, shared mechanisms | 0.193 |
| Ceiling: each drug's true effect known | 0.370 |

The standard rule barely beats never retesting. The agent's first rule beat the baseline in 85% of the 60
campaigns, and its revised rule scored 0.015 higher (95% interval over lines 0.006 to 0.025). Most of the gap to
the ceiling is still open.

## The data

PRISM Repurposing primary screen, release 19Q4 (Broad Institute;
[figshare](https://doi.org/10.6084/m9.figshare.9393293.v4); Corsello et al., Nature Cancer 2020): 4,147 drugs at
2.5 uM on 578 cancer cell lines, each pair read on 3 replicate plates. The readout is viability as log2 fold change
versus DMSO; negative means cells were killed. The pilot keeps the 71% of pairs with all 3 plates.

Because the 3 plates are independent reads of the same pair, both choices replay measurements that really
happened. In each campaign a drug's 3 plates are shuffled into plate A (shown the first time the drug is tested),
plate B (shown only if it is repeated) and plate C (never shown; used only for scoring).

## A campaign

- **Cell line**: one the agent has not seen; only its tissue is named.
- **Library**: 384 drugs, drawn from those that strongly kill (log2 fold change below -1) at least 5% of the other
  lines.
- **Budget**: 4 plates of 96 wells, run one at a time; the agent sees each plate before planning the next. Every
  well is a new drug or a repeat, and a drug can be read at most twice.
- **Known in advance**: each drug's name and mechanism and, from the other 577 lines, its median effect (the
  prior), how much it varies between lines, and its plate-to-plate noise.
- **Output**: a predicted effect for all 384 drugs.

## The score

    score = 1 - MSE(predictions, plate C) / MSE(prior, plate C)

over all 384 drugs, pooled over campaigns: after spending the wells, how much closer are you to an independent
replicate than before screening? The ceiling stays below 1 because plate C is itself noisy.

**Fixed baseline** (`agent_work/rule_baseline.py`), standard screening practice: test drugs in library order;
before adding new drugs to a plate, repeat every reading more than 2 noise SDs from its prior; report each drug's
readings shrunk toward its prior.

## Worked example

Melanoma line IGR-37, after the first plate. Encorafenib (LGX818, a RAF inhibitor) barely touches most lines
(prior +0.14), but plate A reads -2.44, 4.7 noise SDs below the prior. The current estimate is -1.55. Plate C,
which no choice can see, reads -2.12.

| Next well | It reads | Encorafenib estimate | Error on the 3 drugs |
|---|---|---|---|
| Repeat encorafenib (plate B) | -2.96 | -1.55 to -2.11 | 2.59 to 1.83 |
| Test another RAF inhibitor, CEP-32496 | -1.07 | -1.55 to -1.55 | 2.59 to 2.58 |
| Test the next new drug, BAY-11-7082 | -2.09 | -1.55 to -1.55 | 2.59 to 2.38 |

Here repeating wins. Elsewhere the same choice goes the other way: on neuroblastoma line NB-1 a surprising
alectinib reading was best left alone and the well spent on a new drug, and on Ewing sarcoma line TC-32 a
surprising nutlin-3 reading was best checked by testing a second MDM2 inhibitor. No fixed rule is right every
time, which is what the benchmark measures.

Error is the summed squared difference from plate C over the 3 drugs in the table. Estimates come from the
reference model, which shrinks readings toward the prior and shares evidence between drugs with the same
mechanism.

## The self-improvement test

1. A coding agent (Claude Opus 5.5) wrote rule v1 from `agent_work/TASK.md` alone, before running anything.
2. It played one campaign on gastric line IM-95, then saw its score, the baseline's and that campaign's plate C.
3. It wrote rule v2 and `agent_work/lessons.md`.
4. Both rules then played the 20 fresh lines, which it never saw.

What it changed after one line: fewer wells for drugs that kill every line or none, evidence shared between drugs
with the same mechanism, and a fitted estimate of how sensitive the line is overall.

## Limits of v0

- One agent run, one dev line, one model: a pilot result, not a ranking.
- The 3 plates are separate assay plates from the same compound plate and cell pool, so they measure assay noise,
  not batch-to-batch variation in drugs or cells.
- The task allows up to 5 more dev runs while revising. The agent spent 2 of them on probes that read every drug's
  second plate (`agent_work/probe_harvest_a.py` and `_b.py`), then refit its model offline. Scoring is on lines it
  never saw, but the next version should limit what reruns reveal.
- The dataset page lists no license. The data are not in this repo; check the source's terms before reusing them.

## Run

Python 3.12 with numpy and pandas. The comparison takes about 5 minutes on a laptop.

    uv venv .venv --python 3.12
    uv pip install --python .venv/bin/python -r requirements.txt
    .venv/bin/python pilot/fetch.py
    .venv/bin/python pilot/prepare.py data/raw/prism19q4 data/prism_reps.npz
    .venv/bin/python -m pilot.compare_paired agent_work/rule_baseline.py pilot/rule_screen_once.py agent_work/rule_v1.py agent_work/rule_v2.py pilot/ref_rule.py
    .venv/bin/python -m pilot.worked_example IGR37_SKIN LGX818

`fetch.py` downloads about 118 MB from figshare and checks each file's checksum.

## Layout

- `pilot/fetch.py`, `pilot/prepare.py`: download the screen and build the replicate array
- `pilot/env.py`: the campaign (plates A, B and C), what the agent sees, and the score
- `pilot/policies.py`, `pilot/rule_screen_once.py`: simple comparison rules
- `pilot/reference.py`, `pilot/ref_rule.py`: the reference rule, never shown to the agent
- `pilot/splits.py`: the dev line and the 20 fresh lines
- `pilot/compare_paired.py`, `pilot/judge_fresh.py`: scoring on the fresh lines
- `pilot/worked_example.py`, `pilot/find_examples.py`: the worked example and how it was found
- `pilot/simulate.py`: simple rules on 40 random lines
- `agent_work/`: what the agent saw (`TASK.md`, `rule_baseline.py`, `run_campaign.py`) and what it wrote
  (`rule_v1.py`, `rule_v2.py`, `lessons.md`, `probe_harvest_a.py`, `probe_harvest_b.py`); its scratch analysis
  files are left out
