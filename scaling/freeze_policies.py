"""Freeze trained checkpoints before they play any test line.

Records each checkpoint's hash and the hashes of the evaluation code in
scaling/out/frozen_policies.json. Freezing goes by stage: --max-budget B freezes every checkpoint up to B
that all training seeds have saved and that no earlier stage froze. Training never sees a test line and
its settings were fixed before any evaluation, so a later stage cannot be tuned on an earlier stage's
results. Code hashes must match across stages. Refuses to change a frozen entry.

Usage: python -m scaling.freeze_policies --max-budget 4096 [--out scaling/out]   (later: --max-budget 16384)
"""
import argparse, json, os, sys, time

from scaling.common import PLAN, check_frozen, load_json, sha256

# The report only summarizes the frozen results by the plan's frozen rules; its history is in git.
EVAL_CODE = ["scaling/common.py", "scaling/evaluate.py", "scaling/freeze_policies.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-budget", type=int, required=True)
    ap.add_argument("--out", default="scaling/out")
    a = ap.parse_args()
    plan = load_json(PLAN)
    check_frozen(plan)
    seeds, budgets = plan["planners"]["rl"]["seeds"], plan["planners"]["rl"]["budgets_episodes"]
    path = os.path.join(a.out, "frozen_policies.json")
    frozen = load_json(path) if os.path.exists(path) else dict(stages=[])
    done = {(c["seed"], c["episodes"]) for st in frozen["stages"] for c in st["checkpoints"]}
    code = {f: sha256(f) for f in EVAL_CODE}
    if frozen["stages"] and frozen["stages"][0]["code_sha256"] != code:
        sys.exit("evaluation code changed since stage 1 was frozen")
    new = []
    for ep in budgets:
        if ep > a.max_budget:
            continue
        files = [os.path.join(a.out, "runs", f"seed{s}", f"ep{ep:05d}.npz") for s in seeds]
        if not all(os.path.exists(f) for f in files):
            sys.exit(f"budget {ep}: not every seed has saved it yet")
        for s, f in zip(seeds, files):
            if (s, ep) not in done:
                new.append(dict(seed=s, episodes=ep, file=os.path.relpath(f), sha256=sha256(f)))
    if not new:
        sys.exit("nothing new to freeze")
    frozen["stages"].append(dict(stage=len(frozen["stages"]) + 1, max_budget=a.max_budget,
                                 frozen_at=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checkpoints=new, code_sha256=code))
    with open(path, "w") as f:
        json.dump(frozen, f, indent=1)
    print(f"stage {len(frozen['stages'])}: froze {len(new)} checkpoints "
          f"({sorted({c['episodes'] for c in new})} episodes x {len(seeds)} seeds)")


if __name__ == "__main__":
    main()
