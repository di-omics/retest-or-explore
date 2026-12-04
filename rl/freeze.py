"""Freeze the trained policies before evaluation: record each checkpoint's hash, the low and high training
budgets, and the hashes of the policy and evaluation code. Refuses to overwrite.

Usage: python -m rl.freeze --low 256 --high 4096 [--out rl/out]
"""
import argparse, glob, json, os, sys

from rl.common import ROOT, load_json, sha256

CODE = ["rl/policy.py", "rl/evaluate.py", "rl/common.py", "rl/train.py", "rl/report.py", "rl/trace.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rl/out")
    ap.add_argument("--low", type=int, required=True)
    ap.add_argument("--high", type=int, required=True)
    a = ap.parse_args()
    path = os.path.join(a.out, "frozen_policies.json")
    if os.path.exists(path):
        sys.exit(f"{path} exists: the policies are frozen")
    runs = sorted(glob.glob(os.path.join(a.out, "runs", "seed*", "meta.json")))
    if not runs:
        sys.exit("no training runs found")
    ckpts = {}
    for m in runs:
        meta = load_json(m)
        if meta["code_sha256"]["rl/policy.py"] != sha256("rl/policy.py"):
            sys.exit(f"rl/policy.py changed after training seed {meta['seed']}")
        for ep in (a.low, a.high):
            if str(ep) not in meta["saved"]:
                sys.exit(f"seed {meta['seed']} has no checkpoint at {ep} episodes")
        d = os.path.dirname(m)
        ckpts[str(meta["seed"])] = {ep: dict(file=os.path.relpath(os.path.join(d, s["file"]), ROOT),
                                             sha256=sha256(os.path.join(d, s["file"])))
                                    for ep, s in meta["saved"].items()}
    frozen = dict(low_episodes=a.low, high_episodes=a.high, checkpoints=ckpts,
                  code_sha256={f: sha256(f) for f in CODE})
    with open(path, "w") as f:
        json.dump(frozen, f, indent=1)
    print(f"froze {sum(len(v) for v in ckpts.values())} checkpoints from {len(ckpts)} seeds -> {path}")


if __name__ == "__main__":
    main()
