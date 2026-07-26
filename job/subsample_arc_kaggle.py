"""Subsample the bundled ARC-AGI kaggle JSON files down to a small number of puzzles
per subset, for a toy-scale training smoke test (full ARC-AGI training in the paper
uses all 960/1280 puzzles for 100,000 epochs on 4xH100 -- infeasible for this
reproduction's budget; see Claim 4 page for the reasoning)."""
import argparse
import json
import os
import random


def subsample(input_prefix, output_prefix, subset, n, seed):
    with open(f"{input_prefix}_{subset}_challenges.json") as f:
        challenges = json.load(f)
    keys = sorted(challenges.keys())
    random.Random(seed).shuffle(keys)
    keep = set(keys[:n])
    challenges = {k: v for k, v in challenges.items() if k in keep}

    with open(f"{output_prefix}_{subset}_challenges.json", "w") as f:
        json.dump(challenges, f)

    sol_path = f"{input_prefix}_{subset}_solutions.json"
    if os.path.isfile(sol_path):
        with open(sol_path) as f:
            sols = json.load(f)
        sols = {k: v for k, v in sols.items() if k in keep}
        with open(f"{output_prefix}_{subset}_solutions.json", "w") as f:
            json.dump(sols, f)
    print(f"{subset}: {len(challenges)} puzzles kept")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-prefix", required=True)
    ap.add_argument("--output-prefix", required=True)
    ap.add_argument("--subset", required=True, action="append")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.output_prefix), exist_ok=True)
    for s in args.subset:
        subsample(args.input_prefix, args.output_prefix, s, args.n, args.seed)
