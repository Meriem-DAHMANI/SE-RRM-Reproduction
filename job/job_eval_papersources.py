"""Re-run zero-shot cross-size eval (HRM/TRM/SE-RRM) against the paper's *actual* cited
4x4/16x16/25x25 datasets (built by dataset_sudoku_paper_sources.py), reusing the already-trained
9x9 checkpoints from job_sudoku.py -- no retraining, eval only. See Claim 2/3 logbook pages for
why this replaces the earlier self-generated proxy test sets."""
import json
import os
import subprocess
import sys

REPO = "/workspace/repo"
JOB = "/workspace/job"
DATA_OUT = "/data"

all_results = {}
RESULTS_PATH = f"{DATA_OUT}/results/sudoku_papersources_results.json"
if os.path.exists(RESULTS_PATH):
    with open(RESULTS_PATH) as f:
        all_results = json.load(f)


def run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=cwd)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")


sizes = {
    "4x4": f"{DATA_OUT}/data/sudoku-4x4-paper",
    "16x16": f"{DATA_OUT}/data/sudoku-16x16-paper",
    "25x25": f"{DATA_OUT}/data/sudoku-25x25-paper",
}

for arch in ["hrm", "trm", "trm_equi"]:
    ckpt_dir = f"{DATA_OUT}/checkpoints/{arch}"
    cfg_json_path = f"{DATA_OUT}/checkpoints/{arch}_model_cfg.json"
    steps = sorted(int(f.split("_")[1]) for f in os.listdir(ckpt_dir) if f.startswith("step_"))
    ckpt_path = os.path.join(ckpt_dir, f"step_{steps[-1]}")

    all_results.setdefault(arch, {})
    for size_name, data_dir in sizes.items():
        out_json = f"{DATA_OUT}/results/papersources_{arch}_{size_name}.json"
        print(f"\n=== {arch} on {size_name} (paper source) ===", flush=True)
        run([
            sys.executable, f"{JOB}/crosssize_eval.py",
            "--arch", arch,
            "--checkpoint", ckpt_path,
            "--data-dir", data_dir,
            "--model-cfg-json", cfg_json_path,
            "--halt-max-steps", "16",
            "--batch-size", "128",
            "--out-json", out_json,
        ], cwd=REPO)
        with open(out_json) as f:
            all_results[arch][size_name] = json.load(f)
        with open(RESULTS_PATH, "w") as f:
            json.dump(all_results, f, indent=2)

print("\n\n===== FINAL RESULTS (paper-sourced test sets) =====")
print(json.dumps(all_results, indent=2))
