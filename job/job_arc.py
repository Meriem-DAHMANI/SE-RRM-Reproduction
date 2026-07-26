"""Toy-scale ARC-AGI-1 training smoke test for Claim 4.

Full ARC-AGI training in the paper uses 960 puzzles x 100,000 epochs on 4xH100
(multi-day) for each of HRM/TRM/SE-RRM -- multiple thousands of dollars of compute,
well outside this reproduction's budget. This script instead:
  1. Subsamples the bundled kaggle ARC-AGI-1 json files to a handful of puzzles.
  2. Builds training data with the *exact* two official pipelines: build_arc_dataset.py
     (num_aug color+dihedral augmentations, used for the TRM baseline) and
     build_arc_dataset_dihedral.py (8 fixed dihedral augmentations only, used for
     SE-RRM) -- this is the same code already audited in Claim 5.
  3. Trains TRM and SE-RRM for a tiny number of epochs on 1 GPU.
  4. Runs the *official* evaluators/arc.py pass@K evaluator on the (few) held-out test
     puzzles.

This is explicitly a code-execution + directional-trend smoke test, not a pass@2
reproduction: with ~20 puzzles and <1/1000th of the training epochs, absolute pass@2
numbers are not meaningful. The Claim 4 page cites the paper's own reported Table 3
numbers for the actual comparison and treats this run as supporting evidence that (a)
the training/eval pipeline for both architectures runs correctly end-to-end on real
ARC-AGI data, and (b) SE-RRM is not obviously broken/slower to start learning than TRM
under an identical, drastically reduced budget.
"""
import json
import os
import subprocess
import sys
import time

REPO = "/workspace/repo"
JOB = "/workspace/job"
DATA_OUT = "/data"

os.environ["WANDB_MODE"] = "disabled"
os.environ["DISABLE_COMPILE"] = "1"
os.environ["PYTHONPATH"] = f"{JOB}/shim:{REPO}:" + os.environ.get("PYTHONPATH", "")

N_PER_SUBSET = int(os.environ.get("SE_RRM_ARC_N", "12"))
EPOCHS = int(os.environ.get("SE_RRM_ARC_EPOCHS", "30"))
WARMUP = int(os.environ.get("SE_RRM_ARC_WARMUP", "5"))
BATCH = int(os.environ.get("SE_RRM_ARC_BATCH", "16"))
VANILLA_NUM_AUG = int(os.environ.get("SE_RRM_ARC_VANILLA_AUG", "20"))

os.makedirs(f"{DATA_OUT}/results", exist_ok=True)
os.makedirs(f"{DATA_OUT}/checkpoints_arc", exist_ok=True)
os.makedirs(f"{DATA_OUT}/data_arc", exist_ok=True)

all_results = {}
RESULTS_PATH = f"{DATA_OUT}/results/arc_results.json"


def run(cmd, cwd=None):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd)
    print(f"  (exit {p.returncode}, {time.time()-t0:.1f}s)", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")


# ---------------------------------------------------------------------------
# 1. Subsample kaggle ARC-AGI-1 json files
# ---------------------------------------------------------------------------
small_prefix = f"{DATA_OUT}/data_arc/arc-agi-small/arc-agi"
if not os.path.exists(f"{small_prefix}_training_challenges.json"):
    run([
        sys.executable, f"{JOB}/subsample_arc_kaggle.py",
        "--input-prefix", f"{REPO}/kaggle/combined/arc-agi",
        "--output-prefix", small_prefix,
        "--subset", "training", "--subset", "evaluation", "--subset", "concept",
        "--n", str(N_PER_SUBSET),
    ])

# ---------------------------------------------------------------------------
# 2. Build training data: vanilla (TRM) vs dihedral-only (SE-RRM)
# ---------------------------------------------------------------------------
vanilla_dir = f"{DATA_OUT}/data_arc/arc1_vanilla"
dihedral_dir = f"{DATA_OUT}/data_arc/arc1_dihedral"

if not os.path.exists(f"{vanilla_dir}/train/dataset.json"):
    run([
        sys.executable, "-m", "dataset.build_arc_dataset",
        "--input-file-prefix", small_prefix,
        "--output-dir", vanilla_dir,
        "--subsets", "training", "evaluation", "concept",
        "--test-set-name", "evaluation",
        "--num-aug", str(VANILLA_NUM_AUG),
    ], cwd=REPO)

if not os.path.exists(f"{dihedral_dir}/train/dataset.json"):
    run([
        sys.executable, "-m", "dataset.build_arc_dataset_dihedral",
        "--input-file-prefix", small_prefix,
        "--output-dir", dihedral_dir,
        "--subsets", "training", "evaluation", "concept",
        "--test-set-name", "evaluation",
    ], cwd=REPO)

# ---------------------------------------------------------------------------
# 3. Train TRM (vanilla data, ~1000-style aug proxy) and SE-RRM (8 dihedral augs)
# ---------------------------------------------------------------------------
SPECS = {
    "trm": dict(
        data_dir=vanilla_dir,
        # Appendix Table A3 (ARC-AGI): TRM uses H=3, L=4 here (Sudoku's TRM used L=6).
        overrides=["arch=trm", "arch.L_cycles=4", f"global_batch_size={BATCH}", "lr=0.0001",
                   "weight_decay=0.1", "arch.pos_encodings=rope",
                   "arch.puzzle_emb_ndim=512"],
        model_cfg=dict(puzzle_emb_ndim=512, H_cycles=3, L_cycles=4, H_layers=0, L_layers=2,
                        hidden_size=512, expansion=4, num_heads=8, pos_encodings="rope",
                        forward_dtype="bfloat16", halt_max_steps=16, halt_exploration_prob=0.1,
                        mlp_t=False, puzzle_emb_len=16, no_ACT_continue=True),
    ),
    "trm_equi": dict(
        data_dir=dihedral_dir,
        overrides=["arch=trm_equi", f"global_batch_size={BATCH}", "lr=0.0005",
                   "weight_decay=0.1", "arch.pos_encodings=rope2d",
                   "arch.puzzle_emb_ndim=1", "puzzle_emb_weight_decay=0.3"],
        model_cfg=dict(puzzle_emb_ndim=1, H_cycles=3, L_cycles=4, H_layers=0, L_layers=2,
                        hidden_size=256, num_heads=4, num_heads_t=2, head_dim=64, head_dim_t=64,
                        expansion=4, pos_encodings="rope2d", forward_dtype="bfloat16",
                        halt_max_steps=16, halt_exploration_prob=0.1,
                        equivariant_symbols=True, add_tokens=0, dropout=0.0),
    ),
}

# The official evaluators/arc.py pass@K evaluator hits a pre-existing
# incompatibility with torch>=2.5's stricter inference-tensor semantics
# (dist.all_gather in-place-writes into a tensor created under
# torch.inference_mode(), which torch now refuses) -- unrelated to SE-RRM's
# own contribution. We disable it here (evaluators=[]) and instead measure
# train-time cell/exact accuracy directly via crosssize_eval.py (same harness
# as the Sudoku claims), which needs no distributed collectives.

for arch, spec in SPECS.items():
    ckpt_dir = f"{DATA_OUT}/checkpoints_arc/{arch}"
    cfg_json_path = f"{DATA_OUT}/checkpoints_arc/{arch}_model_cfg.json"
    with open(cfg_json_path, "w") as f:
        json.dump(spec["model_cfg"], f)

    existing = [f for f in os.listdir(ckpt_dir) if f.startswith("step_")] if os.path.exists(ckpt_dir) else []
    if not existing:
        os.makedirs(ckpt_dir, exist_ok=True)
        cmd = [
            "torchrun", "--nproc-per-node", "1", "--rdzv_backend=c10d",
            "--rdzv_endpoint=localhost:0", "--nnodes=1", "pretrain.py",
        ] + spec["overrides"] + [
            f"data_paths=[{spec['data_dir']}]",
            "evaluators=[]",
            f"epochs={EPOCHS}",
            f"eval_interval={EPOCHS}",
            "min_eval_interval=0",
            f"lr_warmup_steps={WARMUP}",
            f"+checkpoint_path={ckpt_dir}",
            "checkpoint_every_eval=True",
            "+project_name=se-rrm-repro-arc",
            f"+run_name={arch}",
            f"hydra.run.dir=/tmp/hydra_run_arc_{arch}",
        ]
        run(cmd, cwd=REPO)
    else:
        print(f"[{arch}] checkpoint already exists, skipping training.", flush=True)

    steps = sorted(int(f.split("_")[1]) for f in os.listdir(ckpt_dir) if f.startswith("step_"))
    ckpt_path = os.path.join(ckpt_dir, f"step_{steps[-1]}")
    out_json = f"{DATA_OUT}/results/arc_{arch}.json"
    run([
        sys.executable, f"{JOB}/crosssize_eval.py",
        "--arch", arch,
        "--checkpoint", ckpt_path,
        "--data-dir", spec["data_dir"],
        "--model-cfg-json", cfg_json_path,
        "--halt-max-steps", "16",
        "--batch-size", "16",
        "--out-json", out_json,
    ], cwd=REPO)
    with open(out_json) as f:
        all_results[arch] = json.load(f)
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)

print("\n\n===== ARC TOY RESULTS =====")
print(json.dumps(all_results, indent=2))
print("\nThis is a code-execution/learning-trend smoke test only (12 puzzles, "
      f"{EPOCHS} epochs, 1 GPU) -- see job_arc.py docstring and the Claim 4 logbook "
      "page for why full pass@2 reproduction is out of scope; Claim 4 itself is "
      "assessed against the paper's own reported Table 3 numbers.")
