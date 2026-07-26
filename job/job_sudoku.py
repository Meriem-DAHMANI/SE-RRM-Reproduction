"""Scaled reproduction of SE-RRM Table 1 (Sudoku): trains HRM, TRM, SE-RRM on 9x9
Sudoku with the official ml-jku/SE-RRM training pipeline (pretrain.py) at a reduced
epoch budget, then evaluates all three, zero-shot, on 9x9 (in-distribution), 4x4, 16x16
and 25x25 (out-of-distribution grid sizes) using crosssize_eval.py.

Designed to run inside an HF Jobs GPU container with the repo mounted at /workspace/repo
and this job/ directory mounted at /workspace/job. Writes all results + checkpoints to
/data (expected to be a mounted bucket) so they survive after the job exits.
"""
import json
import os
import subprocess
import sys
import time

REPO = "/workspace/repo"
JOB = "/workspace/job"
DATA_OUT = "/data"          # bucket mount: checkpoints + results (persisted, small, few big reads)
LOCAL_DATA = "/tmp/data"    # local container disk: training/test datasets (random-access mmap
                            # reads every training step -- measured ~75x slower when this lived
                            # on the network-mounted bucket instead; not persisted, rebuilt each
                            # run, which is fine since the build itself takes ~2-3 minutes)

os.environ["WANDB_MODE"] = "disabled"
os.environ["DISABLE_COMPILE"] = "1"
os.environ["SE_RRM_REPO"] = REPO
os.environ["PYTHONPATH"] = f"{JOB}/shim:{REPO}:" + os.environ.get("PYTHONPATH", "")

EPOCHS = int(os.environ.get("SE_RRM_EPOCHS", "300"))
LR_WARMUP_STEPS = int(os.environ.get("SE_RRM_WARMUP", "50"))
SUDOKU_TRAIN_SUBSAMPLE = int(os.environ.get("SE_RRM_TRAIN_SUBSAMPLE", "1000"))
SUDOKU_TRAIN_AUG = int(os.environ.get("SE_RRM_TRAIN_AUG", "50"))
SUDOKU_TEST_SUBSAMPLE = int(os.environ.get("SE_RRM_TEST_SUBSAMPLE", "3000"))

os.makedirs(f"{DATA_OUT}/results", exist_ok=True)
os.makedirs(f"{DATA_OUT}/checkpoints", exist_ok=True)
os.makedirs(LOCAL_DATA, exist_ok=True)

RESULTS_PATH = f"{DATA_OUT}/results/sudoku_results.json"
all_results = {}
if os.path.exists(RESULTS_PATH):
    with open(RESULTS_PATH) as f:
        all_results = json.load(f)


def run(cmd, cwd=None, env=None):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})})
    print(f"  (exit {p.returncode}, {time.time()-t0:.1f}s)", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed: {cmd}")


def save_results():
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)
    print("Saved results to", RESULTS_PATH, flush=True)


# ---------------------------------------------------------------------------
# 1. Build 9x9 data (official pipeline: sapientinc/sudoku-extreme via HF hub)
# ---------------------------------------------------------------------------
sudoku9_dir = f"{LOCAL_DATA}/sudoku-9x9"
if not os.path.exists(f"{sudoku9_dir}/train/dataset.json"):
    run([
        sys.executable, "dataset/build_sudoku_dataset.py",
        "--output-dir", sudoku9_dir,
        "--subsample-size", str(SUDOKU_TRAIN_SUBSAMPLE),
        "--num-aug", str(SUDOKU_TRAIN_AUG),
    ], cwd=REPO)

    # Subsample the (large, official, 422786-row) test split down for a bounded-cost eval.
    import numpy as np
    test_dir = os.path.join(sudoku9_dir, "test")
    inputs = np.load(os.path.join(test_dir, "all__inputs.npy"))
    labels = np.load(os.path.join(test_dir, "all__labels.npy"))
    n_total = inputs.shape[0]
    rng = np.random.default_rng(0)
    keep = rng.choice(n_total, size=min(SUDOKU_TEST_SUBSAMPLE, n_total), replace=False)
    keep.sort()
    inputs = inputs[keep]
    labels = labels[keep]
    n = inputs.shape[0]
    np.save(os.path.join(test_dir, "all__inputs.npy"), inputs)
    np.save(os.path.join(test_dir, "all__labels.npy"), labels)
    np.save(os.path.join(test_dir, "all__puzzle_identifiers.npy"), np.zeros(n, dtype=np.int32))
    np.save(os.path.join(test_dir, "all__puzzle_indices.npy"), np.arange(n + 1, dtype=np.int32))
    np.save(os.path.join(test_dir, "all__group_indices.npy"), np.arange(n + 1, dtype=np.int32))
    with open(os.path.join(test_dir, "dataset.json")) as f:
        meta = json.load(f)
    meta["total_groups"] = n
    meta["total_puzzles"] = n
    with open(os.path.join(test_dir, "dataset.json"), "w") as f:
        json.dump(meta, f)
    print(f"Subsampled official 9x9 test set: {n_total} -> {n} puzzles", flush=True)
else:
    print("9x9 dataset already built, skipping.", flush=True)

# ---------------------------------------------------------------------------
# 2. Build zero-shot 4x4 / 16x16 / 25x25 test sets (self-built proxy, see
#    dataset_sudoku_generic.py docstring for why + limitations)
# ---------------------------------------------------------------------------
zero_shot_sets = {
    "4x4": dict(n=2, num_puzzles=200, blank_ratio=0.6),
    "16x16": dict(n=4, num_puzzles=80, blank_ratio=0.6),
    "25x25": dict(n=5, num_puzzles=42, blank_ratio=0.6),
}
for name, cfg in zero_shot_sets.items():
    out_dir = f"{LOCAL_DATA}/sudoku-{name}"
    if not os.path.exists(f"{out_dir}/test/dataset.json"):
        run([
            sys.executable, f"{JOB}/dataset_sudoku_generic.py",
            "--n", str(cfg["n"]),
            "--num-puzzles", str(cfg["num_puzzles"]),
            "--blank-ratio", str(cfg["blank_ratio"]),
            "--output-dir", out_dir,
        ])

# ---------------------------------------------------------------------------
# 3. Train HRM, TRM, SE-RRM on 9x9 (reduced epoch budget) + build model_cfg jsons
# ---------------------------------------------------------------------------
ARCH_SPECS = {
    "hrm": dict(
        # Paper's Appendix Table A2 batch size (384) -- ran successfully at this size, no OOM.
        overrides=["arch=hrm", "global_batch_size=384", "lr=0.0001", "weight_decay=1"],
        model_cfg=dict(
            puzzle_emb_ndim=512, H_cycles=2, L_cycles=2, H_layers=4, L_layers=4,
            hidden_size=512, expansion=4, num_heads=8, pos_encodings="rope",
            forward_dtype="bfloat16", halt_max_steps=16, halt_exploration_prob=0.1,
            mlp_t=False,
        ),
    ),
    "trm": dict(
        # Paper's Appendix Table A2 batch size (768). OOM'd on A10G (24GB) at 768;
        # this run uses A100 (80GB) for all three archs, so the exact paper batch fits.
        overrides=["arch=trm", "global_batch_size=768", "lr=0.0001", "weight_decay=1"],
        model_cfg=dict(
            puzzle_emb_ndim=512, H_cycles=3, L_cycles=6, H_layers=0, L_layers=2,
            hidden_size=512, expansion=4, num_heads=8, pos_encodings="rope",
            forward_dtype="bfloat16", halt_max_steps=16, halt_exploration_prob=0.1,
            mlp_t=False, puzzle_emb_len=16, no_ACT_continue=True,
        ),
    ),
    "trm_equi": dict(
        overrides=[
            "arch=trm_equi", "arch.L_cycles=6", "ema=True", "weight_decay=1",
            "arch.dropout=0.2", "arch.puzzle_emb_ndim=0", "arch.add_tokens=4",
            # Paper's Appendix Table A2 batch size (272). OOM'd on A10G (24GB) at both
            # 272 and a reduced 192 -- SE-RRM's (B,K,I,D) activations are ~K=11x larger
            # than a vanilla (B,I,D) model's at the same hidden size (paper Sec 2.3's own
            # complexity analysis). Run this arch on a100-large (80GB) instead.
            "global_batch_size=272", "arch.halt_exploration_prob=0.05", "lr=0.0005",
        ],
        model_cfg=dict(
            puzzle_emb_ndim=0, H_cycles=3, L_cycles=6, H_layers=0, L_layers=2,
            hidden_size=256, num_heads=4, num_heads_t=2, head_dim=64, head_dim_t=64,
            expansion=4, pos_encodings="rope2d", forward_dtype="bfloat16",
            halt_max_steps=16, halt_exploration_prob=0.05,
            equivariant_symbols=True, add_tokens=4, dropout=0.2,
        ),
    ),
}

for arch, spec in ARCH_SPECS.items():
    ckpt_dir = f"{DATA_OUT}/checkpoints/{arch}"
    cfg_json_path = f"{DATA_OUT}/checkpoints/{arch}_model_cfg.json"
    with open(cfg_json_path, "w") as f:
        json.dump(spec["model_cfg"], f)

    existing = [f for f in os.listdir(ckpt_dir) if f.startswith("step_")] if os.path.exists(ckpt_dir) else []
    if not existing:
        os.makedirs(ckpt_dir, exist_ok=True)
        cmd = [
            sys.executable, "pretrain.py",
        ] + spec["overrides"] + [
            f"data_paths=[{sudoku9_dir}]",
            f"data_paths_test=[{sudoku9_dir}]",
            "evaluators=[]",
            f"epochs={EPOCHS}",
            f"eval_interval={EPOCHS}",
            "min_eval_interval=0",
            f"lr_warmup_steps={LR_WARMUP_STEPS}",
            f"+checkpoint_path={ckpt_dir}",
            "checkpoint_every_eval=True",
            f"+project_name=se-rrm-repro",
            f"+run_name={arch}",
            f"hydra.run.dir=/tmp/hydra_run_{arch}",
        ]
        run(cmd, cwd=REPO)
    else:
        print(f"[{arch}] checkpoint already exists, skipping training.", flush=True)

# ---------------------------------------------------------------------------
# 4. Zero-shot cross-size evaluation for every (arch, grid size) pair
# ---------------------------------------------------------------------------
eval_sets = {"9x9": sudoku9_dir}
for name in zero_shot_sets:
    eval_sets[name] = f"{LOCAL_DATA}/sudoku-{name}"

for arch in ARCH_SPECS:
    ckpt_dir = f"{DATA_OUT}/checkpoints/{arch}"
    cfg_json_path = f"{DATA_OUT}/checkpoints/{arch}_model_cfg.json"
    steps = sorted(int(f.split("_")[1]) for f in os.listdir(ckpt_dir) if f.startswith("step_"))
    ckpt_path = os.path.join(ckpt_dir, f"step_{steps[-1]}")
    print(f"\n[{arch}] using checkpoint {ckpt_path}", flush=True)

    all_results.setdefault(arch, {})
    for size_name, data_dir in eval_sets.items():
        out_json = f"{DATA_OUT}/results/{arch}_{size_name}.json"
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
        save_results()

print("\n\n===== FINAL RESULTS =====")
print(json.dumps(all_results, indent=2))
save_results()
