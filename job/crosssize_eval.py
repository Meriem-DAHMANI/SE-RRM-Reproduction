"""Evaluate a trained checkpoint (from pretrain.py) on a (possibly different-size)
Sudoku test set built by dataset/build_sudoku_dataset.py or dataset_sudoku_generic.py.

Bypasses hydra/PuzzleDataset (built for the training loop) and instead loads the raw
.npy arrays directly, replicating the exact FSR (exact_accuracy) / GPA (accuracy)
metrics computed by models/losses.py::ACTLossHead, and running inference to
halt_max_steps exactly as pretrain.py's evaluate() does (paper: "During inference, all
models ... execute the full maximum number of deep supervision steps").

For SE-RRM (equivariant_symbols=True), the checkpoint's state_dict has no
seq_len/vocab_size-dependent tensors, so it loads unmodified into a freshly built model
with a *different* seq_len/vocab_size (this is exactly the zero-shot extrapolation the
paper claims). For HRM/TRM this must fail with a shape mismatch on
embed_symbols/puzzle_emb/lm_head -- caught explicitly below to make that structural
incompatibility (Claim 2/3) part of the recorded evidence, not silently skipped.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.environ.get("SE_RRM_REPO", "/workspace/repo")
sys.path.insert(0, REPO_ROOT)

from utils.functions import load_model_class  # noqa: E402

IGNORE_LABEL_ID = -100


def load_metadata(data_dir):
    with open(os.path.join(data_dir, "test", "dataset.json")) as f:
        return json.load(f)


def load_arrays(data_dir):
    d = os.path.join(data_dir, "test")
    return {
        "inputs": np.load(os.path.join(d, "all__inputs.npy")),
        "labels": np.load(os.path.join(d, "all__labels.npy")),
        "puzzle_identifiers": np.load(os.path.join(d, "all__puzzle_identifiers.npy")),
    }


def build_model(arch_name: str, model_cfg: dict):
    model_cls = load_model_class(arch_name)  # default prefix "models." matches config/arch/*.yaml "name" fields
    with torch.device("cuda"):
        model = model_cls(model_cfg)
    return model


def strip_prefixes(state_dict):
    out = {}
    for k, v in state_dict.items():
        nk = k
        for pref in ("_orig_mod.", "model."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        out[nk] = v
    return out


@torch.inference_mode()
def evaluate(model, arrays, halt_max_steps, batch_size=256):
    n = arrays["inputs"].shape[0]
    total_count = 0
    total_correct_cells = 0
    total_cells = 0
    total_exact = 0

    model.eval()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        inputs = torch.from_numpy(arrays["inputs"][start:end]).long().cuda()
        labels = torch.from_numpy(arrays["labels"][start:end]).long().cuda()
        puzzle_ids = torch.from_numpy(arrays["puzzle_identifiers"][start:end]).long().cuda()
        labels = torch.where(labels == 0, torch.full_like(labels, IGNORE_LABEL_ID), labels)

        batch = {"inputs": inputs, "labels": labels, "puzzle_identifiers": puzzle_ids}
        with torch.device("cuda"):
            carry = model.initial_carry(batch)

        steps = 0
        while True:
            carry, outputs = model(carry=carry, batch=batch)
            steps += 1
            if bool(carry.halted.all()) or steps >= halt_max_steps:
                break

        preds = torch.argmax(outputs["logits"], dim=-1)
        # FSR ("solved exactly") checks the whole grid against the solution.
        fsr_mask = labels != IGNORE_LABEL_ID
        seq_is_correct = ((preds == labels) & fsr_mask).sum(-1) == fsr_mask.sum(-1)

        # GPA, per the paper's own definition (Sec 3.1): "the fraction of correctly
        # predicted, INITIALLY UNFILLED cells" -- restrict to cells that were blank in
        # the *input* (encoded as 1 post the dataset builders' +1 PAD shift; verified by
        # hand against the raw sapientinc/sudoku-extreme CSV and against all four grid
        # sizes' unique input values -- see Claim 1/2/3 pages), not every cell. A prior
        # version of this script masked on `labels != IGNORE_LABEL_ID`, which is true for
        # every cell (labels/solutions are never 0), so it scored already-given clue
        # cells as trivially-correct "predictions" too -- inflating GPA on any test set
        # with a low blank ratio (see Claim 3's writeup).
        blank_mask = inputs == 1
        is_correct = blank_mask & (preds == labels)

        total_count += inputs.shape[0]
        total_correct_cells += is_correct.sum().item()
        total_cells += blank_mask.sum().item()
        total_exact += seq_is_correct.sum().item()

    return {
        "count": total_count,
        "GPA": total_correct_cells / max(total_cells, 1),
        "FSR": total_exact / max(total_count, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["hrm", "trm", "trm_equi"])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model-cfg-json", required=True, help="JSON file with the architecture hyperparams used at train time")
    ap.add_argument("--halt-max-steps", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    arch_name = {"hrm": "recursive_reasoning.hrm@HierarchicalReasoningModel_ACTV1",
                 "trm": "recursive_reasoning.trm@TinyRecursiveReasoningModel_ACTV1",
                 "trm_equi": "recursive_reasoning.trm_equi@SERRM"}[args.arch]

    with open(args.model_cfg_json) as f:
        base_cfg = json.load(f)

    meta = load_metadata(args.data_dir)
    arrays = load_arrays(args.data_dir)

    model_cfg = dict(base_cfg)
    model_cfg["batch_size"] = args.batch_size
    model_cfg["seq_len"] = meta["seq_len"]
    model_cfg["vocab_size"] = meta["vocab_size"]
    model_cfg["num_puzzle_identifiers"] = meta["num_puzzle_identifiers"]

    result = {
        "arch": args.arch,
        "data_dir": args.data_dir,
        "seq_len": meta["seq_len"],
        "vocab_size": meta["vocab_size"],
        "n_puzzles": int(arrays["inputs"].shape[0]),
    }

    try:
        model = build_model(arch_name, model_cfg)
        raw_sd = torch.load(args.checkpoint, map_location="cuda")
        sd = strip_prefixes(raw_sd)
        model.load_state_dict(sd, strict=True)
    except RuntimeError as e:
        result["status"] = "INCOMPATIBLE"
        result["error"] = str(e)[:2000]
        print(json.dumps(result, indent=2))
        with open(args.out_json, "w") as f:
            json.dump(result, f, indent=2)
        return

    metrics = evaluate(model, arrays, args.halt_max_steps, args.batch_size)
    result["status"] = "OK"
    result.update(metrics)
    print(json.dumps(result, indent=2))
    with open(args.out_json, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
