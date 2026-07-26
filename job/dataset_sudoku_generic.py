"""Build zero-shot Sudoku test sets for grid sizes other than 9x9.

The official ml-jku/SE-RRM repo only ships a 9x9 builder (dataset/build_sudoku_dataset.py)
that pulls from sapientinc/sudoku-extreme; it does not release the 4x4 / 16x16 / 25x25
zero-shot test sets used in Table 1 (those come from external repos: Black-Phoenix's
4x4-Sudoku-Dataset, py-sudoku, and liamjdavis/Sudoku-SMT-Solvers). This script builds a
self-contained proxy for those sizes: it constructs valid full NxN Sudoku solutions via
the standard base-pattern + band/stack-shuffle + digit-relabel method (the same
generalization of build_sudoku_dataset.py's shuffle_sudoku to arbitrary box size n),
then blanks a random subset of cells to form puzzles. This does not guarantee puzzle
uniqueness (no exact-cover/SAT solve), which the paper's curated external test sets do --
documented as a scope limitation in the logbook. GPA (per-cell accuracy against the
generating solution) is unaffected by uniqueness; FSR may be a slight over/under-estimate
of the paper's curated-puzzle FSR.
"""
import argparse
import json
import os

import numpy as np


def base_solution(n: int) -> np.ndarray:
    N = n * n
    r = np.arange(N).reshape(N, 1)
    c = np.arange(N).reshape(1, N)
    return (r * n + r // n + c) % N


def shuffle_solution(base: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    N = n * n
    digit_map = rng.permutation(N)
    transpose_flag = rng.random() < 0.5

    bands = rng.permutation(n)
    row_perm = np.concatenate([b * n + rng.permutation(n) for b in bands])
    stacks = rng.permutation(n)
    col_perm = np.concatenate([s * n + rng.permutation(n) for s in stacks])

    mapping = np.array([row_perm[i // N] * N + col_perm[i % N] for i in range(N * N)])

    x = base.T if transpose_flag else base
    new_board = x.flatten()[mapping].reshape(N, N)
    return digit_map[new_board]


def make_puzzle(n: int, blank_ratio: float, rng: np.random.Generator):
    N = n * n
    full = shuffle_solution(base_solution(n), n, rng) + 1  # values 1..N
    mask = rng.random((N, N)) < blank_ratio
    puzzle = full.copy()
    puzzle[mask] = 0  # 0 = blank
    return puzzle, full


def build(n: int, num_puzzles: int, blank_ratio: float, seed: int, output_dir: str):
    N = n * n
    rng = np.random.default_rng(seed)

    inputs, labels = [], []
    for _ in range(num_puzzles):
        p, s = make_puzzle(n, blank_ratio, rng)
        inputs.append(p.flatten())
        labels.append(s.flatten())

    inputs = np.stack(inputs).astype(np.int64) + 1   # PAD=0 shift, matches build_sudoku_dataset.py convention
    labels = np.stack(labels).astype(np.int64) + 1

    num_groups = num_puzzles
    results = {
        "inputs": inputs,
        "labels": labels,
        "group_indices": np.arange(num_groups + 1, dtype=np.int32),
        "puzzle_indices": np.arange(num_groups + 1, dtype=np.int32),
        "puzzle_identifiers": np.zeros(num_groups, dtype=np.int32),
    }

    metadata = dict(
        seq_len=N * N,
        vocab_size=N + 2,
        pad_id=0,
        ignore_label_id=0,
        blank_identifier_id=0,
        num_puzzle_identifiers=1,
        total_groups=num_groups,
        mean_puzzle_examples=1,
        total_puzzles=num_groups,
        sets=["all"],
    )

    save_dir = os.path.join(output_dir, "test")
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "dataset.json"), "w") as f:
        json.dump(metadata, f)
    for k, v in results.items():
        np.save(os.path.join(save_dir, f"all__{k}.npy"), v)
    with open(os.path.join(output_dir, "identifiers.json"), "w") as f:
        json.dump(["<blank>"], f)

    print(f"Built {num_puzzles} puzzles for n={n} (N={N}x{N}), vocab_size={N+2}, seq_len={N*N} -> {save_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True, help="box size (2->4x4, 4->16x16, 5->25x25)")
    ap.add_argument("--num-puzzles", type=int, required=True)
    ap.add_argument("--blank-ratio", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", type=str, required=True)
    args = ap.parse_args()
    build(args.n, args.num_puzzles, args.blank_ratio, args.seed, args.output_dir)
