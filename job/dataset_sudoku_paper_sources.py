"""Build zero-shot Sudoku test sets from the paper's ACTUAL cited external sources,
replacing the self-generated proxy in dataset_sudoku_generic.py:

- 4x4:   Black-Phoenix/4x4-Sudoku-Dataset's `4x4_sudoku_unique_solution.csv` -- the exact
         288 "unique combinations" the paper cites (footnote, Sec 3.1 Data).
- 16x16: py-sudoku (pip package `py-sudoku`), width=4 height=4, difficulty-parametrized --
         the exact generator the paper cites ("created 216 16x16 puzzles ... with py-sudoku").
- 25x25: liamjdavis/Sudoku-SMT-Solvers' `resources/benchmarks/*.json` puzzles, filtered to
         the 42 puzzle_ids where results/results.csv records solver=Z3, status=sat -- the
         exact "42 out of 100" the paper reports. We do NOT run Z3 ourselves (would need the
         `sudoku_smt_solvers` package + its solver stack); instead we solve the same 42
         already-mostly-filled grids (paper's puzzles are ~99% given, see Claim 3 page) with a
         simple constraint-propagation + backtracking solver, and verify the result satisfies
         all row/col/box constraints before use. This is a solver substitution (Z3 -> our own
         solver) on the paper's real puzzles, not a puzzle substitution.
"""
import argparse
import csv
import io
import json
import os
import urllib.request

import numpy as np


def fetch(url: str) -> str:
    with urllib.request.urlopen(url) as f:
        return f.read().decode()


def build_4x4(output_dir: str):
    csv_text = fetch("https://raw.githubusercontent.com/Black-Phoenix/4x4-Sudoku-Dataset/master/4x4_sudoku_unique_solution.csv")
    reader = csv.reader(io.StringIO(csv_text), delimiter="\t")
    next(reader)  # header
    inputs, labels = [], []
    for puzzle, solution in reader:
        if not puzzle:
            continue
        inp = np.array([int(c) for c in puzzle], dtype=np.int64)
        lab = np.array([int(c) for c in solution], dtype=np.int64)
        assert inp.shape == (16,) and lab.shape == (16,)
        assert (lab > 0).all(), "solution must have no blanks"
        inputs.append(inp)
        labels.append(lab)
    _save(inputs, labels, N=4, output_dir=output_dir)
    print(f"4x4: {len(inputs)} puzzles (Black-Phoenix/4x4-Sudoku-Dataset, exact source)")


def solve_constraint_prop(board: np.ndarray, N: int, n: int) -> np.ndarray:
    """board: NxN with 0 = blank, values 1..N. Constraint propagation + backtracking."""
    board = board.copy()

    def candidates(r, c):
        used = set(board[r, :]) | set(board[:, c])
        br, bc = (r // n) * n, (c // n) * n
        used |= set(board[br:br + n, bc:bc + n].flatten())
        used.discard(0)
        return [v for v in range(1, N + 1) if v not in used]

    def propagate():
        changed = True
        while changed:
            changed = False
            for r in range(N):
                for c in range(N):
                    if board[r, c] == 0:
                        cands = candidates(r, c)
                        if len(cands) == 0:
                            return False
                        if len(cands) == 1:
                            board[r, c] = cands[0]
                            changed = True
        return True

    def backtrack():
        blanks = [(r, c) for r in range(N) for c in range(N) if board[r, c] == 0]
        if not blanks:
            return True
        r, c = min(blanks, key=lambda rc: len(candidates(*rc)))
        for v in candidates(r, c):
            board[r, c] = v
            if backtrack():
                return True
            board[r, c] = 0
        return False

    if not propagate():
        raise ValueError("no solution (propagation contradiction)")
    if not backtrack():
        raise ValueError("no solution (backtracking exhausted)")
    return board


def validate_solution(board: np.ndarray, N: int, n: int) -> bool:
    full = set(range(1, N + 1))
    for r in range(N):
        if set(board[r, :]) != full:
            return False
    for c in range(N):
        if set(board[:, c]) != full:
            return False
    for br in range(n):
        for bc in range(n):
            if set(board[br * n:(br + 1) * n, bc * n:(bc + 1) * n].flatten()) != full:
                return False
    return True


class _Timeout(Exception):
    pass


def _generate_one(seed: int, difficulty: float):
    """Runs in a subprocess so a pathological backtracking case can be hard-killed on timeout
    (py-sudoku's uniqueness search has no internal time limit, and some specific
    seed/difficulty combinations blow up even within an otherwise-fast difficulty range --
    measured directly: one seed ran for >10 minutes with no sign of terminating)."""
    from sudoku import Sudoku
    puzzle = Sudoku(4, 4, seed=seed).difficulty(difficulty)
    sol = puzzle.solve()
    sol_board = [[v if v is not None else 0 for v in row] for row in sol.board]
    puz_board = [[v if v is not None else 0 for v in row] for row in puzzle.board]
    return puz_board, sol_board


def build_16x16(output_dir: str, num_puzzles: int, seed: int):
    import random
    from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeout
    rng = random.Random(seed)

    inputs, labels = [], []
    attempts = 0
    timeouts = 0
    # py-sudoku's uniqueness-search backtracking becomes impractically slow (>15s/puzzle,
    # sometimes much worse) for 16x16 at difficulty>=0.6 -- measured directly, not assumed.
    # Capped to 0.3-0.55 so generation is *usually* fast, but a handful of seeds still hang
    # regardless of difficulty (measured: one ran >10min) -- each attempt gets a hard 10s
    # per-process timeout and is skipped (not retried indefinitely) if it doesn't finish.
    with ProcessPoolExecutor(max_workers=1) as pool:
        while len(inputs) < num_puzzles and attempts < num_puzzles * 6:
            attempts += 1
            difficulty = rng.uniform(0.3, 0.55)
            puzzle_seed = rng.randint(1, 10 ** 9)
            fut = pool.submit(_generate_one, puzzle_seed, difficulty)
            try:
                puz_board, sol_board = fut.result(timeout=10)
            except FutureTimeout:
                timeouts += 1
                pool.shutdown(wait=False, cancel_futures=True)
                pool = ProcessPoolExecutor(max_workers=1)
                continue
            except Exception:
                continue
            sol_board = np.array(sol_board, dtype=np.int64)
            if sol_board.min() == 0 or not validate_solution(sol_board, 16, 4):
                continue
            puz_board = np.array(puz_board, dtype=np.int64)
            inputs.append(puz_board.flatten())
            labels.append(sol_board.flatten())
            if len(inputs) % 10 == 0:
                print(f"  ...{len(inputs)}/{num_puzzles} (attempts={attempts}, timeouts={timeouts})", flush=True)
    _save(inputs, labels, N=16, output_dir=output_dir)
    print(f"  {timeouts} attempts hit the 10s per-puzzle timeout and were skipped", flush=True)
    print(f"16x16: {len(inputs)} puzzles (py-sudoku, width=4 height=4, the paper's cited generator)")


def build_25x25(output_dir: str):
    results_csv = fetch("https://raw.githubusercontent.com/liamjdavis/Sudoku-SMT-Solvers/main/results/results.csv")
    reader = csv.DictReader(io.StringIO(results_csv))
    z3_solved_ids = [row["puzzle_id"] for row in reader if row["solver"] == "Z3" and row["status"] == "sat"]
    assert len(z3_solved_ids) == 42, f"expected 42 Z3-solved puzzles per the paper, got {len(z3_solved_ids)}"

    inputs, labels = [], []
    failed = []
    for puzzle_id in z3_solved_ids:
        import urllib.parse
        url = f"https://raw.githubusercontent.com/liamjdavis/Sudoku-SMT-Solvers/main/resources/benchmarks/{urllib.parse.quote(puzzle_id)}.json"
        d = json.loads(fetch(url))
        grid = np.array(d["grid"], dtype=np.int64)
        assert grid.shape == (25, 25)
        try:
            sol = solve_constraint_prop(grid, N=25, n=5)
            assert validate_solution(sol, 25, 5)
        except (ValueError, AssertionError) as e:
            failed.append((puzzle_id, str(e)))
            continue
        inputs.append(grid.flatten())
        labels.append(sol.flatten())

    if failed:
        print(f"WARNING: {len(failed)} of the 42 Z3-sat puzzles could not be solved by our "
              f"constraint-propagation solver: {failed}")
    _save(inputs, labels, N=25, output_dir=output_dir)
    print(f"25x25: {len(inputs)}/{len(z3_solved_ids)} puzzles "
          f"(liamjdavis/Sudoku-SMT-Solvers, exact Z3-sat subset the paper reports; "
          f"solved with our own constraint-propagation solver, not Z3 -- see docstring)")


def _save(inputs, labels, N: int, output_dir: str):
    inputs = np.stack(inputs).astype(np.int64) + 1  # PAD=0 shift, matches build_sudoku_dataset.py
    labels = np.stack(labels).astype(np.int64) + 1
    num_groups = inputs.shape[0]
    results = {
        "inputs": inputs,
        "labels": labels,
        "group_indices": np.arange(num_groups + 1, dtype=np.int32),
        "puzzle_indices": np.arange(num_groups + 1, dtype=np.int32),
        "puzzle_identifiers": np.zeros(num_groups, dtype=np.int32),
    }
    metadata = dict(
        seq_len=N * N, vocab_size=N + 2, pad_id=0, ignore_label_id=0, blank_identifier_id=0,
        num_puzzle_identifiers=1, total_groups=num_groups, mean_puzzle_examples=1,
        total_puzzles=num_groups, sets=["all"],
    )
    save_dir = os.path.join(output_dir, "test")
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "dataset.json"), "w") as f:
        json.dump(metadata, f)
    for k, v in results.items():
        np.save(os.path.join(save_dir, f"all__{k}.npy"), v)
    with open(os.path.join(output_dir, "identifiers.json"), "w") as f:
        json.dump(["<blank>"], f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=["4x4", "16x16", "25x25"], required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--num-puzzles", type=int, default=216)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.size == "4x4":
        build_4x4(args.output_dir)
    elif args.size == "16x16":
        build_16x16(args.output_dir, args.num_puzzles, args.seed)
    else:
        build_25x25(args.output_dir)
