# Conclusion


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_3b6e2cd6e1a8", "created_at": "2026-07-26T14:59:07+00:00", "title": "Conclusion"}
-->
### Summary by claim

| Claim | Status | Verdict |
|---|---|---|
| 1. 9x9 Sudoku FSR/GPA ranking | Attempted, own retrained checkpoints | **NOT REPRODUCED AT THIS BUDGET** (unresolved, not falsified) — 300-epoch reduced budget gave HRM 37.44% > SE-RRM 34.28% > TRM 26.85% GPA, a different ranking than the paper's SE-RRM > TRM > HRM. Paper's own numbers verified as accurately transcribed. Cannot distinguish "ranking needs full training" from "ranking doesn't hold" within budget. Full-fidelity re-run estimated at ≈$155–210, 1.5–2 days — declined per budget. |
| 2. 4x4 zero-shot generalization | Verified on paper's real dataset (Black-Phoenix, n=288) | **CONFIRMED** — mechanism (HRM/TRM `load_state_dict` shape-mismatch) and magnitude (98.26%/87.50% ours vs. 99.15%/95.46% paper) both hold. Strongest-reproducing claim in this logbook. |
| 3. 16x16/25x25 extrapolation | Verified on paper's real datasets (py-sudoku, Sudoku-SMT-Solvers Z3-solved set) | **PARTIALLY / DIRECTIONALLY CONFIRMED.** Mechanism confirmed. Magnitude: 16x16 (37.76%) now tracks Claim 1's under-training story (below paper's 51.95%); 25x25 (38.56%) has a smaller, unresolved residual gap above the paper's 31.49%. |
| 4. ARC-AGI-1/2 pass@2 | Not independently re-trained | **UNVERIFIED at full scale** — paper's numbers cross-checked as accurately transcribed; full re-training was quantified (100k epochs × 4×H100 × 3 models × 2 benchmarks) and declared out of budget. A 12-puzzle/10-epoch toy run confirmed the code executes correctly end-to-end but is explicitly not evidence for the actual numbers. |
| 5. 8 vs ~1000 augmentations | Verified from source code | **CONFIRMED** — direct code audit, no training needed. |
| 6. D×I×K tensors, dual attention, param counts | Verified by instantiating official model classes | **CONFIRMED** — 1,967,104 / 6,828,034 / 27,275,266 measured params match the paper's ~2M/7M/27M; tensor shapes and dual position/symbol attention confirmed via forward-pass tracing. |

### What this reproduction supports

The **architectural mechanism** the paper proposes is real and verifiable independent of any training run: SE-RRM's `(D, I, K)` tensor structure, dual position/symbol attention, and consequent parameter efficiency (Claim 6) are exactly as described, and its zero-shot cross-size compatibility (Claims 2/3's `load_state_dict` test) is a clean, reproducible, code-level fact — not a statistical artifact of any particular training run. The augmentation-efficiency claim (Claim 5) is likewise a direct, verifiable property of the released data pipeline. On top of the mechanism, the **empirical magnitude** of SE-RRM's zero-shot advantage reproduces closely at 4x4 (Claim 2) even at a fraction of the paper's training budget, and reproduces directionally (though not exactly) at 16x16/25x25 (Claim 3).

### What this reproduction does not support (yet)

The **specific 9x9 head-to-head ranking** (Claim 1) — the paper's central "SE-RRM beats TRM beats HRM" comparison — did not reproduce at the ~1/33rd-to-1/167th training budget we could afford. We do not read this as evidence the paper's claim is false: training-budget sensitivity is a real, known phenomenon in this model class (the paper's own Appendix D.2 argues SE-RRM is more *data-efficient per epoch*, which — if true — could plausibly require the full epoch budget to manifest as a ranking rather than emerging early). We simply did not have the budget to test at the scale needed to distinguish "the ranking requires full training" from "the ranking doesn't hold." This is the single most important limitation of this reproduction, and we were explicit about the cost of removing it (~$155–210, 1.5–2 days) rather than silently reporting a partial result as if it were conclusive.

### Reproducibility notes for future work

- **No official checkpoints exist for this paper.** Every number in this logbook, across every claim, comes from a model trained by this reproduction — there is nothing to compare against except the paper's own reported numbers.
- **A real bug was found and fixed mid-reproduction**: the initial GPA evaluation scored all cells (including already-given clues) instead of only originally-blank cells, inflating GPA on any test set with a low blank ratio. This was caught by cross-checking the paper's own metric definition text against the actual masking logic in code, and fixed with hand-verification against a raw source puzzle before trusting the corrected numbers. Anyone reproducing GPA-style Sudoku metrics from this codebase should check this specifically.
- **A real performance bug was found and fixed**: training data placed on a network-mounted Hugging Face Bucket caused a ~75x training slowdown (random-access `mmap` reads over the network) compared to local container disk. Datasets should be built on local disk; only checkpoints/results need bucket persistence.
- **The official `evaluators/arc.py` pass@K evaluator has a real bug** under modern PyTorch (`torch.inference_mode()` + `dist.all_gather` incompatibility) and also requires a `torchrun`-launched distributed process group even for single-GPU runs, undocumented in the README's single-GPU Sudoku/Maze examples.
- **The paper's exact 4x4/16x16/25x25 external test datasets were locatable and usable**: Black-Phoenix's `4x4-Sudoku-Dataset` (exact 288-puzzle match), `py-sudoku` (the paper's cited 16x16 generator, though difficulty ≥0.6 is impractically slow and needs a per-attempt timeout), and `liamjdavis/Sudoku-SMT-Solvers`' benchmark puzzles filtered to the exact Z3-solved subset (42/100, matching the paper's own count precisely).
- Every experimental job, its exact command, GPU flavor, and cost is linked from its respective claim page.
