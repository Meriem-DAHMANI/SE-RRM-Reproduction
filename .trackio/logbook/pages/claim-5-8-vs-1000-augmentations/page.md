# Claim 5: 8 vs ~1000 augmentations


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_8eeb158be268", "created_at": "2026-07-25T19:23:34+00:00", "title": "Claim 5 verification"}
-->
## Claim 5: 8 dihedral augmentations (SE-RRM) vs ~1000 (HRM/TRM)

**Method:** independent code audit of the two ARC-AGI dataset builders shipped in [ml-jku/SE-RRM@59ff163](https://github.com/ml-jku/SE-RRM/tree/59ff163407fe217e5ddf44da520b67459fe3f4f9):
- `dataset/build_arc_dataset.py` — the vanilla augmentation pipeline (used for HRM/TRM-style training, `README.md` doesn't invoke it for SE-RRM but it is the ancestor pipeline from the HRM/TRM codebases this repo is forked from).
- `dataset/build_arc_dataset_dihedral.py` — the pipeline the README's `SE-RRM` training commands actually call (`python -m dataset.build_arc_dataset_dihedral ...`).

**Findings:**
- `build_arc_dataset.py:24` sets `num_aug: int = 1000` and its `aug()` function (`build_arc_dataset.py:98-101`) draws a **random dihedral transform** (`np.random.randint(0, 8)`) *and* a **random color permutation** (`np.random.permutation(np.arange(1, 10))`) per augmented copy, deduplicating by hash — this is the "extensive colour augmentation" (≈1000 augmentations/sample) the paper attributes to HRM/TRM.
- `build_arc_dataset_dihedral.py:98-108`'s `aug()` fixes the color mapping to the **identity** (`np.arange(1, 10)`, no `random.permutation` call at all) and its caller (`build_arc_dataset_dihedral.py:141`, `for _trial in range(8)`) enumerates the full dihedral group of the square (rotations + reflections, `|D_4| = 8`) **exactly once each**, deterministically, with **zero color augmentation**.
- This directly matches the paper's Sec. 3.2 claim: SE-RRM needs no color/symbol augmentation because permutation-equivariance is architectural (Claim 6), so only the 8 geometric dihedral symmetries remain — vs. HRM/TRM which must augment color assignments stochastically (~1000x) to approximate the same invariance empirically.

**Verdict: CONFIRMED** — directly from the dataset-building source code, no training required. The "8 vs ~1000" ratio in Sec. 3.2 is an exact description of `range(8)` (identity color map) vs `num_aug=1000` (random color permutation + random dihedral) in the two builder scripts.
