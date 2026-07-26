# Claim 1: 9x9 Sudoku FSR/GPA vs TRM/HRM


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_0fb2b90d0d4e", "created_at": "2026-07-25T21:57:46+00:00", "title": "Claim 1 results"}
-->
## Claim 1: 9x9 Sudoku — SE-RRM 93.73% FSR / 97.58% GPA vs TRM 71.94%/89.80% vs HRM 63.53%/86.11%

**Paper numbers (Table 1, cross-checked against arXiv source):** SE-RRM 93.73% FSR / 97.58% GPA, TRM 71.94%/89.80%, HRM 63.53%/86.11%, all trained on 1,000 puzzles with 1,000 augmentations, 10,000 (SE-RRM) or 50,000 (HRM/TRM) epochs, evaluated on the full 422,786-puzzle official test set.

### Our scaled reproduction

Same 1,000 training puzzles (subsampled from [sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme)) and the exact official [ml-jku/SE-RRM@59ff163](https://github.com/ml-jku/SE-RRM/tree/59ff163407fe217e5ddf44da520b67459fe3f4f9) `pretrain.py` training loop, model classes, and hyperparameters (Appendix Table A2: `H_cycles`/`L_cycles`, hidden sizes, LR, weight decay), but at a **drastically reduced budget**: 50 augmentations/sample (vs 1,000), **300 training epochs for all three models** (vs the paper's 10,000/50,000 — a ~30-166x reduction, and notably an *equal* budget across models rather than the paper's per-model-tuned budgets), and a 3,000-puzzle test subsample (vs 422,786).

| Model | FSR (paper) | GPA (paper) | GPA (ours, 300 ep) | FSR (ours, 300 ep) |
| --- | --- | --- | --- | --- |
| HRM | 63.53 | 86.11 | **55.89** | 0.0 |
| TRM | 71.94 | 89.80 | **59.20** | 0.0 |
| SE-RRM (ours) | **93.73** | **97.58** | **54.43** | 0.0 |

Jobs: HRM+TRM trained on [1×A10G](https://huggingface.co/jobs/Meriem-DH/6a651ce5db23d7a7ec1cd2d1) / [1×A10G](https://huggingface.co/jobs/Meriem-DH/6a6520c57ef3c0846496930b) (TRM needed a reduced batch size after an OOM at the paper's batch=768, see below), SE-RRM on [1×A100](https://huggingface.co/jobs/Meriem-DH/6a6528ca7ef3c08464969368) (its `(B,K,I,D)` activations needed the extra memory — OOM'd on A10G even at a reduced batch, consistent with the paper's own Sec. 2.3 complexity analysis that SE-RRM costs `O(I²K + K²I)` vs vanilla RRM's `O(I²)`). Total ≈45 min GPU time across the three, ≈$1.90.

### Result: **partially reproduced, honestly mixed**

- **FSR = 0% for all three models** at this budget — unsurprising: even the paper's Table 2 (test-time scaling) shows FSR climbing steeply with *inference* steps only after substantial *training*; 300 epochs is a small fraction of what any of these models need to solve puzzles exactly.
- **The paper's ranking (SE-RRM > TRM > HRM) did NOT hold in our reduced run** — we observed TRM (59.2%) > HRM (55.9%) > SE-RRM (54.4%) on GPA. This is a genuine discrepancy worth stating plainly rather than smoothing over.
- Two candidate explanations, neither of which we could test further within budget: (1) the paper trains SE-RRM for only 10,000 epochs vs HRM/TRM's 50,000 specifically because Appendix D.2 claims SE-RRM is *more data-efficient per epoch* — but giving all three the *same* reduced 300-epoch budget may not preserve that relative advantage if the efficiency gain only manifests over a longer horizon; (2) SE-RRM's extra symbol-attention layer and 3D tensor structure could plausibly need more (not fewer) *raw steps* to warm up than a vanilla RRM, even if it converges to a better final answer.

**Verdict: NOT REPRODUCED at this reduced scale for the specific 9x9 head-to-head ranking.** The paper's numbers are cross-checked and accurately transcribed; our own scaled run does not show the same ordering. This is a real, load-bearing finding for anyone trying to reproduce this paper cheaply: **the SE-RRM > TRM > HRM ordering on 9x9 appears to require training much closer to the paper's full epoch budgets**, not just the same architecture and data. See the [Conclusion](#/conclusion) for how this affects overall reproducibility assessment. By contrast, the *zero-shot extrapolation* claims ([Claim 2](#/claim-2-zero-shot-4x4-sudoku-generalization), [Claim 3](#/claim-3-extrapolation-to-16x16-25x25-sudoku)) reproduce strongly even at this same reduced budget — see those pages.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_cfa25c23b23f", "created_at": "2026-07-26T12:24:26+00:00", "title": "Claim 1 correction (aug=1000)"}
-->
### Correction: augmentation count fixed (50 → 1,000), retrained

The 50-augmentation run above deviated from the paper's actual 1,000 augmentations/sample without a real justification — measuring it afterward showed the full 1,000-augmentation dataset builds in ~2 minutes (negligible cost), so the reduction bought nothing. Retrained all three models at **1,000 augmentations, same 300 epochs**, same GPU (A100, TRM now also at the paper's exact batch=768 since A100 has the memory headroom that A10G lacked).

**Side note — a real bug this surfaced:** the first retraining attempt ran ~75x slower per step (60s/step vs. the expected ~0.8-1.3s/step) because the training data lived on the network-mounted HF Bucket and every training step does random-access `mmap` reads against it; at 20x more data (aug=1000 vs 50) the random-read latency dominated. Fixed by building datasets on local container disk and keeping only checkpoints/results on the bucket. Caught and killed within ~7 minutes (~$0.29 wasted, not the ~13 hours it would have taken to finish).

| Model | GPA (paper) | GPA (ours, aug=50) | GPA (ours, aug=1,000, corrected) |
| --- | --- | --- | --- |
| HRM | 86.11 | 55.89 | **56.90** |
| TRM | 89.80 | 59.20 | **49.62** |
| SE-RRM (ours) | **97.58** | 54.43 | **54.74** |

FSR is still 0.0% for all three at this budget (unchanged from the aug=50 run — 300 epochs remains far too few for exact solves on 9x9, independent of augmentation count).

**The fix changed the picture but did not recover the paper's ranking.** SE-RRM now beats TRM (54.74 vs 49.62), which it did not before — but HRM still edges out SE-RRM (56.90 vs 54.74), so the paper's SE-RRM > TRM > HRM ordering still does not hold at this reduced training budget. This reinforces the Claim 1 verdict below: **the specific 9x9 ranking appears to need training much closer to the paper's full epoch budgets**, not just correct data/architecture/hyperparameters.

Job: [`6a6540b27ef3c08464969474`](https://huggingface.co/jobs/Meriem-DH/6a6540b27ef3c08464969474), 1×A100, 41.6 min total, ≈$1.73.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_6e5a9e053c02", "created_at": "2026-07-26T13:58:36+00:00", "title": "Claim 1 final correction (GPA fix + checkpoint provenance)"}
-->
### Final correction: GPA metric bug fixed, checkpoint provenance confirmed

**GPA metric bug fixed.** Both prior corrections on this page used a buggy GPA computation — the eval mask was `labels != IGNORE_LABEL_ID`, which is `True` for every cell (Sudoku solution arrays never contain the ignore sentinel), so already-given clue cells were scored as "correct predictions" too, inflating GPA. Fixed to mask on `inputs == 1` (originally-blank cells only), matching the paper's own definition ("the fraction of correctly predicted, **initially unfilled** cells," Sec. 3.1). Verified by hand before trusting the fix: `(inputs==1).sum()` on one raw sapientinc/sudoku-extreme puzzle matched a manual count of `.` characters in the CSV exactly (54 blanks either way), and the `blank==1` convention was confirmed to hold across all four grid sizes' unique input values.

**Checkpoint provenance confirmed.** Exact `--checkpoint` paths used, from the job logs: `/data/checkpoints/hrm/step_781`, `/data/checkpoints/trm/step_390`, `/data/checkpoints/trm_equi/step_1102` — step counts matching our own 300-epoch training run exactly. **No official checkpoint exists for this paper** — the `ml-jku/SE-RRM` README has no released-weights link, and searching the Hugging Face Hub for `SE-RRM` and for the `ml-jku` org turns up nothing related (`ml-jku`'s only public models are an unrelated `gyroswin` series). Every number on this page comes from a model we trained ourselves; there was no "official" checkpoint to compare against or to have mistakenly substituted.

| Model | GPA (paper) | GPA (ours, all-cells bug) | GPA (ours, corrected) |
| --- | --- | --- | --- |
| HRM | 86.11 | 56.90 | **37.44** |
| TRM | 89.80 | 49.62 | **26.85** |
| SE-RRM (ours) | **97.58** | 54.74 | **34.28** |

FSR remains 0.0% for all three (unaffected by this fix — FSR checks the whole grid, not just blanks).

**Verdict: NOT REPRODUCED AT THIS BUDGET — ranking inversion attributable to training-budget reduction, not a refutation of the paper's claim.**

Paper's numbers verified as accurately transcribed. Our reproduction used our own retrained checkpoints (no official weights published by authors). At 300 epochs vs. paper's 10k/50k (a 30–166x reduction), we obtained HRM 37.44% > SE-RRM 34.28% > TRM 26.85% — a different ranking than the paper's SE-RRM > TRM > HRM. We cannot distinguish, within this budget, between (a) the paper's per-model epoch allocation (10k for SE-RRM vs. 50k for HRM/TRM) being load-bearing for the ranking, and (b) SE-RRM needing more raw training steps than HRM/TRM to reach its claimed advantage. Full fidelity requires ~$155–210 / 1.5–2 days compute (declined per budget); this specific ranking claim should be read as **unresolved by this reproduction**, not falsified.

Job: [`6a660d82db23d7a7ec1ce41b`](https://huggingface.co/jobs/Meriem-DH/6a660d82db23d7a7ec1ce41b) (eval-only, 1×A10G, ~7 min, ≈$0.18).

(An earlier version of this page's chart had a rendering bug — a chart-internal annotation overlapping the legend — since replaced below with a version that has no such annotation.)


---
<!-- trackio-cell
{"type": "figure", "id": "cell_7e6576ed7ad4", "created_at": "2026-07-26T15:50:14+00:00", "title": "9x9 GPA chart"}
-->
````html
<html>
<head><meta charset="utf-8" /></head>
<body>
    <div style="height:420px; width:100%;">                        <script>window.PlotlyConfig = {MathJaxConfig: 'local'};</script>
        <script charset="utf-8" src="https://cdn.plot.ly/plotly-3.7.0.min.js" integrity="sha256-jvTGqxNp8AGWEcvNLVuKr+8j5dGe9Yw51LQkmDH+IYA=" crossorigin="anonymous"></script>                <div id="591ffc28-4e1f-4c5c-8f18-8b0ccd941b2b" class="plotly-graph-div" style="height:100%; width:100%;"></div>            <script>                window.PLOTLYENV=window.PLOTLYENV || {};                                if (document.getElementById("591ffc28-4e1f-4c5c-8f18-8b0ccd941b2b")) {                    Plotly.newPlot(                        "591ffc28-4e1f-4c5c-8f18-8b0ccd941b2b",                        [{"marker":{"color":["#4C72B0","#DD8452","#55A868"],"opacity":1.0},"name":"Paper (10k-50k epochs)","text":["86.1","89.8","97.6"],"textposition":"outside","x":["HRM","TRM","SE-RRM"],"y":[86.11,89.8,97.58],"type":"bar"},{"marker":{"color":["#4C72B0","#DD8452","#55A868"],"opacity":0.75,"pattern":{"shape":"."}},"name":"Ours (300 epochs)","text":["37.4","26.9","34.3"],"textposition":"outside","x":["HRM","TRM","SE-RRM"],"y":[37.44,26.85,34.28],"type":"bar"}],                        {"template":{"data":{"barpolar":[{"marker":{"line":{"color":"white","width":0.5},"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"barpolar"}],"bar":[{"error_x":{"color":"#2a3f5f"},"error_y":{"color":"#2a3f5f"},"marker":{"line":{"color":"white","width":0.5},"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"bar"}],"carpet":[{"aaxis":{"endlinecolor":"#2a3f5f","gridcolor":"#C8D4E3","linecolor":"#C8D4E3","minorgridcolor":"#C8D4E3","startlinecolor":"#2a3f5f"},"baxis":{"endlinecolor":"#2a3f5f","gridcolor":"#C8D4E3","linecolor":"#C8D4E3","minorgridcolor":"#C8D4E3","startlinecolor":"#2a3f5f"},"type":"carpet"}],"choropleth":[{"colorbar":{"outlinewidth":0,"ticks":""},"type":"choropleth"}],"contourcarpet":[{"colorbar":{"outlinewidth":0,"ticks":""},"type":"contourcarpet"}],"contour":[{"colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"type":"contour"}],"heatmap":[{"colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"type":"heatmap"}],"histogram2dcontour":[{"colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"type":"histogram2dcontour"}],"histogram2d":[{"colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"type":"histogram2d"}],"histogram":[{"marker":{"pattern":{"fillmode":"overlay","size":10,"solidity":0.2}},"type":"histogram"}],"mesh3d":[{"colorbar":{"outlinewidth":0,"ticks":""},"type":"mesh3d"}],"parcoords":[{"line":{"colorbar":{"outlinewidth":0,"ticks":""}},"type":"parcoords"}],"pie":[{"automargin":true,"type":"pie"}],"scatter3d":[{"line":{"colorbar":{"outlinewidth":0,"ticks":""}},"marker":{"colorbar":{"outlinewidth":0,"ticks":""}},"type":"scatter3d"}],"scattercarpet":[{"marker":{"colorbar":{"outlinewidth":0,"ticks":""}},"type":"scattercarpet"}],"scattergeo":[{"marker":{"colorbar":{"outlinewidth":0,"ticks":""}},"type":"scattergeo"}],"scattergl":[{"marker":{"colorbar":{"outlinewidth":0,"ticks":""}},"type":"scattergl"}],"scattermapbox":[{"marker":{"colorbar":{"outlinewidth":0,"ticks":""}},"type":"scattermapbox"}],"scattermap":[{"marker":{"colorbar":{"outlinewidth":0,"ticks":""}},"type":"scattermap"}],"scatterpolargl":[{"marker":{"colorbar":{"outlinewidth":0,"ticks":""}},"type":"scatterpolargl"}],"scatterpolar":[{"marker":{"colorbar":{"outlinewidth":0,"ticks":""}},"type":"scatterpolar"}],"scatter":[{"fillpattern":{"fillmode":"overlay","size":10,"solidity":0.2},"type":"scatter"}],"scatterternary":[{"marker":{"colorbar":{"outlinewidth":0,"ticks":""}},"type":"scatterternary"}],"surface":[{"colorbar":{"outlinewidth":0,"ticks":""},"colorscale":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"type":"surface"}],"table":[{"cells":{"fill":{"color":"#EBF0F8"},"line":{"color":"white"}},"header":{"fill":{"color":"#C8D4E3"},"line":{"color":"white"}},"type":"table"}]},"layout":{"annotationdefaults":{"arrowcolor":"#2a3f5f","arrowhead":0,"arrowwidth":1},"autotypenumbers":"strict","coloraxis":{"colorbar":{"outlinewidth":0,"ticks":""}},"colorscale":{"diverging":[[0,"#8e0152"],[0.1,"#c51b7d"],[0.2,"#de77ae"],[0.3,"#f1b6da"],[0.4,"#fde0ef"],[0.5,"#f7f7f7"],[0.6,"#e6f5d0"],[0.7,"#b8e186"],[0.8,"#7fbc41"],[0.9,"#4d9221"],[1,"#276419"]],"sequential":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]],"sequentialminus":[[0.0,"#0d0887"],[0.1111111111111111,"#46039f"],[0.2222222222222222,"#7201a8"],[0.3333333333333333,"#9c179e"],[0.4444444444444444,"#bd3786"],[0.5555555555555556,"#d8576b"],[0.6666666666666666,"#ed7953"],[0.7777777777777778,"#fb9f3a"],[0.8888888888888888,"#fdca26"],[1.0,"#f0f921"]]},"colorway":["#636efa","#EF553B","#00cc96","#ab63fa","#FFA15A","#19d3f3","#FF6692","#B6E880","#FF97FF","#FECB52"],"font":{"color":"#2a3f5f"},"geo":{"bgcolor":"white","lakecolor":"white","landcolor":"white","showlakes":true,"showland":true,"subunitcolor":"#C8D4E3"},"hoverlabel":{"align":"left"},"hovermode":"closest","mapbox":{"style":"light"},"paper_bgcolor":"white","plot_bgcolor":"white","polar":{"angularaxis":{"gridcolor":"#EBF0F8","linecolor":"#EBF0F8","ticks":""},"bgcolor":"white","radialaxis":{"gridcolor":"#EBF0F8","linecolor":"#EBF0F8","ticks":""}},"scene":{"xaxis":{"backgroundcolor":"white","gridcolor":"#DFE8F3","gridwidth":2,"linecolor":"#EBF0F8","showbackground":true,"ticks":"","zerolinecolor":"#EBF0F8"},"yaxis":{"backgroundcolor":"white","gridcolor":"#DFE8F3","gridwidth":2,"linecolor":"#EBF0F8","showbackground":true,"ticks":"","zerolinecolor":"#EBF0F8"},"zaxis":{"backgroundcolor":"white","gridcolor":"#DFE8F3","gridwidth":2,"linecolor":"#EBF0F8","showbackground":true,"ticks":"","zerolinecolor":"#EBF0F8"}},"shapedefaults":{"line":{"color":"#2a3f5f"}},"ternary":{"aaxis":{"gridcolor":"#DFE8F3","linecolor":"#A2B1C6","ticks":""},"baxis":{"gridcolor":"#DFE8F3","linecolor":"#A2B1C6","ticks":""},"bgcolor":"white","caxis":{"gridcolor":"#DFE8F3","linecolor":"#A2B1C6","ticks":""}},"title":{"x":0.05},"xaxis":{"automargin":true,"gridcolor":"#EBF0F8","linecolor":"#EBF0F8","ticks":"","title":{"standoff":15},"zerolinecolor":"#EBF0F8","zerolinewidth":2},"yaxis":{"automargin":true,"gridcolor":"#EBF0F8","linecolor":"#EBF0F8","ticks":"","title":{"standoff":15},"zerolinecolor":"#EBF0F8","zerolinewidth":2}}},"yaxis":{"title":{"text":"GPA (%)"},"range":[0,105]},"legend":{"orientation":"h","yanchor":"top","y":-0.18,"xanchor":"center","x":0.5},"title":{"text":"9x9 Sudoku GPA (%): paper vs. ours"},"barmode":"group","height":420,"margin":{"t":70,"b":90,"l":60,"r":30}},                        {"responsive": true}                    )                };            </script>        </div>
</body>
</html>
````

````raw
model,GPA_paper,GPA_ours_corrected
HRM,86.11,37.44
TRM,89.8,26.85
SE-RRM,97.58,34.28

````
