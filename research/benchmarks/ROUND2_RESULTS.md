# Benchmark Round 2 — Results
Generated 2026-10-13T16:13:39+00:00 by `scripts/compile_round2_results.py`. Numbers are read from artifacts; nothing is hand-typed.
Protocol: `research/benchmarks/PROTOCOL.md` (pre-registered, committed before any run) + amendment A1.

## Item 2 — matbench_perovskites, official matbench API folds, 5-fold nested CV
Leaderboard reference: 0.0417 eV per unit cell (MEGNet v0.2.2, general purpose) — https://hackingmaterials.lbl.gov/automatminer/datasets.html (Matbench v0.1 leaderboard table) (retrieved 2026-10-13).
matbench_perovskites target is e_form in eV PER UNIT CELL (matbench convention). Our model is trained on the raw target column, so MAE is directly in that unit.

**Label: SUBSAMPLE n=2000 (amendment A1)** — not comparable to the leaderboard, which uses all 18,928 structures.

| fold | n test | status | epochs | best val MAE | test MAE | test RMSE |
|:--|--:|:--|--:|--:|--:|--:|
| 0 | 398 | exit 0 (early stop) | 146 | 0.1635 | 0.1783 | 0.2366 |
| 1 | — | running-or-finished | 127 | 0.1528 | — | — |
| 2 | — | not-started | — | — | — | — |
| 3 | — | not-started | — | — | — | — |
| 4 | — | not-started | — | — | — | — |

Completed folds: 1/5 — mean MAE 0.1783 ± 0.0000 (folds 0).

## Item 1 — MatUQ (arXiv:2511.11697)
Official repository located: https://github.com/researchdev7/MatUQ (public, no license file declared; cloned read-only to scratch/, not committed).
Datasets shipped: dielectric, elasticity, jdft2d, mp_gap, perovskites, supercon3d, each with SOAP-LOCO fold files.

Run: jdft2d SOAP-LOCO fold 0 (40 LOCO clusters), full 636-structure dataset — status running-or-finished, last epoch 10, best val MAE 76.420816 (target unit: meV/atom, matbench_jdft2d convention).

## Item 5 — CHGNet/MACE disagreement vs DFT error (Matbench Discovery WBM)

PROXY-static-labels-no-relaxation-drop — n = 256,925 structures.

| quantity | value |
|:--|--:|
| CHGNet MAE vs DFT | 0.0837 eV/atom |
| MACE-mp-0 MAE vs DFT | 0.0785 eV/atom |
| tau (90th pct CHGNet abs err) | 0.2143 eV/atom |
| AUROC, disagreement vs chgnet_error | 0.5915 |
| AUROC, single-model baseline vs chgnet_error | 0.4944 |
| AUROC, disagreement vs mace_error | 0.5766 |
| AUROC, single-model baseline vs mace_error | 0.5104 |

Recall at 10% flag rate: disagreement 0.2228 vs single-model 0.0331 (base rate 0.1000).
AUROC difference (disagreement − single model): 0.0972, bootstrap 95% CI [0.0923, 0.1026], B = 1000, seed 42.

Single-model baseline definition: |e_form_per_atom_chgnet - mean(e_form_per_atom_chgnet)| (the published CHGNet file carries no per-structure uncertainty column).

Provenance: wbm_summary = figshare 44225498 (article 22715158 v38); chgnet = figshare 51607268 (article 28187990), chgnet-0.3.0 wbm IS2RE; mace = figshare 51607280 (article 28187990), mace-mp-0 wbm IS2RE FIRE.

## Items 3, 4, 6 — not run in this window

| item | status | reason |
|:--|:--|:--|
| 3 same-budget CGCNN / ALIGNN / single-scale | not run | user-scoped the round to a 1-hour window; 9 baseline trainings need 4-5 h of GPU on this machine |
| 4 six-method UQ comparison | not run | needs 4 extra ensemble members + MC-dropout scoring, ~2 h GPU |
| 6 DFT vs JARVIS/MP halides | not run | 20-50 Quantum ESPRESSO jobs at ~10 min each on this CPU |

Measured throughput for the record: ~9.4 steps/s warm cache, ~0.3 steps/s cold cache at batch 32 (RTX 4050 Laptop 6 GB).
