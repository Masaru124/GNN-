# Benchmark Results — Materials Screening AI / Crystal GNN
Generated 2026-10-06T16:56:27.848248+00:00 from committed artifacts.
All numbers below are computed by `scripts/compile_benchmark_results.py` from
committed artifacts. Nothing is hand-typed.

## 1. Accuracy — 10-fold LOCO (nested leave-one-cluster-out, same splits as production/LOFO)
| fold | n | MAE (eV/atom) | RMSE (eV/atom) | coverage @ shipped q | 95% CI | nested q | nested cov |
|------|------------:|------------:|:--------------------:|:------:|--------:|:---------:|
| 0 | 7178 | 0.0741 | 0.0985 | 0.8605 | [0.8523, 0.8684] | 1.8165 | 0.9858 |
| 1 | 6898 | 0.0789 | 0.1060 | 0.6785 | [0.6673, 0.6894] | 1.7155 | 0.8897 |
| 2 | 2527 | 0.0855 | 0.1106 | 1.0000 | [0.9985, 1.0000] | 1.7619 | 1.0000 |
| 3 | 7678 | 0.0908 | 0.1229 | 0.6806 | [0.6701, 0.6910] | 1.7077 | 0.8827 |
| 4 | 6103 | 0.0907 | 0.1213 | 0.6670 | [0.6551, 0.6788] | 1.7222 | 0.8974 |
| 5 | 101 | 0.0958 | 0.1157 | 1.0000 | [0.9634, 1.0000] | 1.7253 | 1.0000 |
| 6 | 5332 | 0.0608 | 0.0825 | 0.7764 | [0.7651, 0.7874] | 1.7694 | 0.9571 |
| 7 | 6066 | 0.1296 | 0.1746 | 0.5547 | [0.5422, 0.5672] | 1.6178 | 0.7511 |
| 8 | 6604 | 0.0818 | 0.1080 | 0.6217 | [0.6100, 0.6334] | 1.6882 | 0.8546 |
| 9 | 511 | 0.1176 | 0.1740 | 1.0000 | [0.9925, 1.0000] | 1.7318 | 1.0000 |

### Aggregated accuracy across folds (cluster-bootstrap 95% CIs, seed 42, 2000 resamples)
- Mean MAE: 0.0906 eV/atom, 95% CI [0.0796, 0.1031]
- Median MAE: 0.0881 eV/atom
- Worst MAE: 0.1296 eV/atom at fold 7
- Mean RMSE: 0.1214 eV/atom, 95% CI [0.1051, 0.1407]
- Median RMSE: 0.1132 eV/atom
- Worst RMSE: 0.1746 eV/atom at fold 7
- Total pooled n: 48998

### Nested cross-conformal coverage at per-fold leave-one-fold-out q
- Pooled coverage: 0.8961
- Macro coverage: 0.9218
- Median half-width: 0.1717 eV
- q spread: min 1.6178, median 1.7237, max 1.8165
- Per-fold coverage stats: min 0.7511, Q1 0.8844, median 0.9272, Q3 0.9964, max 1.0000, worst fold 7 (0.7511)

## 2. Baselines
Same splits, same training budget. Retrained baselines available in this commit:

### Single-scale variant (A7 headline config ablation comparison)
A1–A7 are the paper ablation configs on the same soap_loco split, single seed (42).
A4 and A5 are deduplicated in the headline comparison: both were attempted; A5 has no
evaluation.json in this commit and is reported as not evaluated. Headline config (A7) is
a single seed; mean±std is therefore not available from this commit.

| ablation | MAE | RMSE | ECE | Spearman(sigma, |err|) | coverage |
|:---------|------:|:------:|:------:|:----------------------------:|:--------:|
| A1 | 0.0369 | 0.0540 | 0.0323 | 0.1986 | 0.9159 |
| A2 | 0.0364 | 0.0543 | 0.0534 | 0.1920 | 0.9567 |
| A3 | 0.0393 | 0.0563 | 0.0233 | 0.2093 | 0.9580 |
| A4 | 0.0423 | 0.0580 | 0.0544 | 0.1784 | 0.9508 |
| A6 | 0.0491 | 0.0683 | 0.0635 | 0.2382 | 0.9636 |
| A7 | 0.0641 | 0.0831 | 0.0921 | 0.1925 | 0.9383 |

CGCNN / ALIGNN: a same-budget retrained CGCNN or ALIGNN baseline on this commit's
soap_loco fold is not present in the committed artifacts and could not be retrained within
the benchmarking window. Report as ZERO-SHOT and NON-COMPARABLE where available:

- ALIGNN soap_loco zero-shot eval exists at crystal_gnn\results\alignn_soap_loco_zeroshot_eval.csv; treated as zero-shot, non-comparable (no same-budget retraining).

## 3. UQ table (all folds)
Metrics below use the committed LOCO per-fold scores. Per-fold NLL, ECE, and
Spearman(sigma, |err|) computed directly from the committed score NPZs are in
section 7.1 (technical effect); the headline block below remains the A7
fold-0 evaluation.json view (the only fold with a committed evaluation.json for
the headline config). Per-fold MC-dropout is not committed; nested LOFO q and
distance-q are computed from the committed score NPZs.

### Headline UQ (A7, fold 0 evaluation.json)
- Raw DER 95% coverage: 0.9383
- ECE: 0.0921
- Spearman(sigma, |err|): 0.1925
- Median interval half-width (eV): 0.3480

### Conformal quantile variants (all folds, from committed artifacts)
| variant | pooled cov | macro cov | median half-width (eV) | note |
|:--------|-----------:|:---------:|:----------------------:|:-----|
| shipped q = 1.0254 | 0.7124 | 0.7840 | 0.1025 | deployed production q |
| nested LOFO q (per-fold) | 0.8961 | 0.9218 | 0.1717 | PRIMARY, nested |
| pooled 10-fold q = 1.7242 | — | 0.9252 | 0.1724 | non-nested single q |
| distance-bin q (nested) | 0.8904 | 0.9166 | 0.1707 | optional shift-aware mode, shipped |
| shift-aware own-fold q = 1.8143 | 0.9123 | 0.9340 | 0.1814 | NON-NESTED ORACLE, not a result |

### Selective prediction curve (MAE vs fraction retained)
Reported per fold and pooled in section 7.2 (technical effect), computed from
the committed fold*_scores.npz arrays (sigma-ranked retention).

## 4. Shift table (per fold)
Flag fold 7: highest MAE, lowest shipped coverage, worst nested coverage.

| fold | n | MAE (eV/atom) | coverage @ shipped q | coverage @ nested LOFO q | coverage @ distance-q |
|------|----:|------------:|:--------------------:|:----------------------:|:--------------------:|
| 0 | 7178 | 0.0741 | 0.8605 | 0.9858 | 0.9685 | |
| 1 | 6898 | 0.0789 | 0.6785 | 0.8897 | 0.9024 | |
| 2 | 2527 | 0.0855 | 1.0000 | 1.0000 | 1.0000 | |
| 3 | 7678 | 0.0908 | 0.6806 | 0.8827 | 0.9120 | |
| 4 | 6103 | 0.0907 | 0.6670 | 0.8974 | 0.8873 | |
| 5 | 101 | 0.0958 | 1.0000 | 1.0000 | 1.0000 | |
| 6 | 5332 | 0.0608 | 0.7764 | 0.9571 | 0.9105 | |
| 7 | 6066 | 0.1296 | 0.5547 | 0.7511 | 0.8038 |  (flagged) |
| 8 | 6604 | 0.0818 | 0.6217 | 0.8546 | 0.7820 | |
| 9 | 511 | 0.1176 | 1.0000 | 1.0000 | 1.0000 | |

### Distance-q decision rule outcome
- Outcome: ship_optional_shift_aware_mode
- min coverage improved over global nested LOFO q: True
- Q1 coverage improved: True
- median half-width ratio: 0.9937 (within 3%: True)

## 5. Pipeline
- Ensemble-gate on 177 pairs: 98.3% high-confidence agreement, 1.7% moderate agreement, max disagreement 0.0262 eV/atom, median 0.0005 eV/atom.
- Per-tier latency/throughput: not committed as numeric artifacts in this round; the orchestrator uses a sigma-unit Tier-2 gate (default 50% promote target, sigma >= 0.09997 eV). At shipped q, 99.7% of pooled points exceed the legacy 0.10 eV width gate; see diagnostics.json routing_thresholds.
- S.U.N. rate: computed by `app.services.stability_analysis.DiscoveryRunReportService.compute_sun_rate` from e_above_hull (GNN-predicted, not DFT-relaxed), formula dedup, and novelty status. Caveats (must accompany any reported S.U.N.): energy is ML-predicted not DFT; generation is scaffold-substitution constrained, not unconstrained generative sampling. Therefore not an apples-to-apples comparison with MatterGen / CrystalGRW / LeMat-GenBench.

## 6. DER lambda sweep
[0.001, 0.005, 0.01, 0.05, 0.1]

| lambda | MAE | RMSE | coverage | status |
|:-------|------:|:------:|:--------:|:------|
| 0.001 | — | — | — | trained not evaluated |
| 0.005 | — | — | — | not run |
| 0.01 | — | — | — | not run |
| 0.05 | — | — | — | not run |
| 0.1 | — | — | — | not run |

Only lambda=0.001 has a trained run in this commit (history.csv present, no evaluation.json).
The sweep as specified was NOT fully run; do not claim results for the other lambdas.

## 7. Technical effect
This section contains only the numbers computed for it: (7.1) per-fold NLL /
ECE / Spearman(sigma, abs(err)), (7.2) the sigma-ranked selective-prediction
curve, (7.3) the retrospective screening simulation. All are computed from
committed artifacts by `scripts/compile_benchmark_results.py` (7.3 from
`scripts/screening_simulation.py` output); nothing is hand-typed.

### 7.1 Per-fold NLL / ECE / Spearman(sigma, abs(err))
All four metrics requested for this section are computable from the committed
fold*_scores.npz arrays (target, mu, sigma): NO array is missing. Definitions:
NLL = Gaussian negative log-likelihood mean per point (eV/atom); ECE = 15-bin
normalized-uncertainty ECE (`crystal_gnn/evaluation/metrics.py`); Spearman =
rank correlation of (sigma, abs(y - mu)).

| fold | n | NLL | ECE | Spearman(sigma, abs(err)) |
|:-----|--:|----:|----:|:-------------------------:|
| 0 | 7178 | -0.8701 | 0.1624 | 0.2127 |
| 1 | 6898 | -0.9008 | 0.1264 | 0.3381 |
| 2 | 2527 | 1.1892 | 0.6542 | -0.1755 |
| 3 | 7678 | -0.7019 | 0.1460 | 0.2183 |
| 4 | 6103 | -0.7791 | 0.1929 | 0.2546 |
| 5 | 101 | 1.2269 | 0.5547 | 0.1183 |
| 6 | 5332 | -1.1755 | 0.0728 | 0.3223 |
| 7 | 6066 | -0.2648 | 0.2007 | 0.3956 |
| 8 | 6604 | -0.8661 | 0.1115 | 0.3004 |
| 9 | 511 | 1.2217 | 0.7699 | -0.0069 |
| pooled | 48998 | -0.6621 | 0.0578 | 0.2571 |

### 7.2 Selective-prediction curve (MAE vs fraction retained, sigma-ranked)
Retained = ceil(fraction * n) points with the smallest sigma in the pool.
fraction = 1.00 reproduces the full-pool MAE in section 1.

| pool | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |
|:-----|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|
| 0 | 0.0533 | 0.0553 | 0.0571 | 0.0586 | 0.0603 | 0.0615 | 0.0636 | 0.0663 | 0.0692 | 0.0741 |
| 1 | 0.0446 | 0.0510 | 0.0532 | 0.0553 | 0.0577 | 0.0601 | 0.0632 | 0.0692 | 0.0734 | 0.0789 |
| 2 | 0.1009 | 0.0969 | 0.0963 | 0.0976 | 0.1002 | 0.0992 | 0.0950 | 0.0913 | 0.0883 | 0.0855 |
| 3 | 0.0716 | 0.0701 | 0.0702 | 0.0706 | 0.0732 | 0.0753 | 0.0784 | 0.0816 | 0.0850 | 0.0908 |
| 4 | 0.0608 | 0.0651 | 0.0672 | 0.0689 | 0.0719 | 0.0735 | 0.0752 | 0.0791 | 0.0825 | 0.0907 |
| 5 | 0.0913 | 0.0816 | 0.0780 | 0.0775 | 0.0870 | 0.0928 | 0.0978 | 0.0958 | 0.0978 | 0.0958 |
| 6 | 0.0372 | 0.0378 | 0.0406 | 0.0418 | 0.0440 | 0.0463 | 0.0492 | 0.0523 | 0.0553 | 0.0608 |
| 7 | 0.0523 | 0.0654 | 0.0742 | 0.0819 | 0.0887 | 0.0963 | 0.1044 | 0.1117 | 0.1194 | 0.1296 |
| 8 | 0.0517 | 0.0553 | 0.0563 | 0.0585 | 0.0612 | 0.0652 | 0.0688 | 0.0713 | 0.0755 | 0.0818 |
| 9 | 0.1242 | 0.1203 | 0.1221 | 0.1168 | 0.1157 | 0.1204 | 0.1222 | 0.1231 | 0.1211 | 0.1176 |
| pooled | 0.0523 | 0.0548 | 0.0591 | 0.0630 | 0.0664 | 0.0698 | 0.0737 | 0.0783 | 0.0845 | 0.0870 |

### 7.3 Retrospective formation-energy screening simulation

> RETROSPECTIVE FORMATION-ENERGY SCREENING SIMULATION - not a DFT result, not a band-gap result. Replay of committed LOCO held-out labels; no retraining.

Windows (fixed a priori): W1 = |Ef| in [1.2, 1.6] eV/atom; W2 = |Ef| in [2.0, 2.4] eV/atom; W3 = Ef <= -2.0 eV/atom.
Strategies: `random` = uniform random order (point estimate = mean over R
random orders); `point` = pure point-prediction proximity ranking over all
points (no gate); gates = promoted points first, then non-promoted, BOTH
ordered by point-prediction proximity: `sigma-gate` = Tier-2 sigma gate at
the 50% default (sigma >= 0.09997 eV); `int-*` = interval-overlap
gate (yhat +/- q*sigma intersects the window) with shipped q = 1.0254 (`int-shipped`),
nested LOFO q fitted on the other 9 folds (`int-nested`), and nested
distance-conditional bin q (`int-dist`). Counts = expensive evaluations
needed to reach the recall target. CIs = 95% percentile bootstrap, B = 1000,
seed 42 family; per-fold = resample points within fold, pooled = cluster
bootstrap resampling the 10 folds with replacement.

True hits per window in the held-out labels:

| window | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | fold 6 | fold 7 | fold 8 | fold 9 | pooled |
|:-------|----:|----:|----:|----:|----:|----:|----:|----:|----:|----:|-------:|
| W1: \|Ef\| in [1.2, 1.6] eV/atom | 358 | 495 | 398 | 652 | 378 | 10 | 432 | 1137 | 427 | 91 | 4378 |
| W2: \|Ef\| in [2.0, 2.4] eV/atom | 1719 | 326 | 465 | 307 | 554 | 0 | 1512 | 221 | 963 | 59 | 6126 |
| W3: Ef <= -2.0 eV/atom | 5207 | 936 | 1078 | 518 | 2136 | 6 | 3588 | 319 | 4063 | 110 | 17961 |

#### W1: |Ef| in [1.2, 1.6] eV/atom

Expensive-evaluation count to 90% recall of true hits (est [95% CI]):

| pool | random | point | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------:|--------------:|--------------:|--------------:|--------------:|--------------:|
| fold 0 | 6463 [6219, 6656] | 505 [434, 548] | 505 [434, 548] | 505 [434, 548] | 505 [434, 548] | 505 [434, 548] |
| fold 1 | 6201 [5997, 6376] | 726 [661, 786] | 2111 [2037, 2186] | 713 [660, 796] | 726 [661, 786] | 726 [661, 784] |
| fold 2 | 2273 [2199, 2337] | 479 [442, 532] | 479 [442, 532] | 479 [442, 532] | 479 [442, 532] | 479 [442, 532] |
| fold 3 | 6906 [6719, 7063] | 1037 [951, 1120] | 4320 [4232, 4402] | 1036 [951, 1109] | 1037 [951, 1120] | 1037 [951, 1120] |
| fold 4 | 5491 [5307, 5648] | 571 [517, 631] | 2808 [2736, 2879] | 580 [517, 637] | 571 [517, 631] | 571 [517, 631] |
| fold 5 | 82 [62, 101] | 15 [9, 23] | 15 [9, 23] | 15 [9, 23] | 15 [9, 23] | 15 [9, 23] |
| fold 6 | 4795 [4638, 4934] | 520 [479, 570] | 1020 [968, 1075] | 520 [479, 570] | 520 [479, 570] | 520 [479, 570] |
| fold 7 | 5459 [5361, 5550] | 1919 [1813, 2021] | 3948 [3881, 4014] | 1901 [1803, 2016] | 1919 [1813, 2019] | 1919 [1813, 2021] |
| fold 8 | 5943 [5741, 6106] | 563 [508, 626] | 1902 [1829, 1980] | 561 [508, 634] | 563 [508, 625] | 563 [508, 624] |
| fold 9 | 456 [423, 483] | 103 [83, 176] | 103 [83, 176] | 103 [83, 176] | 103 [83, 176] | 103 [83, 176] |
| pooled | 44078 [27584, 57072] | 6424 [3592, 9869] | 24989 [11968, 34889] | 6414 [3592, 9832] | 6424 [3592, 9869] | 6422 [3592, 9869] |

Gate minus pure point-proximity at 90% recall (negative = gate beats proximity):

| pool | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------------------:|--------------------------:|--------------------------:|--------------------------:|
| fold 0 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 1 | +1385 [+1305, +1466] loses | -13 [-25, +34] inconclusive | +0 [+0, +0] inconclusive | +0 [-4, +0] inconclusive |
| fold 2 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 3 | +3283 [+3181, +3388] loses | -1 [-22, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 4 | +2237 [+2152, +2314] loses | +9 [-14, +23] inconclusive | +0 [+0, +0] inconclusive | +0 [-1, +0] inconclusive |
| fold 5 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 6 | +500 [+449, +547] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 7 | +2029 [+1916, +2141] loses | -18 [-52, +18] inconclusive | +0 [-5, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 8 | +1339 [+1264, +1416] loses | -2 [-13, +24] inconclusive | +0 [-2, +0] inconclusive | +0 [-6, +3] inconclusive |
| fold 9 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| pooled | +18565 [+8161, +27104] loses | -10 [-52, +7] inconclusive | +0 [-2, +0] inconclusive | -2 [-9, +7] inconclusive |

Expensive-evaluation count to 95% recall of true hits (est [95% CI]):

| pool | random | point | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------:|--------------:|--------------:|--------------:|--------------:|--------------:|
| fold 0 | 6821 [6639, 6953] | 580 [515, 661] | 580 [515, 661] | 580 [515, 661] | 580 [515, 661] | 580 [515, 661] |
| fold 1 | 6552 [6399, 6667] | 906 [811, 1039] | 2194 [2107, 2275] | 920 [808, 1027] | 887 [811, 963] | 895 [802, 971] |
| fold 2 | 2399 [2342, 2445] | 561 [511, 608] | 561 [511, 608] | 561 [511, 608] | 561 [511, 608] | 561 [511, 608] |
| fold 3 | 7294 [7152, 7403] | 1282 [1146, 1430] | 4361 [4272, 4443] | 1296 [1148, 1440] | 1270 [1145, 1378] | 1277 [1144, 1398] |
| fold 4 | 5797 [5651, 5908] | 704 [616, 900] | 2831 [2758, 2905] | 695 [613, 869] | 708 [616, 841] | 694 [613, 806] |
| fold 5 | 92 [67, 101] | 17 [9, 25] | 17 [9, 25] | 17 [9, 25] | 17 [9, 25] | 17 [9, 25] |
| fold 6 | 5066 [4940, 5157] | 588 [538, 634] | 1055 [1001, 1112] | 588 [538, 634] | 588 [538, 634] | 588 [538, 634] |
| fold 7 | 5764 [5694, 5824] | 2251 [2126, 2387] | 4014 [3945, 4083] | 2252 [2128, 2388] | 2202 [2104, 2295] | 2224 [2116, 2332] |
| fold 8 | 6268 [6133, 6393] | 673 [612, 745] | 1952 [1880, 2038] | 690 [630, 758] | 668 [610, 735] | 678 [609, 762] |
| fold 9 | 484 [457, 501] | 184 [102, 225] | 184 [102, 225] | 184 [102, 225] | 184 [102, 225] | 184 [102, 225] |
| pooled | 46533 [29044, 60273] | 7786 [4387, 12005] | 25333 [14710, 35561] | 9949 [4591, 14235] | 7764 [4385, 11853] | 7750 [4397, 11880] |

Gate minus pure point-proximity at 95% recall (negative = gate beats proximity):

| pool | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------------------:|--------------------------:|--------------------------:|--------------------------:|
| fold 0 | +0 [+0, +0] inconclusive | +0 [-1, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 1 | +1288 [+1151, +1388] loses | +14 [-49, +28] inconclusive | -19 [-96, +22] inconclusive | -11 [-82, +15] inconclusive |
| fold 2 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 3 | +3079 [+2915, +3231] loses | +14 [-25, +30] inconclusive | -12 [-70, +0] inconclusive | -5 [-36, +0] inconclusive |
| fold 4 | +2127 [+1924, +2226] loses | -9 [-134, +25] inconclusive | +4 [-84, +103] inconclusive | -10 [-115, +42] inconclusive |
| fold 5 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 6 | +467 [+420, +517] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 7 | +1763 [+1632, +1892] loses | +1 [+0, +5] inconclusive | -49 [-118, -10] beats | -27 [-70, -7] beats |
| fold 8 | +1279 [+1198, +1358] loses | +17 [-10, +37] inconclusive | -5 [-20, +0] inconclusive | +5 [-25, +50] inconclusive |
| fold 9 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| pooled | +17547 [+9414, +26614] loses | +2163 [-15, +5196] inconclusive | -22 [-249, +28] inconclusive | -36 [-223, +57] inconclusive |

Hard-block operating point (W1): promoted points are evaluated;
non-promoted points are accepted without evaluation iff yhat is inside
the window. Precision = true hits / declared positives (evaluated
promoted hits + accepted points). evals@90/95 = evaluations inside the
promoted set to hit the recall target, or the unreachable note.

| pool | gate | evaluations | recall | precision | evals@90 | evals@95 |
|:-----|:-----|------------:|-------:|----------:|---------:|---------:|
| fold 0 | sigma-gate | 5893 [5829, 5953] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 505 [434, 548] | 580 [515, 661] |
| fold 0 | int-shipped | 788 [737, 838] | 0.994 [0.986, 1.000] | 1.000 [1.000, 1.000] | 505 [434, 548] | 580 [515, 661] |
| fold 0 | int-nested | 1085 [1025, 1140] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 505 [434, 548] | 580 [515, 661] |
| fold 0 | int-dist | 1012 [955, 1066] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 505 [434, 548] | 580 [515, 661] |
| fold 1 | sigma-gate | 1834 [1767, 1906] | 0.794 [0.758, 0.828] | 0.936 [0.911, 0.959] | target unreachable (max recall 79.4%) | target unreachable (max recall 79.4%) |
| fold 1 | int-shipped | 755 [705, 807] | 0.909 [0.886, 0.935] | 1.000 [1.000, 1.000] | 713 [657, 765] | target unreachable (max recall 90.9%) |
| fold 1 | int-nested | 1053 [995, 1110] | 0.980 [0.966, 0.991] | 1.000 [1.000, 1.000] | 726 [661, 786] | 887 [811, 963] |
| fold 1 | int-dist | 1086 [1026, 1145] | 0.988 [0.977, 0.996] | 1.000 [1.000, 1.000] | 726 [661, 784] | 895 [802, 971] |
| fold 2 | sigma-gate | 2527 [2527, 2527] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 479 [442, 532] | 561 [511, 608] |
| fold 2 | int-shipped | 2451 [2434, 2467] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 479 [442, 532] | 561 [511, 608] |
| fold 2 | int-nested | 2527 [2527, 2527] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 479 [442, 532] | 561 [511, 608] |
| fold 2 | int-dist | 2524 [2521, 2527] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 479 [442, 532] | 561 [511, 608] |
| fold 3 | sigma-gate | 4266 [4177, 4347] | 0.969 [0.956, 0.981] | 0.965 [0.950, 0.977] | 934 [850, 1043] | 1222 [1102, 1627] |
| fold 3 | int-shipped | 1137 [1078, 1196] | 0.929 [0.910, 0.949] | 1.000 [1.000, 1.000] | 1036 [951, 1108] | target unreachable (max recall 92.9%) |
| fold 3 | int-nested | 1474 [1404, 1539] | 0.980 [0.969, 0.991] | 1.000 [1.000, 1.000] | 1037 [951, 1120] | 1270 [1145, 1378] |
| fold 3 | int-dist | 1602 [1531, 1670] | 0.983 [0.973, 0.993] | 1.000 [1.000, 1.000] | 1037 [951, 1120] | 1277 [1144, 1398] |
| fold 4 | sigma-gate | 2760 [2686, 2834] | 0.944 [0.920, 0.966] | 0.981 [0.964, 0.994] | 564 [483, 782] | target unreachable (max recall 94.4%) |
| fold 4 | int-shipped | 638 [596, 685] | 0.931 [0.905, 0.956] | 1.000 [1.000, 1.000] | 580 [517, 637] | target unreachable (max recall 93.1%) |
| fold 4 | int-nested | 843 [792, 895] | 0.974 [0.956, 0.989] | 1.000 [1.000, 1.000] | 571 [517, 631] | 708 [616, 841] |
| fold 4 | int-dist | 798 [745, 850] | 0.971 [0.953, 0.986] | 1.000 [1.000, 1.000] | 571 [517, 631] | 694 [612, 792] |
| fold 5 | sigma-gate | 101 [101, 101] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 15 [9, 23] | 17 [9, 25] |
| fold 5 | int-shipped | 101 [101, 101] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 15 [9, 23] | 17 [9, 25] |
| fold 5 | int-nested | 101 [101, 101] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 15 [9, 23] | 17 [9, 25] |
| fold 5 | int-dist | 101 [101, 101] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 15 [9, 23] | 17 [9, 25] |
| fold 6 | sigma-gate | 989 [937, 1043] | 0.933 [0.909, 0.955] | 0.971 [0.953, 0.986] | 478 [435, 526] | target unreachable (max recall 93.3%) |
| fold 6 | int-shipped | 670 [625, 718] | 0.981 [0.967, 0.993] | 1.000 [1.000, 1.000] | 520 [479, 570] | 588 [538, 634] |
| fold 6 | int-nested | 828 [775, 879] | 0.998 [0.993, 1.000] | 1.000 [1.000, 1.000] | 520 [479, 570] | 588 [538, 634] |
| fold 6 | int-dist | 771 [723, 820] | 0.995 [0.988, 1.000] | 1.000 [1.000, 1.000] | 520 [479, 570] | 588 [538, 634] |
| fold 7 | sigma-gate | 3873 [3800, 3938] | 0.971 [0.961, 0.981] | 0.966 [0.954, 0.976] | 1739 [1640, 1845] | 2154 [2002, 2510] |
| fold 7 | int-shipped | 1912 [1842, 1987] | 0.903 [0.885, 0.920] | 1.000 [1.000, 1.000] | 1901 [1795, 1956] | target unreachable (max recall 90.3%) |
| fold 7 | int-nested | 2273 [2198, 2354] | 0.963 [0.952, 0.973] | 1.000 [1.000, 1.000] | 1919 [1813, 2019] | 2202 [2104, 2291] |
| fold 7 | int-dist | 2398 [2325, 2478] | 0.973 [0.962, 0.981] | 1.000 [1.000, 1.000] | 1919 [1813, 2021] | 2224 [2116, 2332] |
| fold 8 | sigma-gate | 1745 [1677, 1821] | 0.892 [0.863, 0.919] | 0.934 [0.909, 0.956] | target unreachable (max recall 89.2%) | target unreachable (max recall 89.2%) |
| fold 8 | int-shipped | 643 [598, 691] | 0.927 [0.901, 0.950] | 1.000 [1.000, 1.000] | 561 [508, 619] | target unreachable (max recall 92.7%) |
| fold 8 | int-nested | 795 [745, 845] | 0.981 [0.966, 0.993] | 1.000 [1.000, 1.000] | 563 [508, 625] | 668 [610, 735] |
| fold 8 | int-dist | 737 [688, 784] | 0.963 [0.943, 0.979] | 1.000 [1.000, 1.000] | 563 [508, 624] | 678 [608, 736] |
| fold 9 | sigma-gate | 511 [511, 511] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 103 [83, 176] | 184 [102, 225] |
| fold 9 | int-shipped | 493 [485, 501] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 103 [83, 176] | 184 [102, 225] |
| fold 9 | int-nested | 511 [511, 511] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 103 [83, 176] | 184 [102, 225] |
| fold 9 | int-dist | 511 [511, 511] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 103 [83, 176] | 184 [102, 225] |
| pooled | sigma-gate | 24499 [13973, 34884] | 0.943 [0.891, 0.975] | 0.968 [0.954, 0.984] | 6192 [3537, 9566] | target unreachable (max recall 94.3%) |
| pooled | int-shipped | 9588 [5764, 14312] | 0.939 [0.918, 0.970] | 1.000 [1.000, 1.000] | 6414 [3592, 9832] | target unreachable (max recall 93.9%) |
| pooled | int-nested | 11490 [7179, 16116] | 0.981 [0.972, 0.992] | 1.000 [1.000, 1.000] | 6424 [3592, 9869] | 7764 [4385, 11853] |
| pooled | int-dist | 11540 [6987, 16360] | 0.982 [0.975, 0.992] | 1.000 [1.000, 1.000] | 6422 [3592, 9869] | 7750 [4397, 11880] |

#### W2: |Ef| in [2.0, 2.4] eV/atom

Expensive-evaluation count to 90% recall of true hits (est [95% CI]):

| pool | random | point | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------:|--------------:|--------------:|--------------:|--------------:|--------------:|
| fold 0 | 6464 [6367, 6544] | 1907 [1831, 1981] | 5900 [2582, 5951] | 1907 [1831, 1981] | 1907 [1831, 1981] | 1907 [1831, 1981] |
| fold 1 | 6188 [5958, 6397] | 440 [400, 485] | 1918 [1849, 1994] | 440 [400, 485] | 440 [400, 485] | 440 [400, 485] |
| fold 2 | 2275 [2212, 2329] | 614 [567, 657] | 614 [567, 657] | 614 [567, 657] | 614 [567, 657] | 614 [567, 657] |
| fold 3 | 6897 [6631, 7144] | 474 [432, 548] | 506 [440, 608] | 474 [432, 546] | 474 [432, 548] | 474 [432, 548] |
| fold 4 | 5489 [5331, 5631] | 825 [756, 898] | 2887 [2815, 2960] | 814 [755, 886] | 825 [756, 896] | 822 [756, 892] |
| fold 5 | n/a | n/a | n/a | n/a | n/a | n/a |
| fold 6 | 4802 [4728, 4862] | 1669 [1587, 1748] | 2551 [2478, 2636] | 1669 [1587, 1748] | 1669 [1587, 1748] | 1669 [1587, 1748] |
| fold 7 | 5445 [5193, 5662] | 534 [431, 614] | 524 [431, 613] | 534 [425, 614] | 476 [426, 615] | 490 [427, 532] |
| fold 8 | 5944 [5827, 6055] | 1241 [1181, 1328] | 2621 [2543, 2701] | 1241 [1181, 1328] | 1241 [1181, 1328] | 1241 [1181, 1328] |
| fold 9 | 460 [413, 487] | 89 [71, 105] | 89 [71, 105] | 89 [71, 105] | 89 [71, 105] | 89 [71, 105] |
| pooled | 44108 [27536, 57165] | 7740 [4197, 11667] | 26842 [11102, 36150] | 7740 [4151, 11667] | 7740 [4197, 11667] | 7740 [4175, 11667] |

Gate minus pure point-proximity at 90% recall (negative = gate beats proximity):

| pool | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------------------:|--------------------------:|--------------------------:|--------------------------:|
| fold 0 | +3993 [+675, +4065] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 1 | +1478 [+1409, +1552] loses | +0 [-4, +6] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 2 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 3 | +32 [-5, +96] inconclusive | +0 [-2, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 4 | +2062 [+1975, +2154] loses | -11 [-26, +10] inconclusive | +0 [-2, +0] inconclusive | -3 [-8, +0] inconclusive |
| fold 5 | n/a | n/a | n/a | n/a |
| fold 6 | +882 [+828, +953] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 7 | -10 [-24, +34] inconclusive | +0 [-4, +1] inconclusive | -58 [-89, +4] inconclusive | -44 [-102, +0] inconclusive |
| fold 8 | +1380 [+1292, +1441] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 9 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| pooled | +19102 [+6739, +26591] loses | +0 [-52, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [-16, +0] inconclusive |

Expensive-evaluation count to 95% recall of true hits (est [95% CI]):

| pool | random | point | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------:|--------------:|--------------:|--------------:|--------------:|--------------:|
| fold 0 | 6818 [6754, 6884] | 2187 [2074, 2297] | 5992 [5932, 6050] | 2187 [2074, 2296] | 2187 [2074, 2297] | 2187 [2074, 2297] |
| fold 1 | 6532 [6354, 6683] | 540 [459, 587] | 1947 [1877, 2024] | 509 [456, 587] | 537 [459, 600] | 536 [459, 603] |
| fold 2 | 2400 [2356, 2440] | 681 [627, 736] | 681 [627, 736] | 681 [627, 736] | 681 [627, 736] | 681 [627, 736] |
| fold 3 | 7271 [7081, 7447] | 610 [523, 715] | 685 [569, 992] | 615 [522, 715] | 610 [523, 711] | 610 [523, 726] |
| fold 4 | 5795 [5676, 5889] | 1021 [902, 1097] | 2942 [2869, 3011] | 1002 [906, 1091] | 1003 [900, 1074] | 985 [892, 1051] |
| fold 5 | n/a | n/a | n/a | n/a | n/a | n/a |
| fold 6 | 5069 [5012, 5110] | 1947 [1866, 2040] | 2839 [2745, 2916] | 1947 [1866, 2040] | 1947 [1866, 2040] | 1947 [1866, 2040] |
| fold 7 | 5736 [5550, 5896] | 683 [561, 925] | 659 [554, 874] | 683 [561, 925] | 684 [495, 925] | 647 [478, 925] |
| fold 8 | 6273 [6182, 6357] | 1501 [1390, 1590] | 2782 [2702, 2875] | 1475 [1385, 1554] | 1501 [1390, 1590] | 1494 [1388, 1577] |
| fold 9 | 486 [447, 504] | 92 [76, 109] | 92 [76, 109] | 92 [76, 109] | 92 [76, 109] | 92 [76, 109] |
| pooled | 46534 [28934, 60260] | 9268 [5113, 13795] | 27482 [17488, 37168] | 9062 [5258, 13609] | 9262 [5049, 13795] | 9203 [4975, 13744] |

Gate minus pure point-proximity at 95% recall (negative = gate beats proximity):

| pool | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------------------:|--------------------------:|--------------------------:|--------------------------:|
| fold 0 | +3805 [+3685, +3916] loses | +0 [-3, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 1 | +1407 [+1342, +1506] loses | -31 [-51, +8] inconclusive | -3 [-12, +35] inconclusive | -4 [-13, +40] inconclusive |
| fold 2 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 3 | +75 [-5, +358] inconclusive | +5 [-23, +8] inconclusive | +0 [-7, +0] inconclusive | +0 [-6, +0] inconclusive |
| fold 4 | +1921 [+1829, +2041] loses | -19 [-43, +19] inconclusive | -18 [-33, -1] beats | -36 [-60, -6] beats |
| fold 5 | n/a | n/a | n/a | n/a |
| fold 6 | +892 [+815, +945] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 7 | -24 [-67, +131] inconclusive | +0 [+0, +0] inconclusive | +1 [-76, +3] inconclusive | -36 [-177, +1] inconclusive |
| fold 8 | +1281 [+1195, +1379] loses | -26 [-52, +0] inconclusive | +0 [+0, +0] inconclusive | -7 [-23, +0] inconclusive |
| fold 9 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| pooled | +18214 [+10696, +25566] loses | -206 [-422, +1405] inconclusive | -6 [-157, +0] inconclusive | -65 [-289, +0] inconclusive |

Hard-block operating point (W2): promoted points are evaluated;
non-promoted points are accepted without evaluation iff yhat is inside
the window. Precision = true hits / declared positives (evaluated
promoted hits + accepted points). evals@90/95 = evaluations inside the
promoted set to hit the recall target, or the unreachable note.

| pool | gate | evaluations | recall | precision | evals@90 | evals@95 |
|:-----|:-----|------------:|-------:|----------:|---------:|---------:|
| fold 0 | sigma-gate | 5893 [5829, 5953] | 0.962 [0.952, 0.970] | 0.993 [0.989, 0.996] | 1831 [1742, 1920] | 2551 [2243, 2873] |
| fold 0 | int-shipped | 2643 [2558, 2725] | 0.979 [0.972, 0.986] | 1.000 [1.000, 1.000] | 1907 [1831, 1981] | 2187 [2074, 2296] |
| fold 0 | int-nested | 3367 [3286, 3448] | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 1907 [1831, 1981] | 2187 [2074, 2297] |
| fold 0 | int-dist | 3136 [3056, 3220] | 0.996 [0.993, 0.999] | 1.000 [1.000, 1.000] | 1907 [1831, 1981] | 2187 [2074, 2297] |
| fold 1 | sigma-gate | 1834 [1767, 1906] | 0.929 [0.901, 0.956] | 0.944 [0.919, 0.969] | 374 [309, 488] | target unreachable (max recall 92.9%) |
| fold 1 | int-shipped | 493 [453, 532] | 0.945 [0.919, 0.968] | 1.000 [1.000, 1.000] | 440 [400, 484] | target unreachable (max recall 94.5%) |
| fold 1 | int-nested | 597 [555, 640] | 0.969 [0.948, 0.987] | 1.000 [1.000, 1.000] | 440 [400, 485] | 537 [459, 587] |
| fold 1 | int-dist | 595 [551, 637] | 0.969 [0.949, 0.987] | 1.000 [1.000, 1.000] | 440 [400, 485] | 536 [459, 595] |
| fold 2 | sigma-gate | 2527 [2527, 2527] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 614 [567, 657] | 681 [627, 736] |
| fold 2 | int-shipped | 2253 [2222, 2282] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 614 [567, 657] | 681 [627, 736] |
| fold 2 | int-nested | 2527 [2527, 2527] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 614 [567, 657] | 681 [627, 736] |
| fold 2 | int-dist | 2527 [2527, 2527] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 614 [567, 657] | 681 [627, 736] |
| fold 3 | sigma-gate | 4266 [4177, 4347] | 1.000 [1.000, 1.000] | 0.987 [0.974, 0.997] | 463 [422, 535] | 598 [513, 702] |
| fold 3 | int-shipped | 588 [540, 634] | 0.945 [0.918, 0.969] | 1.000 [1.000, 1.000] | 474 [432, 544] | target unreachable (max recall 94.5%) |
| fold 3 | int-nested | 756 [702, 809] | 0.977 [0.959, 0.993] | 1.000 [1.000, 1.000] | 474 [432, 548] | 610 [523, 711] |
| fold 3 | int-dist | 796 [739, 850] | 0.974 [0.955, 0.990] | 1.000 [1.000, 1.000] | 474 [432, 548] | 610 [523, 718] |
| fold 4 | sigma-gate | 2760 [2686, 2834] | 0.951 [0.934, 0.968] | 0.926 [0.905, 0.948] | 681 [580, 775] | 1196 [810, 1220] |
| fold 4 | int-shipped | 884 [833, 941] | 0.924 [0.902, 0.945] | 1.000 [1.000, 1.000] | 814 [755, 882] | target unreachable (max recall 92.4%) |
| fold 4 | int-nested | 1113 [1061, 1172] | 0.984 [0.973, 0.993] | 1.000 [1.000, 1.000] | 825 [756, 896] | 1003 [900, 1074] |
| fold 4 | int-dist | 1070 [1017, 1128] | 0.980 [0.968, 0.991] | 1.000 [1.000, 1.000] | 822 [756, 892] | 985 [892, 1051] |
| fold 5 | sigma-gate | 101 | n/a | n/a | no hits in pool | no hits in pool |
| fold 5 | int-shipped | 32 | n/a | n/a | no hits in pool | no hits in pool |
| fold 5 | int-nested | 101 | n/a | n/a | no hits in pool | no hits in pool |
| fold 5 | int-dist | 101 | n/a | n/a | no hits in pool | no hits in pool |
| fold 6 | sigma-gate | 989 [937, 1043] | 0.877 [0.860, 0.894] | 0.871 [0.853, 0.886] | target unreachable (max recall 87.7%) | target unreachable (max recall 87.7%) |
| fold 6 | int-shipped | 2249 [2178, 2323] | 0.980 [0.973, 0.987] | 1.000 [1.000, 1.000] | 1669 [1587, 1748] | 1947 [1866, 2040] |
| fold 6 | int-nested | 2685 [2617, 2761] | 0.998 [0.996, 1.000] | 1.000 [1.000, 1.000] | 1669 [1587, 1748] | 1947 [1866, 2040] |
| fold 6 | int-dist | 2507 [2435, 2585] | 0.989 [0.984, 0.994] | 1.000 [1.000, 1.000] | 1669 [1587, 1748] | 1947 [1866, 2040] |
| fold 7 | sigma-gate | 3873 [3800, 3938] | 0.995 [0.986, 1.000] | 0.995 [0.985, 1.000] | 524 [431, 613] | 659 [554, 874] |
| fold 7 | int-shipped | 397 [356, 433] | 0.837 [0.782, 0.886] | 1.000 [1.000, 1.000] | target unreachable (max recall 83.7%) | target unreachable (max recall 83.7%) |
| fold 7 | int-nested | 486 [441, 524] | 0.914 [0.876, 0.951] | 1.000 [1.000, 1.000] | 476 [424, 512] | target unreachable (max recall 91.4%) |
| fold 7 | int-dist | 516 [473, 557] | 0.946 [0.914, 0.974] | 1.000 [1.000, 1.000] | 490 [427, 530] | target unreachable (max recall 94.6%) |
| fold 8 | sigma-gate | 1745 [1677, 1821] | 0.876 [0.853, 0.897] | 0.826 [0.803, 0.848] | target unreachable (max recall 87.6%) | target unreachable (max recall 87.6%) |
| fold 8 | int-shipped | 1545 [1475, 1610] | 0.968 [0.956, 0.978] | 1.000 [1.000, 1.000] | 1241 [1181, 1328] | 1475 [1385, 1554] |
| fold 8 | int-nested | 1840 [1773, 1914] | 0.988 [0.980, 0.994] | 1.000 [1.000, 1.000] | 1241 [1181, 1328] | 1501 [1390, 1590] |
| fold 8 | int-dist | 1711 [1645, 1783] | 0.980 [0.971, 0.988] | 1.000 [1.000, 1.000] | 1241 [1181, 1328] | 1494 [1388, 1577] |
| fold 9 | sigma-gate | 511 [511, 511] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 89 [71, 105] | 92 [76, 109] |
| fold 9 | int-shipped | 305 [283, 327] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 89 [71, 105] | 92 [76, 109] |
| fold 9 | int-nested | 511 [511, 511] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 89 [71, 105] | 92 [76, 109] |
| fold 9 | int-dist | 511 [511, 511] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 89 [71, 105] | 92 [76, 109] |
| pooled | sigma-gate | 24499 [13973, 34884] | 0.931 [0.897, 0.973] | 0.927 [0.873, 0.984] | 5412 [3095, 8361] | target unreachable (max recall 93.1%) |
| pooled | int-shipped | 11389 [5950, 17475] | 0.966 [0.936, 0.978] | 1.000 [1.000, 1.000] | 7740 [4151, 11667] | 9062 [5296, 13708] |
| pooled | int-nested | 13983 [7648, 21102] | 0.990 [0.974, 0.996] | 1.000 [1.000, 1.000] | 7740 [4197, 11667] | 9262 [5049, 13795] |
| pooled | int-dist | 13470 [7516, 20136] | 0.986 [0.976, 0.992] | 1.000 [1.000, 1.000] | 7740 [4175, 11667] | 9203 [4975, 13744] |

#### W3: Ef <= -2.0 eV/atom

Expensive-evaluation count to 90% recall of true hits (est [95% CI]):

| pool | random | point | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------:|--------------:|--------------:|--------------:|--------------:|--------------:|
| fold 0 | 6462 [6429, 6491] | 4701 [4635, 4765] | 6328 [6294, 6361] | 4701 [4635, 4765] | 4701 [4635, 4765] | 4701 [4635, 4765] |
| fold 1 | 6210 [6073, 6329] | 857 [809, 908] | 1949 [1878, 2019] | 857 [809, 908] | 857 [809, 908] | 857 [809, 908] |
| fold 2 | 2273 [2238, 2306] | 992 [949, 1035] | 992 [949, 1035] | 992 [949, 1035] | 992 [949, 1035] | 992 [949, 1035] |
| fold 3 | 6905 [6709, 7097] | 521 [480, 563] | 530 [487, 574] | 521 [480, 563] | 521 [480, 563] | 521 [480, 563] |
| fold 4 | 5494 [5431, 5550] | 1943 [1882, 2011] | 3198 [3127, 3272] | 1943 [1882, 2011] | 1943 [1882, 2011] | 1943 [1882, 2011] |
| fold 5 | 87 [41, 101] | 6 [2, 10] | 6 [2, 10] | 6 [2, 10] | 6 [2, 10] | 6 [2, 10] |
| fold 6 | 4798 [4768, 4829] | 3234 [3176, 3292] | 4004 [3951, 4053] | 3234 [3176, 3292] | 3234 [3176, 3292] | 3234 [3176, 3292] |
| fold 7 | 5460 [5262, 5625] | 448 [397, 534] | 454 [400, 543] | 450 [384, 534] | 447 [397, 502] | 447 [397, 502] |
| fold 8 | 5944 [5903, 5985] | 3661 [3592, 3727] | 4448 [4384, 4514] | 3661 [3592, 3727] | 3661 [3592, 3727] | 3661 [3592, 3727] |
| fold 9 | 455 [429, 481] | 105 [90, 124] | 105 [90, 124] | 105 [90, 124] | 105 [90, 124] | 105 [90, 124] |
| pooled | 44096 [27601, 57212] | 16288 [7325, 26100] | 31013 [19338, 41242] | 16288 [7325, 26100] | 16288 [7325, 26100] | 16288 [7325, 26100] |

Gate minus pure point-proximity at 90% recall (negative = gate beats proximity):

| pool | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------------------:|--------------------------:|--------------------------:|--------------------------:|
| fold 0 | +1627 [+1552, +1694] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 1 | +1092 [+1035, +1153] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 2 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 3 | +9 [-4, +23] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 4 | +1255 [+1193, +1316] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 5 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 6 | +770 [+722, +822] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 7 | +6 [-8, +46] inconclusive | +2 [-31, +5] inconclusive | -1 [-51, +10] inconclusive | -1 [-40, +0] inconclusive |
| fold 8 | +787 [+737, +838] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 9 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| pooled | +14725 [+7827, +21902] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |

Expensive-evaluation count to 95% recall of true hits (est [95% CI]):

| pool | random | point | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------:|--------------:|--------------:|--------------:|--------------:|--------------:|
| fold 0 | 6820 [6797, 6842] | 4987 [4916, 5055] | 6588 [6554, 6622] | 4987 [4916, 5055] | 4987 [4916, 5055] | 4987 [4916, 5055] |
| fold 1 | 6555 [6460, 6640] | 924 [870, 976] | 1996 [1924, 2068] | 924 [870, 976] | 924 [870, 976] | 924 [870, 976] |
| fold 2 | 2401 [2376, 2424] | 1072 [1025, 1118] | 1072 [1025, 1118] | 1072 [1025, 1118] | 1072 [1025, 1118] | 1072 [1025, 1118] |
| fold 3 | 7291 [7137, 7420] | 578 [530, 640] | 650 [559, 706] | 578 [530, 640] | 578 [530, 640] | 578 [530, 640] |
| fold 4 | 5798 [5753, 5838] | 2078 [2012, 2149] | 3305 [3231, 3383] | 2078 [2012, 2149] | 2078 [2012, 2149] | 2078 [2012, 2149] |
| fold 5 | 87 [41, 101] | 6 [2, 11] | 6 [2, 11] | 6 [2, 11] | 6 [2, 11] | 6 [2, 11] |
| fold 6 | 5065 [5042, 5087] | 3431 [3368, 3492] | 4194 [4139, 4246] | 3431 [3368, 3492] | 3431 [3368, 3492] | 3431 [3368, 3492] |
| fold 7 | 5762 [5594, 5882] | 618 [515, 749] | 626 [518, 801] | 618 [515, 749] | 619 [465, 749] | 520 [469, 749] |
| fold 8 | 6273 [6247, 6300] | 3882 [3812, 3957] | 4654 [4588, 4723] | 3882 [3812, 3957] | 3882 [3812, 3957] | 3882 [3812, 3957] |
| fold 9 | 483 [462, 500] | 115 [98, 138] | 115 [98, 138] | 115 [98, 138] | 115 [98, 138] | 115 [98, 138] |
| pooled | 46542 [29039, 60250] | 17414 [8005, 27748] | 31918 [20153, 42522] | 17414 [8005, 27748] | 17414 [8005, 27748] | 17414 [8005, 27748] |

Gate minus pure point-proximity at 95% recall (negative = gate beats proximity):

| pool | sigma-gate | int-shipped | int-nested | int-dist |
|:-----|--------------------------:|--------------------------:|--------------------------:|--------------------------:|
| fold 0 | +1601 [+1528, +1667] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 1 | +1072 [+1012, +1133] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 2 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 3 | +72 [+6, +96] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 4 | +1227 [+1164, +1288] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 5 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 6 | +763 [+714, +816] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 7 | +8 [-38, +90] inconclusive | +0 [+0, +0] inconclusive | +1 [-86, +4] inconclusive | -98 [-171, +0] inconclusive |
| fold 8 | +772 [+720, +818] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| fold 9 | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |
| pooled | +14504 [+7707, +21627] loses | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive | +0 [+0, +0] inconclusive |

Hard-block operating point (W3): promoted points are evaluated;
non-promoted points are accepted without evaluation iff yhat is inside
the window. Precision = true hits / declared positives (evaluated
promoted hits + accepted points). evals@90/95 = evaluations inside the
promoted set to hit the recall target, or the unreachable note.

| pool | gate | evaluations | recall | precision | evals@90 | evals@95 |
|:-----|:-----|------------:|-------:|----------:|---------:|---------:|
| fold 0 | sigma-gate | 5893 [5829, 5953] | 1.000 [1.000, 1.000] | 0.999 [0.999, 1.000] | 3743 [3665, 3823] | 4027 [3947, 4108] |
| fold 0 | int-shipped | 5701 [5639, 5769] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4701 [4635, 4765] | 4987 [4916, 5055] |
| fold 0 | int-nested | 5938 [5879, 5998] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4701 [4635, 4765] | 4987 [4916, 5055] |
| fold 0 | int-dist | 5881 [5821, 5941] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 4701 [4635, 4765] | 4987 [4916, 5055] |
| fold 1 | sigma-gate | 1834 [1767, 1906] | 0.991 [0.985, 0.997] | 0.989 [0.982, 0.996] | 650 [606, 698] | 715 [665, 765] |
| fold 1 | int-shipped | 1025 [971, 1084] | 0.990 [0.984, 0.996] | 1.000 [1.000, 1.000] | 857 [809, 908] | 924 [870, 976] |
| fold 1 | int-nested | 1088 [1031, 1145] | 0.996 [0.991, 0.999] | 1.000 [1.000, 1.000] | 857 [809, 908] | 924 [870, 976] |
| fold 1 | int-dist | 1088 [1032, 1146] | 0.996 [0.991, 0.999] | 1.000 [1.000, 1.000] | 857 [809, 908] | 924 [870, 976] |
| fold 2 | sigma-gate | 2527 [2527, 2527] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 992 [949, 1035] | 1072 [1025, 1118] |
| fold 2 | int-shipped | 2254 [2223, 2284] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 992 [949, 1035] | 1072 [1025, 1118] |
| fold 2 | int-nested | 2527 [2527, 2527] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 992 [949, 1035] | 1072 [1025, 1118] |
| fold 2 | int-dist | 2526 [2523, 2527] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 992 [949, 1035] | 1072 [1025, 1118] |
| fold 3 | sigma-gate | 4266 [4177, 4347] | 1.000 [1.000, 1.000] | 0.990 [0.982, 0.998] | 504 [464, 546] | 560 [515, 622] |
| fold 3 | int-shipped | 772 [719, 822] | 0.996 [0.990, 1.000] | 1.000 [1.000, 1.000] | 521 [480, 563] | 578 [530, 640] |
| fold 3 | int-nested | 913 [857, 968] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 521 [480, 563] | 578 [530, 640] |
| fold 3 | int-dist | 950 [894, 1005] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 521 [480, 563] | 578 [530, 640] |
| fold 4 | sigma-gate | 2760 [2686, 2834] | 0.995 [0.992, 0.998] | 0.993 [0.990, 0.997] | 1292 [1236, 1352] | 1428 [1366, 1492] |
| fold 4 | int-shipped | 2288 [2216, 2367] | 0.991 [0.987, 0.995] | 1.000 [1.000, 1.000] | 1943 [1882, 2011] | 2078 [2012, 2149] |
| fold 4 | int-nested | 2416 [2344, 2491] | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 1943 [1882, 2011] | 2078 [2012, 2149] |
| fold 4 | int-dist | 2396 [2324, 2470] | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 1943 [1882, 2011] | 2078 [2012, 2149] |
| fold 5 | sigma-gate | 101 [101, 101] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 6 [2, 10] | 6 [2, 11] |
| fold 5 | int-shipped | 32 [23, 41] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 6 [2, 10] | 6 [2, 11] |
| fold 5 | int-nested | 101 [101, 101] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 6 [2, 10] | 6 [2, 11] |
| fold 5 | int-dist | 101 [101, 101] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 6 [2, 10] | 6 [2, 11] |
| fold 6 | sigma-gate | 989 [937, 1043] | 0.975 [0.970, 0.980] | 0.990 [0.987, 0.993] | 0 [0, 0] | 126 [95, 160] |
| fold 6 | int-shipped | 3765 [3703, 3829] | 0.995 [0.993, 0.997] | 1.000 [1.000, 1.000] | 3234 [3176, 3292] | 3431 [3368, 3492] |
| fold 6 | int-nested | 3935 [3872, 4000] | 0.999 [0.999, 1.000] | 1.000 [1.000, 1.000] | 3234 [3176, 3292] | 3431 [3368, 3492] |
| fold 6 | int-dist | 3861 [3796, 3927] | 0.998 [0.996, 0.999] | 1.000 [1.000, 1.000] | 3234 [3176, 3292] | 3431 [3368, 3492] |
| fold 7 | sigma-gate | 3873 [3800, 3938] | 0.997 [0.990, 1.000] | 1.000 [1.000, 1.000] | 449 [396, 534] | 603 [513, 739] |
| fold 7 | int-shipped | 414 [374, 452] | 0.887 [0.850, 0.923] | 1.000 [1.000, 1.000] | target unreachable (max recall 88.7%) | target unreachable (max recall 88.7%) |
| fold 7 | int-nested | 498 [453, 536] | 0.940 [0.913, 0.966] | 1.000 [1.000, 1.000] | 447 [397, 501] | target unreachable (max recall 94.0%) |
| fold 7 | int-dist | 527 [484, 567] | 0.962 [0.940, 0.982] | 1.000 [1.000, 1.000] | 447 [397, 502] | 520 [467, 559] |
| fold 8 | sigma-gate | 1745 [1677, 1821] | 0.985 [0.981, 0.988] | 0.995 [0.992, 0.997] | 609 [555, 667] | 812 [757, 872] |
| fold 8 | int-shipped | 4189 [4118, 4263] | 0.997 [0.995, 0.998] | 1.000 [1.000, 1.000] | 3661 [3592, 3727] | 3882 [3812, 3957] |
| fold 8 | int-nested | 4279 [4206, 4354] | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | 3661 [3592, 3727] | 3882 [3812, 3957] |
| fold 8 | int-dist | 4242 [4168, 4317] | 0.998 [0.996, 0.999] | 1.000 [1.000, 1.000] | 3661 [3592, 3727] | 3882 [3812, 3957] |
| fold 9 | sigma-gate | 511 [511, 511] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 105 [90, 124] | 115 [98, 138] |
| fold 9 | int-shipped | 305 [283, 327] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 105 [90, 124] | 115 [98, 138] |
| fold 9 | int-nested | 511 [511, 511] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 105 [90, 124] | 115 [98, 138] |
| fold 9 | int-dist | 510 [508, 511] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 105 [90, 124] | 115 [98, 138] |
| pooled | sigma-gate | 24499 [13973, 34884] | 0.991 [0.982, 0.999] | 0.995 [0.992, 0.998] | 8072 [2826, 14960] | 9167 [3603, 16476] |
| pooled | int-shipped | 20745 [10093, 32480] | 0.995 [0.985, 0.998] | 1.000 [1.000, 1.000] | 16288 [7325, 26100] | 17414 [8005, 27748] |
| pooled | int-nested | 22206 [11161, 34253] | 0.998 [0.994, 1.000] | 1.000 [1.000, 1.000] | 16288 [7325, 26100] | 17414 [8005, 27748] |
| pooled | int-dist | 22082 [11152, 33887] | 0.998 [0.995, 0.999] | 1.000 [1.000, 1.000] | 16288 [7325, 26100] | 17414 [8005, 27748] |

## 8. Claims supported / not supported

### Supported by this commit's artifacts

- 10-fold LOCO nested leave-one-cluster-out, 89.6% pooled / 92.2% macro coverage at per-fold nested q; worst fold 7 (75.1%).
- At shipped q = 1.0254: 71.2% pooled / 78.4% macro coverage; fold 7 = 55.5%.
- Distance-bin nested q improves min and Q1 over global nested LOFO q while keeping median half-width within 3%; shipped as optional shift-aware mode.
- External Pb-halide set (n=235, 92.8% at shipped q) coverage is driven by 2.51x sigma inflation, not calibration transfer; LOCO's own Pb-halide subset (n=122) covers 60.7%.
- Ensemble gate: 177 pairs, 98.3% high-confidence agreement.
- Per-fold NLL / ECE / Spearman(sigma, abs(err)) and the sigma-ranked selective-
  prediction curve, computed from the committed fold*_scores.npz: section 7.1-7.2.
- Retrospective formation-energy screening simulation (LOCO held-out labels,
  not a DFT result): section 7.3.
- A7 headline config: fold 0 raw DER 95% coverage 0.9383, ECE 0.0921, Spearman 0.1925; per-fold nested LOFO q 1.6178–1.8165.

### Not supported / not done (with reason)

- Same-budget retrained CGCNN/ALIGNN baseline: not present and not retrained in the benchmarking window; zero-shot ALIGNN eval is non-comparable.
- A7 headline mean±std over 3 seeds: only seed 42 is committed; not available.
- A5 ablation evaluation: A5 history.csv exists but no evaluation.json; not evaluated.
- Per-fold MC-dropout UQ table: not committed; not reported.
- Full DER lambda sweep: only lambda=0.001 trained; sweep not completed; no results claimed for other lambdas.
- Per-tier latency/throughput numeric artifacts: not committed in this round.
- Full benchmark retrains of baselines within budget: not completed.

## 9. Reproducibility line

- Test count: full suite and QE subset to be run below (`pytest` + `tsc`).
- Commit: 61136e461f095395f15c5ffd62a970bcb5caa7ec
- Tag: v1.2.0
- Seeds: ablation headline config seed 42 (single seed); LOCO folds share an identical wall-clock budget; distance-q SOAP sketch seed 42.
- Splits hash: production soap_loco split used for LOCO folds; split artifacts under materials-screening-ai/research/loco_cross_conformal/manifest.jsonl and NPZs.

## 10. Verification

Run from repository root:

```bash
python -m pytest materials-screening-ai/backend/tests -q
# plus frontend typecheck:
npm --prefix materials-screening-ai/frontend run typecheck
```
