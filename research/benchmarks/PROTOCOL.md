# Benchmark Round 2 — Pre-registered Protocol

Status: **pre-registered BEFORE any round-2 run.** This file is committed first and is
not edited after results exist, except to append a dated amendment that records any
deviation forced by an environment failure (deviations are labelled, never silent).

Repository: materials-screening-ai / crystal_gnn (local checkout, branch `main`).
Model under test: A7 headline config (`crystal_gnn/configs/ablation_A7.yaml` →
`default.yaml`), evidential DER training, `formation_energy_per_atom` target.

## 0. Global rules

- No pushing, no tagging. Local commits only.
- Every table in the report is produced by a script that writes both a `.md`/`.csv`
  artifact and the numbers it printed. No hand-typed numbers anywhere.
- Seeds are fixed below and never chosen after seeing a result.
- Negative results are reported as measured. Items that cannot run are listed with the
  concrete blocking reason (missing code, missing data, missing runtime, compute cap).
- Comparison against published numbers always carries the source URL and retrieval date.
- Anything that is a proxy rather than the real quantity is labelled a proxy in the
  artifact itself.

### Seed schedule

| purpose | seeds |
|:--------|:------|
| baseline training (CGCNN, ALIGNN, single-scale variant) | 42, 43, 44 |
| deep-ensemble members | 42, 43, 44, 45, 46 |
| bootstrap CIs / random-order baselines | 42 family (B = 1000) |
| conformal / split-conformal shuffle | 42 |

Seed 42 alone is the seed already used by every round-1 artifact, so seed-42 rows are
directly comparable to the committed round-1 numbers.

### Compute budget (per run caps)

| run type | wall-clock cap |
|:---------|:---------------|
| single baseline training run | 6 h |
| MatUQ dataset run | 6 h |
| matbench_perovskites fold | 6 h |
| Tier-2 / UQ re-scoring (no retraining) | 1 h |
| DFT (QE) structure, total tier-6 set | 12 h total, 20 min per structure |

A run hitting its cap is reported as `cap-exceeded` with the epoch/step reached, not
silently extended.

---

## Item 1 — MatUQ protocol run

- **Task.** Locate the official MatUQ code and datasets for arXiv:2511.11697. If the
  official code/datasets are obtainable, run our model on one or two feasible MatUQ
  datasets with their SOAP-LOCO splits, scored with their metrics, reported next to
  their published baselines. If they are not obtainable, state so and stop this item.
- **Splits.** MatUQ's own published splits as shipped by the authors. No local re-splitting.
- **Metrics.** MatUQ's own reported metrics. Where the paper reports MAE/RMSE and
  interval coverage, we reproduce those definitions exactly; any substitution is labelled.
- **Success criteria.** Either (a) a result table on ≥1 MatUQ dataset with our MAE and
  the published baseline MAE side by side, both numbers traceable to a file/URL, or
  (b) a documented unavailability finding (repo/dataset 404, license, or runtime
  blocker) with the exact URLs probed. Nothing in between is reported as a result.
- **Stops if.** No official artifact is reachable within a reasonable search.

## Item 2 — matbench_perovskites, 5-fold nested CV

- **Task.** Run the official `matbench` API on `matbench_perovskites` with the official
  5 folds; report MAE; compare with leaderboard values.
- **Splits.** `matbench.get_task("matbench_perovskites").folds` — official folds, used
  unchanged. **Nested** means: inner CV on the 4 outer-training folds only, used solely
  for the epoch/early-stopping decision and the single pre-registered hyperparameter
  choice below; the test fold is never touched for selection.
- **Inner CV.** 3-fold, deterministic (seed 42) partition of the outer training set.
- **Hyperparameters.** Fixed a priori from round 1 (no grid search): A7 default config.
  Only `max_epochs`/early stopping is selected by inner validation MAE
  (patience 20, taken from `default.yaml`).
- **Metrics.** MAE (matbench official definition, eV/atom), plus RMSE as secondary.
- **Success criteria.** All 5 folds complete → report fold MAEs, mean ± std, and the
  leaderboard MAE with source URL + retrieval date. Any fold that fails is reported as
  failed with its log tail; a partial mean is labelled partial.
- **Comparison source.** matbench leaderboard (hackingmaterials.github.io/matbench/)
  fetched on the run date and stored verbatim in the artifact.

## Item 3 — Same-budget baselines

- **Task.** Official CGCNN code and official ALIGNN code, plus our single-scale
  variant, trained on **identical splits and identical budget**, 3 seeds each,
  mean ± std.
- **Splits.** The round-1 `soap_loco` split file
  (`crystal_gnn/data/splits/soap_loco.json`), fold 0 as the primary comparison fold
  (fold 0 is the fold with a committed round-1 `evaluation.json`), plus fold 7 as the
  pre-registered hard fold. Baselines receive the exact same train/val/test index lists
  as our model — no baseline-specific reshuffling.
- **Budget.** Same max training epochs (150), same early-stopping rule (patience 20),
  same batch size (32) and same target (`formation_energy_per_atom`). Graph construction
  is the official code's own (CGCNN cutoff/default, ALIGNN bond graph) — that is part of
  the model, not the budget. Any run that cannot honour the budget is reported with the
  exact mismatch.
- **Single-scale variant.** A7 with `radii: [6.0]` (one shell instead of three) — the
  single-scale ablation, seeds 42/43/44.
- **Metrics.** MAE, RMSE (eV/atom); mean ± std over 3 seeds.
- **Success criteria.** Each of the three model families yields mean ± std on ≥1 common
  fold, or is reported as not run with the blocking reason (official repo unreachable,
  runtime incompatibility, compute cap). Zero-shot numbers are labelled zero-shot and
  are **not** presented as same-budget comparisons.
- **Runs.** 3 models × 2 folds × 3 seeds = 18 runs max, each capped at 6 h; runs are
  ordered fold 0 → fold 7 and stopped when the cap is reached, with the completed
  subset reported.

## Item 4 — UQ comparison on the same folds

- **Task.** On the same folds/splits as item 3, compare six uncertainty methods.
- **Methods (exactly these six):**
  1. raw DER (shipped evidential outputs, no post-hoc calibration)
  2. DER + MC-dropout (T = 30, `default.yaml`)
  3. 5-member deep ensemble (members = seeds 42–46; if budget forces fewer, the actual
     size is stated in the table header — never called a 5-member ensemble)
  4. DER + split conformal (1 − α = 0.90, calibration split carved from the training
     indices only, seed 42 shuffle)
  5. nested LOFO conformal q (q fitted on the other folds, per fold)
  6. distance-conditional (binned) conformal q, nested the same way
- **Metrics.** coverage at 90%, median interval half-width (eV/atom), Gaussian NLL,
  ECE (15 bins, `crystal_gnn/evaluation/metrics.py`), Spearman(σ, |err|), and the
  selective-prediction curve (MAE vs fraction retained, σ-ranked, fractions
  0.1 … 1.0), plus AURC summary of that curve.
- **Nesting rule.** Conformal quantiles are fitted strictly on data disjoint from the
  points they are scored on. A quantile fitted on its own fold's residuals is reported
  only as a labelled oracle, never as a method result.
- **Success criteria.** A complete 6-row table on the same test points for every
  available fold, with the point count per fold printed in the table. Deep-ensemble
  member count and any method not run are stated explicitly with the reason.

## Item 5 — Tier-2 gate vs DFT (Matbench Discovery)

- **Task.** Using Matbench Discovery WBM DFT labels and the published CHGNet/MACE
  predictions, test whether **disagreement between two models predicts error against
  DFT**, compared with a single-model baseline.
- **Data.** Matbench Discovery WBM set: DFT (relaxation) references plus published
  CHGNet and MACE committee predictions. If per-structure relaxation energy drops are
  not present in the downloaded files, the analysis is labelled
  **PROXY — static (unrelaxed) reference labels, no relaxation drop** in every table.
- **Positive class.** |ŷ_CHGNet − ŷ_DFT| > τ with τ = the dataset's 90th percentile of
  absolute error (τ value printed in the artifact); the same τ-quantile definition is
  applied to the single-model baseline so both tasks are symmetric.
- **Score being tested.** Disagreement score = |ŷ_CHGNet − ŷ_MACE|.
- **Baseline.** Single model's own predicted uncertainty / distance score: |ŷ_CHGNet −
  ŷ_MACE| is compared against (a) CHGNet's reported uncertainty if the file carries one,
  else (b) |ŷ_CHGNet − Ȳ| style score is NOT used; instead the single-model baseline is
  the same error-prediction task scored by CHGNet alone's ensemble-free proxy =
  absolute deviation from the training-set mean, stated explicitly. Whatever variant is
  used is written into the artifact before numbers appear.
- **Metrics.** AUROC; recall at a fixed flag rate of 10% (and 20%); precision at those
  rates; base rate printed alongside.
- **Success criteria.** AUROC for disagreement and for the single-model baseline on the
  same points, with n and base rate, plus a bootstrap 95% CI (B = 1000, seed 42) on the
  AUROC difference. Negative or inconclusive difference is reported as such.

## Item 6 — DFT tier vs JARVIS / MP PBE (halides)

- **Task.** For 20–50 halide structures, compare our DFT tier's PBE lattice constant
  and band gap against JARVIS and Materials Project PBE references.
- **Structure set.** 20–50 halide (anion F/Cl/Br/I) structures available in both our
  pipeline's input space and at least one reference source. Selection rule fixed before
  running: take halides in the intersection, sort by formula, take the first 50 (or all
  if fewer); no post-hoc pruning of outliers. Overlap with the 13 already-tested
  structures is allowed but flagged.
- **Reference source precedence.** JARVIS-DFT PBE (optB88vdW/lattice, PBE band gap as
  published) first; Materials Project PBE (mp-api, requires `MP_API_KEY`) second; where
  both exist, both are reported per structure and never averaged silently.
- **Metrics.** MAE of lattice constant (Å) and MAE of band gap (eV), over the
  structures where the reference exists; n per metric printed. Metals (gap = 0 /
  reference flag) are counted as 0 eV and also reported excluding metals.
- **Success criteria.** ≥20 structures with a usable reference and ≥80% of attempted DFT
  runs converged; if fewer converge, report the achieved n and the failure reasons
  (convergence, pseudopotential, time cap) in the same table.
- **Proxy labelling.** Where a reference is a relaxed total energy at a different
  functional/vdW setting, the row carries the functional tag from the source.

---

## Amendment A1 (2026-10-13, before any round-2 result was read) — throughput-driven scope reduction

Measured on this machine before any benchmark run: the A7 model trains at
**~0.6 steps/s at batch 32 with 4 dataloader workers** (~53 crystal-graphs/s,
RTX 4050 Laptop 6 GB, 15.7 GB RAM, other desktop load present). That is ~13 min/epoch
on the full 18,928-structure matbench_perovskites training fold, i.e. **~32 h per fold at
the pre-registered 150 epochs**, and ~2.7 h per run on the round-1 MP soap_loco folds
(train ~35k). The 6 h per-run cap in this protocol would therefore be hit by every
single full-size run, and none of items 2-4 would produce an early-stopped model.

The pre-registered intent (identical splits, identical budget, nested selection) is kept;
the dataset size is what has to change. Amendment, applied uniformly to items 2, 3 and 4:

- **Subsample size N = 2,000** structures, taken as the **first 2,000 rows in the official
  dataset order** (matbench fold-0 train/val/test concatenation order; MatUQ: lowest
  structure indices). No selection on targets, structures or errors. Same 2,000
  structures are used for our model, CGCNN, ALIGNN and the single-scale variant.
- All other pre-registered settings are unchanged: 5 outer folds (official matbench
  folds restricted to the subsample), inner validation split for early stopping,
  max 150 epochs, patience 20, batch 32, seeds 42/43/44, 6 h cap per run.
- **Every table produced under this amendment carries the label
  `SUBSAMPLE n=2000 (amendment A1)`** and is explicitly **not comparable to the
  matbench leaderboard**, which is computed on the full 18,928 structures. Leaderboard
  values are still printed next to ours, with the comparability caveat attached.
- Item 1 (MatUQ) is run on the **full** MatUQ perovskites SOAP-LOCO fold 0
  (train 7,148 / val 1,786 / test 9,994) under the 6 h cap, because that is the item
  whose whole point is comparison to the authors' own numbers on their own splits.
- Item 6 (DFT vs JARVIS/MP) runs concurrently on CPU and is unaffected.

Anything that does not finish inside these caps is reported `cap-exceeded` with the
epoch reached, per the rules above.

## Reporting

- Artifact directory: `research/benchmarks/round2/` (raw JSON/CSV from each runner) and
  `research/benchmarks/ROUND2_RESULTS.md` (compiled, script-generated).
- Compilation script: `scripts/compile_round2_results.py`, mirroring the round-1
  compiler, so the report cannot contain hand-typed numbers.
- Final local commit records: report hash, per-item status (`run` / `partial` /
  `not-run+reason`), and the tables.

## Pre-registered success criteria summary

| item | passes when | partial when | not-run when |
|:-----|:------------|:-------------|:-------------|
| 1 MatUQ | ≥1 dataset result table w/ published baseline side by side | — | official artifact unreachable (URLs logged) |
| 2 matbench | 5/5 folds complete, leaderboard cited w/ date | 1–4 folds complete | matbench API/dataset unobtainable |
| 3 baselines | all 3 families, mean±std, 3 seeds, ≥1 common fold | ≥1 family mean±std, rest w/ reason | all families blocked |
| 4 UQ | 6-method table on identical test points | <6 methods, sizes/reasons stated | no folds available |
| 5 gate | AUROC + recall@10% w/ CI vs single-model baseline | AUROC without CI | WBM/MACE/CHGNet files unavailable |
| 6 halides | ≥20 refs, ≥80% DFT convergence, MAE both metrics | achieved n reported w/ failures | no QE runtime or no references |
