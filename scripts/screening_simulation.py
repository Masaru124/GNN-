#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Retrospective formation-energy screening simulation on LOCO held-out labels.

THIS IS NOT A DFT RESULT AND NOT A BAND-GAP RESULT. No model is retrained and
no new label is computed. Everything is replayed from the committed per-fold
score arrays (materials-screening-ai/research/loco_cross_conformal/
fold*_scores.npz: material_ids, target, mu, sigma, score) plus the committed
nested leave-one-fold-out q values (cross_conformal_summary.json).

Targets (fixed a priori, never tuned):
  W1: |Ef| in [1.2, 1.6] eV/atom
  W2: |Ef| in [2.0, 2.4] eV/atom
  W3: Ef <= -2.0 eV/atom (one-sided)

Strategies (evaluation order over the held-out pool):
  random       uniform random order; point estimate = mean over R random orders.
  point        pure point-prediction proximity ranking over all points (no gate).
  sigma_gate   Tier-2 sigma gate, 50% promote target (sigma >= 0.09997 eV).
  interval_*   interval-overlap gate: promote iff [yhat - q*sigma, yhat + q*sigma]
               intersects the target set in y-space, with
                 shipped  q = 1.0254 (production constant),
                 nested  q = per-fold LOFO q fitted on the other 9 folds,
                 distance q = nested distance-bin conditional q (distance bins
                 and per-bin 90% score quantiles fitted on the other 9 folds;
                 point's own distance is cosine distance to its fold's own
                 train split, SOAP -> count-sketch 512d seed 42, identical to
                 crystal_gnn/scripts/loco_distance_q.py).
  For gated strategies the order is: promoted points first, then non-promoted,
  both groups ordered by point-prediction proximity (never random).

Point-proximity key (ascending; deeper inside the window sorts first):
  two-sided [a, b] on t:  t_hat - b if t_hat > b; a - t_hat if t_hat < a;
                          -min(t_hat - a, b - t_hat) inside.
  one-sided (-inf, b]:    t_hat - b.
  t = |y| (t_hat = |mu|) for W1/W2; t = y (t_hat = mu) for W3.

Primary operating point: expensive-evaluation count needed to reach 90% and
95% recall of true hits (recall = found hits / all hits in the pool).

Hard-block operating point (per gate): promoted points are evaluated;
non-promoted points are accepted without evaluation iff yhat is inside the
window. Reports evaluations, recall, precision, and "target unreachable
(max recall X%)" where applicable.

Uncertainty: 95% percentile bootstrap, B=1000 replicates.
  per fold -> resample points within the fold (seed base 4201 + fold).
  pooled   -> cluster bootstrap, resample the 10 folds with replacement
              (seed base 4202). Random-strategy replicates draw a fresh
              random order each replicate, so their CIs include ordering
              variance as well.

Output: research/benchmarks/screening_simulation.json

Run from repository root:
  python scripts/screening_simulation.py
"""
from __future__ import annotations

import gzip
import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CRYSTAL = ROOT / "crystal_gnn"
LOCO_DIR = ROOT / "materials-screening-ai" / "research" / "loco_cross_conformal"
OUT = ROOT / "research" / "benchmarks" / "screening_simulation.json"

FINGERPRINT = CRYSTAL / "data" / "cache" / "soap_fingerprint512_seed42.npz"
STRUCTURES = CRYSTAL / "data" / "raw" / "mp_structures.json.gz"
SPLITS = CRYSTAL / "data" / "splits" / "soap_loco.json"
ID_INDEX_CACHE = CRYSTAL / "data" / "cache" / "material_id_record_index.json"
DIST_CACHE = CRYSTAL / "data" / "cache" / "loco_own_train_distances_seed42.npz"

MAX_STRUCTURES = 50000  # LOCO folds trained with --max_structures 50000
SIGMA_GATE = 0.09997    # TIER2_SIGMA_GATE_DEFAULT (50% promote target), eV
Q_SHIPPED = 1.0254
COVERAGE = 0.90
N_BINS = 10
B_BOOT = 1000
R_RANDOM_FOLD = 200
R_RANDOM_POOL = 100
TARGETS = (0.90, 0.95)
SEED = 42

WINDOWS = [
    {"id": "W1", "label": "|Ef| in [1.2, 1.6] eV/atom", "kind": "abs",
     "a": 1.2, "b": 1.6},
    {"id": "W2", "label": "|Ef| in [2.0, 2.4] eV/atom", "kind": "abs",
     "a": 2.0, "b": 2.4},
    {"id": "W3", "label": "Ef <= -2.0 eV/atom", "kind": "one_sided",
     "a": None, "b": -2.0},
]

GATES = ["sigma_gate", "interval_shipped_q", "interval_nested_lofo_q",
         "interval_distance_bin_q"]
STRATEGIES = ["random", "point"] + GATES


# --------------------------------------------------------------------------- #
# per-point distance to each fold's own train split (mirrors loco_distance_q) #
# --------------------------------------------------------------------------- #

def build_id_index() -> dict[str, int]:
    """material_id -> record index in mp_structures.json.gz (last wins)."""
    if ID_INDEX_CACHE.exists():
        return json.loads(ID_INDEX_CACHE.read_text(encoding="utf-8"))
    t0 = time.time()
    with gzip.open(STRUCTURES, "rt", encoding="utf-8") as fh:
        records = json.load(fh)
    idx_of: dict[str, int] = {}
    for i, rec in enumerate(records):
        mid = rec.get("material_id")
        if mid:
            idx_of[mid] = i
    del records
    ID_INDEX_CACHE.write_text(json.dumps(idx_of), encoding="utf-8")
    print(f"[id-index] {len(idx_of)} records in {time.time() - t0:.1f}s",
          flush=True)
    return idx_of


def own_train_distances(folds: list[dict]) -> dict[int, np.ndarray]:
    """Cosine distance from each held-out point to its fold's OWN train split."""
    if DIST_CACHE.exists():
        z = np.load(DIST_CACHE)
        if all(f"fold{f['fold']}" in z.files for f in folds):
            return {int(f["fold"]): z[f"fold{f['fold']}"] for f in folds}
    t0 = time.time()
    idx_of = build_id_index()
    z = np.load(FINGERPRINT)
    pos = {int(i): n for n, i in enumerate(z["idx"])}
    X = z["X"]
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))["splits"]
    out: dict[int, np.ndarray] = {}
    for f in folds:
        c = f["fold"]
        train_rows = [pos[i] for i in splits[c]["train"]
                      if i < MAX_STRUCTURES and i in pos]
        q_rows = [pos[idx_of[m]] for m in f["material_ids"]]
        T = X[train_rows]
        Q = X[q_rows]
        dmin = np.empty(len(Q), dtype=np.float32)
        for s in range(0, len(Q), 512):
            sim = Q[s:s + 512] @ T.T
            dmin[s:s + 512] = 1.0 - sim.max(axis=1)
        out[c] = dmin
        print(f"[knn] fold {c}: train={len(train_rows)} q={len(Q)} "
              f"median_d={float(np.median(dmin)):.4f} "
              f"elapsed={time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(DIST_CACHE,
                        **{f"fold{c}": v for c, v in out.items()})
    return out


# --------------------------------------------------------------------------- #
# nested distance-bin conditional q (identical scheme to loco_distance_q.py)  #
# --------------------------------------------------------------------------- #

def nested_distance_bin_q(dist: dict[int, np.ndarray],
                          score: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    order = sorted(dist)
    q_per_fold: dict[int, np.ndarray] = {}
    for c in order:
        o_d = np.concatenate([dist[o] for o in order if o != c])
        o_s = np.concatenate([score[o] for o in order if o != c])
        edges = np.unique(np.quantile(o_d, np.linspace(0, 1, N_BINS + 1)))
        if len(edges) < 3:
            edges = np.array([-np.inf, np.inf])
        oidx = np.clip(np.searchsorted(edges, o_d, side="right") - 1,
                       0, len(edges) - 2)
        qidx = np.clip(np.searchsorted(edges, dist[c], side="right") - 1,
                       0, len(edges) - 2)
        q_glob = float(np.quantile(o_s, COVERAGE))
        qs = np.empty(len(edges) - 1)
        for b in range(len(edges) - 1):
            sb = o_s[oidx == b]
            qs[b] = float(np.quantile(sb, COVERAGE)) if len(sb) >= 100 else q_glob
        q_per_fold[c] = qs[qidx]
    return q_per_fold


# --------------------------------------------------------------------------- #
# windows                                                                      #
# --------------------------------------------------------------------------- #

def hits_for(w: dict, y: np.ndarray) -> np.ndarray:
    if w["kind"] == "abs":
        ay = np.abs(y)
        return (ay >= w["a"]) & (ay <= w["b"])
    return y <= w["b"]


def in_window_pred(w: dict, mu: np.ndarray) -> np.ndarray:
    if w["kind"] == "abs":
        am = np.abs(mu)
        return (am >= w["a"]) & (am <= w["b"])
    return mu <= w["b"]


def proximity_key(w: dict, mu: np.ndarray) -> np.ndarray:
    if w["kind"] == "abs":
        t = np.abs(mu)
        a, b = w["a"], w["b"]
        return np.where(t > b, t - b,
                        np.where(t < a, a - t,
                                 -np.minimum(t - a, b - t)))
    return mu - w["b"]


def interval_intersects(w: dict, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    if w["kind"] == "abs":
        a, b = w["a"], w["b"]
        return ((hi >= -b) & (lo <= -a)) | ((hi >= a) & (lo <= b))
    return lo <= w["b"]


# --------------------------------------------------------------------------- #
# ordering + recall counts                                                     #
# --------------------------------------------------------------------------- #

def count_to_recall(order: np.ndarray, hits: np.ndarray,
                    target: float) -> int | None:
    h = int(hits.sum())
    if h == 0:
        return None
    need = int(math.ceil(target * h - 1e-9))
    cum = np.cumsum(hits[order])
    k = int(np.searchsorted(cum, need, side="left")) + 1
    return k


def strategy_order(name: str, keys: np.ndarray, promoted: np.ndarray | None,
                   rng: np.random.Generator) -> np.ndarray:
    if name == "random":
        return rng.permutation(len(keys))
    if promoted is None:
        return np.argsort(keys, kind="stable")
    return np.lexsort((keys, ~promoted))


def hard_block_stats(keys: np.ndarray, promoted: np.ndarray,
                     hits: np.ndarray, in_pred: np.ndarray) -> dict:
    h = int(hits.sum())
    evals = int(promoted.sum())
    accepted = (~promoted) & in_pred
    hits_prom = hits & promoted
    hits_acc = hits & accepted
    tp = int(hits_prom.sum()) + int(hits_acc.sum())
    denom_prec = int(hits_prom.sum()) + int(accepted.sum())
    recall = (tp / h) if h else None
    precision = (tp / denom_prec) if denom_prec else None
    max_recall = recall
    # evaluations inside the promoted set, proximity order, accepted hits
    # counted as already found (they are accepted without evaluation)
    evals_to = {}
    if h:
        order_p = np.argsort(keys[promoted], kind="stable")
        cum = np.cumsum(hits_prom[promoted][order_p])
        found0 = int(hits_acc.sum())
        for t in TARGETS:
            need = int(math.ceil(t * h - 1e-9))
            if found0 >= need:
                evals_to[t] = 0
            else:
                k = int(np.searchsorted(cum, need - found0, side="left")) + 1
                evals_to[t] = k if k <= evals else None
    else:
        evals_to = {t: None for t in TARGETS}
    return {
        "evaluations": evals,
        "recall": recall,
        "precision": precision,
        "max_recall": max_recall,
        "evals_to": evals_to,
    }


def pct_ci(vals: list[float | None]) -> tuple[float | None, float | None]:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    a = np.asarray(vals, dtype=float)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


# --------------------------------------------------------------------------- #
# main                                                                         #
# --------------------------------------------------------------------------- #

def main() -> None:
    t_start = time.time()
    cc = json.loads(
        (LOCO_DIR / "cross_conformal_summary.json").read_text(encoding="utf-8"))
    dq = json.loads((LOCO_DIR / "distance_q.json").read_text(encoding="utf-8"))
    audit = dq["own_train_distance_audit"]

    folds: list[dict] = []
    for npz in sorted(LOCO_DIR.glob("fold*_scores.npz")):
        c = int(npz.stem.replace("fold", "").replace("_scores", ""))
        d = dict(np.load(npz, allow_pickle=True))
        folds.append({
            "fold": c,
            "material_ids": [str(m) for m in d["material_ids"]],
            "y": d["target"].astype(np.float64),
            "mu": d["mu"].astype(np.float64),
            "sigma": d["sigma"].astype(np.float64),
            "score": d["score"].astype(np.float64),
        })
    order = [f["fold"] for f in folds]
    assert order == list(range(10)), order

    q_lofo = {int(f["cluster"]): float(f["q_cross_conformal_exact"])
              for f in cc["per_fold"]}

    dist = own_train_distances(folds)
    # parity check against the committed distance_q.json audit
    for f in folds:
        c = f["fold"]
        med = float(np.median(dist[c]))
        ref = audit[str(c)]["median_d_own_train"]
        assert abs(med - ref) <= 5e-4, (c, med, ref)
    print("[knn] parity vs distance_q.json audit: OK", flush=True)

    score_a = {f["fold"]: f["score"] for f in folds}
    q_dist = nested_distance_bin_q(dist, score_a)

    # ---- per-window, per-point ingredients -------------------------------- #
    results_primary: dict = {}
    results_hard: dict = {}
    hit_counts: dict = {}

    rng_seed_boot = SEED + 1  # 43 -> per-fold streams derived below
    rng_seed_pool = SEED + 2  # 44 -> pooled cluster bootstrap

    for w in WINDOWS:
        wid = w["id"]
        keys_f, hits_f, inpred_f = {}, {}, {}
        promoted_f: dict[int, dict[str, np.ndarray]] = {}
        for f in folds:
            c = f["fold"]
            y, mu, sigma = f["y"], f["mu"], f["sigma"]
            keys_f[c] = proximity_key(w, mu)
            hits_f[c] = hits_for(w, y)
            inpred_f[c] = in_window_pred(w, mu)
            half = {
                "sigma_gate": sigma >= SIGMA_GATE,
                "interval_shipped_q": interval_intersects(
                    w, mu - Q_SHIPPED * sigma, mu + Q_SHIPPED * sigma),
                "interval_nested_lofo_q": interval_intersects(
                    w, mu - q_lofo[c] * sigma, mu + q_lofo[c] * sigma),
                "interval_distance_bin_q": interval_intersects(
                    w, mu - q_dist[c] * sigma, mu + q_dist[c] * sigma),
            }
            promoted_f[c] = half

        pooled_keys = np.concatenate([keys_f[c] for c in order])
        pooled_hits = np.concatenate([hits_f[c] for c in order])
        pooled_inpred = np.concatenate([inpred_f[c] for c in order])
        pooled_prom = {g: np.concatenate([promoted_f[c][g] for c in order])
                       for g in GATES}
        fold_slices = {}
        start = 0
        for c in order:
            n = len(keys_f[c])
            fold_slices[c] = (start, start + n)
            start += n

        hit_counts[wid] = {
            "label": w["label"],
            "per_fold": {str(c): int(hits_f[c].sum()) for c in order},
            "pooled": int(pooled_hits.sum()),
        }

        # ---------- point estimates ---------------------------------------- #
        est: dict = {c: {} for c in order}
        est_pooled: dict = {}
        rng_perm = np.random.default_rng(SEED + 100 + WINDOWS.index(w))

        for c in order:
            n = len(keys_f[c])
            for name in STRATEGIES:
                if name == "random":
                    c90, c95 = [], []
                    for _ in range(R_RANDOM_FOLD):
                        o = rng_perm.permutation(n)
                        c90.append(count_to_recall(o, hits_f[c], 0.90))
                        c95.append(count_to_recall(o, hits_f[c], 0.95))
                    est[c][name] = {
                        "r90": (float(np.mean(c90))
                                if c90 and c90[0] is not None else None),
                        "r95": (float(np.mean(c95))
                                if c95 and c95[0] is not None else None)}
                else:
                    prom = promoted_f[c][name] if name in GATES else None
                    o = strategy_order(name, keys_f[c], prom, rng_perm)
                    est[c][name] = {
                        "r90": count_to_recall(o, hits_f[c], 0.90),
                        "r95": count_to_recall(o, hits_f[c], 0.95),
                    }
        n_pool = len(pooled_keys)
        for name in STRATEGIES:
            if name == "random":
                c90 = [count_to_recall(rng_perm.permutation(n_pool),
                                       pooled_hits, 0.90)
                       for _ in range(R_RANDOM_POOL)]
                c95 = [count_to_recall(rng_perm.permutation(n_pool),
                                       pooled_hits, 0.95)
                       for _ in range(R_RANDOM_POOL)]
                est_pooled[name] = {"r90": float(np.mean(c90)),
                                    "r95": float(np.mean(c95))}
            else:
                prom = pooled_prom[name] if name in GATES else None
                o = strategy_order(name, pooled_keys, prom, rng_perm)
                est_pooled[name] = {
                    "r90": count_to_recall(o, pooled_hits, 0.90),
                    "r95": count_to_recall(o, pooled_hits, 0.95),
                }

        # ---------- bootstrap ---------------------------------------------- #
        def collect(pool_label: str, keys, hits, inpred, prom, resample_fn,
                    n_rep: int, rng: np.random.Generator):
            """Returns per-strategy per-target count lists and delta-vs-point
            lists, plus hard-block stat lists per gate."""
            acc_counts = {s: {0.90: [], 0.95: []} for s in STRATEGIES}
            acc_delta = {g: {0.90: [], 0.95: []} for g in GATES}
            acc_hard = {g: {"evaluations": [], "recall": [], "precision": [],
                            "evals_to": {0.90: [], 0.95: []}} for g in GATES}
            skipped = 0
            for _ in range(n_rep):
                idx = resample_fn(rng)
                hits_r = hits[idx]
                if int(hits_r.sum()) == 0:
                    skipped += 1
                    continue
                keys_r = keys[idx]
                inpred_r = inpred[idx]
                counts_point = {}
                for name in STRATEGIES:
                    if name == "random":
                        o = rng.permutation(len(idx))
                        r90 = count_to_recall(o, hits_r, 0.90)
                        r95 = count_to_recall(o, hits_r, 0.95)
                    else:
                        prom_r = (prom[name][idx] if name in GATES else None)
                        o = strategy_order(name, keys_r, prom_r, rng)
                        r90 = count_to_recall(o, hits_r, 0.90)
                        r95 = count_to_recall(o, hits_r, 0.95)
                    acc_counts[name][0.90].append(r90)
                    acc_counts[name][0.95].append(r95)
                    if name == "point":
                        counts_point = {0.90: r90, 0.95: r95}
                for g in GATES:
                    for t in TARGETS:
                        if acc_counts[g][t][-1] is not None and \
                                counts_point.get(t) is not None:
                            acc_delta[g][t].append(
                                acc_counts[g][t][-1] - counts_point[t])
                    hb = hard_block_stats(keys_r, prom[g][idx], hits_r,
                                          inpred_r)
                    acc_hard[g]["evaluations"].append(hb["evaluations"])
                    acc_hard[g]["recall"].append(hb["recall"])
                    acc_hard[g]["precision"].append(hb["precision"])
                    for t in TARGETS:
                        acc_hard[g]["evals_to"][t].append(hb["evals_to"][t])
            out_counts, out_delta, out_hard = {}, {}, {}
            for name in STRATEGIES:
                out_counts[name] = {}
                for t in TARGETS:
                    vals = [v for v in acc_counts[name][t] if v is not None]
                    lo, hi = pct_ci(vals)
                    out_counts[name][f"r{int(t * 100)}"] = {"lo": lo,
                                                            "hi": hi,
                                                            "n_valid": len(vals)}
            for g in GATES:
                out_delta[g] = {}
                for t in TARGETS:
                    lo, hi = pct_ci(acc_delta[g][t])
                    out_delta[g][f"r{int(t * 100)}"] = {"lo": lo, "hi": hi}
                out_hard[g] = {
                    "evaluations": pct_ci(acc_hard[g]["evaluations"]),
                    "recall": pct_ci(acc_hard[g]["recall"]),
                    "precision": pct_ci(acc_hard[g]["precision"]),
                    "evals_to": {},
                }
                for t in TARGETS:
                    vals = [v for v in acc_hard[g]["evals_to"][t]
                            if v is not None]
                    out_hard[g]["evals_to"][f"r{int(t * 100)}"] = {
                        "ci": pct_ci(vals), "n_reachable": len(vals),
                        "n_total": len(acc_hard[g]["evals_to"][t]),
                    }
            print(f"[boot] {wid} {pool_label}: skipped={skipped} "
                  f"valid={max((v['n_valid'] for v in out_counts['point'].values()), default=0)}",
                  flush=True)
            return out_counts, out_delta, out_hard

        per_fold_boot: dict = {}
        per_fold_hard: dict = {}
        for c in order:
            def rf(rng, _c=c):
                n = len(keys_f[_c])
                return rng.integers(0, n, n)
            bc, bd, bh = collect(
                f"fold{c}", keys_f[c], hits_f[c], inpred_f[c], promoted_f[c],
                rf, B_BOOT, np.random.default_rng(rng_seed_boot * 1000 + c))
            per_fold_boot[c] = {"counts": bc, "delta": bd}
            per_fold_hard[c] = bh

        def rp(rng):
            parts = rng.integers(0, 10, 10)
            return np.concatenate([
                np.arange(fold_slices[order[i]][0], fold_slices[order[i]][1])
                for i in parts])

        bc, bd, bh = collect("pooled", pooled_keys, pooled_hits, pooled_inpred,
                             pooled_prom, rp, B_BOOT,
                             np.random.default_rng(rng_seed_pool))
        pooled_boot = {"counts": bc, "delta": bd}
        pooled_hard = bh

        # ---------- assemble ---------------------------------------------- #
        def finish_counts(point_est: dict, boot_counts: dict) -> dict:
            out = {}
            for name in STRATEGIES:
                out[name] = {}
                for t in TARGETS:
                    tag = f"r{int(t * 100)}"
                    out[name][tag] = {
                        "est": point_est[name][tag],
                        "lo": boot_counts[name][tag]["lo"],
                        "hi": boot_counts[name][tag]["hi"],
                    }
            return out

        def finish_delta(point_est: dict, boot_delta: dict) -> dict:
            out = {}
            for g in GATES:
                out[g] = {}
                for t in TARGETS:
                    tag = f"r{int(t * 100)}"
                    e90 = point_est[g][tag]
                    p90 = point_est["point"][tag]
                    est_d = (None if e90 is None or p90 is None
                             else e90 - p90)
                    lo = boot_delta[g][tag]["lo"]
                    hi = boot_delta[g][tag]["hi"]
                    if lo is None or hi is None or est_d is None:
                        verdict = "n/a"
                    elif hi < 0:
                        verdict = "beats"
                    elif lo > 0:
                        verdict = "loses"
                    else:
                        verdict = "inconclusive"
                    out[g][tag] = {"est": est_d, "lo": lo, "hi": hi,
                                   "verdict": verdict}
            return out

        def finish_hard(point_hard_src: dict, boot_hard: dict) -> dict:
            out = {}
            for g in GATES:
                # full-data hard-block stats are computed below per pool
                src = point_hard_src[g]
                b = boot_hard[g]
                entry = {
                    "evaluations": {"est": src["evaluations"],
                                    "lo": b["evaluations"][0],
                                    "hi": b["evaluations"][1]},
                    "recall": {"est": src["recall"],
                               "lo": b["recall"][0], "hi": b["recall"][1]},
                    "precision": {"est": src["precision"],
                                  "lo": b["precision"][0],
                                  "hi": b["precision"][1]},
                    "max_recall": src["max_recall"],
                    "evals_to": {},
                }
                for t in TARGETS:
                    tag = f"r{int(t * 100)}"
                    e = src["evals_to"][t]
                    ci = b["evals_to"][tag]["ci"]
                    if e is None:
                        note = (f"target unreachable "
                                f"(max recall {src['max_recall'] * 100:.1f}%)"
                                if src["max_recall"] is not None else
                                "no hits in pool")
                        entry["evals_to"][tag] = {
                            "est": None, "lo": ci[0], "hi": ci[1],
                            "note": note}
                    else:
                        entry["evals_to"][tag] = {
                            "est": e, "lo": ci[0], "hi": ci[1], "note": None}
                out[g] = entry
            return out

        # full-data hard-block operating points
        point_hard_fold = {}
        for c in order:
            point_hard_fold[c] = {
                g: hard_block_stats(keys_f[c], promoted_f[c][g], hits_f[c],
                                    inpred_f[c]) for g in GATES}
        point_hard_pooled = {
            g: hard_block_stats(pooled_keys, pooled_prom[g], pooled_hits,
                                pooled_inpred) for g in GATES}

        results_primary[wid] = {
            "label": w["label"],
            "per_fold": {str(c): finish_counts(est[c],
                                               per_fold_boot[c]["counts"])
                         for c in order},
            "per_fold_delta": {str(c): finish_delta(est[c],
                                                    per_fold_boot[c]["delta"])
                               for c in order},
            "pooled": finish_counts(est_pooled, pooled_boot["counts"]),
            "pooled_delta": finish_delta(est_pooled, pooled_boot["delta"]),
        }
        results_hard[wid] = {
            "label": w["label"],
            "per_fold": {str(c): finish_hard(point_hard_fold[c],
                                             per_fold_hard[c])
                         for c in order},
            "pooled": finish_hard(point_hard_pooled, pooled_hard),
        }

    out_doc = {
        "meta": {
            "label": ("RETROSPECTIVE FORMATION-ENERGY SCREENING SIMULATION - "
                      "not a DFT result, not a band-gap result. Replay of "
                      "committed LOCO held-out labels; no retraining."),
            "sources": [
                "materials-screening-ai/research/loco_cross_conformal/"
                "fold{0..9}_scores.npz (target, mu, sigma, score)",
                "materials-screening-ai/research/loco_cross_conformal/"
                "cross_conformal_summary.json (nested LOFO q, other 9 folds)",
                "materials-screening-ai/research/loco_cross_conformal/"
                "distance_q.json (distance audit parity)",
                "crystal_gnn/data/cache/soap_fingerprint512_seed42.npz "
                "(per-point own-train cosine distance)",
            ],
            "windows": WINDOWS,
            "strategies": STRATEGIES,
            "sigma_gate_eV": SIGMA_GATE,
            "q_shipped": Q_SHIPPED,
            "targets": list(TARGETS),
            "bootstrap": {
                "B": B_BOOT, "seed_per_fold_base": rng_seed_boot * 1000,
                "seed_pooled": rng_seed_pool,
                "interval": "percentile 95% (2.5, 97.5)",
                "per_fold": "resample points within fold",
                "pooled": "cluster bootstrap, resample 10 folds with "
                          "replacement",
            },
            "random_orders": {"per_fold": R_RANDOM_FOLD,
                              "pooled": R_RANDOM_POOL},
            "elapsed_s": None,
        },
        "hit_counts": hit_counts,
        "primary": results_primary,
        "hard_block": results_hard,
    }
    out_doc["meta"]["elapsed_s"] = round(time.time() - t_start, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out_doc, indent=1), encoding="utf-8")
    print(f"wrote {OUT} ({out_doc['meta']['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
