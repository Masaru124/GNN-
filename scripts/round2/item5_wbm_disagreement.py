"""Item 5: does CHGNet/MACE disagreement predict error against WBM DFT labels?

Inputs (downloaded from the Matbench Discovery figshare articles, see PROVENANCE in the
output JSON):
  wbm_summary.csv.gz        DFT formation energies (e_form_per_atom_wbm)
  chgnet_wbm_IS2RE.csv.gz   published CHGNet predictions
  mace_mp0_wbm_IS2RE.csv.gz published MACE-mp-0 predictions

Proxy label: per-structure relaxation ENERGY drops are not present in these files, so
every table this script writes carries the label PROXY-static-labels-no-relaxation-drop.

Writes research/benchmarks/round2/item5_wbm_disagreement.json and prints the numbers.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEED = 42
B = 1000

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "scratch" / "r2" / "mbd"
OUT = REPO / "research" / "benchmarks" / "round2" / "item5_wbm_disagreement.json"


def recall_at_flag_rate(y_true: np.ndarray, score: np.ndarray, rate: float) -> tuple[float, float]:
    n_flag = max(1, int(round(rate * len(score))))
    flagged = np.argsort(-score)[:n_flag]
    return float(y_true[flagged].mean()), n_flag


def main() -> None:
    summary = pd.read_csv(DATA / "wbm_summary.csv.gz")
    chgnet = pd.read_csv(DATA / "chgnet_wbm_IS2RE.csv.gz")
    mace = pd.read_csv(DATA / "mace_mp0_wbm_IS2RE.csv.gz")

    df = summary[["material_id", "formula", "e_form_per_atom_wbm"]].rename(
        columns={"e_form_per_atom_wbm": "y_dft"}
    )
    df = df.merge(chgnet[["material_id", "e_form_per_atom_chgnet"]], on="material_id")
    df = df.merge(mace[["material_id", "e_form_per_atom_mace"]], on="material_id")
    df = df.dropna()

    y = df["y_dft"].to_numpy(float)
    pred_c = df["e_form_per_atom_chgnet"].to_numpy(float)
    pred_m = df["e_form_per_atom_mace"].to_numpy(float)

    err_c = np.abs(y - pred_c)
    err_m = np.abs(y - pred_m)
    disagree = np.abs(pred_c - pred_m)
    single = np.abs(pred_c - pred_c.mean())

    tau = float(np.quantile(err_c, 0.90))
    pos_c = err_c > tau
    pos_m = err_m > tau

    aucs = {}
    for name, pos in (("chgnet_error", pos_c), ("mace_error", pos_m)):
        aucs[name] = {
            "disagreement": float(roc_auc_score(pos, disagree)),
            "single_model_abs_dev_from_mean": float(roc_auc_score(pos, single)),
            "base_rate": float(pos.mean()),
        }

    flags = {}
    for rate in (0.10, 0.20):
        rec_c, n_flag = recall_at_flag_rate(pos_c.astype(float), disagree, rate)
        rec_c_single, _ = recall_at_flag_rate(pos_c.astype(float), single, rate)
        flags[f"{int(rate * 100)}pct"] = {
            "n_flagged": n_flag,
            "recall_disagreement": rec_c,
            "recall_single_model": rec_c_single,
            "precision_disagreement": rec_c,
            "precision_single_model": rec_c_single,
            "base_rate": float(pos_c.mean()),
        }

    rng = np.random.default_rng(SEED)
    diffs = []
    n = len(y)
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if pos_c[idx].sum() == 0 or pos_c[idx].sum() == len(idx):
            continue
        diffs.append(
            roc_auc_score(pos_c[idx], disagree[idx]) - roc_auc_score(pos_c[idx], single[idx])
        )
    diffs = np.asarray(diffs)
    ci = [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]

    payload = {
        "date": date.today().isoformat(),
        "proxy_label": "PROXY-static-labels-no-relaxation-drop",
        "n_structures": int(n),
        "tau_90th_pct_chgnet_abs_err_eV_per_atom": tau,
        "mae_chgnet": float(err_c.mean()),
        "mae_mace": float(err_m.mean()),
        "auc": aucs,
        "flags": flags,
        "auc_diff_bootstrap_ci95": ci,
        "auc_diff_mean": float(diffs.mean()) if len(diffs) else None,
        "provenance": {
            "wbm_summary": "figshare 44225498 (article 22715158 v38)",
            "chgnet": "figshare 51607268 (article 28187990), chgnet-0.3.0 wbm IS2RE",
            "mace": "figshare 51607280 (article 28187990), mace-mp-0 wbm IS2RE FIRE",
            "retrieved": date.today().isoformat(),
        },
        "single_model_baseline_definition": "|e_form_per_atom_chgnet - mean(e_form_per_atom_chgnet)| "
        "(the published CHGNet file carries no per-structure uncertainty column)",
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
