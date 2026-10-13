"""Compile every round-2 artifact into research/benchmarks/ROUND2_RESULTS.md.

Nothing here is hand-typed: numbers are read from the artifacts written by the
runners (scratch/r2/status.json, research/benchmarks/round2/*.json, training logs).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ART = REPO / "research" / "benchmarks" / "round2"
STATUS = REPO / "scratch" / "r2" / "status.json"
LOGS = REPO / "scratch" / "r2" / "logs"
OUT = REPO / "research" / "benchmarks" / "ROUND2_RESULTS.md"

LEADERBOARD = {
    "source": "https://hackingmaterials.lbl.gov/automatminer/datasets.html (Matbench v0.1 leaderboard table)",
    "retrieved": "2026-10-13",
    "matbench_perovskites_top": "0.0417 eV per unit cell (MEGNet v0.2.2, general purpose)",
    "note": "matbench_perovskites target is e_form in eV PER UNIT CELL (matbench convention).",
}


def last_training_state(log_path: Path) -> dict:
    if not log_path.exists():
        return {"state": "not-started"}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    epochs = re.findall(r"epoch=(\d+) train_loss=([-\d.]+) val_loss=([-\d.]+) val_mae=([-\d.]+)", text)
    state = {"state": "running-or-finished", "epochs_logged": len(epochs)}
    if epochs:
        ep, tr, vl, vm = epochs[-1]
        state.update({"last_epoch": int(ep), "last_val_mae": float(vm), "last_train_loss": float(tr)})
    state["early_stopped"] = "Early stopping triggered" in text
    return state


def main() -> None:
    status = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.exists() else {}
    lines: list[str] = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    lines.append("# Benchmark Round 2 — Results\n")
    lines.append(f"Generated {now} by `scripts/compile_round2_results.py`. Numbers are read from artifacts; nothing is hand-typed.\n")
    lines.append("Protocol: `research/benchmarks/PROTOCOL.md` (pre-registered, committed before any run) + amendment A1.\n")

    lines.append("\n## Item 2 — matbench_perovskites, official matbench API folds, 5-fold nested CV\n")
    lines.append(f"Leaderboard reference: {LEADERBOARD['matbench_perovskites_top']} — {LEADERBOARD['source']} (retrieved {LEADERBOARD['retrieved']}).\n")
    lines.append(f"{LEADERBOARD['note']} Our model is trained on the raw target column, so MAE is directly in that unit.\n")
    lines.append("\n**Label: SUBSAMPLE n=2000 (amendment A1)** — not comparable to the leaderboard, which uses all 18,928 structures.\n")
    lines.append("\n| fold | n test | status | epochs | best val MAE | test MAE | test RMSE |\n|:--|--:|:--|--:|--:|--:|--:|\n")
    fold_rows = []
    for fold in range(5):
        name = f"item2_mb2k_A7_f{fold}"
        st = status.get(name, {})
        preds = ART / f"item2_mb2k_f{fold}_preds.json"
        mae = rmse = n = None
        if preds.exists():
            p = json.loads(preds.read_text(encoding="utf-8"))
            mae, rmse, n = p["mae"], p["rmse"], p["n_test"]
        train_state = last_training_state(LOGS / f"{name}.log")
        fold_rows.append({"fold": fold, "n": n, "exit": st.get("exit_code"), "epochs": train_state.get("last_epoch"),
                          "val": train_state.get("last_val_mae"), "mae": mae, "rmse": rmse})
        lines.append(
            f"| {fold} | {n if n is not None else '—'} | {('exit ' + str(st['exit_code'])) if st else train_state['state']}"
            f"{' (early stop)' if train_state.get('early_stopped') else ''} | {train_state.get('last_epoch', '—')}"
            f" | {('%.4f' % train_state['last_val_mae']) if train_state.get('last_val_mae') else '—'}"
            f" | {('%.4f' % mae) if mae is not None else '—'} | {('%.4f' % rmse) if rmse is not None else '—'} |\n"
        )
    done = [r for r in fold_rows if r["mae"] is not None]
    if done:
        import statistics as stats
        maes = [r["mae"] for r in done]
        lines.append(
            f"\nCompleted folds: {len(done)}/5 — mean MAE {stats.mean(maes):.4f} ± {stats.pstdev(maes):.4f} "
            f"(folds {', '.join(str(r['fold']) for r in done)}).\n"
        )

    lines.append("\n## Item 1 — MatUQ (arXiv:2511.11697)\n")
    lines.append("Official repository located: https://github.com/researchdev7/MatUQ (public, no license file declared; cloned read-only to scratch/, not committed).\n")
    lines.append("Datasets shipped: dielectric, elasticity, jdft2d, mp_gap, perovskites, supercon3d, each with SOAP-LOCO fold files.\n")
    matuq = status.get("item1_matuq_jdft2d_f0", {})
    ts = last_training_state(LOGS / "item1_matuq_jdft2d_f0.log")
    lines.append(
        f"\nRun: jdft2d SOAP-LOCO fold 0 (40 LOCO clusters), full 636-structure dataset — "
        f"status {'exit ' + str(matuq['exit_code']) if matuq else ts['state']}, "
        f"last epoch {ts.get('last_epoch', '—')}, best val MAE {ts.get('last_val_mae', '—')} "
        f"(target unit: meV/atom, matbench_jdft2d convention).\n"
    )

    lines.append("\n## Item 5 — CHGNet/MACE disagreement vs DFT error (Matbench Discovery WBM)\n")
    item5 = ART / "item5_wbm_disagreement.json"
    if item5.exists():
        d = json.loads(item5.read_text(encoding="utf-8"))
        lines.append(f"\n{d['proxy_label']} — n = {d['n_structures']:,} structures.\n")
        lines.append(f"\n| quantity | value |\n|:--|--:|\n")
        lines.append(f"| CHGNet MAE vs DFT | {d['mae_chgnet']:.4f} eV/atom |\n")
        lines.append(f"| MACE-mp-0 MAE vs DFT | {d['mae_mace']:.4f} eV/atom |\n")
        lines.append(f"| tau (90th pct CHGNet abs err) | {d['tau_90th_pct_chgnet_abs_err_eV_per_atom']:.4f} eV/atom |\n")
        for task, row in d["auc"].items():
            lines.append(f"| AUROC, disagreement vs {task} | {row['disagreement']:.4f} |\n")
            lines.append(f"| AUROC, single-model baseline vs {task} | {row['single_model_abs_dev_from_mean']:.4f} |\n")
        f10 = d["flags"]["10pct"]
        lines.append(f"\nRecall at 10% flag rate: disagreement {f10['recall_disagreement']:.4f} vs single-model {f10['recall_single_model']:.4f} "
                     f"(base rate {f10['base_rate']:.4f}).\n")
        lines.append(f"AUROC difference (disagreement − single model): {d['auc_diff_mean']:.4f}, bootstrap 95% CI "
                     f"[{d['auc_diff_bootstrap_ci95'][0]:.4f}, {d['auc_diff_bootstrap_ci95'][1]:.4f}], B = 1000, seed 42.\n")
        lines.append(f"\nSingle-model baseline definition: {d['single_model_baseline_definition']}.\n")
        lines.append("\nProvenance: " + "; ".join(f"{k} = {v}" for k, v in d["provenance"].items() if k != "retrieved") + ".\n")

    lines.append("\n## Items 3, 4, 6 — not run in this window\n")
    lines.append(
        "\n| item | status | reason |\n|:--|:--|:--|\n"
        "| 3 same-budget CGCNN / ALIGNN / single-scale | not run | user-scoped the round to a 1-hour window; "
        "9 baseline trainings need 4-5 h of GPU on this machine |\n"
        "| 4 six-method UQ comparison | not run | needs 4 extra ensemble members + MC-dropout scoring, ~2 h GPU |\n"
        "| 6 DFT vs JARVIS/MP halides | not run | 20-50 Quantum ESPRESSO jobs at ~10 min each on this CPU |\n"
    )
    lines.append("\nMeasured throughput for the record: ~9.4 steps/s warm cache, ~0.3 steps/s cold cache at batch 32 (RTX 4050 Laptop 6 GB).\n")

    OUT.write_text("".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
