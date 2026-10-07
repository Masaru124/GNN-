#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate paper figures for paper/matscreen_ai_paper.tex from committed
artifacts. Run from repository root:  python paper/make_figures.py"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOCO = ROOT / "materials-screening-ai" / "research" / "loco_cross_conformal"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "font.family": "serif",
})


def load(p: pathlib.Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def basic_bootstrap(vals, nboot=2000, alpha=0.05, seed=42):
    vals = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    means = [float(np.mean(rng.choice(vals, size=len(vals), replace=True)))
             for _ in range(nboot)]
    return (float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


# --------------------------------------------------------------------------- #
# Fig. 1: system architecture (block diagram)                                  #
# --------------------------------------------------------------------------- #
def fig_architecture() -> None:
    # Sized close to its final print width (0.92\textwidth) so fonts and
    # boxes keep their intended ratio instead of text overflowing on scale-up.
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eaf2fb", ec="#20456e", fs=8.0, lw=0.9):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.6,rounding_size=1.5",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, zorder=3, linespacing=1.15)

    def arrow(x1, y1, x2, y2, style="-|>", color="#20456e"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                     mutation_scale=7, lw=0.9, color=color,
                                     zorder=1))

    # model row
    box(1, 68, 17, 20, "Crystal graph\n$G=(V,E)$\n+cutoffs $r$")
    box(23, 74, 20, 8, "NNConv 4 $\\AA$", fc="#ffffff")
    box(23, 64, 20, 8, "NNConv 6 $\\AA$", fc="#ffffff")
    box(23, 54, 20, 8, "NNConv 8 $\\AA$", fc="#ffffff")
    box(48, 64, 21, 20, "ScaleFusion\ncross-attention")
    box(74, 64, 24, 20, "DER head\nNIG posterior\n$(\\gamma,\\nu,\\alpha,\\beta)$")
    arrow(18.5, 78, 23, 78)
    arrow(18.5, 76, 23, 68)
    arrow(18.5, 74, 23, 58)
    arrow(43.5, 78, 48, 76)
    arrow(43.5, 68, 48, 72)
    arrow(43.5, 58, 48, 68)
    arrow(69.5, 74, 74, 74)

    box(48, 36, 21, 13, "Split-conformal\n$\\hat q$ (nested LOFO,\ndistance-bin)")
    box(74, 36, 24, 13, "$\\hat y \\pm \\hat q\\,\\sigma$\ncalibrated interval")
    arrow(86, 64, 86, 49)
    arrow(69.5, 42, 74, 42)

    # pipeline row
    y0 = 10
    steps = [
        (1, "Constraint\nparsing"),
        (17.5, "Scaffold\ngeneration"),
        (34, "Charge\nneutrality"),
        (50.5, "Tier-1 GNN\nPromote/Hold/\nExclude"),
        (67, "Tier-2\nCHGNet+MACE"),
        (83.5, "Tier-3\nQuantum\nESPRESSO"),
    ]
    for x, t in steps:
        box(x, y0, 15.5, 15, t, fc="#fdf3e6", ec="#8a5a12", fs=6.8)
    for i in range(len(steps) - 1):
        arrow(steps[i][0] + 15.5, y0 + 7.5, steps[i + 1][0], y0 + 7.5)

    ax.text(50, 97, "(a) Multi-scale evidential predictor",
            ha="center", fontsize=9.5, style="italic")
    ax.text(50, 30, "(b) Five-stage screening pipeline leading to the Quantum ESPRESSO tier",
            ha="center", fontsize=9.5, style="italic")
    fig.savefig(OUT / "fig_arch.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 2: per-fold LOCO MAE with mean cluster-bootstrap CI                     #
# --------------------------------------------------------------------------- #
def fig_mae(cc: dict) -> None:
    folds = cc["per_fold"]
    maes = np.array([f["test_mae_eV_per_atom"] for f in folds])
    ids = [f["cluster"] for f in folds]
    lo, hi = basic_bootstrap(maes)
    mean = float(np.mean(maes))

    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    ax.bar([str(i) for i in ids], maes, color="#3b6ea5", width=0.68)
    ax.axhspan(lo, hi, color="#d1495b", alpha=0.16, zorder=0)
    ax.axhline(mean, color="#d1495b", lw=1.0, ls="--",
               label=f"mean {mean:.4f} [{lo:.4f}, {hi:.4f}]")
    ax.set_xlabel("held-out cluster fold")
    ax.set_ylabel("MAE (eV/atom)")
    ax.set_ylim(0, 0.145)
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "fig_mae.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 3: coverage and interval width across q variants                        #
# --------------------------------------------------------------------------- #
def fig_coverage(cc: dict, diag: dict, dq: dict) -> None:
    nested = cc["nested_lofo_result"]
    dist = dq["nested_distance_bin_q"]
    shipped = diag["coverage"]
    names = ["shipped\n$q=1.0254$", "nested LOFO\n$q$ (primary)",
             "distance-bin\n$q$ (nested)"]
    pooled = [shipped["pooled_coverage_at_shipped_q"],
              nested["pooled_coverage"], dist["pooled_cov"]]
    macro = [shipped["macro_coverage_at_shipped_q"],
             nested["macro_coverage"], dist["macro_cov"]]
    width = [diag["q_variants"]["shipped_q_1p0254"]["median_half_width_eV"],
             nested["median_half_width_eV"], dist["median_half_width_eV"]]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    ax.bar(x - 0.19, pooled, 0.36, label="pooled", color="#3b6ea5")
    ax.bar(x + 0.19, macro, 0.36, label="macro", color="#8fb3d9")
    ax.axhline(0.9, color="#666666", lw=0.8, ls=":", label="90% target")
    for i, v in enumerate(pooled):
        ax.text(i - 0.19, v + 0.015, f"{v:.3f}", ha="center", fontsize=6)
    for i, v in enumerate(macro):
        ax.text(i + 0.19, v + 0.015, f"{v:.3f}", ha="center", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.55, 1.02)
    ax.set_ylabel("empirical coverage")
    ax.spines[["top"]].set_visible(False)
    ax2 = ax.twinx()
    ax2.plot(x, width, marker="o", color="#d1495b", lw=1.1, ms=4,
             label="median half-width")
    for i, v in enumerate(width):
        ax2.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=6,
                 color="#d1495b")
    ax2.set_ylabel("median half-width (eV/atom)", color="#d1495b")
    ax2.tick_params(axis="y", colors="#d1495b")
    ax2.set_ylim(0.05, 0.24)
    ax2.spines[["top"]].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="lower right",
              fontsize=6.3)
    fig.savefig(OUT / "fig_coverage.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 4: selective-prediction curve (sigma-ranked)                            #
# --------------------------------------------------------------------------- #
def _sel_curve(y, mu, sg, fracs):
    """MAE on the fraction f of points with the smallest sigma."""
    n = len(y)
    order = np.argsort(sg, kind="stable")
    out = []
    for f in fracs:
        k = max(1, int(np.ceil(f * n)))
        idx = order[:k]
        out.append(float(np.mean(np.abs(y[idx] - mu[idx]))))
    return out


def fig_selective() -> None:
    fracs = np.arange(0.05, 1.001, 0.05)
    pooled_y, pooled_m, pooled_s = [], [], []
    fig, ax = plt.subplots(figsize=(3.5, 2.15))
    for npz in sorted(LOCO.glob("fold*_scores.npz")):
        z = np.load(npz)
        y, mu, sg = z["target"], z["mu"], z["sigma"]
        ax.plot(fracs, _sel_curve(y, mu, sg, fracs), lw=0.6,
                color="#3b6ea5", alpha=0.45)
        pooled_y.append(y); pooled_m.append(mu); pooled_s.append(sg)
    y = np.concatenate(pooled_y); mu = np.concatenate(pooled_m)
    sg = np.concatenate(pooled_s)
    ax.plot(fracs, _sel_curve(y, mu, sg, fracs), lw=1.6, color="#d1495b",
            label="pooled (n = 48,998)")
    ax.set_xlabel("fraction retained (smallest $\\sigma$ first)")
    ax.set_ylabel("MAE (eV/atom)")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "fig_selective.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig. 5: retrospective screening simulation, pooled counts to 90% recall      #
# --------------------------------------------------------------------------- #
def fig_screening() -> None:
    sim = load(ROOT / "research" / "benchmarks" / "screening_simulation.json")
    strats = ["random", "point", "sigma_gate", "interval_shipped_q",
              "interval_nested_lofo_q", "interval_distance_bin_q"]
    labels = ["random", "point", "$\\sigma$-gate",
              "int-shipped", "int-nested", "int-dist"]
    wins = ["W1", "W2", "W3"]
    wlab = {"W1": r"$|E_f|\in[1.2,1.6]$",
            "W2": r"$|E_f|\in[2.0,2.4]$",
            "W3": r"$E_f\leq-2.0$"}
    colors = ["#b0b0b0", "#3b6ea5", "#d1495b", "#e0a458", "#5aa469", "#7e6fb8"]

    x = np.arange(len(wins))
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    width = 0.13
    for j, (s, lab) in enumerate(zip(strats, labels)):
        vals = [sim["primary"][w]["pooled"][s]["r90"]["est"] for w in wins]
        ax.bar(x + (j - 2.5) * width, vals, width, label=lab, color=colors[j])
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([wlab[w] for w in wins])
    ax.set_ylabel("expensive evals to 90% recall (log)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, fontsize=6.2, loc="upper center",
              bbox_to_anchor=(0.5, 1.02))
    fig.savefig(OUT / "fig_screening.pdf")
    plt.close(fig)


def main() -> None:
    cc = load(LOCO / "cross_conformal_summary.json")
    diag = load(LOCO / "diagnostics.json")
    dq = load(LOCO / "distance_q.json")
    fig_architecture()
    fig_mae(cc)
    fig_coverage(cc, diag, dq)
    fig_selective()
    fig_screening()
    for f in sorted(OUT.glob("*.pdf")):
        print("wrote", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
