"""Evaluate a round-2 checkpoint on the held-out test indices of one fold.

Writes a JSON with per-point predictions (DER parameters, raw DER sigma, optional
MC-dropout sigma) plus MAE/RMSE, so every downstream table (items 2, 3, 4) is
computed from the same artifact.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import importlib.util  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "crystal_gnn"))

from crystal_gnn.data.dataset import MultiScaleCollate, MultiScaleDataset  # noqa: E402

_spec = importlib.util.spec_from_file_location("cg_train", REPO / "crystal_gnn" / "scripts" / "train.py")
_cg_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cg_train)
_build_model = _cg_train._build_model
load_data = _cg_train.load_data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--ws", required=True, help="workspace dir with data/raw and data/splits")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mc-dropout", type=int, default=0, help="T MC-dropout passes (0 = disabled)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    ws = Path(args.ws).resolve()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    device = args.device if torch.cuda.is_available() else "cpu"

    structures, labels = load_data(str(ws / "data" / "raw"))
    dataset = MultiScaleDataset(
        structures=structures,
        labels=labels,
        radii=cfg["model"].get("radii", [4.0, 6.0, 8.0]),
        target=cfg["data"]["target"],
        cache_dir=str(ws / cfg["data"]["cache_dir"]),
        max_neighbors=cfg["data"]["max_neighbors"],
    )

    splits = json.loads((ws / "data" / "splits" / "soap_loco.json").read_text())["splits"]
    mapping = dataset.orig_to_dataset_idx
    test_idx = [mapping[i] for i in splits[args.fold]["test"] if i in mapping]

    subset = torch.utils.data.Subset(dataset, test_idx)
    loader = torch.utils.data.DataLoader(
        subset, batch_size=args.batch_size, shuffle=False, collate_fn=MultiScaleCollate(), num_workers=0
    )

    model = _build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    use_der = bool(cfg["model"].get("use_der"))

    ids, ys, mus, vs, alphas, betas, mc_means, mc_stds = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for b1, b2, b3, y, batch_ids in loader:
            b1, b2, b3, y = b1.to(device), b2.to(device), b3.to(device), y.to(device)
            out = model(b1, b2, b3)
            if use_der:
                mu, v, alpha, beta = [o.detach().cpu().numpy().reshape(-1) for o in out]
            else:
                mu = out.detach().cpu().numpy().reshape(-1)
                v = alpha = beta = np.zeros_like(mu)
            ids.extend(batch_ids)
            ys.extend(y.detach().cpu().numpy().reshape(-1).tolist())
            mus.extend(mu.tolist())
            vs.extend(v.tolist())
            alphas.extend(alpha.tolist())
            betas.extend(beta.tolist())

            if args.mc_dropout > 0:
                model.train()  # dropout active by design
                samples = []
                for _ in range(args.mc_dropout):
                    out_mc = model(b1, b2, b3)
                    m = out_mc[0] if use_der else out_mc
                    samples.append(m.detach().cpu().numpy().reshape(-1))
                model.eval()
                samples = np.stack(samples, axis=0)
                mc_means.extend(samples.mean(axis=0).tolist())
                mc_stds.extend(samples.std(axis=0, ddof=1).tolist())

    y_arr = np.asarray(ys, dtype=float)
    mu_arr = np.asarray(mus, dtype=float)
    alpha_arr = np.asarray(alphas, dtype=float)
    beta_arr = np.asarray(betas, dtype=float)
    v_arr = np.asarray(vs, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_der = np.sqrt(np.where((alpha_arr > 1.01) & (v_arr > 0), beta_arr / (v_arr * (alpha_arr - 1.0)), np.nan))

    payload = {
        "ckpt": str(args.ckpt),
        "fold": args.fold,
        "n_test": len(ids),
        "best_val_mae": float(ckpt.get("best_val_mae", float("nan"))),
        "epochs_trained": int(ckpt.get("epoch", -1)) + 1,
        "mae": float(np.mean(np.abs(y_arr - mu_arr))),
        "rmse": float(np.sqrt(np.mean((y_arr - mu_arr) ** 2))),
        "ids": ids,
        "y_true": y_arr.tolist(),
        "mu": mu_arr.tolist(),
        "v": v_arr.tolist(),
        "alpha": alpha_arr.tolist(),
        "beta": beta_arr.tolist(),
        "sigma_der": np.where(np.isfinite(sigma_der), sigma_der, 0.0).tolist(),
        "mc_mean": mc_means,
        "mc_std": mc_stds,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[eval] fold={args.fold} n={len(ids)} mae={payload['mae']:.4f} rmse={payload['rmse']:.4f} -> {out_path}")


if __name__ == "__main__":
    main()
