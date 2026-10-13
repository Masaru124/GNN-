"""Build a train.py-compatible workspace from an external dataset (MatUQ or matbench).

Writes, under --out:
  data/raw/mp_structures.json.gz   [{"material_id": ..., "structure": {pmg dict}}]
  data/raw/mp_labels.csv           material_id, formation_energy_per_atom, band_gap,
                                   crystal_system, nelements, <extra numeric columns>
  data/splits/soap_loco.json       {"splits": [{"train": [...], "val": [...], "test": [...]}]}
  provenance.json                  what was built, from where, index map checksum

The split file uses positional indices into the structures list (the same convention as
crystal_gnn/data/splits/*.json). train.py maps them through dataset.orig_to_dataset_idx.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

from pymatgen.core import Structure


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", text)


def _write_workspace(out: Path, ids, structs, targets, extra_cols, splits) -> None:
    raw = out / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (out / "data" / "splits").mkdir(parents=True, exist_ok=True)

    with gzip.open(raw / "mp_structures.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(
            [{"material_id": mid, "structure": s} for mid, s in zip(ids, structs)],
            fh,
        )

    fields = ["material_id", "formation_energy_per_atom", "band_gap", "crystal_system", "nelements"] + list(extra_cols)
    with (raw / "mp_labels.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for mid, tgt in zip(ids, targets):
            row = {"material_id": mid, "formation_energy_per_atom": repr(float(tgt)), "band_gap": "nan", "crystal_system": "unknown", "nelements": "1"}
            writer.writerow(row)

    with (out / "data" / "splits" / "soap_loco.json").open("w", encoding="utf-8") as fh:
        json.dump({"splits": splits}, fh)

    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    provenance = {
        "n_structures": len(ids),
        "n_splits": len(splits),
        "split_sizes": [{"train": len(s["train"]), "val": len(s["val"]), "test": len(s["test"])} for s in splits],
        "ids_sha256": digest,
        "target_column": "formation_energy_per_atom",
    }
    with (out / "provenance.json").open("w", encoding="utf-8") as fh:
        json.dump(provenance, fh, indent=2)


def build_matuq(dataset: str, matuq_root: Path, out: Path, split_stem: str) -> None:
    data_dir = matuq_root / "data" / dataset
    target_file = data_dir / "targets.csv"

    rows = []
    with target_file.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row:
                continue
            rows.append((int(float(row[0])), float(row[1])))
    rows.sort(key=lambda r: r[0])
    ids = [str(i) for i, _ in rows]
    targets = [t for _, t in rows]

    structs = []
    kept_ids = []
    kept_targets = []
    for mid, tgt in zip(ids, targets):
        cif = data_dir / f"{mid}.cif"
        if not cif.exists():
            continue
        try:
            structs.append(Structure.from_file(str(cif)).as_dict())
        except Exception as exc:  # noqa: BLE001
            print(f"[build] skip {mid}: {exc}")
            continue
        kept_ids.append(mid)
        kept_targets.append(tgt)
    pos = {mid: i for i, mid in enumerate(kept_ids)}

    fold_root = matuq_root / "folds" / f"{dataset}_folds"
    test = json.load((fold_root / "test" / f"{split_stem}_test.json").open())
    train = json.load((fold_root / "train" / f"{split_stem}_train.json").open())
    val = json.load((fold_root / "val" / f"{split_stem}_val.json").open())

    splits = []
    for key in sorted(test, key=lambda k: int(k)):
        splits.append({
            "train": [pos[str(i)] for i in train[key] if str(i) in pos],
            "val": [pos[str(i)] for i in val[key] if str(i) in pos],
            "test": [pos[str(i)] for i in test[key] if str(i) in pos],
        })

    _write_workspace(out, kept_ids, structs, kept_targets, {}, splits)
    print(f"[build] matuq/{dataset}: {len(kept_ids)} structures, {len(splits)} folds -> {out}")


def build_matbench(task_name: str, out: Path, max_structures: int | None = None) -> None:
    from matbench.bench import MatbenchBenchmark

    mb = MatbenchBenchmark(autoload=False)
    task = mb.tasks_map[task_name]
    task.load()

    targets_by_id: dict[str, float] = {}
    structs_by_id: dict[str, object] = {}
    fold_ids: list[dict[str, list[str]]] = []
    for fold in range(5):
        tr, va = task.get_train_and_val_data(fold)
        te_struct, te_target = task.get_test_data(fold, as_type="tuple", include_target=True)
        for mid in te_struct.index:
            targets_by_id[str(mid)] = float(te_target.loc[mid])
            structs_by_id[str(mid)] = te_struct.loc[mid]
        fold_ids.append({"train": [str(x) for x in tr.index], "val": [str(x) for x in va.index], "test": [str(x) for x in te_struct.index]})

    ordered = sorted(targets_by_id)
    if max_structures is not None:
        ordered = ordered[:max_structures]
    keep = set(ordered)
    ids = ordered
    pos = {mid: i for i, mid in enumerate(ids)}

    structs = []
    targets = []
    for mid in ids:
        s = structs_by_id[mid]
        structs.append(s.as_dict() if hasattr(s, "as_dict") else dict(s))
        targets.append(targets_by_id[mid])

    splits = []
    for parts in fold_ids:
        fold_split = {part: [pos[m] for m in vals if m in pos] for part, vals in parts.items()}
        if set(fold_split["val"]) == set(fold_split["train"]):
            # matbench returns the same index set for train and val; the model is
            # expected to carve its own validation data. Deterministic 80/20
            # carve-out of the outer training set (protocol item 2, inner CV).
            import numpy as np

            rng = np.random.default_rng(42)
            order = rng.permutation(fold_split["train"])
            n_val = max(1, int(0.2 * len(order)))
            fold_split["val"] = [int(i) for i in order[:n_val]]
            fold_split["train"] = [int(i) for i in order[n_val:]]
        splits.append(fold_split)

    _write_workspace(out, ids, structs, targets, {}, splits)
    print(f"[build] {task_name}: {len(ids)} structures, {len(splits)} folds -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["matuq", "matbench"], required=True)
    parser.add_argument("--dataset", required=True, help="MatUQ dataset dir name or matbench task name")
    parser.add_argument("--matuq-root", default="scratch/MatUQ")
    parser.add_argument("--split-stem", default=None, help="MatUQ split file stem, e.g. SOAP_perovskites_LOCO_target_clusters5")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-structures", type=int, default=None)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.source == "matuq":
        if not args.split_stem:
            raise SystemExit("--split-stem required for MatUQ")
        build_matuq(args.dataset, Path(args.matuq_root), out, args.split_stem)
    else:
        build_matbench(args.dataset, out, args.max_structures)


if __name__ == "__main__":
    main()
