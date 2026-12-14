"""Recompute results from per-target tables and check the linked analysis files."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark_control import SCORES, summarize
from download_annotations import CHECKSUMS

ROOT = Path(__file__).resolve().parents[1]


def check(value, label):
    if not value:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf8", newline="") as source:
        return list(csv.DictReader(source))


def verify(folder, name):
    path = folder / (name + ".csv")
    report = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    meta = report["source"]
    check(meta["builder"] == digest(ROOT / "scripts/prepare_control.py"), "builder changed")
    for key, expected in report["hashes"].items():
        dest = (folder if key == path.name else ROOT / ("scripts" if key == "benchmark_control.py" else "magaop_cell"))
        check(digest(dest / key) == expected, f"{key} changed")
    if "ontology" in meta:
        for lib, expected in CHECKSUMS.items():
            check(meta["ontology"][lib + ".gmt"]["sha256"] == expected, lib)
    rows = read(path)
    check(len(rows) == len({r["target_sha256"] for r in rows}) == report["scored"], "coverage")
    check(sum(int(r["n_evaluation"]) for r in rows) == report["scored_cells"], "cell count")
    folds = np.array([int(r["fold"]) for r in rows])
    groups = np.array([int(r["group"]) for r in rows])
    check(set(folds) == set(range(5)), "fold count")
    check(len(set(zip(folds, groups))) == len(set(groups)), "component overlap")
    if "threshold" in meta:
        check(max(f["max_similarity"] for f in report["fits"]) < meta["threshold"], "similarity")
    data = {}
    for method in report["means"]:
        values = np.array([[float(r.get(method + "_" + s, 0)) for s in SCORES] for r in rows])
        check(np.isfinite(values).all() and (np.abs(values[:, :2]) <= 1).all()
              and (values[:, 2:] >= 0).all(), "metrics")
        data[method] = values
    check({"stack", "mean", "permuted", "linear_stack", "ridge"} <= set(data), "missing methods")
    recalculated = summarize(data, folds, groups if "threshold" in meta else None)
    for method, means in recalculated["means"].items():
        for key, value in means.items():
            if value is not None:
                np.testing.assert_allclose(value, report["means"][method][key], atol=1e-9)
    for method, comparisons in recalculated["stack_minus"].items():
        for key, estimates in comparisons.items():
            for stat, value in estimates.items():
                np.testing.assert_allclose(value, report["stack_minus"][method][key][stat], atol=1e-9)
    print(name, "verified", len(rows))
    return {r["target_sha256"]: int(r["fold"]) for r in rows}


def verify_historical(folder):
    from benchmark_control import interval
    info = json.loads((folder / "historic.json").read_text(encoding="utf8"))
    check(digest(ROOT / "scripts/compare_archive.py") == info["script_sha256"], "archive script changed")
    rows = read(folder / "historic.csv")
    by_seed = []
    ids = None
    for seed in info["seeds"]:
        panel = [r for r in rows if int(r["seed"]) == seed]
        keys = [r["target_sha256"] for r in panel]
        check(len(keys) == len(set(keys)) == 367 and (ids is None or keys == ids), "historical alignment")
        ids = keys
        by_seed.append(np.array([[float(r[c]) for c in info["columns"]] for r in panel]))
    avg = np.mean(by_seed, axis=0)
    np.testing.assert_allclose(avg.mean(0), [info["means"][k] for k in info["columns"]])
    delta = avg[:, -2:] - avg[:, :2]
    np.testing.assert_allclose(interval(delta), info["intervals"])
    np.testing.assert_allclose(delta.mean(0), info["paired_delta"])
    check(round(avg[:, 0].mean(), 5) == 0.35723 and len(rows) == 5 * 367, "archived score")
    print("historic verified", len(ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--include-rpe1", action="store_true")
    parser.add_argument("--skip-historical", action="store_true", help="Only verify the new cross-validation runs")
    args = parser.parse_args()
    for prefix in ["pooled", "shifted"] + (["rpe1"] if args.include_rpe1 else []):
        ref = verify(args.folder, prefix + "_joint")
        for kind in ("go", "ctrl", "groups"):
            membership = verify(args.folder, prefix + "_" + kind)
            check(ref.keys() == membership.keys(), "target coverage differs")
            if kind != "groups":
                check(ref == membership, "inconsistent ablation folds")
    if not args.skip_historical:
        verify_historical(args.folder)
