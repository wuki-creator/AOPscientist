"""Replay the five historical training partitions and compare against archived target scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from benchmark_control import control_stack, interval, metrics, ontology

SEEDS = (0, 1, 2, 3, 42)


def compare(cache, go_dir, out, archive=None, historical_csv=None):
    with np.load(cache, allow_pickle=False) as data:
        ids, y, cis = (data[k] for k in ("ids", "y", "cis"))
        meta = json.loads(str(data["meta"]))
        kernels = {k: data[k] for k in ("within", "adjusted")}
    if meta["screen"] != "k562" or meta["test_batches"] or len(ids) != 1835:
        raise ValueError("Expected the pooled K562 essential screen")
    k, sources = ontology.gene_kernel(ids, go_dir)
    kernels.update(ontology=k, combined=0.5 * k + 0.25 * (kernels["within"] + kernels["adjusted"]))
    if archive:
        with np.load(archive / "k562_rich_features_v2.npz", allow_pickle=False) as old:
            np.testing.assert_array_equal(ids, old["ids"])
    else:
        with historical_csv.open(encoding="utf8") as f:
            reference = list(csv.DictReader(f))
    rows, per_seed, per_target = [], {}, []
    for seed in SEEDS:
        train, _, _, test = metrics.make_sealed_split(ids, seed)
        if archive:
            with np.load(archive / f"exp23_seed_{seed}.npz", allow_pickle=False) as a:
                previous = a["m_0.00"][:, :2]
        else:
            ref = [row for row in reference if int(row["seed"]) == seed]
            np.testing.assert_array_equal([row["target_sha256"] for row in ref], ids[test])
            previous = np.array([[float(row[k]) for k in ("v25_pcc", "v25_mae")] for row in ref])
        if previous.shape != (len(test), 2) or not np.isfinite(previous).all():
            raise ValueError("Bad historical scores")
        pred, _ = control_stack.fit_stack(kernels, train, test, y[train], cis[train])
        panels = [previous] + [metrics.per_target_metrics(pred[m], y[test], cis[test])[:, :2]
                               for m in ("ridge", "linear_stack", "stack")]
        scores = np.column_stack(panels)
        per_seed[seed] = scores.mean(0).tolist()
        per_target.append(scores)
        rows.extend([[seed, key, *s] for key, s in zip(ids[test], scores)])
        print(seed, per_seed[seed], flush=True)
    values = np.mean(per_target, axis=0)
    if round(values[:, 0].mean(), 5) != 0.35723 or round(values[:, 1].mean(), 5) != 0.07055:
        raise ValueError("Historical means disagree with exp23")
    cols = [m + "_" + metric for m in ("v25", "ridge", "linear_stack", "stack")
            for metric in ("pcc", "mae")]
    delta = values[:, -2:] - values[:, :2]
    report = dict(ontology=sources, targets=len(test), train=len(train), seeds=SEEDS, columns=cols,
                  seed_means=per_seed, means=dict(zip(cols, values.mean(0).tolist())),
                  paired_delta=delta.mean(0).tolist(), intervals=interval(delta).tolist(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out.parent.mkdir(exist_ok=True, parents=True)
    with open(str(out) + ".csv", "w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "target_sha256", *cols])
        writer.writerows(rows)
    Path(str(out) + ".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("go_dir", type=Path)
    p.add_argument("out", type=Path)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--archive", type=Path, help="Original experiment directory containing five v2.5 NPZs")
    choice.add_argument("--historical-csv", type=Path, help="Use the accompanying per-target v2.5 scores")
    compare(**vars(p.parse_args()))
