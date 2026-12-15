"""Build a cross-cell-line transfer field: the measured K562 effect of each perturbation as an input embedding.

Used for the K562 -> RPE1 experiment: when predicting the RPE1 response to knocking down gene g, the
K562 pseudo-bulk effect of the same knock-down (on the K562 read-out panel) is supplied as an extra
input field. Panels need not match because the field is only an embedding of the perturbation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="targets npz of the source cell line (names, y)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-pc", type=int, default=64)
    args = ap.parse_args()
    s = np.load(args.source, allow_pickle=True)
    y = s["y"].astype(np.float64)
    yc = y - y.mean(0)
    U, S, _ = np.linalg.svd(yc, full_matrices=False)  # unsupervised w.r.t. the target cell line
    emb = (U[:, : args.n_pc] * S[: args.n_pc]).astype(np.float32)
    np.savez_compressed(args.out, names=s["names"], embedding=emb)
    print("wrote", args.out, emb.shape)


if __name__ == "__main__":
    main()
