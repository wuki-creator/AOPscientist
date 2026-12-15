"""Build a perturbation-level input field from pre-computed per-gene foundation-model embeddings."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gene-emb", type=Path, required=True, help="npz(genes, emb) per-gene embeddings")
    ap.add_argument("--targets", type=Path, required=True, help="targets npz containing `names`")
    ap.add_argument("--sep", default="_")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ge = np.load(args.gene_emb, allow_pickle=True)
    ge_genes, ge_emb = ge["genes"], ge["emb"].astype(np.float32)
    emb_map = {str(g): ge_emb[i] for i, g in enumerate(ge_genes)}
    t = np.load(args.targets, allow_pickle=True)
    t_names = t["names"]

    kept_names, kept_emb = [], []
    for raw in t_names:
        name = str(raw)
        parts = [p for p in name.split(args.sep) if p]
        if parts and all(p in emb_map for p in parts):
            kept_names.append(name)
            kept_emb.append(np.mean([emb_map[p] for p in parts], axis=0))

    emb_arr = np.asarray(kept_emb, dtype=np.float32)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, names=np.array(kept_names), embedding=emb_arr)
    print(f"wrote {args.out}: {len(kept_names)}/{len(t['names'])} perturbations, shape={emb_arr.shape}")


if __name__ == "__main__":
    main()
