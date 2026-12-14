"""Static annotation similarities for genes indexed by the same hash as MagAOP-Cell."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

LIBRARIES = ("GO_Biological_Process_2021", "GO_Cellular_Component_2021",
             "GO_Molecular_Function_2021")


def gene_kernel(ids, folder):
    """Unit-normalized gene-set memberships, inverse term size in the inner product."""
    index = {k: i for i, k in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError("Duplicate target hashes")
    rows, cols, weights = [], [], []
    provenance = {}
    term = 0
    for library in LIBRARIES:
        path = Path(folder) / (library + ".gmt")
        raw = path.read_bytes()
        lines = raw.decode("utf8").splitlines()
        if not lines or any("(GO:" not in line.split("\t")[0] for line in lines):
            raise ValueError("Expected Enrichr GO term records")
        provenance[path.name] = dict(sha256=hashlib.sha256(raw).hexdigest(), lines=len(lines))
        for line in lines:
            genes = set(line.split("\t")[2:]) - {""}
            if not 2 <= len(genes) <= 500:
                continue
            for gene in sorted(genes):
                key = hashlib.sha256(("rsi-k562-v1|" + gene).encode()).hexdigest()
                if key in index:
                    rows.append(index[key])
                    cols.append(term)
                    weights.append(len(genes) ** -0.5)
            term += 1
    x = sparse.csr_matrix((weights, (rows, cols)), shape=(len(ids), term))
    k = (x @ x.T).toarray()
    scale = np.sqrt(np.diag(k))
    provenance["matched"] = int(np.sum(scale > 0))
    if not provenance["matched"]:
        raise ValueError("No matched annotations")
    scale[scale == 0] = 1
    k /= scale[:, None] * scale[None, :]
    np.fill_diagonal(k, 1.0)  # Unannotated genes have unique orthogonal indicators.
    return k, provenance


def component_folds(ids, kernel, threshold=0.5, folds=5):
    """Keep all gene pairs with similarity >= threshold together, including transitive links."""
    count, labels = connected_components(sparse.csr_matrix(kernel >= threshold), directed=False)
    if count < folds:
        raise ValueError("Too few independent components")
    components = [np.flatnonzero(labels == j) for j in range(count)]
    components.sort(key=lambda c: (-len(c), min(ids[c])))
    loads = np.zeros(folds, int)
    assignment = np.empty(len(ids), int)
    for indices in components:
        f = np.argmin(loads)
        loads[f] += len(indices)
        assignment[indices] = f
    splits = [(np.flatnonzero(assignment != f), np.flatnonzero(assignment == f)) for f in range(folds)]
    return splits, labels
