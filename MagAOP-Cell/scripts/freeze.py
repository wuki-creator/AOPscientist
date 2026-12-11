"""Write / check the pre-registration receipt that freezes the MagAOP-Cell code before external validation.

`python scripts/freeze.py --write` records SHA-256 hashes of every module in `magaop_cell/` (except this
receipt) together with the list of external datasets that had NOT been touched at freeze time.
`python scripts/freeze.py` re-hashes the package and fails if any model file changed afterwards.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "magaop_cell"
RECEIPT = PKG / "FROZEN.json"
# evaluation-only modules may evolve without touching the model
MODEL_FILES = ("aop_ising.py", "losses.py", "model.py", "rsi.py", "trainer.py")


def digest() -> dict[str, str]:
    return {f: hashlib.sha256((PKG / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in MODEL_FILES}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if args.write:
        RECEIPT.write_text(json.dumps(dict(
            frozen_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            primary_output="precision_corsi",
            external_datasets_untouched=["Norman2019 (K562 CRISPRa, singles + pairs)",
                                         "Adamson2016 (K562 CRISPRi UPR screen)",
                                         "Replogle2022 RPE1 essential (CRISPRi)"],
            protocol="5-fold hash-ordered CV over perturbations; epochs=95; backbone=vae; no tuning on external data",
            sha256=digest()), indent=2))
        print("wrote", RECEIPT)
        return
    rec = json.loads(RECEIPT.read_text())
    bad = [f for f, h in digest().items() if rec["sha256"].get(f) != h]
    if bad:
        sys.exit(f"FROZEN CHECK FAILED: modified after freeze: {bad}")
    print("frozen model code intact:", rec["frozen_at"])


if __name__ == "__main__":
    main()
