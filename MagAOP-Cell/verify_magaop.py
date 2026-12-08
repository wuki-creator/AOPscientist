"""Verify MagAOP-Cell archived Lean 4 proof receipt and benchmark JSONs using Python stdlib only."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROOFS = ROOT / "proofs"
RESULTS = ROOT / "results"


def main() -> None:
    lean_src = PROOFS / "CRD_RSI_Theorems.lean"
    receipt = json.loads((PROOFS / "crd_rsi_lean_check.json").read_text(encoding="utf-8"))
    src_hash = sha256(lean_src.read_bytes()).hexdigest()
    assert receipt["passed"], "Lean proof receipt did not pass"
    assert receipt["source_sha256"] == src_hash, (
        f"Lean source SHA-256 mismatch: file={src_hash} vs receipt={receipt['source_sha256']}"
    )
    # Count theorem declarations in CRD_RSI_Theorems.lean (17 new theorems complementing 20 in RiskEvidence.lean)
    thm_lines = [
        line for line in lean_src.read_text(encoding="utf-8").splitlines()
        if line.lstrip().startswith("theorem ")
    ]
    assert len(thm_lines) == 17, f"Expected 17 theorem declarations, found {len(thm_lines)}"

    # Verify archived K562 benchmark JSON receipts exist and are valid JSON
    required_results = [
        "exp10_magaop_cell_results.json",
        "exp11_bio_discovery_results.json",
        "exp12_llm_literature_novelty.json",
        "exp13_sota_backbone_results.json",
        "exp14_magaop_ablation_results.json",
        "exp17_magaop_v2_super_results.json",
        "exp18_hepg2_results.json",
        "exp19_genome_scale_results.json",
        "exp20_silent_gene_rescue_results.json",
        "exp21_scgen_results.json",
        "exp22_pareto_slider_results.json",
        "exp23_magaop_v25_results.json",
    ]
    loaded = {}
    for fname in required_results:
        p = RESULTS / fname
        assert p.exists(), f"Missing archived result file: {p}"
        loaded[fname] = json.loads(p.read_text(encoding="utf-8"))

    v2 = loaded["exp17_magaop_v2_super_results.json"]["summary"]
    v25 = loaded["exp23_magaop_v25_results.json"]["curve"]
    assert v25["0.00"]["dPCC"] > v2["V2S_3_Prec_RSI2"]["pcc"] > loaded["exp10_magaop_cell_results.json"]["summary"]["C3_magaop_evo"]["pcc"]

    # Verify manuscript and all 9 figures exist with relative links only
    ms = ROOT / "paper" / "MagAOP_Cell_Manuscript.md"
    assert ms.exists(), f"Missing manuscript: {ms}"
    ms_text = ms.read_text(encoding="utf-8")
    assert "file:///" not in ms_text and "C:/Users" not in ms_text, "Manuscript contains local absolute paths"
    figs = sorted((ROOT / "paper" / "figures").glob("fig*.png"))
    assert len(figs) == 9, f"Expected 9 manuscript figures, found {len(figs)}"

    print(
        f"Verified Lean 4 receipt ({len(thm_lines)} new theorems, SHA-256 {src_hash[:12]}...), "
        f"{len(required_results)} archived K562 benchmark receipts, and manuscript + {len(figs)} figures."
    )


if __name__ == "__main__":
    main()
