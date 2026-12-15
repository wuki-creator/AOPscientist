"""Verify MagAOP-Cell Lean 4 proof receipt, benchmark JSONs, and manuscript integrity (stdlib only)."""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
PROOFS = ROOT / "proofs"
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"

REQUIRED_RESULTS = {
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
    "exp24b_closed_form_dial_results.json",
}


def verify_lean() -> tuple[int, list[str]]:
    proof_specs = [
        ("CRD_RSI_Theorems.lean", "crd_rsi_lean_check.json", 17),
        ("RiskEvidence.lean", "risk_evidence_lean_check.json", 20),
    ]
    total_thms = 0
    hashes: list[str] = []
    for lean_name, receipt_name, expected_n in proof_specs:
        lean_src = PROOFS / lean_name
        receipt = json.loads((PROOFS / receipt_name).read_text(encoding="utf-8"))
        src_hash = sha256(lean_src.read_bytes()).hexdigest()
        assert receipt["passed"], f"Lean proof receipt did not pass: {receipt_name}"
        assert receipt["source_sha256"] == src_hash, (
            f"Lean SHA-256 mismatch for {lean_name}: {src_hash} vs {receipt['source_sha256']}"
        )
        assert all(m.get("severity", 3) > 2 for m in receipt.get("messages", [])), (
            f"Lean receipt contains warnings/errors: {receipt_name}"
        )

        code = re.sub(r"/-.*?-/", "", lean_src.read_text(encoding="utf-8"), flags=re.S)
        code = re.sub(r"--[^\n]*", "", code)
        assert not re.search(r"\b(sorry|admit|axiom)\b", code), (
            f"Forbidden sorry/admit/axiom token in {lean_name}"
        )
        n_thms = len(re.findall(r"\btheorem\s+\w+", code))
        assert n_thms == expected_n, f"Expected {expected_n} theorems in {lean_name}, found {n_thms}"
        total_thms += n_thms
        hashes.append(src_hash)
    assert total_thms == 37, f"Expected 37 total theorems, found {total_thms}"
    return total_thms, hashes


def verify_results() -> int:
    json_files = sorted(RESULTS.glob("*.json"))
    loaded = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in json_files}
    missing = REQUIRED_RESULTS - set(loaded)
    assert not missing, f"Missing archived result files: {sorted(missing)}"

    v1 = loaded["exp10_magaop_cell_results.json"]["summary"]["C3_magaop_evo"]["pcc"]
    v2 = loaded["exp17_magaop_v2_super_results.json"]["summary"]["V2S_3_Prec_RSI2"]["pcc"]
    v25 = loaded["exp23_magaop_v25_results.json"]["curve"]
    assert v25["0.00"]["dPCC"] > v2 > v1, "K562 precision progression invariant failed"
    assert v25["1.00"]["PDS"] > v25["0.65"]["PDS"] > v25["0.00"]["PDS"], "Pareto slider monotonicity failed"

    lodo = loaded["exp18_hepg2_results.json"]["task18c_leave_one_drug_out"]
    assert lodo["magaop_v2_transfer"]["pcc"] > lodo["vanilla_ridge"]["pcc"] and lodo["p_pcc_vs_ridge"] < 1e-6

    g5k = loaded["exp19_genome_scale_results.json"]["results"]["5000"]
    assert g5k["MagAOP_v2_Prec"]["pcc"] > g5k["Linear_BioGraph"]["pcc"], "5,000-gene scaling invariant failed"

    sc = loaded["exp21_scgen_results.json"]["summary"]
    assert sc["SCGen_FullCov_Bimodal"]["edist"] < sc["Diag_MagAOP_v2"]["edist"], "SCGen E-distance invariant failed"

    cf = loaded["exp24b_closed_form_dial_results.json"]
    assert cf["arms"]["CF7_BW_Dial"]["w2_t0"] < 0.01291, "Closed-form W2^2 record invariant failed"
    assert cf["contrasts_vs_v25"]["CF11_BW_vs_Scalar_t1.00"]["p_pcc"] < 1e-5, "Geometric dial vs scalar failed"
    return len(loaded)


def verify_frozen() -> str:
    frozen_path = ROOT / "magaop_cell" / "FROZEN.json"
    assert frozen_path.exists(), f"Missing frozen manifest: {frozen_path}"
    manifest = json.loads(frozen_path.read_text(encoding="utf-8"))
    for fname, expected in manifest["sha256"].items():
        data = (ROOT / "magaop_cell" / fname).read_bytes().replace(b"\r\n", b"\n")
        actual = sha256(data).hexdigest()
        assert actual == expected, f"Frozen model checksum mismatch for {fname}: {actual} vs {expected}"
    return manifest["frozen_at"]


def verify_external() -> int:
    ext = RESULTS / "external"
    required_ext = {
        "cv_k562.json",
        "cv_norman.json",
        "cv_norman_gears.json",
        "cv_adamson.json",
        "cv_adamson_gears.json",
        "cv_rpe1.json",
        "cv_rpe1_shared.json",
        "cv_rpe1_transfer.json",
        "cv_k562_genept.json",
        "cv_k562_genept_shared.json",
        "cv_rpe1_genept.json",
        "cv_rpe1_genept_shared.json",
        "cv_k562_scgpt.json",
        "cv_norman_scgpt.json",
        "stats_all.json",
    }
    present = {p.name for p in ext.glob("*.json")}
    missing = required_ext - present
    assert not missing, f"Missing external validation JSONs: {sorted(missing)}"

    def _load(name: str) -> dict:
        return json.loads((ext / name).read_text(encoding="utf-8"))

    for ds in ("cv_k562.json", "cv_norman.json", "cv_adamson.json", "cv_rpe1.json"):
        s = _load(ds)["summary"]
        assert s["magaop_precision_corsi"]["centered_pearson"] > s["linear"]["centered_pearson"], (
            f"centered_pearson invariant failed on {ds}"
        )
        assert s["magaop_precision_corsi"]["pearson_delta"] > s["linear"]["pearson_delta"], (
            f"pearson_delta invariant failed on {ds}"
        )

    ng = _load("cv_norman_gears.json")["summary"]
    assert ng["magaop_precision_corsi"]["pearson_delta"] > ng["gears"]["pearson_delta"]
    assert ng["magaop_precision_corsi"]["centered_pearson"] > ng["gears"]["centered_pearson"]
    assert ng["magaop_precision_corsi"]["pds"] > ng["gears"]["pds"]

    ag = _load("cv_adamson_gears.json")["summary"]
    assert ag["magaop_precision_corsi"]["pearson_delta"] > ag["gears"]["pearson_delta"]

    rs = _load("cv_rpe1_shared.json")["summary"]["magaop_precision_corsi"]
    rt = _load("cv_rpe1_transfer.json")["summary"]["magaop_precision_corsi"]
    assert rt["pearson_delta"] > rs["pearson_delta"]
    assert rt["centered_pearson"] > rs["centered_pearson"]
    assert rt["pds"] > rs["pds"]

    for ds in ("k562", "rpe1"):
        gp = _load(f"cv_{ds}_genept.json")["summary"]
        gs = _load(f"cv_{ds}_genept_shared.json")["summary"]
        assert gp["magaop_precision_corsi"]["centered_pearson"] > gs["magaop_precision_corsi"]["centered_pearson"]
        assert gp["magaop_precision_corsi"]["centered_pearson"] > gp["linear_transfer"]["centered_pearson"]

    return len(present)


def verify_manuscript() -> int:
    ms = PAPER / "MagAOP_Cell_Manuscript.md"
    supp = PAPER / "MagAOP_Cell_Supplementary.md"
    assert ms.exists(), f"Missing manuscript: {ms}"
    assert supp.exists(), f"Missing supplement: {supp}"
    pdf = PAPER / "MagAOP_Cell_Manuscript.pdf"
    supp_pdf = PAPER / "MagAOP_Cell_Supplementary.pdf"
    assert pdf.exists() and pdf.read_bytes()[:5] == b"%PDF-", f"Missing or invalid PDF: {pdf}"
    assert supp_pdf.exists() and supp_pdf.read_bytes()[:5] == b"%PDF-", f"Missing or invalid Supplement PDF: {supp_pdf}"

    text = ms.read_text(encoding="utf-8")
    supp_text = supp.read_text(encoding="utf-8")
    for doc_text, label in ((text, "Manuscript"), (supp_text, "Supplement")):
        for bad in ("file:///", "C:/Users", "C:\\Users", "/Users/"):
            assert bad not in doc_text, f"{label} contains local absolute path token: {bad}"

    refs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert len(refs) >= 6, f"Expected at least 6 main figure references in manuscript, found {len(refs)}"
    for rel in refs:
        p = (ms.parent / rel).resolve()
        assert p.exists(), f"Broken figure link: {rel}"
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {p}"
    return len(refs)


def main() -> None:
    frozen_at = verify_frozen()
    n_thms, src_hashes = verify_lean()
    n_json = verify_results()
    n_ext = verify_external()
    n_figs = verify_manuscript()
    print(
        f"Verified frozen model ({frozen_at}), Lean 4 receipts ({n_thms} theorems: 17 + 20, "
        f"SHA-256 {src_hashes[0][:10]}... / {src_hashes[1][:10]}...), "
        f"{n_json} archived + {n_ext} external validation JSONs, "
        f"and Nature Methods manuscript + supplement PDFs + {n_figs} verified PNG figures."
    )


if __name__ == "__main__":
    main()
