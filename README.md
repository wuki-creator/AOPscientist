# AOPscientist

**Decomposing adverse outcome pathways into questions a virtual cell can answer**

[Read the paper (PDF)](paper/AOP_Virtual_Cell.pdf) · [Editable manuscript (Word)](paper/AOP_Virtual_Cell.docx) · [Manuscript source with TeX equations](paper/manuscript.txt)

The paper tests how much of a registered adverse outcome pathway can be investigated with available expression and functional measurements. The code covers directed retrieval of key event relationships (KERs), single-cell response prediction, training with synthetic response labels, evidence review, and formal verification of the stated mathematical guarantees.

## Equations in the paper

| Equations | Interpretation | Implementation |
| --- | --- | --- |
| 1–4 | Retrieve an AOP and ordered events, train on a mixture of measured and teacher labels, decode expression changes, and generate count profiles for scoring | [Graph solver](research/AOP/十案例复验/solve_cases.py) · [Student and teacher comparison](research/AOP/RSI形式验证/experiment.py) |
| 5–10 | Relate label error to teacher bias and shared errors, characterize the optimal mixture, and specify descent and model promotion criteria | [Lean source](research/AOP/RSI形式验证/RiskEvidence.lean) · [Admission rule](research/AOP/RSI形式验证/promotion.py) |
| 11–14 | Count independently confirmed new claims, identify a direct effect under explicit assumptions, and bound the probability of a false confirmation | [Candidate audit](research/AOP/RSI形式验证/mechanism_audit.py) · [Evidence records](research/AOP/RSI形式验证/mechanism-audit.json) |
| 15 | Apply a direction penalty to eligible pairs with matched upstream measurements and downstream predictions | [Direction loss](research/AOP/KER训练期验证/ker_loss.py) |

## Results

Ten registry-derived questions recovered the ten reference answers. Fourteen registered relationships were represented. None had both functional endpoints required to establish a transition in the routed data. A separate lens hypothesis awaits independent adjudication. [Case-level results](research/AOP/十案例复验/case_results.json)

On eight held-out unstimulated Jurkat targets, mixing in teacher labels reduced mean expression-change MSE from 0.10078 to 0.04936. Shuffling those labels gave 0.05082 and pooling the two real training repeats gave 0.04486. For nine stimulated targets, validation selected zero teacher weight. In both conditions the complete six-metric VCC CellEval score was undefined. The reported CellEval values were recomputed from the published formulas. Numerical agreement with the native scorer remains unverified. [Per-target results and admission decisions](research/AOP/RSI形式验证/results.json) · [VCC metric specification](https://github.com/ArcInstitute/cell-eval2/blob/main/docs/vcc2026_metrics/vcc2026-metrics.md)

## Reproduce

From the repository root, run the following checks on the archived results. They use the Python standard library.

```bash
python research/AOP/verify.py
python research/AOP/联合验证/verify_joint.py
python research/AOP/十案例复验/verify_cases.py
python verify_publication.py
```

To repeat the Jurkat training experiment, install the analysis dependencies. Download the public raw counts as `research/AOP/VCC评分复验/DatlingerBock2017.h5ad`. The training script checks MD5 `c797d8e0320afcc0cc2a94e94805b142` before fitting. The experimental design, scoring inputs and model seeds are recorded with the results. [scPerturb counts](https://zenodo.org/records/7278143/files/DatlingerBock2017.h5ad?download=1) · [GSE92872](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92872) · [Study design](research/AOP/RSI形式验证/复验设计.md)

```bash
python -m pip install -r requirements.txt
python research/AOP/RSI形式验证/experiment.py
python research/AOP/RSI形式验证/mechanism_audit.py
```

For the ten-case retrieval and lens analyses, the following scripts obtain the published data, gene annotation, reference registry and embedding model. Fetches may follow updates at the upstream providers. Check the stored manifests for the study versions before interpreting a rerun.

```bash
python research/AOP/fetch_sources.py
python research/AOP/fetch_annotations.py --missing-only
python research/AOP/KER真实数据验证/fetch_inputs.py
python research/AOP/十案例复验/sources.py
python research/AOP/十案例复验/solve_cases.py
python research/AOP/十案例复验/predict_recheck.py
python research/AOP/十案例复验/mechanism_check.py
```

The formal source uses Lean and Mathlib. In a matching Mathlib environment, run `lake env lean /absolute/path/to/RiskEvidence.lean`. The archived check used Lean 4.37.0-rc2 and records 20 theorems, their axiom dependencies and the source SHA-256. The online check script sends the mathematical source to the public Lean playground. [Verification receipt](research/AOP/RSI形式验证/lean-check.json)

To rebuild the Word manuscript and export the PDF with LibreOffice, run the commands below. Each displayed equation has a TeX source line and a native editable Word equation. The builder verifies the stored equation against its source hash. After changing an equation, `paper/build.py --help` describes how to regenerate the equation objects using a MathML-to-OMML stylesheet and `latex2mathml==3.81.1`.

```bash
python -m pip install python-docx lxml
python paper/build.py
soffice --headless --convert-to pdf --outdir paper paper/AOP_Virtual_Cell.docx
```

The conditional VAE implementation carries its original [MIT notice](research/虚拟细胞RSI验证_20261203/MODEL-LICENSE.txt). Public dataset and model sources are identified in the analysis scripts and manifests.

---

## MagAOP-Cell v2.5: Genome-Scale K562 + HepG2 Virtual Cell & Formal RSI Extension

[Read the MagAOP-Cell v2.5 Manuscript (Markdown with 9 Figures)](MagAOP-Cell/paper/MagAOP_Cell_Manuscript.md) · [Package README & Quickstart](MagAOP-Cell/README.md) · [Lean 4.37.0-rc2 Proofs (17 New Theorems)](MagAOP-Cell/proofs/CRD_RSI_Theorems.lean)

The self-contained [`MagAOP-Cell/`](MagAOP-Cell/README.md) package extends `AOPscientist` to genome-scale single-cell perturbation prediction on Replogle K562 (310,385 cells, 1,835 perturbations, 367 cryptographically sealed targets, 10 unseen OOD batches), uniting zero-leakage multi-scale control-only AOP-Ising cascade fields, signed magnetic-dipole physics with exact 2D Givens Larmor rotation, 6-band spectral multi-kernel RKHS, backbone-agnostic swapping (`PerturbVAE`, `GEARS-GNN`, `Transformer`, `Flow-Matching ODE`), and formally certified RSI (17 additional Lean 4.37.0-rc2 + Mathlib theorems in [`MagAOP-Cell/proofs/CRD_RSI_Theorems.lean`](MagAOP-Cell/proofs/CRD_RSI_Theorems.lean), 37 total with `RiskEvidence.lean`).

```bash
python MagAOP-Cell/verify_magaop.py
```
