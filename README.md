# AOPscientist

**Decomposing Adverse Outcome Pathways into Questions a Virtual Cell Can Answer — and Building Formally Certified, Physics-Informed Virtual Cells (`MagAOP-Cell`)**

| Pillar | Scope | Manuscript | Formal Proofs (Lean 4.37.0-rc2) | One-Command Verify |
| :--- | :--- | :--- | :--- | :--- |
| **Core AOPscientist** | AOP→Virtual-Cell decomposition, 10 registry cases, Jurkat Perturb-seq RSI | [PDF](paper/AOP_Virtual_Cell.pdf) · [Word](paper/AOP_Virtual_Cell.docx) · [TeX](paper/manuscript.txt) | [20 theorems](research/AOP/RSI%E5%BD%A2%E5%BC%8F%E9%AA%8C%E8%AF%81/RiskEvidence.lean) | `python verify_publication.py` |
| **MagAOP-Cell (v2.5)** | Genome-scale K562 (310k cells) + HepG2 drugs, AOP-Ising dipole physics, `SCGen`, continuous Pareto slider | [PDF](MagAOP-Cell/paper/MagAOP_Cell_Manuscript.pdf) · [Slides (PPTX)](MagAOP-Cell/paper/MagAOP_Cell_Advisor_Presentation.pptx) · [Manuscript + Scheme 1 + 9 Figs](MagAOP-Cell/paper/MagAOP_Cell_Manuscript.md) | [17 theorems](MagAOP-Cell/proofs/CRD_RSI_Theorems.lean) (**37 total**) | `python MagAOP-Cell/verify_magaop.py` |

---

## Pillar 1 · Core AOPscientist Study

Tests how much of a registered adverse outcome pathway can be investigated with available expression and functional measurements, covering directed KER retrieval, single-cell perturbation prediction, synthetic-label training, evidence review, and machine-checked mathematical guarantees.

### Equations in the Paper

| Equations | Interpretation | Implementation |
| :--- | :--- | :--- |
| **1–4** | Retrieve an AOP and ordered events, train on measured + teacher labels, decode expression changes, and generate count profiles | [Graph solver](research/AOP/十案例复验/solve_cases.py) · [Student/teacher comparison](research/AOP/RSI形式验证/experiment.py) |
| **5–10** | Relate label error to teacher bias and shared errors, characterize optimal mixture, and specify descent & promotion criteria | [Lean source](research/AOP/RSI形式验证/RiskEvidence.lean) · [Admission rule](research/AOP/RSI形式验证/promotion.py) |
| **11–14** | Count independently confirmed new claims, identify a direct effect under explicit assumptions, and bound false-confirmation probability | [Candidate audit](research/AOP/RSI形式验证/mechanism_audit.py) · [Evidence records](research/AOP/RSI形式验证/mechanism-audit.json) |
| **15** | Apply a direction penalty to eligible pairs with matched upstream measurements and downstream predictions | [Direction loss](research/AOP/KER训练期验证/ker_loss.py) |

### Key Results
- **Ten Registry Cases:** All 10 registry-derived questions recovered the 10 reference answers; 14 registered relationships were represented, none with both functional endpoints required to establish a transition in the routed data; a separate lens hypothesis awaits independent adjudication ([case_results.json](research/AOP/十案例复验/case_results.json)).
- **Jurkat Perturb-seq RSI:** On 8 held-out unstimulated targets, teacher-label mixing cut mean expression-change MSE from `0.10078` to `0.04936` (vs. `0.05082` shuffled labels and `0.04486` pooled repeats); on 9 stimulated targets, validation selected zero teacher weight ([results.json](research/AOP/RSI形式验证/results.json)).
- **CellEval Note:** In both conditions the full six-metric VCC CellEval score was undefined; reported values were recomputed from the published [VCC metric specification](https://github.com/ArcInstitute/cell-eval2/blob/main/docs/vcc2026_metrics/vcc2026-metrics.md) (numerical agreement with the native scorer remains unverified).

### Reproduce Core Study

**1. Verify archived results (Python stdlib only):**
```bash
python research/AOP/verify.py
python research/AOP/联合验证/verify_joint.py
python research/AOP/十案例复验/verify_cases.py
python verify_publication.py
```

**2. Re-run Jurkat training** (download [scPerturb counts](https://zenodo.org/records/7278143/files/DatlingerBock2017.h5ad?download=1) / [GSE92872](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92872) to `research/AOP/VCC评分复验/DatlingerBock2017.h5ad`, MD5 `c797d8e0320afcc0cc2a94e94805b142`; see [study design](research/AOP/RSI形式验证/复验设计.md)):
```bash
python -m pip install -r requirements.txt
python research/AOP/RSI形式验证/experiment.py
python research/AOP/RSI形式验证/mechanism_audit.py
```

**3. Re-run ten-case retrieval & lens analyses** (check stored manifests for study versions before interpreting upstream reruns):
```bash
python research/AOP/fetch_sources.py
python research/AOP/fetch_annotations.py --missing-only
python research/AOP/KER真实数据验证/fetch_inputs.py
python research/AOP/十案例复验/sources.py
python research/AOP/十案例复验/solve_cases.py
python research/AOP/十案例复验/predict_recheck.py
python research/AOP/十案例复验/mechanism_check.py
```

**4. Lean 4 proofs & manuscript build:**
- Lean 4.37.0-rc2 + Mathlib check: `lake env lean /absolute/path/to/RiskEvidence.lean` ([receipt](research/AOP/RSI形式验证/lean-check.json), 20 theorems).
- Word/PDF rebuild (`paper/build.py --help` documents `latex2mathml==3.81.1` equation regeneration):
```bash
python -m pip install python-docx lxml
python paper/build.py
soffice --headless --convert-to pdf --outdir paper paper/AOP_Virtual_Cell.docx
```

The conditional VAE implementation carries its original [MIT notice](research/虚拟细胞RSI验证_20261203/MODEL-LICENSE.txt).

---

## Pillar 2 · MagAOP-Cell (v2.5) — Genome-Scale Virtual Cell Extension

Extends `AOPscientist` to **310,385 Replogle K562 cells** (1,835 perturbations, 367 sealed targets, 10 unseen OOD batches) and **35,410 HepG2 drug cells** (35 compounds), backed by **17 additional Lean 4.37.0-rc2 theorems** (37 total):
- **Headline Benchmarks:** Record K562 `ΔPCC = 0.3572` / strict 38-batch OOD `0.2524` / single-cell `W2² = 0.01292` and continuous single-model Pareto slider (`PDS = 0.6054` at `τ = 0.65`, `0.6222` at `τ = 1.00`), plus zero-neural `v2.5 Lite` (`5.6 s`/seed, record `W2² = 0.01290`); HepG2 Leave-One-Drug-Out `ΔPCC = 0.7274` (`PDS = 0.8571`, $p = 3.1 \times 10^{-11}$); 5,000-gene scaling in `6.0 s`/seed; full-covariance single-cell generation (`SCGen`).
- **Explore & Verify:** See [`MagAOP-Cell/README.md`](MagAOP-Cell/README.md) · [PDF](MagAOP-Cell/paper/MagAOP_Cell_Manuscript.pdf) · [Slides (PPTX)](MagAOP-Cell/paper/MagAOP_Cell_Advisor_Presentation.pptx) · [Flowchart](MagAOP-Cell/paper/figures/scheme1_workflow_flowchart.png) · [`MagAOP-Cell/paper/MagAOP_Cell_Manuscript.md`](MagAOP-Cell/paper/MagAOP_Cell_Manuscript.md) · run `python MagAOP-Cell/verify_magaop.py`.
