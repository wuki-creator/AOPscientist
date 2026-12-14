# Control and ontology kernels for single-gene prediction

The numerical path uses Python, NumPy, SciPy and h5py. It runs on CPU without an installed neural backend. Run from this directory. The output is a predicted mean expression change, in log1p counts per 10,000, for each target and readout gene. The method does not generate individual cells.

## Data and commands

Use [scPerturb record 10044268](https://zenodo.org/records/10044268) and the exact Enrichr libraries below. The reader verifies the original H5AD MD5, checks dense integer counts and fails if a batch lacks its own control. The annotations have SHA-256 pins in the downloader. Keep the caches outside Git.

```bash
python -m pip install "numpy>=1.24" "scipy>=1.10" "h5py>=3.8" "matplotlib>=3.7"
python tests/test_control_stack.py -v
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p data/control
cd data/control
curl -fLO https://zenodo.org/records/10044268/files/ReplogleWeissman2022_K562_essential.h5ad
curl -fLO https://zenodo.org/records/10044268/files/ReplogleWeissman2022_rpe1.h5ad
cd ../..
python scripts/download_annotations.py data/control
python scripts/prepare_control.py data/control/ReplogleWeissman2022_K562_essential.h5ad data/control/pooled.npz --screen k562
python scripts/prepare_control.py data/control/ReplogleWeissman2022_K562_essential.h5ad data/control/shifted.npz --screen k562 --holdout 10
python scripts/prepare_control.py data/control/ReplogleWeissman2022_rpe1.h5ad data/control/rpe1.npz --screen rpe1
for run in pooled shifted rpe1
do
  python scripts/benchmark_control.py "data/control/$run.npz" "runs/${run}_joint" --go-dir data/control --save-predictions
  python scripts/benchmark_control.py "data/control/$run.npz" "runs/${run}_ctrl"
  python scripts/benchmark_control.py "data/control/$run.npz" "runs/${run}_go" --go-dir data/control --go-only
  python scripts/benchmark_control.py "data/control/$run.npz" "runs/${run}_groups" --go-dir data/control --grouped
done
python scripts/plot_control.py runs runs/figures --include-rpe1
python scripts/verify_control.py runs --include-rpe1 --skip-historical
```

For a K562-only analysis, omit the RPE1 download and preparation, remove `rpe1` from the loop and drop `--include-rpe1`. Use `--save-predictions` to retain fold-level arrays in each run. The JSON files contain parameters, selected weights, file checksums and full-precision summary statistics. CSV files contain one row per scored target with its salted identifier, fold, group index, response cell count and scores. A group is a singleton except in the component analysis.

## Optional historical audit

The original five per-target arrays are separate from the public v2.5 summary JSON. The comparison accepts either a directory containing `k562_rich_features_v2.npz` and the five `exp23_seed_*.npz` files, or a historical score table produced by that comparison. Keep the historical input separate from the output.

```bash
python scripts/compare_archive.py data/control/pooled.npz data/control runs/historic --archive /path/to/exp23
# Alternatively with the target-level supplement
python scripts/compare_archive.py data/control/pooled.npz data/control runs/historic --historical-csv /path/to/historic.csv
python scripts/verify_control.py runs --include-rpe1
```

The verifier checks source digests, coverage, means, paired changes and intervals. It uses the comparison table for the archival scores. An archive audit is optional for model fitting. The table contains repeated measurements on the same targets, so aggregate across seeds before resampling.

## Model and design

* The readout panel is the 512 genes of highest variance in fitting controls. Each target needs 20 training-batch cells and detectable variation in controls. In the batch analysis the last 10 sorted batches supply evaluation outcomes only. A held-out target needs 10 test cells for scoring.
* Two kernels compare whole-transcriptome correlation profiles from controls, with and without technical covariate adjustment. The direct self-correlation is zeroed. A third kernel compares GO memberships with inverse term-size weighting. A fourth is a fixed average of these similarities. Missing GO signatures receive mutually orthogonal indicators.
* Each kernel supports linear, squared and radial terms. Each term uses five penalties. Kernel ridge with a free intercept gives deletion residuals for every fixed candidate. A nonnegative regularized regression combines the deviations from the leave-one-out training mean. The outer fold evaluates the selected weights. The training interface accepts only the training response rows.
* The ridge selector chooses among the same linear inputs. A linear stack mixes the linear candidates. The permutation control shuffles predictions within each fold. The nominal five-fold partition is deterministic over salted target hashes. The grouped alternative uses connected components of the GO similarity graph at 0.5. The threshold is exploratory.
* The primary reported units are targets. Mean-centered correlation subtracts the training mean response from both profiles before correlation. The direct target coordinate is masked at scoring and during weight selection. The raw training response matrix retains this coordinate. Degenerate correlations are assigned zero by convention. Centered correlation for the mean baseline is omitted.

## Interpretation

The original five seeds reuse one test panel. Its results are retrospective. The prior strict-batch workflow chose readouts using controls across all batches. The revised path fixes that dependency. Evaluation controls define the observed contrast within each held-out batch and do not enter the model. The HepG2 task in the original release predicts remaining genes from measured responses to a drug. It is a completion task. A proof of an algebraic invariant does not certify data provenance, statistical assumptions or prospective predictive validity.

The grouped benchmark tests a specific definition of annotation similarity. It does not remove every form of functional relatedness. Intervals are conditional on the trained fits and shared controls. No result is a prospective experimental validation. See the [Nature Methods article format](https://www.nature.com/nmeth/content) for journal expectations.
