<!-- # Internal quality indices for biclustering: a benchmark against known ground truth -->

<!-- Code, analysis plan and result tables for the paper -->

<!-- > P. Tiwari, I. N. Kumar, J. C. Bezdek, and P. Rathore, "Internal Quality Indices for Biclustering:
> A Benchmark Against Known Ground Truth," submitted to *IEEE Transactions on Computational Biology
> and Bioinformatics*. -->

The benchmark scores the planted truth, 24 controlled corruptions of it and the outputs of 12
biclustering algorithms with 12 internal quality indices and two baselines (random score and
bicluster size), and measures how well each index agrees with the truth (synthetic data) or with
Gene Ontology enrichment (17 yeast data sets).

## Licence

GPL-3.0-or-later (full text in `LICENSE`). The code in `src/bench/third_party/` is adapted from
biclustlib (Padilha and Campello, GPL-3.0-or-later); its copyright notices are kept and the changes
are listed in `src/bench/third_party/NOTICE.md`. The R package isa2, needed only for ISA, is
licensed CC BY-NC-SA 4.0 (non-commercial use); it is called through Rscript and is not included.

## Contents

| Path | Content |
|---|---|
| `src/bench/` | The package: indices (`metrics.py`), synthetic scenarios (`synthetic.py`), corruptions (`corruptions.py`), external scores (`external.py`), algorithm pool (`algorithms.py`, `r_algorithms.py`, `r/run_algo.R`), validity rule (`validity.py`). `third_party/` holds code adapted from biclustlib. |
| `experiments/` | One folder per experiment, each with unit scripts and an `aggregate.py`: `e1` and `d1x` (exploratory suite), `xsyn` (confirmatory synthetic, Preli&#263;-style series, scaled-up synthetic), `xyeast` (yeast data and GO enrichment), `xruntime` (run time). |
| `results/` | Aggregated result tables (CSV) behind every number, table and figure in the paper; see "Result tables" below. |
| `tools/` | Run launcher (`launch.py`, `run_wrapper.py`), progress (`status.py`) and the figure script (`make_figures.py`). |
| `tests/` | pytest suite. |
| `bin/` | Empty; the QUBIC and BiMax executables go here (see `bin/README.md`). |
| `data/go/` | Download record (URLs, dates, sha256) of the Gene Ontology files. |

Comments in the code refer to internal planning notes (for example "PREREG" or "DECISIONS N18")
that are not part of this repository. The plan itself is summarised under "Analysis plan" below.

## Data conditions

| Id in code | Name in the paper | Content | Sets |
|---|---|---|---|
| D1 (`e1`, `d1x`) | Exploratory synthetic | 16 scenarios, 300 x 40, seeds 0 to 19 | 320 |
| D2 | Confirmatory synthetic | the same 16 scenarios, new seeds 20 to 39 | 320 |
| D3 | Preli&#263;-style series | constant and additive biclusters on 100 x 100, noise and overlap series, seeds 20 to 29 | 220 |
| D4 | Scaled-up synthetic | six scenarios on 1000 x 100, seeds 20 to 29 | 60 |
| D5 | Yeast expression | the 17 yeast benchmark data sets of biclustlib, algorithm seeds 0 to 2 | 17 |

## Analysis plan

The hypotheses were formed on the exploratory suite (D1) only and fixed, together with all
constants, algorithm settings and index code, before any confirmatory run. D1 is never pooled with
the confirmatory data.

Unit of analysis: one D2 set (n = 320). For each set and index I, rho(I) is the Spearman correlation,
across the set's algorithm outputs, between the index (oriented so that higher is better; undefined
values ranked worst) and the clustering error CE with the planted truth. A set where the index or CE
is constant has rho = NaN and is dropped from the tests involving that index.

Primary hypotheses, each decided by rejecting its null hypothesis at p < 0.01 (Wilcoxon signed-rank
tests, `scipy.stats.wilcoxon`, zero differences dropped):

| | Hypothesis | Test |
|---|---|---|
| H1 | rho(AvgVE) > rho(NVE) | one-sided paired |
| H2 | rho(AvgVE) > rho(NSR) | one-sided paired |
| H3 | rho(AvgMSR) < 0 | one-sided one-sample against 0 |
| H4 | rho(NVE_cov) < rho(NVE) | one-sided paired |
| H5 | rho(R2adj) differs from rho(AvgVE) | two-sided paired |

The remaining eight indices (AvgSMSR, AvgVAR, AvgACV, AvgASpR, AvgVE^T, CR, mean area, random) are
compared with AvgVE by two-sided paired Wilcoxon tests with Holm correction at familywise
alpha = 0.01. Effects are reported as the mean per-set difference with a 95% bootstrap CI over seeds
(2000 resamples, `numpy.random.default_rng(0)`) and the median difference. The same tests with
Preli&#263; F and CSI in place of CE are sensitivity checks and are not used for decisions. The
Preli&#263;-style, scaled-up, yeast and run-time analyses are descriptive. All five hypotheses were
supported; the test results are in `results/xsyn/hypotheses.csv`.

Code that defines the indices, data and candidates was frozen before the confirmatory runs
(sha256, first 16 hex digits):

| File | sha256 (16) |
|---|---|
| `src/bench/metrics.py` | 337d336502bc45fa |
| `src/bench/synthetic.py` | d28cbab7ae024f1f |
| `src/bench/corruptions.py` | d796e060f1d6967f |
| `src/bench/external.py` | 440ecdd92c37ace9 |
| `src/bench/validity.py` | 21d63650a2c2aaec |
| `src/bench/r_algorithms.py` | 16ce428e816b122d |
| `src/bench/r/run_algo.R` | 11f6c8767523e422 |
| `experiments/d1x/aggregate.py` | d59baa8cf25fe30d |
| `src/bench/algorithms.py` | 34cc8597c3e4bc63 (one planned change before the confirmatory runs: a 600 s timeout per algorithm call; before it, 463ca75cfd8b5cd7) |

Editing the machine-specific path in `r_algorithms.py` (see Setup) changes its hash but not the
computation.

## Requirements

- Linux (tested on Linux Mint 22.2, Intel Core i7-12700K, 20 logical CPUs, 62 GB RAM).
- Python 3.11 with the packages in `requirements.txt`.
- R 4.5.3 in a separate conda environment with biclust 2.0.3.1, isa2 0.3.6, fabia 2.56.0 and
  runibic 1.32.0 (Bioconductor), called through `Rscript`. biclust was archived on CRAN on
  2025-12-19; install version 2.0.3.1 from the CRAN archive.
- No Java. BBC, OPSM, RInClose, BCCA, QUBIC2 and ARBic are not used.

## Setup

1. Clone biclustlib (https://github.com/padilha/biclustlib) next to this repository, so that
   `../biclustlib/biclustlib/datasets/data/yeast_benchmark/` holds the 17 yeast data sets.
2. Copy the QUBIC and BiMax executables from biclustlib into `bin/` (see `bin/README.md`).
3. Download the GO files listed in `data/go/README.md` into `data/go/`.
4. Set the machine-specific paths: `PY` in `tools/launch.py` (Python interpreter) and `RSCRIPT` in
   `src/bench/r_algorithms.py` (Rscript of the R environment).

## Reproducing the results

All commands run from the repository root with `PY` set to the Python interpreter. Long runs are
started with `tools/launch.py`, which detaches the run, splits it into units that are written
atomically under `runs/` and resumes after an interruption; `$PY tools/status.py` shows progress.

```bash
$PY -m pytest -q -p no:cacheprovider tests
```

Confirmatory synthetic (D2), Preli&#263;-style (D3) and scaled-up (D4) suites (algorithm runs take
about 70 to 95 minutes each with 4 to 5 workers):

```bash
$PY tools/launch.py xs_d2_algo_a -m experiments.xsyn.algos --cond D2 --seeds 20 21 22 23 24 25 26 27 28 29 --workers 5
$PY tools/launch.py xs_d2_algo_b -m experiments.xsyn.algos --cond D2 --seeds 30 31 32 33 34 35 36 37 38 39 --workers 5
$PY tools/launch.py xs_d3_algo -m experiments.xsyn.algos --cond D3 --workers 5
$PY tools/launch.py xs_d4_algo -m experiments.xsyn.algos --cond D4 --workers 4
$PY tools/launch.py xs_d2_metrics -m experiments.xsyn.metrics --cond D2 --algo-runs xs_d2_algo_a xs_d2_algo_b
$PY tools/launch.py xs_d3_metrics -m experiments.xsyn.metrics --cond D3 --algo-runs xs_d3_algo
$PY tools/launch.py xs_d4_metrics -m experiments.xsyn.metrics --cond D4 --algo-runs xs_d4_algo
$PY -m experiments.xsyn.aggregate
```

Yeast data and GO enrichment (D5):

```bash
PYTHONPATH=src $PY -m experiments.xyeast.map_check
$PY tools/launch.py xy_d5_algo -m experiments.xyeast.algos --workers 8
$PY tools/launch.py xy_d5_metrics -m experiments.xyeast.metrics --algo-runs xy_d5_algo --workers 9
PYTHONPATH=src $PY -m experiments.xyeast.aggregate --runs xy_d5_metrics
```

Run time:

```bash
$PY tools/launch.py xr_a6 -m experiments.xruntime.runtime
PYTHONPATH=src $PY -m experiments.xruntime.aggregate --run xr_a6
```

Exploratory suite (D1). The D1 metrics reuse the stored truth, corruptions and algorithm outputs of
an earlier study (`runs/e1a`, `runs/e1b_*`, about 80 MB), which are not included here; they are
available from the authors on request. The aggregated D1 tables are in `results/e1` and
`results/d1x`.

```bash
$PY tools/launch.py d1x_metrics -m experiments.d1x.metrics
$PY -m experiments.d1x.aggregate
```

Figures 1 to 5 of the paper (written to `figures/`, from the tables in `results/`):

```bash
$PY tools/make_figures.py
```

The raw per-unit outputs (`runs/`, about 340 MB) are not included; apart from the D1 inputs above
they are regenerated by the commands above.

## Result tables

| Folder | Content |
|---|---|
| `results/xsyn/D2`, `D3`, `D4` | Per-set and summary rank agreement (`per_set_rho.csv`, `rho_summary.csv`), selection regret (`regret_per_set.csv`, `regret_summary.csv`), top-1 hits, index values of the planted truth (`truth_values.csv`), NaN counts, algorithm failures and candidate descriptors. |
| `results/xsyn/hypotheses.csv` | Hypothesis tests on D2: H1 to H5 (`family` H), the Holm family (F) and the solution-level comparisons against AvgACV (A4), each with CE and, as sensitivity checks, Preli&#263; F and CSI (`external`). The `reject` column holds the decision for the CE tests. |
| `results/xyeast` | Per-data-set and summary agreement with GO enrichment, the same with size-tertile control (`*_size.csv`), candidates, ORF mapping rates, failures and NaN counts. |
| `results/xruntime` | Run times per index, K and matrix size. |
| `results/e1`, `results/d1x` | Exploratory suite (D1). |

## Citation

P. Tiwari, I. N. Kumar, J. C. Bezdek, and P. Rathore, "Internal Quality Indices for Biclustering: A
Benchmark Against Known Ground Truth," submitted to IEEE Transactions on Computational Biology and
Bioinformatics.
