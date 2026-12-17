# som-ssim-precipitation

Code accompanying *"Evaluation of Similarity Metrics for Self-Organizing Maps of
Summer Precipitation Anomalies in Eastern Subtropical South America"*.

Hernández, G., Vasconcellos, F. C., Vasconcellos, E. C., Müller, G. V. (under
review, *Computers & Geosciences*).

The pipeline classifies monthly October–March precipitation anomaly fields over
eastern subtropical South America with Self-Organizing Maps (SOMs) and compares
four similarity metrics for the Best Matching Unit (BMU) search, all trained
under the same scheme:

| Name in the paper | `--metric` | Compares |
|---|---|---|
| Euclidean distance | `euclidean` | amplitude and sign, pixel by pixel |
| Correlation-based distance | `correlation` | spatial arrangement only (1 − Pearson r) |
| G-SSIM | `ssim_global` | SSIM with domain-wide means, variances and covariance |
| L-SSIM | `ssim_local` | SSIM in 11×11 Gaussian windows, averaged over land |

Version 3.0 corresponds to the revised manuscript. It replaces the exploratory
scripts of version 2.0 with a single training program, `som_epoch_runs.py`,
used for every SOM in the paper, and adds the scripts of the robustness
experiments.

---

## Installation

```
git clone https://github.com/ghuruguaya/som-ssim-precipitation.git
cd som-ssim-precipitation
pip install -r requirements.txt
```

Python 3.9 or later. On Windows, `cartopy` installs more easily through conda
(`conda install -c conda-forge cartopy`). `fig01_study_region.py` additionally
uses `geopandas`, `shapely` and `rasterio` if available.

---

## Quick test (synthetic data, a few minutes)

```
python make_sample_data.py --output sample.nc
python som_epoch_runs.py --netcdf sample.nc --metric ssim_local --grid 4 \
    --init pca --order fixed --epochs 8 --avg legacy --out runs
python export_bmus_by_date.py --cfg-dir runs/<run folder> --netcdf sample.nc
python fig02_node_heatmap.py --csv runs/<run folder>_BMUs_por_fecha.csv --outdir figures
```

`<run folder>` is the folder created by `som_epoch_runs.py`
(e.g. `som_4x4_ssim_local_pca_fixed_s145_ep8_lr0.4_sgdef_legacy`).

---

## Pipeline

Every script takes `--help`.

### 1. Data

| Script | Writes |
|---|---|
| `preprocess_anomalies.py` | `chirps_normalized.nc` (October–March anomalies, Min–Max per pixel to [0, 1]) and `chirps_anom_oct_mar.nc` (anomalies in mm) |
| `make_robust_normalized.py` | `chirps_normalized_robust.nc` (per-pixel rescaling between the 2nd and 98th percentiles) |
| `make_surrogates.py` | five sets of IAAFT surrogate fields (Text S1.7) |

### 2. Training

`som_epoch_runs.py` trains one SOM: sequential, epoch-based training with a
Gaussian neighbourhood, learning rate 0.4 and radius half the grid side, both
decaying linearly with the epoch. The seed sets the presentation order
(`--order shuffle`) and, with `--init random`, the initial prototypes. Each run
folder holds `BMUs.npy`, `weights.npy`, `valid_idx.npy`, `config.json`
(every parameter used), `metrics.json` and `convergence.csv`.

**Classification analyzed in the paper** (4×4, L-SSIM, PCA initialization,
chronological presentation order, 8 epochs; deterministic):

```
python som_epoch_runs.py --netcdf chirps_normalized.nc --metric ssim_local \
    --grid 4 --init pca --order fixed --epochs 8 --avg legacy --out runs
```

`--avg legacy` averages the local SSIM map over the whole rectangular grid, as
in the original training of this classification; every other run uses the
default `--avg land`. `--engine exact` gives a bit-identical replica with the
full 2D kernel.

**Batches of runs.** `make_run_plan.py` writes `runs.tsv` (main comparison:
4 metrics × 3 grids × 2 initializations × 12 orders, with 8 and 100 epochs) and
`make_extra_plan.py` writes `runs_extra.tsv` (SSIM window, robust
normalization, surrogates and out-of-sample). They are launched with
`run_local.sh` (parallel, no queue system) or `run_array.sbatch` (SLURM):

```
python make_run_plan.py
bash run_local.sh 1 579 16            # lines 1–579 of runs.tsv, 16 at a time
python make_extra_plan.py --epochs 8
PLAN=runs_extra.tsv OUT=runs_extra bash run_local.sh 1 160 16
```

Finished runs are skipped and interrupted runs resume from their last epoch.

### 3. Analysis

| Script | Produces |
|---|---|
| `analyze_runs.py` | per-run and per-group (mean ± SD over orders) validity indices, topographic error, occupancy, ARI between orders, agreement with the reference classification, Cramér's V with ENSO (season-block permutation test). Use `--eval-own-data` for runs trained on robust-normalized or surrogate fields |
| `oos_analysis.py` | out-of-sample test: quantization-error ratio, agreement with the full-period run, composite correlations |
| `post_analysis.py` | representative run and node robustness (co-association); month-by-month comparison between grid sizes, with figures |
| `enso_robustness.py` | continuous dry–wet index, monthly ENSO phase, per-month correlations, observed reference |
| `enso_statistics.py` | dry–wet index of the analyzed classification versus ENSO phase (ANOVA, Kruskal–Wallis) |
| `grid_align.py` | helper: aligns two maps up to rotation and reflection |

`--reference-bmus` is the `BMUs.npy` of the analyzed classification (step 2).

```
python analyze_runs.py --root runs --netcdf chirps_normalized.nc \
    --enso-csv ENSO_ONI_DJF_1980_2023.csv --reference-bmus <reference>/BMUs.npy
python post_analysis.py --root runs --anom chirps_anom_oct_mar.nc \
    --reference-bmus <reference>/BMUs.npy --enso-csv ENSO_ONI_DJF_1980_2023.csv --out post8
python oos_analysis.py --extra-root runs_extra --full-root runs \
    --anom chirps_anom_oct_mar.nc --out oos8
python enso_robustness.py --root runs --anom chirps_anom_oct_mar.nc \
    --enso-csv ENSO_ONI_DJF_1980_2023.csv --oni-monthly oni.ascii.txt \
    --reference-bmus <reference>/BMUs.npy --epochs 8 --out enso8
```

`oni.ascii.txt` is the monthly ONI table of the NOAA Climate Prediction Center
(https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt).

### 4. Figures

`export_bmus_by_date.py` writes the BMU of every month with its date; that
table feeds the figure scripts. All import `plot_style.py`.

| Script | Produces |
|---|---|
| `fig01_study_region.py` | Figure 1 |
| `fig02_node_heatmap.py` | Figure 2 |
| `fig03_som_patterns.py` | Figure 3 |
| `fig04_05_06_node_seasonality.py` | Figures 4, 5 and 6 |
| `fig07_annual_composition_enso.py` | Figure 7 |
| `colorbar_graphical_abstract.py` | standalone colorbar |
| `export_months_by_node.py` | months of each node, to an Excel workbook |

---

## Where each result of the paper comes from

| Paper | Runs | Script |
|---|---|---|
| Table 1 | — | `make_run_plan.py`, `make_extra_plan.py` |
| Table 2, Section 3.1, Table S1 | `runs.tsv`, 8 epochs | `analyze_runs.py` |
| Section 3.2, Table S2 (100 epochs) | `runs.tsv`, 100 epochs | `analyze_runs.py` |
| Tables S3 (window) and S4 (normalization), surrogates in Section 3.2 | `runs_extra.tsv` | `analyze_runs.py --eval-own-data` |
| Table S5 (out-of-sample) | `runs_extra.tsv` | `oos_analysis.py` |
| Table S6, Section 3.3, Figures S1–S2 | `runs.tsv`, 8 epochs | `post_analysis.py` |
| Section 3.7 | analyzed classification and 12 L-SSIM 4×4 runs | `enso_statistics.py`, `enso_robustness.py` |
| Figures 1–7 | analyzed classification | `fig*.py` |

---

## Data

The scripts expect a NetCDF with dimensions `(time, latitude, longitude)`,
monthly time steps and NaN outside the land mask. CHIRPS v2.0 monthly
precipitation is available from the
[Climate Hazards Center](https://www.chc.ucsb.edu/data/chirps).
`ENSO_ONI_DJF_1980_2023.csv` lists the DJF Oceanic Niño Index and ENSO phase of
each season ([NOAA Climate Prediction Center](https://origin.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/ONI_v5.php)).

## Computational requirements

Euclidean, correlation-based and G-SSIM runs take minutes. L-SSIM must be
evaluated between every field and every prototype at every presentation: on
the full dataset (264 fields × 89 544 land pixels) a 4×4 run of 8 epochs takes
about 15 minutes and a 6×6 run of 100 epochs several hours, so the batches in
the paper were run on a computing cluster.

---

## Citation

Please cite the paper and the archived release of this code (Zenodo, concept
DOI for all versions: https://doi.org/10.5281/zenodo.20287660).

## License

MIT (see `LICENSE`).
