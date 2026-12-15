# SQSC-Net: Gridded Wheat Yield Prediction

This repository contains the data and model files for **Weakly Supervised Gridded Yield Prediction for Winter and Spring Wheat Using Multi-Source Data Fusion**.

The Shared-Query and Static-Conditioned Network (SQSC-Net) estimates winter and spring wheat yields separately on a 10-km grid. County-level wheat statistics provide supervision during training.

## Authors and affiliations

Yuqi Zhang<sup>1</sup>, Yue Chen<sup>1</sup>, Jiayu Sun<sup>2</sup>, Nan Zhang<sup>3</sup>, and Haozun Sun<sup>3</sup>

1. Business School, Central South University, Changsha 410083, China
2. College of Landscape Architecture and Architecture, Central South University of Forestry and Technology, Changsha 410004, China
3. School of Architecture and Art, Central South University, Changsha 410083, China

Haozun Sun is the corresponding author.

## Download and read the data

Select **Code → Download ZIP**, extract the archive, and open the CSV files in `data/` with spreadsheet software or Python. CSV files use UTF-8. Read `county_code` as text to preserve administrative identifiers. No GPU or cloud account is needed to use the released tables or recompute the main scores.

| Start here | Contents |
|---|---|
| `data/county_labels_main_experiment.csv` | 8,053 county-year records of wheat statistics used in the main experiment |
| `data/county_labels_2024_evaluation.csv` | Statistics for the 392 counties evaluated separately in 2024 |
| `data/experiment_county_years.csv` | County names, provinces, and experiment-role flags for these records |
| `data/evaluation_yields.csv` | 1,247 county-year reference yields for 2022, 2023, and 2024 |
| `data/county_predictions_60d.csv` | 7,482 frozen county predictions: six models on the same evaluation samples |
| `data/annual_grid_yield_2022_2024.csv` | 21,955 physical-grid-year predictions with representative geographic coordinates |
| `data/grid_fragments_2022_2023_60d.csv` | 23,032 grid–county-fragment predictions for 2022–2023 |
| `data/grid_fragments_2024_60d.csv` | 11,334 grid–county-fragment predictions, including seasonal outputs, for 2024 |
| `data/common_grid_mean_2022_2023.csv` | Two-year mean for 6,770 grids with comparable coverage |
| `data/winter27_validation.csv` | Separate winter-wheat validation records for 27 counties |
| `data/county_statistics_provenance.csv` | Statistical source titles, URLs, table/page locations, and verification records |
| `data/county_statistics_provenance_2024.csv` | Source records matching all 392 additional evaluation counties |
| `data/yearbook_source_index.csv` | Deduplicated yearbook/table source index |

Yields are in kg ha⁻¹, planted areas in hectares, and production in metric tons. Coordinates use WGS84. The physical-grid table and fragment tables describe different spatial units; see [the data guide](docs/DATA.md). Gridded values are model predictions. County statistics provide the reference values for the reported predictive metrics.

## Recompute the main results

Python 3.10 or later is sufficient; this command uses only the standard library:

```bash
python scripts/reproduce_metrics.py
```

The script checks duplicate records, consistent evaluation samples across models, and the reported SQSC-Net R² values. It writes `results/reproduced_metrics.csv`.

| Evaluation | County-years | SQSC-Net R² | RMSE (kg ha⁻¹) |
|---|---:|---:|---:|
| 2022 | 426 | 0.6787 | 935.31 |
| 2023 | 429 | 0.7029 | 856.93 |
| 2022–2023 pooled | 855 | 0.6903 | 896.84 |
| 2024 | 392 | 0.7301 | 876.65 |

The pooled result is computed from all 855 records, rather than by averaging annual R². The historical identifier `soil_head_gain` denotes the complete SQSC-Net. The paper's main evaluation years are 2022 and 2023; 2024 is evaluated separately. For the grid predictions, the forecast cutoff falls 60 days before the start of the earliest wheat harvest period in each county’s crop calendar. Winter and spring wheat share that cutoff. Supplementary result tables in `results/` include ablations and other lead times.

## Model artifacts

`src/sqsc_model.py` builds the final 176,731-parameter model. `checkpoints/` contains its 15 year/fold model states; `configs/` and `scalers/` contain the corresponding saved metadata.

```bash
python -m pip install -r requirements-model.txt
python scripts/check_weights.py
```

The check runs on CPU and strictly restores each model state. The saved configurations retain historical base-model names; the constructor applies the shared-query encoder, identity value projection, and seasonal environmental conditioning used in SQSC-Net. Read [MODEL.md](docs/MODEL.md) before using those configurations.

## Retrain the 60-day SQSC-Net model

The original period-level inputs, historical-label admission records, source-fitted scalers and auxiliary wheat-type models are supplied as a versioned [training-data release](https://github.com/yuqizhang777/SQSC-Net/releases/tag/training-60d-v1). Follow [TRAINING.md](docs/TRAINING.md) to prepare the exact folds, repeat historical-only epoch selection, refit the model, resume interrupted runs and generate county forecasts. The workflow covers 2022–2024, five folds per year, at the 60-day lead time.

```bash
python reproduction/download_assets.py --directory training_data
python reproduction/prepare_inputs.py --assets training_data --year 2024 --fold 0 --stage outer --output work/2024_fold0_outer
python reproduction/train.py --assets training_data --prepared work/2024_fold0_outer --output work/2024_fold0_refit --device cuda
```

Read the scope and validation notes before training. A successful replay of saved predictions is different from repeating a complete optimization run.

## Scope and sources

This release provides compiled labels, frozen predictions, metric-reproduction scripts, trained-model artifacts, and the 60-day SQSC-Net retraining workflow. The separate training archive supplies the original period-level input arrays and fixed auxiliary wheat-type models. The preparation code retains the original fold selection, normalization and numerical checks. Rebuilding period-level observations from raw satellite scenes or preparing entirely new locations remains a separate upstream data task. The 30-/90-day and supplementary comparison results are provided as result tables; the new retraining entrypoint is scoped to the main 60-day SQSC-Net fits.

The 8,053 county-years cover 2003–2023 and are the union of main-experiment samples, not the training set of every fold. Nine historical records retain area supervision with no available yield. The separate 2024 label table contains the 392 evaluated counties and has its own source table. The 2024 grid-fragment table covers 437 forecast counties; only 392 have eligible labels for the principal county evaluation.

Original remote-sensing rasters, yearbook PDFs, published papers, basemaps, and administrative boundary products are obtained from the providers listed in [DATA.md](docs/DATA.md) and the source tables. These third-party files are not bundled. See [REUSE.md](docs/REUSE.md) for reuse information.

## Verification

`manifest.json` records file sizes and SHA-256 hashes. Verify a downloaded copy with:

```bash
python scripts/verify_package.py
```

The hash check covers all release files except the manifest itself. `docs/FILE_INDEX.csv` lists the files and CSV schemas.
