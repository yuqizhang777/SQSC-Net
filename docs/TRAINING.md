# Reproduce the 60-day SQSC-Net fits

This workflow prepares the **original 60-day model inputs** and retrains SQSC-Net for the five spatial folds in 2022, 2023 and 2024. It supplies the processed observation arrays, fold definitions, historical-label admission records, source-fitted scalers, frozen auxiliary wheat-type models and original zero-step initialization. It does not substitute county means for grid inputs or initialize from the reported trained weights.

The 30- and 90-day results and the comparison/ablation results remain in the released result tables. The commands below reproduce the 60-day SQSC-Net training workflow; they are not a launcher for every supplementary experiment or a downloader for the original satellite scenes.

## Environment and download

Use the current repository or the `training-60d-v1.1` source release with the unchanged `training-60d-v1` data archive. Version 1.1 includes the frozen 2024 support metadata and portable path resolution; the initial v1 source archive is superseded.

Use a separate Python environment. This workflow was checked on Linux with Python 3.13.9, PyTorch 2.8.0+cu128 and CatBoost 1.2.10. Install the official PyTorch build suitable for your CUDA driver, then install the remaining dependencies in `requirements-training.txt`. CUDA is recommended for full training. CPU checks do not require a cloud account. Allow at least 8 GB of host memory for training multiple internal-validation contexts; input preparation streams contexts and keeps only one raw year in its cache.

Run from the repository root:

```bash
python reproduction/download_assets.py --directory training_data
```

The archive is approximately 209 MiB and expands to approximately 354 MiB. Its published SHA-256 and the per-file manifest are checked before use. It contains compiled, period-level inputs and scientific code snapshots. Original third-party rasters, yearbooks and boundaries remain available from the providers in `DATA.md`; they are not included.

The historical absolute paths in the snapshots are identifiers. A process-local path bridge maps them into `training_data`; you do not need to recreate `/root` or change your machine's system folders. Source bytes and the numerical/hash assertions are retained. Run each preparation command in a separate process.

## Prepare a fold and verify its inputs

For example, prepare the 2024 outer fold 0 inputs:

```bash
python reproduction/prepare_inputs.py --assets training_data --year 2024 --fold 0 --stage outer --output work/2024_fold0_outer
python reproduction/train.py --assets training_data --prepared work/2024_fold0_outer --output work/2024_fold0_check --device cpu --check-only
```

The check validates the original cold SQSC-Net state and evaluates a complete source/history batch without optimizer updates. The expected initial tensor digest is `e900be12f592fae0fccbd1bac646bd88c4fb445f64bcaee745c7ba69dfa3212c`. The prepared outer validation inputs contain no target labels.

`--audit-only` on `prepare_inputs.py` verifies the contexts without saving full tensors. Audit-only output cannot be passed to the trainer.

## Refit for the original selected number of epochs

```bash
python reproduction/train.py --assets training_data --prepared work/2024_fold0_outer --output work/2024_fold0_refit --device cuda
```

The default epoch count is the historically selected value in `configs/sqsc_2024_fold0.json`. It is not a fresh search on the evaluation year. Each run creates `history.json`, a resumable `last.pt`, `model_state.pt`, `forecasts.csv`, and `forecast_freeze.json`. Use `--resume` with the same command and output directory after an interruption. The code rejects a changed input identity or training configuration on resume.

## Repeat historical-only epoch selection

```bash
python reproduction/prepare_inputs.py --assets training_data --year 2024 --fold 0 --stage inner --output work/2024_fold0_inner
python reproduction/train.py --assets training_data --prepared work/2024_fold0_inner --output work/2024_fold0_selection --device cuda
python reproduction/train.py --assets training_data --prepared work/2024_fold0_outer --selection work/2024_fold0_selection/selection.json --output work/2024_fold0_reselected_refit --device cuda
```

Selection uses only the archived internal-validation records. The score combines cold-county and historical-county yield RMSE with equal squared-error weights. At least 100 epochs are evaluated, the cap is 200, and stopping uses 15 epochs without improvement. The selected epoch can precede epoch 100; exact ties retain the earlier epoch. Each internal model has its own saved random-number state.

Repeat the commands for years `2022`, `2023`, `2024` and folds `0` through `4`. Use a new output folder for each case. The implementation preserves the original complete-county sampler, historical-bag schedule, AdamW settings, joint area/yield loss, gradient clipping and initialization. GPU full training uses AMP; the CPU checks use FP32. Different hardware/library builds need not produce bit-identical optimization trajectories.

## Evaluate after forecasts are fixed

Training does not load `data/evaluation_yields.csv`. First finish and retain the forecast files for the relevant cases; then join predictions to the published evaluation table by `county_code` and `yield_year`. Keep county codes as text and require exactly the original evaluation keys. The 2024 model forecasts 437 counties, while the principal evaluation uses 392 eligible counties.

`scripts/reproduce_metrics.py` independently recomputes the manuscript scores from the frozen published predictions. These frozen-score checks do not claim that a newly retrained run has reproduced the same values. Consult `reproduction/VERIFICATION.json` for the checks actually performed on this public workflow.

## Auxiliary models and raw preprocessing

The archive includes the original fold-specific CatBoost models, their fit keys, receipts and training plans. These fixed models supply wheat-type fractions during the neural fits. The archived preprocessing sources document the historical processing and auxiliary-fit procedure. `prepare_inputs.py` performs the guarded fold selection, missingness handling, normalization and auxiliary inference from the supplied period-level arrays. Rebuilding those period-level arrays from original imagery is a separate upstream data acquisition task; product links, variable definitions and quality criteria are supplied in `DATA.md` and the supplementary materials.
