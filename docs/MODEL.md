# Model restoration

Use `src/sqsc_model.py::build_model(config)` to construct SQSC-Net. It creates the common gridded area/yield backbone, replaces both source-specific temporal encoders with shared-query layers, uses direct grouped value channels, and installs the environment-conditioned seasonal heads. The final parameter count is 176,731.

The configuration files preserve metadata from the historical run. In particular, inherited fields such as `comparison.name = transformer_full` describe the base configuration and must not be interpreted as the released final architecture. The constructor and the checkpoint tensors define the restored model.

`training.max_epochs` in an outer refit configuration is the selected refit length for that year/fold, not the overall inner-search budget. `selection_level = outer` is the historical outer-stage flag; it does not mean hyperparameters were chosen using outer evaluation scores. Architecture construction and checkpoint restoration do not reproduce the original training selection process.

The checkpoint manifest records the year, fold, saved epoch, original-file SHA-256, and model-state export SHA-256. State files contain model tensors without optimizer states. Scaling metadata are included, but input arrays, calendar masks, county membership, and the fixed auxiliary wheat-type fractions are also required to perform inference on complete county batches.

CPU restoration was previously verified with PyTorch 2.10.0+cu126. Historical training used PyTorch 2.8.0+cu128. The metric-reproduction command does not require PyTorch.

## Cold initialization for retraining

The architecture constructor above is intended for checkpoint restoration. Training uses `reproduction/train.py::initial_model`, which restores the exact zero-step Transformer tensors, installs the shared-query/value-bypass encoder and identity-initialized conditional heads, and restores the archived random-number state. It checks the final cold tensor digest before any optimization. See [TRAINING.md](TRAINING.md) for the processed input archive and historical-only selection workflow.
