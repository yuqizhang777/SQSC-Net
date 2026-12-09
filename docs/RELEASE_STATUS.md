# Release scope

The public package includes the main label union, evaluation yields, frozen county/grid predictions, source indexes, supplementary result tables, metric-reproduction scripts, model definitions, and 15 trained SQSC-Net states.

The `training-60d-v1` release adds the original processed input arrays, fixed auxiliary models, fold/scaler/admission records and initialization required by the 60-day SQSC-Net workflow. `docs/TRAINING.md` provides the preparation, historical-only selection, fixed-epoch refit, checkpoint-resume and forecast commands.

Use the `training-60d-v1.1` source code or current main with that unchanged data archive. Version 1.1 includes the frozen 2024 support metadata and fixes historical path resolution. The initial v1 source archive is superseded. The outer-2024 and inner-2022 preparation checks also passed using an independently extracted archive in place of the original experiment directories.

Verification includes all 2,896 archived file hashes, representative inner/outer data-context checks, cold-tensor identity, pretrained inference replays for 2022 and 2024, and a discarded CPU optimizer/resume test. The complete published score table was recomputed. These are software and data checks; the full 15-case optimization matrix was not rerun for this release. Exact checks and tolerances are recorded in `reproduction/VERIFICATION.json`.

Original satellite rasters and full yearbooks are not bundled. Rebuilding the period-level arrays from provider products and preparing new locations remain separate upstream tasks. The new training entrypoint covers 60-day SQSC-Net; other lead-time, baseline and ablation outcomes remain available as published result tables.
