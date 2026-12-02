# Three-object SDAS/GDAS grid

Run from the repository with the BioHPC Python environment activated.

    sh run_3objects_grid.sh --o-layers 2 --q-layers 8 --ap-layers 11 12 --at-layers 26

Extend any layer list in the same command and use the same output root:

    sh run_3objects_grid.sh --o-layers 2 --q-layers 8 --ap-layers 11 12 13 --at-layers 26

Only missing SDAS handles, GDAS dependency keys and configurations are trained or evaluated. Completed results remain in summary.csv. O1-O3 always share a layer, with O < Q < AP < AT. Omitted stage lists use the intersection of object promising layers or other stage promising layers (within 5 percentage points of best calibration IIA) after sweeping missing default candidates.

Use SEED=1 for another seed. DATASET, SDAS, SDAS_IF and OUTPUT environment variables override the default folders. Existing SDAS settings are used for newly requested layers. Use --plan-only to preview after the SDAS sweep without loading the model.

## Methods

Weights use AP-Q-O groups, farthest-to-nearest descendants within each group; each pair is (replay, readout).
- original: 22-0022-000022 (immediate downstream)
- readout: 02-0202-020202
- full: 22-2222-222222
- SDAS: baseline; AT is reused in every method.

Original and full reuse AP22 for the same AP layer and AT checkpoint. Other handles reuse only when their active dependencies, weights and settings match. IF cache depends on the intervened variable and its descendants. Existing standalone SDAS IF readouts are imported when signatures match. Standalone GDAS checkpoints are not automatically migrated.

## Files

- mcqa_plan_3objects.py: configurations and missing SDAS layers
- mcqa_cache_3objects.py: handle, readout and IF cache
- mcqa_grid_3objects.py: orchestration
- mcqa_sdas_3objects.py / mcqa_gdas_3objects.py: epoch-level resume

Keep one writer per output root. Interruptions inside an epoch repeat that epoch. Readout and IF resume at completed handle/bank boundaries. Keep the same data, model snapshot, code and hyperparameters when resuming; changing them requires a new cache root. Existing legacy SDAS checkpoints did not record the model revision.

The old fixed-configuration script remains available for reproducing the original run. Four-object code and datasets are unchanged.

The seven three-object modules were renamed to remove `relative`. Dataset schemas, output directories and cache fingerprints are compatible with the preceding implementation; no retraining is required solely for this rename.
