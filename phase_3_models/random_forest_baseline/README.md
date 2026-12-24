# Random Forest baseline

Fold-matched per-pixel Random Forest baseline for BE-NPV-PV fractional vegetation cover
classification, providing a traditional machine-learning comparison for the CNN-based
segmentation pipeline.

## Structure

```
phase_3_models/random_forest_baseline/
├── README.md                     ← this overview
├── code/
│   ├── run_random_forest_baseline.py        Fold-matched training and within-site evaluation.
│   ├── evaluate_random_forest_zero_shot.py  Zero-shot cross-site evaluation of saved models.
│   ├── adapt_random_forest_few_shot.py      Few-shot adaptation of saved models.
│   ├── run_fx10_fx17_random_forest_train_only.sh  Convenience launcher.
│   ├── test_random_forest_baseline.py       Unit tests.
│   └── rf_baseline_data_exploration.ipynb   Data exploration and RF-versus-CNN benchmark.
├── models/
│   ├── README.md                 (models exceed GitHub's 100 MB limit → gitignored;
│   │                              README gives the data-drive source + full provenance)
│   └── random_forest_fold_{0,1,2}.joblib  (present locally, not committed)
└── data/                         (example imagery; not in the public repository)
    └── imagery_sites/
        ├── site01_trained/       ← source-site (SASMDD0001) held-out benchmark tile
        │   ├── inputs_predictors-masks/
        │   │   ├── tiles_hyperspectral_113.dat/.hdr   (296-band FX10-FX17 ENVI stack, 10 cm)
        │   │   └── mask_tile113_fulltile.tif          (BE/NPV/PV reference mask)
        │   └── prediction/
        │       └── cnn_m5_tile113_stitched.tif        (CNN M5 stitched prediction)
        └── site13_inference/     ← external-site (SASMDD0013) zero-shot example
            ├── inputs_predictors-masks/
            │   ├── tiles_hyperspectral_2.dat/.hdr     (296-band FX10-FX17 ENVI stack, 10 cm)
            │   └── mask_tiles_hyperspectral_2.tif     (reference mask)
            └── prediction/
                └── rf_fold1_tile2_zero_shot.tif       (RF fold-1 zero-shot prediction)
```

The notebook resolves the example imagery from `data/` and the models from `models/` when
present and otherwise falls back to the project data drive (`DATA_MODEL_ROOT`, default
`/mnt/i/calperumResearch/data_model`).

Results are reported as three-fold spatial block cross-validation means; see
`outputs_ecosystems/medium/{fx10_fx17,mica_10cm}_random_forest_unweighted/` on the data drive
for the complete metrics, manifests, and zero-shot site-13 evaluations.
