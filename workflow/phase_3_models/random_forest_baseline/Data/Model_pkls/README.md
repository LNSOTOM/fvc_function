# Model files

The trained Random Forest fold models exceed GitHub's 100 MB file limit and are therefore not
committed. Copy them into this folder from the project data drive:

- `random_forest_fold_0.joblib`
- `random_forest_fold_1.joblib`
- `random_forest_fold_2.joblib`

Source (FX10--FX17 296-band models):
`I:\calperumResearch\data_model\outputs_ecosystems\medium\fx10_fx17_random_forest_unweighted\`

MICA 10 cm models are available alongside at
`...\outputs_ecosystems\medium\mica_10cm_random_forest_unweighted\`.

Each model is a scikit-learn `RandomForestClassifier` (300 trees, `max_features="sqrt"`,
`min_samples_leaf=2`, `class_weight=None`, seed 42+fold) trained on at most 50,000 pixels per
class from that fold's training tiles only. Training provenance is recorded in the
`experiment.json` manifest next to the models.
