# Outputs

This directory is ignored by Git except for this README and `.gitkeep`.

`train_cv.py` creates one directory per fold containing:

- `best_model.pth`
- `config.json`
- `training_log.jsonl`
- `metrics.json`
- `l1/label_map.csv`
- `l1/metrics_l1.csv`
- `l1/predictions_l1_fold<k>.csv`

`train_full_predict.py` creates:

- `full_model.pth`
- `train_config.json`
- `training_log.jsonl`
- `test_metrics.csv`
- `test_metrics.json`
- `test/l1/predictions_l1.csv`
- `test/l1/per_class_metrics_l1.csv`

The grid runners additionally create aggregate CSV files, run manifests and
logs at the configured output root.
