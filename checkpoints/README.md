# Checkpoints

Model checkpoints are not tracked in this GitHub repository. When using the
complete local package or files downloaded from a release, the expected layout
is:

```text
checkpoints/ATC_SMILES_full_4modality/
├── full_model.pth
├── train_config.json
├── test_metrics.csv
├── test_metrics.json
├── training_log.jsonl
└── test/l1/
    ├── label_map.csv
    ├── metrics_l1.csv
    ├── per_class_metrics_l1.csv
    ├── predictions_l1.csv
    └── gate_weights_l1.npy
```

`full_model.pth` is the trained four-modality ATC-SMILES checkpoint used by the
inference command in the top-level README.
