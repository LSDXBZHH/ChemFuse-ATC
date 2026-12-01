# Cached features

The following cached feature directories are expected when feature extraction
is not performed locally:

```text
features/
├── ATC_SMILES_all/
├── our_data/
└── our_data_unique/
```

Each directory contains:

- `metadata.csv`
- `image_features.npy`
- `molformer_features.npy`
- `morgan_features.npy`
- `feature_manifest.json`

The graph representation is built online from SMILES and does not require a
cached feature matrix.
