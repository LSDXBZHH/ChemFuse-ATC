# ChemFuse-ATC

This repository contains the ChemFuse-ATC source code, configuration files,
example data and documentation. Cached features, pretrained encoder weights and
trained checkpoints are distributed separately and are not tracked by Git.

## Data and model assets

The CSV datasets are included in this repository. The following files and
directories are expected for the training, feature-extraction and inference
workflows:

- `data/ATC_SMILES.csv`: ATC-SMILES L1 benchmark
- `data/drug_data_5fold_similarity_split_ATC_SMILES.csv`: random,
  scaffold-based and similarity-aware fold assignments
- `data/our_data_unique.csv`: external HATC-Drug records
- `data/our_data_final_atc_code_canonical_label_5fold.csv`: HATC-Drug L1-L4 data
- `features/ATC_SMILES_all`: cached ImageMol, MolFormer and Morgan features
- `features/our_data`: cached HATC-Drug features
- `features/our_data_unique`: cached external-test features
- `pretrained/ImageMol/ImageMol.pth.tar`
- `pretrained/MolFormer_XL_both_10pct/model.safetensors`
- `checkpoints/ATC_SMILES_full_4modality/full_model.pth`

The checkpoint uses all four molecular representations and performs L1
prediction.

## Environment

The tested environment is provided in `environment.yml` and
`requirements.txt`. To create the environment, run:

```powershell
conda env create -f environment.yml
conda activate chemfuse-atc
```

## Install from source

Run from this directory:

```powershell
conda run -n chemfuse-atc python -m pip install -e .
```

## Run inference on ATC-SMILES

```powershell
conda run -n chemfuse-atc python scripts\predict.py `
  --checkpoint checkpoints\ATC_SMILES_full_4modality\full_model.pth `
  --csv data\ATC_SMILES.csv `
  --feature-dir features\ATC_SMILES_all `
  --outdir outputs\inference_atc_smiles `
  --threshold 0.5 `
  --device auto `
  --gpu 0
```

The output includes overall metrics, per-class metrics and molecule-level
probabilities.

## Extract features with pretrained encoders

This command extracts ImageMol, MolFormer and Morgan features for two molecules
and verifies that the configured pretrained weights can be loaded:

```powershell
conda run -n chemfuse-atc python scripts\extract_features.py `
  --csv data\ATC_SMILES.csv `
  --outdir outputs\smoke_features `
  --modalities image,molformer,morgan `
  --max-samples 2 `
  --batch-size 1 `
  --device auto `
  --gpu 0
```

## Run a one-fold smoke training

```powershell
conda run -n chemfuse-atc python scripts\train_cv.py `
  --csv data\ATC_SMILES.csv `
  --feature-dir features\ATC_SMILES_all `
  --outdir outputs\smoke_train `
  --modalities image,molformer,morgan,gnn `
  --levels l1 `
  --folds 0 `
  --epochs 1 `
  --batch-size 128 `
  --early-stop-patience 1 `
  --threshold-grid-steps 5 `
  --device auto `
  --gpu 0
```

## Reproducibility

- Random seed: 42
- Morgan fingerprint: radius 2, 2048 bits
- ImageMol embedding: 512 dimensions
- MolFormer embedding: 768 dimensions
- Fusion: gated
- External inference threshold: fixed, not tuned on test labels
