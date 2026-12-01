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

### Pretrained encoder weights

| Model | Weight download | Upstream code |
|---|---|---|
| ImageMol | [Official pretrained checkpoint](https://drive.google.com/file/d/1wQfby8JIhgo3DxPvFeHXPc14wS-b4KB5/view?usp=sharing) | [HongxinXiang/ImageMol](https://github.com/HongxinXiang/ImageMol) |
| MolFormer | [IBM `MoLFormer-XL-both-10pct`](https://huggingface.co/ibm/MoLFormer-XL-both-10pct) | [IBM/MoLFormer](https://github.com/IBM/molformer) |

Save the ImageMol checkpoint as
`pretrained/ImageMol/ImageMol.pth.tar`. For MolFormer, place
`model.safetensors` and the model/tokenizer configuration files under
`pretrained/MolFormer_XL_both_10pct/`.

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

## Predict one SMILES string

The single-molecule script validates and canonicalizes the input with RDKit,
extracts the required ImageMol, MolFormer and Morgan features, and runs
ChemFuse-ATC inference. The checkpoint and the two pretrained encoders described
above must be available before running the example:

```powershell
conda run -n chemfuse-atc python scripts\predict_single_smiles.py `
  --smiles "CC(=O)OC1=CC=CC=C1C(=O)O" `
  --checkpoint checkpoints\ATC_SMILES_full_4modality\full_model.pth `
  --outdir outputs\single_smiles_aspirin
```

The command writes canonicalized input, extracted features and ranked ATC
predictions to the output directory. The final summary is
`outputs/single_smiles_aspirin/single_smiles_prediction.json`.

Example output from the demonstration run:

```text
[standardized SMILES] CC(=O)Oc1ccccc1C(=O)O
[top predictions: l1]
  B: 0.999924
  A: 0.999726
  N: 0.999486
  V: 0.004571
  S: 0.001494
```

These values are illustrative. Predictions may differ if different model
weights or thresholds are used.

RDKit standardization is performed as follows:

```python
from rdkit import Chem

molecule = Chem.MolFromSmiles(input_smiles)
if molecule is None:
    raise ValueError("Invalid SMILES")

standardized_smiles = Chem.MolToSmiles(
    molecule,
    canonical=True,
    isomericSmiles=True,
)
```

This step validates and sanitizes the molecule and produces a canonical SMILES
while retaining stereochemistry. Salt removal is optional because it can change
the chemical entity used for prediction. Add `--strip-salts` to retain the
largest organic fragment using RDKit's `LargestFragmentChooser`.

By default, the prediction threshold is read from `test_metrics.json` next to
the checkpoint. It can be overridden with `--threshold`.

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
