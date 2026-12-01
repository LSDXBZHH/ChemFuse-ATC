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

## Extract features for the full ATC-SMILES dataset

This command extracts ImageMol, MolFormer and Morgan features for all 4,545
ATC-SMILES molecules and writes them to `features/ATC_SMILES_all`:

```powershell
conda run -n chemfuse-atc python scripts\extract_features.py `
  --csv data\ATC_SMILES.csv `
  --outdir features\ATC_SMILES_all `
  --modalities image,molformer,morgan `
  --batch-size 32 `
  --device auto `
  --gpu 0
```

Molecular graphs are constructed online from SMILES and do not require a cached
feature matrix.

## Train ChemFuse-ATC with five-fold cross-validation

### ATC-SMILES, L1

The provided configuration trains all four molecular representations on the
full 4,545-molecule ATC-SMILES dataset and evaluates all five folds:

```powershell
conda run -n chemfuse-atc python scripts\train_cv.py `
  --config configs\atc_smiles_l1.yaml
```

Training outputs are written to `outputs/atc_smiles_l1_fivefold`, including
`summary.csv`, fold-specific checkpoints, thresholds, metrics and predictions.

### HATC-Drug, L1-L4

First extract ImageMol, MolFormer and Morgan features for the complete
HATC-Drug dataset:

```powershell
conda run -n chemfuse-atc python scripts\extract_features.py `
  --csv data\our_data_final_atc_code_canonical_label_5fold.csv `
  --outdir features\our_data `
  --modalities image,molformer,morgan `
  --batch-size 32 `
  --device auto `
  --gpu 0
```

Then train one shared ChemFuse-ATC model with separate L1-L4 prediction heads
using all five folds:

```powershell
conda run -n chemfuse-atc python scripts\train_cv.py `
  --config configs\hatc_drug_l1_l4.yaml
```

Training outputs are written to `outputs/hatc_drug_l1_l4_fivefold`.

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

For a ChemFuse-ATC model package containing separate L1-L4 prediction heads,
the example below shows aspirin at a uniform probability threshold of `0.50`.
Labels with probability greater than or equal to `0.50` are reported:

```text
[standardized SMILES] CC(=O)Oc1ccccc1C(=O)O
[L1] A (0.555967), B (0.998674), N (0.993829)
[L2] A01 (0.562666), B01 (0.982766), N02 (0.997875)
[L3] A01A (0.995093), B01A (0.998654), N02B (0.999896)
[L4] A01AD (0.868986), B01AC (0.992576), N02BA (0.999000)
```

These values are illustrative. The L1-L4 example uses four-modality
ChemFuse-ATC models. Predictions may differ if different model weights or
thresholds are used.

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
while retaining stereochemistry.

## Reproducibility

- Random seed: 42
- Morgan fingerprint: radius 2, 2048 bits
- ImageMol embedding: 512 dimensions
- MolFormer embedding: 768 dimensions
- Fusion: gated
- External inference threshold: fixed, not tuned on test labels
