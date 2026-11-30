# ChemFuse-ATC 最小可运行版本

该仓库包含 ChemFuse-ATC 的代码、配置文件和使用说明。完整的本地测试包另外包含
实验数据、缓存特征、预训练编码器和一个已经训练好的四模态 ATC-SMILES
checkpoint；大文件不纳入 Git 跟踪，需要单独下载。

## 本地运行所需资产

- `data/ATC_SMILES.csv`
- `data/drug_data_5fold_similarity_split_ATC_SMILES.csv`
- `data/our_data_unique.csv`
- `data/our_data_final_atc_code_canonical_label_5fold.csv`
- `features/ATC_SMILES_all`
- `features/our_data`
- `features/our_data_unique`
- `pretrained/ImageMol/ImageMol.pth.tar`
- `pretrained/MolFormer_XL_both_10pct/model.safetensors`
- `checkpoints/ATC_SMILES_full_4modality/full_model.pth`

## 安装

在本目录下执行：

```powershell
conda run -n pytorch python -m pip install -e .
```

## 使用已有 checkpoint 推理

```powershell
conda run -n pytorch python scripts\predict.py `
  --checkpoint checkpoints\ATC_SMILES_full_4modality\full_model.pth `
  --csv data\ATC_SMILES.csv `
  --feature-dir features\ATC_SMILES_all `
  --outdir outputs\inference_atc_smiles `
  --threshold 0.5 `
  --device auto `
  --gpu 0
```

## 测试包内预训练权重与特征提取

以下命令用两条分子验证 ImageMol、MolFormer 和 Morgan 特征提取链路：

```powershell
conda run -n pytorch python scripts\extract_features.py `
  --csv data\ATC_SMILES.csv `
  --outdir outputs\smoke_features `
  --modalities image,molformer,morgan `
  --max-samples 2 `
  --batch-size 1 `
  --device auto `
  --gpu 0
```

## 单折训练测试

```powershell
conda run -n pytorch python scripts\train_cv.py `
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

本地测试包保留了大文件。上传 GitHub 前可以删除 `data/*.csv`、`features/`、
`checkpoints/` 中的权重和 `pretrained/` 中的权重，再通过 GitHub Releases、
Zenodo 或机构数据仓库提供。
