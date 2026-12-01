# ChemFuse-ATC 最小可运行版本

该仓库包含 ChemFuse-ATC 的源代码、配置文件、示例数据和使用说明。缓存特征、
预训练编码器权重和训练好的 checkpoint 不纳入 Git 跟踪，需要单独下载。

## 数据与模型资产

仓库中包含 CSV 数据集。以下文件及目录用于训练、特征提取和推理：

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

### 预训练编码器权重

| 模型 | 权重下载 | 上游代码 |
|---|---|---|
| ImageMol | [官方预训练权重](https://drive.google.com/file/d/1wQfby8JIhgo3DxPvFeHXPc14wS-b4KB5/view?usp=sharing) | [HongxinXiang/ImageMol](https://github.com/HongxinXiang/ImageMol) |
| MolFormer | [IBM `MoLFormer-XL-both-10pct`](https://huggingface.co/ibm/MoLFormer-XL-both-10pct) | [IBM/MoLFormer](https://github.com/IBM/molformer) |

将 ImageMol 权重保存为
`pretrained/ImageMol/ImageMol.pth.tar`。MolFormer 的 `model.safetensors`
及模型和 tokenizer 配置文件应放在
`pretrained/MolFormer_XL_both_10pct/`。

## 安装

在本目录下执行：

```powershell
conda run -n chemfuse-atc python -m pip install -e .
```

## 使用已有 checkpoint 推理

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

## 使用预训练编码器提取特征

以下命令使用两条分子验证 ImageMol、MolFormer 和 Morgan 特征提取流程：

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

## 单折训练测试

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
