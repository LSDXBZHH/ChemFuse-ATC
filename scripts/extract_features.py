from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tv_models
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw
from torchvision import transforms
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from chemfuse.config import parse_args_with_config
from chemfuse.data import normalize_modalities
from chemfuse.graph_utils import build_morgan_matrix
from chemfuse.label_utils import standardize_dataframe
from chemfuse.utils import resolve_device, save_json, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data" / "ATC_SMILES.csv"
DEFAULT_OUTDIR = PROJECT_ROOT / "features" / "ATC_SMILES_all"
DEFAULT_IMAGEMOL = (
    PROJECT_ROOT / "pretrained" / "ImageMol" / "ImageMol.pth.tar"
)
DEFAULT_MOLFORMER = (
    PROJECT_ROOT / "pretrained" / "MolFormer_XL_both_10pct"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frozen ImageMol, MolFormer and Morgan features for cached ATC fusion.")
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument("--modalities", default="image,molformer,morgan")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--image-pretrained", default=str(DEFAULT_IMAGEMOL))
    parser.add_argument("--image-model-hint", default="ResNet18")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--molformer-pretrained-dir", default=str(DEFAULT_MOLFORMER))
    parser.add_argument("--max-length", type=int, default=202)
    parser.add_argument("--morgan-radius", type=int, default=2)
    parser.add_argument("--morgan-bits", type=int, default=2048)
    parser.add_argument("--use-chirality", action="store_true")
    return parse_args_with_config(parser)


def build_resnet(model_name: str):
    name = model_name.lower().strip()
    if name == "resnet18":
        return tv_models.resnet18(weights=None)
    if name == "resnet34":
        return tv_models.resnet34(weights=None)
    if name == "resnet50":
        return tv_models.resnet50(weights=None)
    if name == "resnet101":
        return tv_models.resnet101(weights=None)
    if name == "resnet152":
        return tv_models.resnet152(weights=None)
    raise ValueError(f"Unsupported ImageMol backbone: {model_name}")


def map_imagemol_key(key: str) -> str:
    key = key.replace("module.", "")
    if key.startswith("embedding_layer.0."):
        return key.replace("embedding_layer.0.", "conv1.")
    if key.startswith("embedding_layer.1."):
        return key.replace("embedding_layer.1.", "bn1.")
    if key.startswith("embedding_layer.4."):
        return key.replace("embedding_layer.4.", "layer1.")
    if key.startswith("embedding_layer.5."):
        return key.replace("embedding_layer.5.", "layer2.")
    if key.startswith("embedding_layer.6."):
        return key.replace("embedding_layer.6.", "layer3.")
    if key.startswith("embedding_layer.7."):
        return key.replace("embedding_layer.7.", "layer4.")
    return key


def load_imagemol_encoder(ckpt_path: str | Path, model_hint: str, device: torch.device) -> tuple[nn.Module, int, int]:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing ImageMol checkpoint: {ckpt_path}")
    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    arch = str(checkpoint.get("arch", model_hint))
    model = build_resnet(arch)
    feature_dim = model.fc.in_features
    model.fc = nn.Identity()
    state = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
    model_state = model.state_dict()
    loaded = {}
    for key, value in state.items():
        mapped = map_imagemol_key(key)
        if mapped in model_state and model_state[mapped].shape == value.shape:
            loaded[mapped] = value
    model_state.update(loaded)
    model.load_state_dict(model_state, strict=False)
    model.eval().to(device)
    for param in model.parameters():
        param.requires_grad = False
    return model, feature_dim, len(loaded)


def image_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def smiles_to_image(smiles: str, image_size: int) -> Image.Image:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid SMILES for image rendering: {smiles}")
    return Draw.MolToImage(mol, size=(image_size, image_size)).convert("RGB")


@torch.no_grad()
def extract_imagemol(table: pd.DataFrame, args: argparse.Namespace, device: torch.device) -> tuple[np.ndarray, dict]:
    model, feature_dim, loaded = load_imagemol_encoder(args.image_pretrained, args.image_model_hint, device)
    tfm = image_transform(args.image_size)
    features = []
    smiles = table["smiles"].astype(str).tolist()
    for start in tqdm(range(0, len(smiles), args.batch_size), desc="[imagemol]"):
        batch_smiles = smiles[start : start + args.batch_size]
        images = torch.stack([tfm(smiles_to_image(s, args.image_size)) for s in batch_smiles], dim=0).to(device)
        feat = model(images).detach().cpu().numpy().astype(np.float32)
        features.append(feat)
    return np.concatenate(features, axis=0), {"feature_dim": feature_dim, "loaded_tensors": loaded}


def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return summed / denom


@torch.no_grad()
def extract_molformer(table: pd.DataFrame, args: argparse.Namespace, device: torch.device) -> tuple[np.ndarray, dict]:
    tokenizer = AutoTokenizer.from_pretrained(args.molformer_pretrained_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(args.molformer_pretrained_dir, trust_remote_code=True, local_files_only=True)
    model.eval().to(device)
    for param in model.parameters():
        param.requires_grad = False
    smiles = table["smiles"].astype(str).tolist()
    features = []
    for start in tqdm(range(0, len(smiles), args.batch_size), desc="[molformer]"):
        batch_smiles = smiles[start : start + args.batch_size]
        enc = tokenizer(batch_smiles, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        outputs = model(**enc)
        pooled = getattr(outputs, "pooler_output", None)
        if pooled is None:
            pooled = masked_mean_pool(outputs.last_hidden_state, enc["attention_mask"])
        features.append(pooled.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(features, axis=0), {"feature_dim": int(model.config.hidden_size), "model_dir": str(args.molformer_pretrained_dir)}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device, args.gpu)
    modalities = [m for m in normalize_modalities(args.modalities) if m != "gnn"]
    if not modalities:
        raise ValueError("Feature extraction supports image, molformer and morgan. GNN is trained online.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.csv)
    if "fold" not in raw.columns:
        raw["fold"] = 0
    table = standardize_dataframe(raw)
    if args.max_samples and args.max_samples > 0:
        table = table.sample(n=min(args.max_samples, len(table)), random_state=args.seed).sort_values("id").reset_index(drop=True)
    else:
        table = table.reset_index(drop=True)

    table.to_csv(outdir / "metadata.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "csv": str(args.csv),
        "num_samples": int(len(table)),
        "modalities": modalities,
        "fold_counts": {str(k): int(v) for k, v in table["fold"].value_counts().sort_index().items()},
    }

    if "morgan" in modalities:
        arr = build_morgan_matrix(table["smiles"].astype(str).tolist(), args.morgan_radius, args.morgan_bits, args.use_chirality)
        np.save(outdir / "morgan_features.npy", arr)
        manifest["morgan"] = {"path": str(outdir / "morgan_features.npy"), "shape": list(arr.shape), "radius": args.morgan_radius, "bits": args.morgan_bits}
        print(f"[saved] {outdir / 'morgan_features.npy'} {arr.shape}")

    if "image" in modalities:
        arr, info = extract_imagemol(table, args, device)
        np.save(outdir / "image_features.npy", arr)
        info.update({"path": str(outdir / "image_features.npy"), "shape": list(arr.shape)})
        manifest["image"] = info
        print(f"[saved] {outdir / 'image_features.npy'} {arr.shape}")

    if "molformer" in modalities:
        arr, info = extract_molformer(table, args, device)
        np.save(outdir / "molformer_features.npy", arr)
        info.update({"path": str(outdir / "molformer_features.npy"), "shape": list(arr.shape)})
        manifest["molformer"] = info
        print(f"[saved] {outdir / 'molformer_features.npy'} {arr.shape}")

    save_json(manifest, outdir / "feature_manifest.json")
    print(f"[complete] feature directory: {outdir}")


if __name__ == "__main__":
    main()
