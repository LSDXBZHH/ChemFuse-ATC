from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

from chemfuse.config import parse_args_with_config
from chemfuse.data import (
    CachedGNNATCDataset,
    build_collate_fn,
    build_graphs,
    load_feature_arrays,
    normalize_modalities,
)
from chemfuse.label_utils import labels_for_row, parse_levels, standardize_dataframe
from chemfuse.metrics import multilabel_metrics
from chemfuse.models import CachedGNNFusionATC
from chemfuse.utils import move_batch_to_device, resolve_device, save_json


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ChemFuse-ATC inference from a trained checkpoint."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=PROJECT_ROOT / "outputs" / "predict")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--thresholds-json", type=Path, default=None)
    parser.add_argument(
        "--allow-unlabeled",
        action="store_true",
        help="Run prediction on a CSV without label columns and skip evaluation metrics.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu", default="0")
    return parse_args_with_config(parser)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def find_label_map(checkpoint_dir: Path, level: str) -> Path | None:
    candidates = [
        checkpoint_dir / f"label_map_{level}.csv",
        checkpoint_dir / level / "label_map.csv",
        checkpoint_dir / "test" / level / "label_map.csv",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load_checkpoint_metadata(checkpoint_path: Path) -> tuple[dict, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config_candidates = [
        checkpoint_path.parent / "train_config.json",
        checkpoint_path.parent / "config.json",
    ]
    adjacent_config = {}
    for path in config_candidates:
        if path.is_file():
            adjacent_config = load_json(path)
            break

    args_payload = checkpoint.get("args", adjacent_config.get("args", {}))
    modalities = checkpoint.get("modalities", adjacent_config.get("modalities"))
    levels = checkpoint.get("levels", adjacent_config.get("levels"))
    level_dims = checkpoint.get(
        "level_dims",
        adjacent_config.get("level_dims", adjacent_config.get("label_dims")),
    )
    vector_dims = checkpoint.get("vector_dims", adjacent_config.get("vector_dims"))
    if not modalities or not levels or not level_dims or vector_dims is None:
        raise ValueError(
            "Checkpoint metadata is incomplete. Supply a self-describing checkpoint "
            "or place train_config.json/config.json next to the checkpoint."
        )

    model_config = checkpoint.get("model_config")
    if not model_config:
        model_config = {
            "encoder_hidden_dim": args_payload.get("encoder_hidden_dim", 512),
            "modality_dim": args_payload.get("modality_dim", 256),
            "fusion_hidden_dim": args_payload.get("fusion_hidden_dim", 512),
            "fusion_mode": args_payload.get("fusion", "gated"),
            "fusion_heads": args_payload.get("fusion_heads", 4),
            "dropout": args_payload.get("dropout", 0.30),
            "vector_encoder": args_payload.get("vector_encoder", "rescnn"),
            "conv_channels": args_payload.get("conv_channels", 64),
            "conv_layers": args_payload.get("conv_layers", 2),
            "conv_kernel_size": args_payload.get("conv_kernel_size", 5),
            "gnn_hidden_dim": args_payload.get("gnn_hidden_dim", 256),
            "gnn_num_layers": args_payload.get("gnn_num_layers", 4),
            "gnn_dropout": args_payload.get("gnn_dropout", 0.20),
            "gnn_backbone": args_payload.get("gnn_backbone", "dgcn"),
        }

    label_vocabs = checkpoint.get("label_vocabs")
    if not label_vocabs:
        label_vocabs = {}
        for level in levels:
            label_map_path = find_label_map(checkpoint_path.parent, level)
            if label_map_path is None:
                raise ValueError(
                    f"No label map found for {level}. Place label_map.csv under "
                    f"{checkpoint_path.parent / level} or provide a self-describing checkpoint."
                )
            label_map = pd.read_csv(label_map_path, encoding="utf-8-sig")
            label_vocabs[level] = label_map.sort_values("class_index")["atc_code"].astype(str).tolist()

    metadata = {
        "modalities": list(modalities),
        "levels": list(levels),
        "level_dims": dict(level_dims),
        "vector_dims": dict(vector_dims),
        "label_vocabs": label_vocabs,
        "model_config": model_config,
    }
    return checkpoint, metadata


def load_test_table(
    csv_path: Path,
    levels: list[str],
    label_vocabs: dict,
    allow_unlabeled: bool = False,
) -> tuple[pd.DataFrame, dict]:
    frame = pd.read_csv(csv_path)
    if "fold" not in frame.columns:
        frame["fold"] = 0
    table = standardize_dataframe(frame).reset_index(drop=True)
    labels = {}
    for level in levels:
        if allow_unlabeled:
            labels[level] = np.zeros(
                (len(table), len(label_vocabs[level])),
                dtype=np.float32,
            )
        else:
            labels[level] = np.stack(
                [
                    labels_for_row(row, level, label_vocabs[level])
                    for _, row in table.iterrows()
                ],
                axis=0,
            ).astype(np.float32)
    return table, labels


def resolve_thresholds(args: argparse.Namespace, levels: list[str]) -> dict[str, float]:
    thresholds = {level: float(args.threshold) for level in levels}
    if args.thresholds_json:
        payload = load_json(args.thresholds_json)
        source = payload.get("thresholds", payload)
        for level in levels:
            if level not in source:
                raise ValueError(f"Threshold for {level} was not found in {args.thresholds_json}")
            thresholds[level] = float(source[level])
    return thresholds


@torch.no_grad()
def predict(model, loader, device, levels):
    model.eval()
    arrays = {level: {"y_true": [], "y_prob": []} for level in levels}
    indices = []
    gate_weights = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch)
        for level in levels:
            arrays[level]["y_true"].append(batch[f"y_{level}"].detach().cpu().numpy())
            arrays[level]["y_prob"].append(torch.sigmoid(outputs[level]).detach().cpu().numpy())
        indices.append(batch["index"].detach().cpu().numpy())
        if "_gate_weights" in outputs:
            gate_weights.append(outputs["_gate_weights"].detach().cpu().numpy())
    output = {
        level: {
            "y_true": np.concatenate(values["y_true"], axis=0),
            "y_prob": np.concatenate(values["y_prob"], axis=0),
        }
        for level, values in arrays.items()
    }
    return output, np.concatenate(indices), np.concatenate(gate_weights) if gate_weights else None


def save_predictions(table, arrays, indices, level, vocab, threshold, path):
    selected = table.iloc[indices].reset_index(drop=True)
    y_true = arrays[level]["y_true"]
    y_prob = arrays[level]["y_prob"]
    y_pred = (y_prob >= threshold).astype(int)
    rows = []
    for i, row in selected.iterrows():
        top1 = int(y_prob[i].argmax())
        rows.append(
            {
                "id": row["id"],
                "smiles": row["smiles"],
                "fold": int(row["fold"]),
                "level": level,
                "true_codes": [vocab[j] for j in np.flatnonzero(y_true[i])],
                "pred_codes": [vocab[j] for j in np.flatnonzero(y_pred[i])],
                "top1_code": vocab[top1],
                "top1_probability": float(y_prob[i, top1]),
                "y_true": y_true[i].astype(int).tolist(),
                "y_pred": y_pred[i].astype(int).tolist(),
                "y_prob": [round(float(value), 6) for value in y_prob[i].tolist()],
                "threshold": float(threshold),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return y_pred


def save_per_class_metrics(y_true, y_prob, y_pred, vocab, path):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    rows = []
    for index, code in enumerate(vocab):
        auc = np.nan
        ap = np.nan
        if np.unique(y_true[:, index]).size == 2:
            auc = float(roc_auc_score(y_true[:, index], y_prob[:, index]))
            ap = float(average_precision_score(y_true[:, index], y_prob[:, index]))
        rows.append(
            {
                "class_index": index,
                "atc_code": code,
                "support": int(support[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "roc_auc": auc,
                "average_precision": ap,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device, args.gpu)
    checkpoint, metadata = load_checkpoint_metadata(args.checkpoint)
    modalities = normalize_modalities(metadata["modalities"])
    levels = parse_levels(",".join(metadata["levels"]))
    label_vocabs = {level: list(metadata["label_vocabs"][level]) for level in levels}

    table, labels = load_test_table(
        args.csv,
        levels,
        label_vocabs,
        allow_unlabeled=args.allow_unlabeled,
    )
    features, feature_dims = load_feature_arrays(args.feature_dir, table, modalities)
    expected_dims = {key: int(value) for key, value in metadata["vector_dims"].items()}
    if feature_dims != expected_dims:
        raise ValueError(f"Feature dimensions {feature_dims} != checkpoint dimensions {expected_dims}")
    graphs = build_graphs(table) if "gnn" in modalities else None

    model_config = metadata["model_config"]
    model = CachedGNNFusionATC(
        modalities=modalities,
        vector_input_dims=feature_dims,
        level_dims=metadata["level_dims"],
        **model_config,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    indices = np.arange(len(table), dtype=np.int64)
    dataset = CachedGNNATCDataset(
        table, labels, features, graphs, indices, modalities, levels
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=build_collate_fn(modalities, levels),
    )
    arrays, predicted_indices, gate_weights = predict(model, loader, device, levels)

    args.outdir.mkdir(parents=True, exist_ok=True)
    thresholds = resolve_thresholds(args, levels)
    metrics = {}
    for level in levels:
        level_dir = args.outdir / level
        level_dir.mkdir(parents=True, exist_ok=True)
        threshold = thresholds[level]
        pd.DataFrame(
            [
                {"class_index": index, "atc_code": code}
                for index, code in enumerate(label_vocabs[level])
            ]
        ).to_csv(level_dir / "label_map.csv", index=False, encoding="utf-8-sig")
        save_predictions(
            table,
            arrays,
            predicted_indices,
            level,
            label_vocabs[level],
            threshold,
            level_dir / f"predictions_{level}.csv",
        )
        if args.allow_unlabeled:
            metrics[level] = {
                "threshold": threshold,
                "unlabeled": True,
            }
        else:
            level_metrics = multilabel_metrics(
                arrays[level]["y_true"], arrays[level]["y_prob"], threshold
            )
            level_metrics["threshold"] = threshold
            metrics[level] = level_metrics
            pd.DataFrame([level_metrics]).to_csv(
                level_dir / f"metrics_{level}.csv",
                index=False,
                encoding="utf-8-sig",
            )
            y_pred = (arrays[level]["y_prob"] >= threshold).astype(int)
            save_per_class_metrics(
                arrays[level]["y_true"],
                arrays[level]["y_prob"],
                y_pred,
                label_vocabs[level],
                level_dir / f"per_class_metrics_{level}.csv",
            )
        if gate_weights is not None and gate_weights.size:
            np.save(level_dir / f"gate_weights_{level}.npy", gate_weights)

    save_json(
        {
            "checkpoint": str(args.checkpoint),
            "test_csv": str(args.csv),
            "feature_dir": str(args.feature_dir),
            "modalities": modalities,
            "levels": levels,
            "num_samples": int(len(table)),
            "unlabeled": bool(args.allow_unlabeled),
            "thresholds": thresholds,
            "metrics": metrics,
        },
        args.outdir / "prediction_metrics.json",
    )
    print(f"[saved] {args.outdir / 'prediction_metrics.json'}")


if __name__ == "__main__":
    main()
