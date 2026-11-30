from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

from chemfuse.config import parse_args_with_config
from chemfuse.data import (
    CachedGNNATCDataset,
    build_collate_fn,
    build_graphs,
    compute_pos_weight,
    load_feature_arrays,
    load_table,
    normalize_modalities,
)
from chemfuse.label_utils import available_levels_from_df, labels_for_row, parse_levels, standardize_dataframe
from chemfuse.metrics import multilabel_metrics
from chemfuse.models import CachedGNNFusionATC
from chemfuse.utils import append_jsonl, move_batch_to_device, resolve_device, save_json, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CSV = PROJECT_ROOT / "data" / "ATC_SMILES.csv"
DEFAULT_TRAIN_FEATURES = PROJECT_ROOT / "features" / "ATC_SMILES_all"
DEFAULT_TEST_CSV = PROJECT_ROOT / "data" / "our_data_unique.csv"
DEFAULT_TEST_FEATURES = PROJECT_ROOT / "features" / "our_data_unique"
DEFAULT_OUTDIR = PROJECT_ROOT / "outputs" / "full_train_external_test"


LEVEL1_CODES = ["A", "B", "C", "D", "G", "H", "J", "L", "M", "N", "P", "R", "S", "V"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one GraphATC fusion model on all rows, then evaluate it on an external CSV."
    )
    parser.add_argument("--csv", default=str(DEFAULT_TRAIN_CSV), help="Full training CSV")
    parser.add_argument("--feature-dir", default=str(DEFAULT_TRAIN_FEATURES), help="Cached training features")
    parser.add_argument("--test-csv", default=str(DEFAULT_TEST_CSV), help="External test CSV")
    parser.add_argument("--test-feature-dir", default=str(DEFAULT_TEST_FEATURES), help="Cached test features")
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument("--modalities", default="image,molformer,morgan,gnn")
    parser.add_argument("--levels", default="l1")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--encoder-hidden-dim", type=int, default=512)
    parser.add_argument("--modality-dim", type=int, default=256)
    parser.add_argument("--vector-encoder", default="rescnn", choices=["mlp", "rescnn"])
    parser.add_argument("--conv-channels", type=int, default=64)
    parser.add_argument("--conv-layers", type=int, default=2)
    parser.add_argument("--conv-kernel-size", type=int, default=5)
    parser.add_argument("--fusion-hidden-dim", type=int, default=512)
    parser.add_argument("--fusion", default="gated", choices=["concat", "gated", "attn", "self_attn", "crossattn", "cross_attn"])
    parser.add_argument("--fusion-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--gnn-hidden-dim", type=int, default=256)
    parser.add_argument("--gnn-num-layers", type=int, default=4)
    parser.add_argument("--gnn-dropout", type=float, default=0.20)
    parser.add_argument("--gnn-backbone", default="dgcn", choices=["gin", "dgcn"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-pos-weight", type=float, default=50.0)
    parser.add_argument("--no-pos-weight", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fixed threshold used for external inference. Do not tune it on the test labels.",
    )
    parser.add_argument(
        "--thresholds-json",
        default=None,
        help="Optional prior metrics.json containing a validation-selected thresholds mapping.",
    )
    parser.add_argument(
        "--load-checkpoint",
        default=None,
        help="Skip training and load an existing full_model.pth for external prediction.",
    )
    return parse_args_with_config(parser)


def build_model(args, modalities, level_dims, vector_dims, device):
    return CachedGNNFusionATC(
        modalities=modalities,
        vector_input_dims=vector_dims,
        level_dims=level_dims,
        encoder_hidden_dim=args.encoder_hidden_dim,
        modality_dim=args.modality_dim,
        fusion_hidden_dim=args.fusion_hidden_dim,
        fusion_mode=args.fusion,
        fusion_heads=args.fusion_heads,
        dropout=args.dropout,
        vector_encoder=args.vector_encoder,
        conv_channels=args.conv_channels,
        conv_layers=args.conv_layers,
        conv_kernel_size=args.conv_kernel_size,
        gnn_hidden_dim=args.gnn_hidden_dim,
        gnn_num_layers=args.gnn_num_layers,
        gnn_dropout=args.gnn_dropout,
        gnn_backbone=args.gnn_backbone,
    ).to(device)


def train_full(
    args,
    table,
    labels,
    label_vocabs,
    feature_arrays,
    vector_dims,
    graphs,
    modalities,
    levels,
    device,
):
    indices = np.arange(len(table), dtype=np.int64)
    dataset = CachedGNNATCDataset(table, labels, feature_arrays, graphs, indices, modalities, levels)
    collate_fn = build_collate_fn(modalities, levels)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=generator,
        collate_fn=collate_fn,
    )

    level_dims = {level: int(labels[level].shape[1]) for level in levels}
    model = build_model(args, modalities, level_dims, vector_dims, device)
    criterion_map = {}
    for level in levels:
        if args.no_pos_weight:
            criterion_map[level] = nn.BCEWithLogitsLoss()
        else:
            criterion_map[level] = nn.BCEWithLogitsLoss(
                pos_weight=compute_pos_weight(labels[level], indices, args.max_pos_weight).to(device)
            )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = outdir / "full_model.pth"
    model_config = {
        "encoder_hidden_dim": args.encoder_hidden_dim,
        "modality_dim": args.modality_dim,
        "fusion_hidden_dim": args.fusion_hidden_dim,
        "fusion_mode": args.fusion,
        "fusion_heads": args.fusion_heads,
        "dropout": args.dropout,
        "vector_encoder": args.vector_encoder,
        "conv_channels": args.conv_channels,
        "conv_layers": args.conv_layers,
        "conv_kernel_size": args.conv_kernel_size,
        "gnn_hidden_dim": args.gnn_hidden_dim,
        "gnn_num_layers": args.gnn_num_layers,
        "gnn_dropout": args.gnn_dropout,
        "gnn_backbone": args.gnn_backbone,
    }
    checkpoint_payload = {
        "schema_version": 1,
        "model_state_dict": model.state_dict(),
        "modalities": modalities,
        "levels": levels,
        "level_dims": level_dims,
        "vector_dims": vector_dims,
        "label_vocabs": label_vocabs,
        "model_config": model_config,
        "args": vars(args),
    }
    save_json(
        {
            "train_mode": "full_all_samples",
            "csv": args.csv,
            "feature_dir": args.feature_dir,
            "modalities": modalities,
            "levels": levels,
            "level_dims": level_dims,
            "vector_dims": vector_dims,
            "train_size": int(len(dataset)),
            "vector_encoder": args.vector_encoder,
            "args": vars(args),
        },
        outdir / "train_config.json",
    )

    print(
        f"[full-train] samples={len(dataset)} modalities={modalities} "
        f"levels={levels} device={device}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        total_loss = 0.0
        total_n = 0
        optimizer.zero_grad(set_to_none=True)

        for batch in loader:
            batch = move_batch_to_device(batch, device)
            batch_size = len(batch["id"])
            with torch.amp.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                outputs = model(batch)
                loss = 0.0
                for level in levels:
                    loss = loss + criterion_map[level](outputs[level], batch[f"y_{level}"].float())
                loss = loss / max(len(levels), 1)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach().cpu()) * batch_size
            total_n += batch_size

        scheduler.step()
        mean_loss = total_loss / max(total_n, 1)
        elapsed = time.time() - started
        append_jsonl(
            {
                "epoch": epoch,
                "train_loss": mean_loss,
                "lr": optimizer.param_groups[0]["lr"],
                "elapsed_seconds": elapsed,
            },
            outdir / "training_log.jsonl",
        )
        print(f"epoch={epoch:03d} train_loss={mean_loss:.6f} time={elapsed:.1f}s")
        if epoch % args.save_every == 0 or epoch == args.epochs:
            checkpoint_payload["model_state_dict"] = model.state_dict()
            torch.save(checkpoint_payload, checkpoint_path)

    checkpoint_payload["model_state_dict"] = model.state_dict()
    torch.save(checkpoint_payload, checkpoint_path)
    return model, level_dims


def load_test_table(csv_path, levels, label_vocabs):
    frame = pd.read_csv(csv_path)
    if "fold" not in frame.columns:
        frame["fold"] = 0
    table = standardize_dataframe(frame).reset_index(drop=True)

    labels = {}
    valid_mask = np.ones(len(table), dtype=bool)
    for level in levels:
        rows = []
        ok = []
        for _, row in table.iterrows():
            try:
                rows.append(labels_for_row(row, level, label_vocabs[level]))
                ok.append(True)
            except Exception:
                rows.append(np.zeros(len(label_vocabs[level]), dtype=np.float32))
                ok.append(False)
        labels[level] = np.stack(rows, axis=0).astype(np.float32)
        valid_mask &= np.asarray(ok, dtype=bool)

    if not valid_mask.all():
        print(f"[test-data] dropped {int((~valid_mask).sum())} rows without valid labels")
        table = table.loc[valid_mask].reset_index(drop=True)
        labels = {level: values[valid_mask] for level, values in labels.items()}
    return table, labels


@torch.no_grad()
def predict_external(model, loader, device, levels):
    model.eval()
    collected = {level: {"y_true": [], "y_prob": []} for level in levels}
    indices = []
    gate_weights = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch)
        for level in levels:
            collected[level]["y_true"].append(batch[f"y_{level}"].detach().cpu().numpy())
            collected[level]["y_prob"].append(torch.sigmoid(outputs[level]).detach().cpu().numpy())
        indices.append(batch["index"].detach().cpu().numpy())
        if "_gate_weights" in outputs:
            gate_weights.append(outputs["_gate_weights"].detach().cpu().numpy())
    return {
        level: {
            "y_true": np.concatenate(values["y_true"], axis=0),
            "y_prob": np.concatenate(values["y_prob"], axis=0),
        }
        for level, values in collected.items()
    }, np.concatenate(indices), np.concatenate(gate_weights) if gate_weights else None


def resolve_thresholds(args, levels):
    thresholds = {level: float(args.threshold) for level in levels}
    if args.thresholds_json:
        with open(args.thresholds_json, "r", encoding="utf-8") as file:
            payload = json.load(file)
        source = payload.get("thresholds", payload)
        for level in levels:
            if level not in source:
                raise ValueError(f"Threshold for {level} not found in {args.thresholds_json}")
            thresholds[level] = float(source[level])
    return thresholds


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
                "y_prob": [round(float(x), 6) for x in y_prob[i].tolist()],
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
        col_true = y_true[:, index]
        col_prob = y_prob[:, index]
        auc = np.nan
        ap = np.nan
        if np.unique(col_true).size == 2:
            auc = float(roc_auc_score(col_true, col_prob))
            ap = float(average_precision_score(col_true, col_prob))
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
    set_seed(args.seed)
    device = resolve_device(args.device, args.gpu)
    modalities = normalize_modalities(args.modalities)
    raw_train = pd.read_csv(args.csv)
    levels = parse_levels(args.levels, available_levels_from_df(raw_train))

    train_table, label_vocabs, train_labels = load_table(args.csv, levels)
    if (
        "l1" in label_vocabs
        and len(label_vocabs["l1"]) == len(LEVEL1_CODES)
        and all(code.startswith("l1_") for code in label_vocabs["l1"])
    ):
        label_vocabs["l1"] = LEVEL1_CODES
    train_features, vector_dims = load_feature_arrays(args.feature_dir, train_table, modalities)
    level_dims = {level: int(train_labels[level].shape[1]) for level in levels}
    if args.load_checkpoint:
        model = build_model(args, modalities, level_dims, vector_dims, device)
        checkpoint = torch.load(args.load_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"[load-model] {args.load_checkpoint}")
    else:
        train_graphs = build_graphs(train_table) if "gnn" in modalities else None
        model, level_dims = train_full(
            args,
            train_table,
            train_labels,
            label_vocabs,
            train_features,
            vector_dims,
            train_graphs,
            modalities,
            levels,
            device,
        )

    test_table, test_labels = load_test_table(args.test_csv, levels, label_vocabs)
    test_features, test_vector_dims = load_feature_arrays(args.test_feature_dir, test_table, modalities)
    if test_vector_dims != vector_dims:
        raise ValueError(f"Training feature dims {vector_dims} != test feature dims {test_vector_dims}")
    test_graphs = build_graphs(test_table) if "gnn" in modalities else None

    test_indices = np.arange(len(test_table), dtype=np.int64)
    test_dataset = CachedGNNATCDataset(
        test_table, test_labels, test_features, test_graphs, test_indices, modalities, levels
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=build_collate_fn(modalities, levels),
    )
    arrays, indices, gate_weights = predict_external(model, test_loader, device, levels)

    outdir = Path(args.outdir)
    thresholds = resolve_thresholds(args, levels)
    metrics = {}
    summaries = {"sample_f1": [], "micro_f1": [], "macro_f1": [], "jaccard_samples": []}
    for level in levels:
        threshold = thresholds[level]
        level_metrics = multilabel_metrics(arrays[level]["y_true"], arrays[level]["y_prob"], threshold)
        level_metrics["threshold"] = float(threshold)
        metrics[level] = level_metrics
        for key in summaries:
            summaries[key].append(level_metrics[key])

        level_dir = outdir / "test" / level
        level_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"class_index": i, "atc_code": code} for i, code in enumerate(label_vocabs[level])]).to_csv(
            level_dir / "label_map.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame([level_metrics]).to_csv(
            level_dir / f"metrics_{level}.csv", index=False, encoding="utf-8-sig"
        )
        y_pred = save_predictions(
            test_table,
            arrays,
            indices,
            level,
            label_vocabs[level],
            threshold,
            level_dir / f"predictions_{level}.csv",
        )
        save_per_class_metrics(
            arrays[level]["y_true"],
            arrays[level]["y_prob"],
            y_pred,
            label_vocabs[level],
            level_dir / f"per_class_metrics_{level}.csv",
        )
        if gate_weights is not None and gate_weights.size:
            np.save(level_dir / f"gate_weights_{level}.npy", gate_weights)

    summary = {f"mean_{key}": float(np.mean(values)) for key, values in summaries.items()}
    save_json(
        {
            "train_csv": args.csv,
            "test_csv": args.test_csv,
            "test_feature_dir": args.test_feature_dir,
            "modalities": modalities,
            "levels": levels,
            "num_test_samples": int(len(test_table)),
            "thresholds": thresholds,
            "metrics": metrics,
            "summary": summary,
            "checkpoint": str(outdir / "full_model.pth"),
        },
        outdir / "test_metrics.json",
    )
    pd.DataFrame(
        [
            {"level": level, "threshold": thresholds[level], **metrics[level]}
            for level in levels
        ]
    ).to_csv(outdir / "test_metrics.csv", index=False, encoding="utf-8-sig")
    print(f"[saved] {outdir / 'test_metrics.json'}")
    print(f"[saved] {outdir / 'test_metrics.csv'}")
    for level in levels:
        print(f"[{level}] {json.dumps(metrics[level], ensure_ascii=False, indent=2)}")


if __name__ == "__main__":
    main()
