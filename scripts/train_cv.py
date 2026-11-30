from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
    split_indices_by_fold,
)
from chemfuse.label_utils import available_levels_from_df, codes_for_label, parse_levels
from chemfuse.metrics import multilabel_metrics, select_best_threshold
from chemfuse.models import CachedGNNFusionATC
from chemfuse.models.model import count_parameters
from chemfuse.utils import append_jsonl, move_batch_to_device, resolve_device, save_json, set_seed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data" / "our_data_final_atc_code_canonical_label_5fold.csv"
DEFAULT_FEATURE_DIR = PROJECT_ROOT / "features" / "our_data"
DEFAULT_OUTDIR = PROJECT_ROOT / "outputs" / "chemfuse_cv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cached-vector + trainable-GNN multimodal ATC classifier.")
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--feature-dir", default=str(DEFAULT_FEATURE_DIR))
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument("--modalities", default="image,molformer,morgan,gnn")
    parser.add_argument("--levels", default="l1")
    parser.add_argument("--folds", default="all")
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
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--select-metric", default="micro_f1")
    parser.add_argument("--early-stop-metric", default="micro_f1")
    parser.add_argument("--early-stop-patience", type=int, default=15)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--threshold-grid-start", type=float, default=0.1)
    parser.add_argument("--threshold-grid-end", type=float, default=0.9)
    parser.add_argument("--threshold-grid-steps", type=int, default=17)
    return parse_args_with_config(parser)


def metric_value(summary: dict, metric_name: str) -> float:
    if metric_name in summary:
        return float(summary[metric_name])
    key = f"mean_{metric_name}"
    if key in summary:
        return float(summary[key])
    raise ValueError(f"Metric {metric_name} not found in summary keys: {sorted(summary)}")


def run_epoch(model, loader, criterion_map, optimizer, device, levels, train: bool, scaler=None, grad_clip: float = 5.0) -> float:
    model.train(train)
    total_loss = 0.0
    total_n = 0
    if train:
        optimizer.zero_grad(set_to_none=True)
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        batch_size = len(batch["id"])
        ctx = torch.amp.autocast(device_type=device.type, enabled=scaler is not None)
        with ctx:
            outputs = model(batch)
            loss = 0.0
            for level in levels:
                target = batch[f"y_{level}"].float()
                loss = loss + criterion_map[level](outputs[level], target)
            loss = loss / max(len(levels), 1)
        if train:
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach().cpu()) * batch_size
        total_n += batch_size
    return total_loss / max(total_n, 1)


@torch.no_grad()
def evaluate(model, loader, criterion_map, device, levels, threshold_grid: np.ndarray, select_metric: str):
    model.eval()
    total_loss = 0.0
    total_n = 0
    collected = {level: {"y_true": [], "y_prob": []} for level in levels}
    indices = []
    gate_weights = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch)
        batch_loss = 0.0
        for level in levels:
            target = batch[f"y_{level}"].float()
            batch_loss = batch_loss + criterion_map[level](outputs[level], target)
            collected[level]["y_true"].append(target.detach().cpu().numpy())
            collected[level]["y_prob"].append(torch.sigmoid(outputs[level]).detach().cpu().numpy())
        batch_loss = batch_loss / max(len(levels), 1)
        total_loss += float(batch_loss.detach().cpu()) * len(batch["id"])
        total_n += len(batch["id"])
        indices.append(batch["index"].detach().cpu().numpy())
        if "_gate_weights" in outputs:
            gate_weights.append(outputs["_gate_weights"].detach().cpu().numpy())

    metrics = {}
    thresholds = {}
    summary_items = {"sample_f1": [], "micro_f1": [], "macro_f1": [], "jaccard_samples": []}
    pred_label_counts = []
    arrays = {}
    for level in levels:
        y_true = np.concatenate(collected[level]["y_true"], axis=0)
        y_prob = np.concatenate(collected[level]["y_prob"], axis=0)
        threshold, level_metrics = select_best_threshold(y_true, y_prob, threshold_grid, select_metric)
        thresholds[level] = threshold
        metrics[level] = level_metrics
        arrays[level] = {"y_true": y_true, "y_prob": y_prob}
        for key in summary_items:
            summary_items[key].append(level_metrics.get(key, float("nan")))
        pred_label_counts.append(level_metrics.get("mean_pred_label_count", float("nan")))

    summary = {f"mean_{key}": float(np.nanmean(values)) for key, values in summary_items.items()}
    summary["mean_pred_label_count"] = float(np.nanmean(pred_label_counts))
    summary["loss"] = total_loss / max(total_n, 1)
    result = {
        "loss": summary["loss"],
        "metrics": metrics,
        "thresholds": thresholds,
        "summary": summary,
        "arrays": arrays,
        "indices": np.concatenate(indices, axis=0) if indices else np.asarray([], dtype=np.int64),
        "gate_weights": np.concatenate(gate_weights, axis=0) if gate_weights else None,
    }
    return result


def save_predictions(table: pd.DataFrame, result: dict, level: str, vocab: list[str], threshold: float, path: Path) -> None:
    indices = result["indices"]
    y_true = result["arrays"][level]["y_true"]
    y_prob = result["arrays"][level]["y_prob"]
    y_pred = (y_prob >= threshold).astype(int)
    rows = []
    selected = table.iloc[indices].reset_index(drop=True)
    for i, row in selected.iterrows():
        prob = y_prob[i]
        top1 = int(prob.argmax())
        rows.append(
            {
                "id": row["id"],
                "smiles": row["smiles"],
                "fold": int(row["fold"]),
                "level": level,
                "true_codes": codes_for_label(y_true[i], vocab),
                "pred_codes": codes_for_label(y_pred[i], vocab),
                "top1_code": vocab[top1],
                "top1_probability": float(prob[top1]),
                "y_true": y_true[i].astype(int).tolist(),
                "y_pred": y_pred[i].astype(int).tolist(),
                "y_prob": [round(float(x), 6) for x in prob.tolist()],
                "threshold": float(threshold),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def train_one_fold(args, table, labels, label_vocabs, feature_arrays, vector_dims, graphs, modalities, levels, fold, device):
    folds = table["fold"].to_numpy(dtype=int)
    train_idx, valid_idx = split_indices_by_fold(folds, fold)
    train_ds = CachedGNNATCDataset(table, labels, feature_arrays, graphs, train_idx, modalities, levels)
    valid_ds = CachedGNNATCDataset(table, labels, feature_arrays, graphs, valid_idx, modalities, levels)
    collate_fn = build_collate_fn(modalities, levels)
    generator = torch.Generator()
    generator.manual_seed(args.seed + int(fold))
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=generator,
        collate_fn=collate_fn,
    )
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    level_dims = {level: int(labels[level].shape[1]) for level in levels}
    model = CachedGNNFusionATC(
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

    criterion_map = {}
    for level in levels:
        if args.no_pos_weight:
            criterion_map[level] = nn.BCEWithLogitsLoss()
        else:
            criterion_map[level] = nn.BCEWithLogitsLoss(pos_weight=compute_pos_weight(labels[level], train_idx, args.max_pos_weight).to(device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=max(args.early_stop_patience // 3, 3))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    threshold_grid = np.linspace(args.threshold_grid_start, args.threshold_grid_end, args.threshold_grid_steps)

    fold_dir = Path(args.outdir) / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        {
            "fold": int(fold),
            "cv_mode": "5fold_train4_valid1",
            "train_folds": sorted(int(x) for x in np.unique(folds[train_idx])),
            "validation_fold": int(fold),
            "modalities": modalities,
            "levels": levels,
            "level_dims": level_dims,
            "vector_dims": vector_dims,
            "vector_encoder": args.vector_encoder,
            "conv_channels": args.conv_channels,
            "conv_layers": args.conv_layers,
            "conv_kernel_size": args.conv_kernel_size,
            "train_size": int(len(train_ds)),
            "valid_size": int(len(valid_ds)),
            "args": vars(args),
            "trainable_parameters": count_parameters(model),
        },
        fold_dir / "config.json",
    )

    print(f"\n[fold {fold}] modalities={modalities} levels={levels} train={len(train_ds)} valid={len(valid_ds)} params={count_parameters(model)}")
    best_score = -float("inf")
    best_early_score = -float("inf")
    best_epoch = 0
    best_result = None
    no_improve = 0
    checkpoint_path = fold_dir / "best_model.pth"
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion_map, optimizer, device, levels, True, scaler if scaler.is_enabled() else None, args.grad_clip)
        val_result = evaluate(model, valid_loader, criterion_map, device, levels, threshold_grid, args.select_metric)
        scheduler.step(val_result["loss"])
        summary = val_result["summary"]
        current = metric_value(summary, args.early_stop_metric)
        select_score = metric_value(summary, args.select_metric)
        log_row = {
            "fold": int(fold),
            "epoch": int(epoch),
            "train_loss": train_loss,
            "val_loss": val_result["loss"],
            "val_mean_micro_f1": summary["mean_micro_f1"],
            "val_mean_sample_f1": summary["mean_sample_f1"],
            "val_mean_jaccard_samples": summary["mean_jaccard_samples"],
            "val_mean_pred_label_count": summary["mean_pred_label_count"],
            "thresholds": val_result["thresholds"],
        }
        append_jsonl(log_row, fold_dir / "training_log.jsonl")
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_result['loss']:.4f} "
            f"val_micro_f1={summary['mean_micro_f1']:.4f} val_sample_f1={summary['mean_sample_f1']:.4f} "
            f"pred_labels={summary['mean_pred_label_count']:.3f}"
        )

        if not math.isnan(select_score) and select_score > best_score:
            best_score = select_score
            best_epoch = epoch
            best_result = {
                "metrics": val_result["metrics"],
                "thresholds": val_result["thresholds"],
                "summary": summary,
            }
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "modalities": modalities,
                    "levels": levels,
                    "level_dims": level_dims,
                    "vector_dims": vector_dims,
                    "args": vars(args),
                    "fold": int(fold),
                    "epoch": int(epoch),
                    "best_score": float(best_score),
                    "best_result": best_result,
                    "label_vocabs": label_vocabs,
                },
                checkpoint_path,
            )

        if current > best_early_score + args.early_stop_min_delta:
            best_early_score = current
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= args.early_stop_patience:
            print(f"[early-stop] fold={fold} epoch={epoch} best_epoch={best_epoch} best_{args.select_metric}={best_score:.5f}")
            break

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    final_result = evaluate(model, valid_loader, criterion_map, device, levels, threshold_grid, args.select_metric)
    save_json(
        {
            "fold": int(fold),
            "best_epoch": int(best_epoch),
            "best_score_metric": args.select_metric,
            "best_score": float(best_score),
            "final_summary": final_result["summary"],
            "final_metrics": final_result["metrics"],
            "thresholds": final_result["thresholds"],
            "elapsed_seconds": time.time() - start,
        },
        fold_dir / "metrics.json",
    )
    for level in levels:
        level_dir = fold_dir / level
        level_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"class_index": i, "atc_code": c} for i, c in enumerate(label_vocabs[level])]).to_csv(
            level_dir / "label_map.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame([final_result["metrics"][level]]).to_csv(level_dir / f"metrics_{level}.csv", index=False, encoding="utf-8-sig")
        save_predictions(
            table,
            final_result,
            level,
            label_vocabs[level],
            final_result["thresholds"][level],
            level_dir / f"predictions_{level}_fold{fold}.csv",
        )
    return {
        "fold": int(fold),
        "best_epoch": int(best_epoch),
        "best_score": float(best_score),
        **{f"final_{k}": v for k, v in final_result["summary"].items()},
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device, args.gpu)
    raw_df = pd.read_csv(args.csv)
    available = available_levels_from_df(raw_df)
    levels = parse_levels(args.levels, available)
    modalities = normalize_modalities(args.modalities)
    table, label_vocabs, labels = load_table(args.csv, levels, args.max_samples, args.seed)
    feature_arrays, vector_dims = load_feature_arrays(args.feature_dir, table, modalities)
    graphs = build_graphs(table) if "gnn" in modalities else None
    folds = sorted(int(x) for x in table["fold"].dropna().unique()) if args.folds.lower() == "all" else [int(x) for x in args.folds.split(",")]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    save_json(
        {
            "csv": args.csv,
            "feature_dir": args.feature_dir,
            "modalities": modalities,
            "levels": levels,
            "available_levels": available,
            "num_samples": int(len(table)),
            "folds": folds,
            "fold_counts": {str(k): int(v) for k, v in table["fold"].value_counts().sort_index().items()},
            "label_dims": {level: int(labels[level].shape[1]) for level in levels},
            "vector_dims": vector_dims,
            "vector_encoder": args.vector_encoder,
            "args": vars(args),
        },
        outdir / "run_config.json",
    )

    rows = []
    for fold in folds:
        rows.append(train_one_fold(args, table, labels, label_vocabs, feature_arrays, vector_dims, graphs, modalities, levels, fold, device))
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "summary.csv", index=False, encoding="utf-8-sig")
    print(f"[saved] {outdir / 'summary.csv'}")


if __name__ == "__main__":
    main()
