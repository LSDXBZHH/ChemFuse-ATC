from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from chemfuse.config import parse_args_with_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
TRAINER = SCRIPTS_DIR / "train_cv.py"
DEFAULT_DATASET = PROJECT_ROOT / "data" / "drug_data_5fold_similarity_split_ATC_SMILES.csv"
DEFAULT_FEATURE_DIR = PROJECT_ROOT / "features" / "ATC_SMILES_all"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "outputs" / "three_split_grid"
BASE_MODALITIES = ["image", "molformer", "morgan", "gnn"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run all 15 non-empty ResCNN modality combinations under the similarity, "
            "scaffold and random five-fold splits in drug_data_5fold_similarity_split_ATC_SMILES.csv."
        )
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--feature-dir", type=Path, default=DEFAULT_FEATURE_DIR)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument(
        "--split-columns",
        default="similarity_fold,scaffold_fold,random_fold",
        help="Comma-separated fold columns from the source dataset.",
    )
    parser.add_argument(
        "--include",
        default="",
        help="Optional semicolon-separated modality combinations, for example 'image;morgan,gnn'.",
    )
    parser.add_argument("--folds", default="all")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--vector-encoder", default="rescnn", choices=["mlp", "rescnn"])
    parser.add_argument("--fusion", default="gated", choices=["concat", "gated", "attn", "self_attn", "crossattn", "cross_attn"])
    parser.add_argument("--encoder-hidden-dim", type=int, default=512)
    parser.add_argument("--modality-dim", type=int, default=256)
    parser.add_argument("--fusion-hidden-dim", type=int, default=512)
    parser.add_argument("--fusion-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--conv-channels", type=int, default=64)
    parser.add_argument("--conv-layers", type=int, default=2)
    parser.add_argument("--conv-kernel-size", type=int, default=5)
    parser.add_argument("--gnn-hidden-dim", type=int, default=256)
    parser.add_argument("--gnn-num-layers", type=int, default=4)
    parser.add_argument("--gnn-dropout", type=float, default=0.20)
    parser.add_argument("--gnn-backbone", default="dgcn", choices=["gin", "dgcn"])
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-pos-weight", type=float, default=50.0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--select-metric", default="micro_f1")
    parser.add_argument("--early-stop-metric", default="micro_f1")
    parser.add_argument("--early-stop-patience", type=int, default=100)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--threshold-grid-start", type=float, default=0.1)
    parser.add_argument("--threshold-grid-end", type=float, default=0.9)
    parser.add_argument("--threshold-grid-steps", type=int, default=17)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--no-pos-weight", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip a split-combination if its summary.csv already exists.",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Do not train; collect metrics from completed runs.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue later split-combinations after a failed run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare split CSVs, validate inputs and print commands without training.",
    )
    return parse_args_with_config(parser)


def split_name(column: str) -> str:
    return column.removesuffix("_fold")


def combo_name(combo: tuple[str, ...]) -> str:
    return "__".join(combo)


def all_combinations() -> list[tuple[str, ...]]:
    return [
        combo
        for size in range(1, len(BASE_MODALITIES) + 1)
        for combo in itertools.combinations(BASE_MODALITIES, size)
    ]


def normalize_combo(text: str) -> tuple[str, ...]:
    aliases = {
        "fp": "morgan",
        "fingerprint": "morgan",
        "morganfp": "morgan",
        "graph": "gnn",
        "imagemol": "image",
    }
    values = []
    for item in text.split(","):
        name = aliases.get(item.strip().lower(), item.strip().lower())
        if not name:
            continue
        if name not in BASE_MODALITIES:
            raise ValueError(f"Unsupported modality: {name}")
        if name not in values:
            values.append(name)
    if not values:
        raise ValueError("A modality combination cannot be empty")
    return tuple(values)


def selected_combinations(include_text: str) -> list[tuple[str, ...]]:
    if not include_text.strip():
        return all_combinations()
    selected = {
        normalize_combo(item)
        for item in include_text.split(";")
        if item.strip()
    }
    return sorted(selected, key=lambda combo: (len(combo), combo))


def validate_static_paths(args: argparse.Namespace) -> None:
    required = [
        TRAINER,
        args.dataset,
        args.feature_dir / "metadata.csv",
        args.feature_dir / "image_features.npy",
        args.feature_dir / "molformer_features.npy",
        args.feature_dir / "morgan_features.npy",
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required files:\n" + "\n".join(f"  - {path}" for path in missing)
        )


def prepare_split_datasets(args: argparse.Namespace) -> dict[str, Path]:
    source = pd.read_csv(args.dataset)
    metadata = pd.read_csv(args.feature_dir / "metadata.csv")
    required_source = {"KEGG_Drug_ID", "smiles", "multi_hot"}
    required_metadata = {"id", "smiles"}
    missing_source = sorted(required_source.difference(source.columns))
    missing_metadata = sorted(required_metadata.difference(metadata.columns))
    if missing_source:
        raise ValueError(f"Dataset is missing columns: {missing_source}")
    if missing_metadata:
        raise ValueError(f"Feature metadata is missing columns: {missing_metadata}")

    split_columns = [item.strip() for item in args.split_columns.split(",") if item.strip()]
    missing_splits = sorted(set(split_columns).difference(source.columns))
    if missing_splits:
        raise ValueError(f"Dataset is missing split columns: {missing_splits}")

    source = source.copy()
    source["KEGG_Drug_ID"] = source["KEGG_Drug_ID"].astype(str)
    metadata = metadata.copy()
    metadata["id"] = metadata["id"].astype(str)
    if source["KEGG_Drug_ID"].duplicated().any():
        raise ValueError("The source dataset contains duplicate KEGG_Drug_ID values")
    if metadata["id"].duplicated().any():
        raise ValueError("Feature metadata contains duplicate molecule IDs")

    source_ids = set(source["KEGG_Drug_ID"])
    metadata_ids = set(metadata["id"])
    if source_ids != metadata_ids:
        missing_from_source = sorted(metadata_ids - source_ids)
        missing_from_metadata = sorted(source_ids - metadata_ids)
        raise ValueError(
            "Source dataset and feature metadata contain different molecule IDs. "
            f"Missing from source={missing_from_source[:10]}, "
            f"missing from metadata={missing_from_metadata[:10]}"
        )

    ordered = source.set_index("KEGG_Drug_ID").loc[metadata["id"]].reset_index()
    smiles_mismatch = (
        ordered["smiles"].astype(str).to_numpy()
        != metadata["smiles"].astype(str).to_numpy()
    )
    if smiles_mismatch.any():
        bad = ordered.loc[smiles_mismatch, ["KEGG_Drug_ID", "smiles"]].head(10)
        raise ValueError(
            "SMILES differ between the dataset and cached feature metadata. "
            f"Examples:\n{bad.to_string(index=False)}"
        )

    prepared_root = args.out_root / "prepared_data"
    prepared_root.mkdir(parents=True, exist_ok=True)
    prepared_paths = {}
    for split_column in split_columns:
        prepared = ordered.copy()
        prepared["source_split_column"] = split_column
        prepared["l1_label"] = prepared["multi_hot"]
        prepared["fold"] = prepared[split_column].astype(int)
        path = prepared_root / f"ATC_SMILES_{split_name(split_column)}.csv"
        prepared.to_csv(path, index=False, encoding="utf-8-sig")
        fold_counts = prepared["fold"].value_counts().sort_index().to_dict()
        if len(fold_counts) != 5 or any(int(value) == 0 for value in fold_counts.values()):
            raise ValueError(
                f"{split_column} does not define five non-empty folds: {fold_counts}"
            )
        prepared_paths[split_column] = path
        print(
            f"[prepared] split={split_name(split_column)} rows={len(prepared)} "
            f"folds={fold_counts} path={path}"
        )
    return prepared_paths


def build_train_command(
    args: argparse.Namespace,
    combo: tuple[str, ...],
    csv_path: Path,
    outdir: Path,
) -> list[str]:
    command = [
        sys.executable,
        "-u",
        str(TRAINER),
        "--csv",
        str(csv_path),
        "--feature-dir",
        str(args.feature_dir),
        "--outdir",
        str(outdir),
        "--modalities",
        ",".join(combo),
        "--levels",
        "l1",
        "--folds",
        args.folds,
        "--vector-encoder",
        args.vector_encoder,
        "--fusion",
        args.fusion,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--encoder-hidden-dim",
        str(args.encoder_hidden_dim),
        "--modality-dim",
        str(args.modality_dim),
        "--fusion-hidden-dim",
        str(args.fusion_hidden_dim),
        "--fusion-heads",
        str(args.fusion_heads),
        "--dropout",
        str(args.dropout),
        "--conv-channels",
        str(args.conv_channels),
        "--conv-layers",
        str(args.conv_layers),
        "--conv-kernel-size",
        str(args.conv_kernel_size),
        "--gnn-hidden-dim",
        str(args.gnn_hidden_dim),
        "--gnn-num-layers",
        str(args.gnn_num_layers),
        "--gnn-dropout",
        str(args.gnn_dropout),
        "--gnn-backbone",
        args.gnn_backbone,
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--max-pos-weight",
        str(args.max_pos_weight),
        "--grad-clip",
        str(args.grad_clip),
        "--select-metric",
        args.select_metric,
        "--early-stop-metric",
        args.early_stop_metric,
        "--early-stop-patience",
        str(args.early_stop_patience),
        "--early-stop-min-delta",
        str(args.early_stop_min_delta),
        "--threshold-grid-start",
        str(args.threshold_grid_start),
        "--threshold-grid-end",
        str(args.threshold_grid_end),
        "--threshold-grid-steps",
        str(args.threshold_grid_steps),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
        "--gpu",
        str(args.gpu),
    ]
    if args.no_pos_weight:
        command.append("--no-pos-weight")
    if args.amp:
        command.append("--amp")
    return command


def run_logged(command: list[str], log_path: Path) -> int:
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write("\n" + "=" * 100 + "\n")
        log_file.write(" ".join(command) + "\n")
        log_file.write("=" * 100 + "\n")
        log_file.flush()
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()
        return process.wait()


def collect_fold_metrics(
    split_column: str,
    combo: tuple[str, ...],
    combo_dir: Path,
) -> list[dict]:
    rows = []
    for metrics_path in sorted(combo_dir.glob("fold_*/metrics.json")):
        with metrics_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        row = {
            "split": split_name(split_column),
            "split_column": split_column,
            "combination": combo_name(combo),
            "modalities": ",".join(combo),
            "n_modalities": len(combo),
            "fold": int(payload["fold"]),
            "best_epoch": payload.get("best_epoch"),
            "best_score": payload.get("best_score"),
            "combo_dir": str(combo_dir),
        }
        for key, value in payload.get("final_summary", {}).items():
            row[f"final_{key}"] = value
        for level, value in payload.get("thresholds", {}).items():
            row[f"threshold_{level}"] = value
        for level, metrics in payload.get("final_metrics", {}).items():
            for metric, value in metrics.items():
                row[f"{level}_{metric}"] = value
        rows.append(row)
    return rows


def write_aggregate_tables(
    rows: list[dict],
    out_root: Path,
    split_columns: list[str],
    combos: list[tuple[str, ...]],
) -> None:
    expected_dirs = [
        out_root / split_name(split_column) / combo_name(combo)
        for split_column in split_columns
        for combo in combos
    ]
    expected_dirs = [path for path in expected_dirs if path.is_dir()]
    if not rows:
        raise FileNotFoundError(f"No fold metrics were found under {out_root}")

    fold_frame = pd.DataFrame(rows)
    fold_path = out_root / "all_combinations_fold_results.csv"
    fold_frame.to_csv(fold_path, index=False, encoding="utf-8-sig")

    id_columns = ["split", "split_column", "combination", "modalities", "n_modalities"]
    excluded = set(id_columns + ["fold", "combo_dir"])
    numeric_columns = [
        column
        for column in fold_frame.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(fold_frame[column])
    ]
    mean_rows = []
    for keys, group in fold_frame.groupby(id_columns, dropna=False):
        row = dict(zip(id_columns, keys))
        row["n_folds"] = int(group["fold"].nunique())
        for column in numeric_columns:
            values = pd.to_numeric(group[column], errors="coerce")
            row[f"{column}_mean"] = float(values.mean()) if values.notna().any() else np.nan
            row[f"{column}_std"] = (
                float(values.std(ddof=1)) if values.notna().sum() > 1 else 0.0
            )
        mean_rows.append(row)

    mean_frame = pd.DataFrame(mean_rows)
    sort_column = "l1_micro_f1_mean"
    mean_frame = mean_frame.sort_values(
        [sort_column if sort_column in mean_frame.columns else "combination"],
        ascending=[False] if sort_column in mean_frame.columns else [True],
    )
    mean_path = out_root / "all_combinations_mean_results.csv"
    mean_frame.to_csv(mean_path, index=False, encoding="utf-8-sig")

    best_rows = []
    for split, group in mean_frame.groupby("split", dropna=False):
        if sort_column in group.columns:
            best_rows.append(group.sort_values(sort_column, ascending=False).iloc[0].to_dict())
    if best_rows:
        pd.DataFrame(best_rows).to_csv(
            out_root / "best_combination_by_split.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print(f"[saved] {fold_path}")
    print(f"[saved] {mean_path}")
    if best_rows:
        print(f"[saved] {out_root / 'best_combination_by_split.csv'}")


def main() -> None:
    args = parse_args()
    args.dataset = args.dataset.resolve()
    args.feature_dir = args.feature_dir.resolve()
    args.out_root = args.out_root.resolve()
    validate_static_paths(args)

    split_columns = [
        item.strip() for item in args.split_columns.split(",") if item.strip()
    ]
    combos = selected_combinations(args.include)
    args.out_root.mkdir(parents=True, exist_ok=True)
    prepared_paths = prepare_split_datasets(args)

    manifest = {
        "dataset": str(args.dataset),
        "feature_dir": str(args.feature_dir),
        "out_root": str(args.out_root),
        "split_columns": split_columns,
        "combinations": [",".join(combo) for combo in combos],
        "n_split_combination_runs": len(split_columns) * len(combos),
        "expected_fold_fits": len(split_columns) * len(combos) * (
            5 if args.folds.lower().strip() == "all" else len(args.folds.split(","))
        ),
        "args": vars(args),
    }
    (args.out_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    failure_path = args.out_root / "failed_runs.csv"
    failure_columns = [
        "split",
        "split_column",
        "combination",
        "modalities",
        "return_code",
        "log",
    ]
    if not args.collect_only and not args.dry_run:
        pd.DataFrame(columns=failure_columns).to_csv(
            failure_path,
            index=False,
            encoding="utf-8-sig",
        )

    if args.collect_only:
        rows = []
        for split_column in split_columns:
            for combo in combos:
                combo_dir = args.out_root / split_name(split_column) / combo_name(combo)
                rows.extend(collect_fold_metrics(split_column, combo, combo_dir))
        write_aggregate_tables(rows, args.out_root, split_columns, combos)
        return

    total = len(split_columns) * len(combos)
    completed = 0
    skipped = 0
    failures = []
    current = 0
    for split_column in split_columns:
        for combo in combos:
            current += 1
            combo_dir = args.out_root / split_name(split_column) / combo_name(combo)
            combo_dir.mkdir(parents=True, exist_ok=True)
            summary_path = combo_dir / "summary.csv"
            command = build_train_command(
                args,
                combo,
                prepared_paths[split_column],
                combo_dir,
            )
            print("\n" + "=" * 100)
            print(
                f"[{current}/{total}] split={split_name(split_column)} "
                f"combination={','.join(combo)}"
            )
            print(f"Output: {combo_dir}")
            print("=" * 100, flush=True)
            print(" ".join(command), flush=True)

            if args.skip_existing and summary_path.is_file():
                print(f"[skip-existing] {summary_path}")
                skipped += 1
                continue
            if args.dry_run:
                continue

            started = time.time()
            return_code = run_logged(command, combo_dir / "run.log")
            elapsed = time.time() - started
            status_line = (
                f"[{datetime.now().isoformat(timespec='seconds')}] "
                f"split={split_name(split_column)} combination={combo_name(combo)} "
                f"return_code={return_code} elapsed_sec={elapsed:.1f}\n"
            )
            with (args.out_root / "run_all.log").open("a", encoding="utf-8") as handle:
                handle.write(status_line)

            if return_code != 0:
                failures.append(
                    {
                        "split": split_name(split_column),
                        "split_column": split_column,
                        "combination": combo_name(combo),
                        "modalities": ",".join(combo),
                        "return_code": return_code,
                        "log": str(combo_dir / "run.log"),
                    }
                )
                print(f"[failed] split={split_name(split_column)} combination={combo_name(combo)}")
                if not args.continue_on_error:
                    break
            else:
                completed += 1
                print(
                    f"[done] split={split_name(split_column)} "
                    f"combination={combo_name(combo)} elapsed_sec={elapsed:.1f}"
                )
        if failures and not args.continue_on_error:
            break

    if failures:
        pd.DataFrame(failures, columns=failure_columns).to_csv(
            failure_path,
            index=False,
            encoding="utf-8-sig",
        )

    rows = []
    for split_column in split_columns:
        for combo in combos:
            combo_dir = args.out_root / split_name(split_column) / combo_name(combo)
            rows.extend(collect_fold_metrics(split_column, combo, combo_dir))
    if rows:
        write_aggregate_tables(rows, args.out_root, split_columns, combos)

    print(
        f"\nCompleted={completed} skipped={skipped} failed={len(failures)} "
        f"dry_run={args.dry_run}"
    )
    if failures and not args.continue_on_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
