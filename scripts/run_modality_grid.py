from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from chemfuse.config import parse_args_with_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "data" / "our_data_final_atc_code_canonical_label_5fold.csv"
DEFAULT_FEATURE_DIR = PROJECT_ROOT / "features" / "our_data"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "outputs" / "modality_grid"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run all modality-ablation experiments and summarize fold/mean metrics.")
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--feature-dir", default=str(DEFAULT_FEATURE_DIR))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--levels", default="l1")
    parser.add_argument("--folds", default="all")
    parser.add_argument("--base-modalities", default="image,molformer,morgan,gnn")
    parser.add_argument("--include", default="", help="Optional semicolon-separated combinations, e.g. image;morgan,gnn")
    parser.add_argument("--exclude", default="", help="Optional semicolon-separated combinations to skip.")
    parser.add_argument("--min-size", type=int, default=1)
    parser.add_argument("--max-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--fusion", default="gated", choices=["concat", "gated", "attn", "self_attn", "crossattn", "cross_attn"])
    parser.add_argument("--vector-encoder", default="rescnn", choices=["mlp", "rescnn"])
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
    parser.add_argument("--no-pos-weight", action="store_true")
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--select-metric", default="micro_f1")
    parser.add_argument("--early-stop-metric", default="micro_f1")
    parser.add_argument("--early-stop-patience", type=int, default=15)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--threshold-grid-start", type=float, default=0.1)
    parser.add_argument("--threshold-grid-end", type=float, default=0.9)
    parser.add_argument("--threshold-grid-steps", type=int, default=17)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true", help="Skip a combination if its summary.csv already exists.")
    parser.add_argument("--collect-only", action="store_true", help="Only collect existing results under out-root.")
    parser.add_argument("--continue-on-error", action="store_true", help="Continue running later combinations when one combination fails.")
    parser.add_argument("--dry-run", action="store_true")
    return parse_args_with_config(parser)


def normalize_combo(text: str) -> tuple[str, ...]:
    aliases = {"fp": "morgan", "fingerprint": "morgan", "morganfp": "morgan", "graph": "gnn", "imagemol": "image"}
    values = []
    for item in text.split(","):
        item = item.strip().lower()
        if not item:
            continue
        item = aliases.get(item, item)
        if item not in values:
            values.append(item)
    return tuple(values)


def combo_name(combo: tuple[str, ...]) -> str:
    return "__".join(combo)


def parse_combo_set(text: str) -> set[tuple[str, ...]]:
    combos = set()
    for part in text.split(";"):
        part = part.strip()
        if part:
            combos.add(normalize_combo(part))
    return combos


def build_combinations(args: argparse.Namespace) -> list[tuple[str, ...]]:
    base = list(normalize_combo(args.base_modalities))
    include = parse_combo_set(args.include)
    exclude = parse_combo_set(args.exclude)
    if include:
        combos = sorted(include, key=lambda c: (len(c), c))
    else:
        max_size = min(args.max_size, len(base))
        combos = []
        for size in range(args.min_size, max_size + 1):
            combos.extend(tuple(x) for x in itertools.combinations(base, size))
    return [combo for combo in combos if combo not in exclude]


def command_for_combo(args: argparse.Namespace, combo: tuple[str, ...], outdir: Path) -> list[str]:
    train_script = Path(__file__).resolve().parent / "train_cv.py"
    cmd = [
        sys.executable,
        "-u",
        str(train_script),
        "--csv",
        args.csv,
        "--feature-dir",
        args.feature_dir,
        "--outdir",
        str(outdir),
        "--modalities",
        ",".join(combo),
        "--levels",
        args.levels,
        "--folds",
        args.folds,
        "--fusion",
        args.fusion,
        "--vector-encoder",
        args.vector_encoder,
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
        args.gpu,
    ]
    if args.max_samples and args.max_samples > 0:
        cmd.extend(["--max-samples", str(args.max_samples)])
    if args.no_pos_weight:
        cmd.append("--no-pos-weight")
    if args.amp:
        cmd.append("--amp")
    return cmd


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def collect_combo(combo: tuple[str, ...], combo_dir: Path) -> list[dict]:
    rows = []
    for metrics_path in sorted(combo_dir.glob("fold_*/metrics.json")):
        payload = load_json(metrics_path)
        row = {
            "combination": combo_name(combo),
            "modalities": ",".join(combo),
            "n_modalities": len(combo),
            "fold": payload.get("fold"),
            "best_epoch": payload.get("best_epoch"),
            "best_score": payload.get("best_score"),
            "combo_dir": str(combo_dir),
        }
        final_summary = payload.get("final_summary", {})
        for key, value in final_summary.items():
            row[f"final_{key}"] = value
        thresholds = payload.get("thresholds", {})
        for level, value in thresholds.items():
            row[f"threshold_{level}"] = value
        final_metrics = payload.get("final_metrics", {})
        for level, metrics in final_metrics.items():
            for metric, value in metrics.items():
                row[f"{level}_{metric}"] = value
        rows.append(row)
    summary_path = combo_dir / "summary.csv"
    if not rows and summary_path.is_file():
        summary = pd.read_csv(summary_path)
        for _, item in summary.iterrows():
            row = {
                "combination": combo_name(combo),
                "modalities": ",".join(combo),
                "n_modalities": len(combo),
                "combo_dir": str(combo_dir),
            }
            row.update(item.to_dict())
            rows.append(row)
    return rows


def write_aggregate_tables(all_rows: list[dict], out_root: Path) -> tuple[Path, Path]:
    if not all_rows:
        raise FileNotFoundError(f"No metrics were found under {out_root}")
    fold_df = pd.DataFrame(all_rows)
    fold_path = out_root / "all_combinations_fold_results.csv"
    fold_df.to_csv(fold_path, index=False, encoding="utf-8-sig")

    id_cols = ["combination", "modalities", "n_modalities"]
    numeric_cols = [
        col
        for col in fold_df.columns
        if col not in set(id_cols + ["fold", "combo_dir"]) and pd.api.types.is_numeric_dtype(fold_df[col])
    ]
    mean_rows = []
    for keys, group in fold_df.groupby(id_cols, dropna=False):
        row = dict(zip(id_cols, keys))
        row["n_folds"] = int(group["fold"].nunique()) if "fold" in group.columns else int(len(group))
        for col in numeric_cols:
            values = pd.to_numeric(group[col], errors="coerce")
            row[f"{col}_mean"] = float(values.mean()) if values.notna().any() else np.nan
            row[f"{col}_std"] = float(values.std(ddof=1)) if values.notna().sum() > 1 else 0.0
        mean_rows.append(row)
    mean_df = pd.DataFrame(mean_rows).sort_values(
        by=["final_mean_micro_f1_mean" if "final_mean_micro_f1_mean" in pd.DataFrame(mean_rows).columns else "combination"],
        ascending=[False] if "final_mean_micro_f1_mean" in pd.DataFrame(mean_rows).columns else [True],
    )
    mean_path = out_root / "all_combinations_mean_results.csv"
    mean_df.to_csv(mean_path, index=False, encoding="utf-8-sig")
    return fold_path, mean_path


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    combos = build_combinations(args)
    manifest = {
        "csv": args.csv,
        "feature_dir": args.feature_dir,
        "out_root": str(out_root),
        "levels": args.levels,
        "folds": args.folds,
        "combinations": [",".join(combo) for combo in combos],
        "args": vars(args),
    }
    with open(out_root / "ablation_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)

    failures = []
    for idx, combo in enumerate(combos, start=1):
        name = combo_name(combo)
        combo_dir = out_root / name
        combo_dir.mkdir(parents=True, exist_ok=True)
        cmd = command_for_combo(args, combo, combo_dir)
        print(f"\n[{idx}/{len(combos)}] {','.join(combo)}")
        print(" ".join(cmd))
        if args.collect_only:
            continue
        if args.skip_existing and (combo_dir / "summary.csv").is_file():
            print(f"[skip-existing] {combo_dir / 'summary.csv'}")
            continue
        if args.dry_run:
            continue

        started = time.time()
        with open(combo_dir / "run_command.txt", "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n")
        with open(combo_dir / "run.log", "w", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                log.write(line)
                log.flush()
            proc.wait()
        elapsed = time.time() - started
        if proc.returncode != 0:
            failure = {"combination": name, "modalities": ",".join(combo), "returncode": proc.returncode, "log": str(combo_dir / "run.log")}
            failures.append(failure)
            print(f"[failed] {name}; see {combo_dir / 'run.log'}")
            if not args.continue_on_error:
                break
        else:
            print(f"[done] {name} elapsed_sec={elapsed:.1f}")

        rows = []
        for done_combo in combos:
            done_dir = out_root / combo_name(done_combo)
            rows.extend(collect_combo(done_combo, done_dir))
        if rows:
            fold_path, mean_path = write_aggregate_tables(rows, out_root)
            print(f"[updated] {fold_path}")
            print(f"[updated] {mean_path}")

    rows = []
    for combo in combos:
        rows.extend(collect_combo(combo, out_root / combo_name(combo)))
    if rows:
        fold_path, mean_path = write_aggregate_tables(rows, out_root)
        print(f"[saved] {fold_path}")
        print(f"[saved] {mean_path}")
    if failures:
        failure_path = out_root / "failed_combinations.csv"
        pd.DataFrame(failures).to_csv(failure_path, index=False, encoding="utf-8-sig")
        print(f"[failures] {failure_path}")
        if not args.continue_on_error:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
