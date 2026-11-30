from __future__ import annotations

import argparse
import csv
import itertools
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from chemfuse.config import parse_args_with_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
TRAINER = SCRIPTS_DIR / "train_full_predict.py"
TRAIN_CSV = PROJECT_ROOT / "data" / "ATC_SMILES.csv"
TEST_CSV = PROJECT_ROOT / "data" / "our_data_unique.csv"
TRAIN_FEATURES = PROJECT_ROOT / "features" / "ATC_SMILES_all"
TEST_FEATURES = PROJECT_ROOT / "features" / "our_data_unique"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "outputs" / "full_external_grid"
MODALITIES = ["image", "molformer", "morgan", "gnn"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and externally test all 15 non-empty modality combinations."
    )
    parser.add_argument("--train-csv", type=Path, default=TRAIN_CSV)
    parser.add_argument("--test-csv", type=Path, default=TEST_CSV)
    parser.add_argument("--train-feature-dir", type=Path, default=TRAIN_FEATURES)
    parser.add_argument("--test-feature-dir", type=Path, default=TEST_FEATURES)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--gpu", default="0")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Retrain combinations even if test_metrics.json already exists.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining combinations after a failed run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands and validate input paths without starting training.",
    )
    return parse_args_with_config(parser)


def modality_combinations() -> list[tuple[str, ...]]:
    return [
        combo
        for size in range(1, len(MODALITIES) + 1)
        for combo in itertools.combinations(MODALITIES, size)
    ]


def validate_paths(args: argparse.Namespace) -> None:
    required = [TRAINER, args.train_csv, args.test_csv]
    required.extend(
        args.train_feature_dir / name
        for name in ("image_features.npy", "molformer_features.npy", "morgan_features.npy")
    )
    required.extend(
        args.test_feature_dir / name
        for name in ("image_features.npy", "molformer_features.npy", "morgan_features.npy")
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        lines = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Missing required files:\n{lines}")


def build_command(combo: tuple[str, ...], outdir: Path, args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        "-u",
        str(TRAINER),
        "--csv",
        str(args.train_csv),
        "--feature-dir",
        str(args.train_feature_dir),
        "--test-csv",
        str(args.test_csv),
        "--test-feature-dir",
        str(args.test_feature_dir),
        "--outdir",
        str(outdir),
        "--modalities",
        ",".join(combo),
        "--levels",
        "l1",
        "--fusion",
        "gated",
        "--vector-encoder",
        "rescnn",
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--threshold",
        str(args.threshold),
        "--gpu",
        str(args.gpu),
    ]


def run_and_log(command: list[str], log_path: Path) -> int:
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write("\n" + "=" * 80 + "\n")
        log_file.write(" ".join(command) + "\n")
        log_file.write("=" * 80 + "\n")
        log_file.flush()
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log_file.write(line)
            log_file.flush()
        return process.wait()


def collect_overall_metrics(results_root: Path) -> None:
    rows = []
    fieldnames = None
    for metric_path in sorted(results_root.glob("combo_*/test_metrics.csv")):
        with metric_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            row = next(reader, None)
            if row is None:
                continue
            if fieldnames is None:
                fieldnames = ["combination", *reader.fieldnames]
            rows.append({"combination": metric_path.parent.name, **row})

    if rows and fieldnames is not None:
        output_path = results_root / "all_combinations_metrics.csv"
        with output_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"[summary] {output_path}")


def main() -> None:
    args = parse_args()
    args.train_csv = args.train_csv.resolve()
    args.test_csv = args.test_csv.resolve()
    args.train_feature_dir = args.train_feature_dir.resolve()
    args.test_feature_dir = args.test_feature_dir.resolve()
    args.results_root = args.results_root.resolve()
    validate_paths(args)
    args.results_root.mkdir(parents=True, exist_ok=True)
    run_log = args.results_root / "run_15_combinations.log"
    combos = modality_combinations()

    print(f"Python: {sys.executable}")
    print(f"Results: {args.results_root}")
    print(f"Log: {run_log}")
    print(f"Combinations: {len(combos)}")

    completed = 0
    skipped = 0
    failed = []

    for index, combo in enumerate(combos, start=1):
        modality_arg = ",".join(combo)
        combo_name = "_".join(combo)
        outdir = args.results_root / f"combo_{combo_name}"
        metric_path = outdir / "test_metrics.json"
        command = build_command(combo, outdir, args)

        print("\n" + "=" * 80)
        print(f"[{index}/{len(combos)}] {modality_arg}")
        print(f"Output: {outdir}")
        print("=" * 80, flush=True)

        if metric_path.is_file() and not args.overwrite:
            print("[skip] Existing test_metrics.json found")
            skipped += 1
            continue

        if args.dry_run:
            print(" ".join(command))
            continue

        outdir.mkdir(parents=True, exist_ok=True)
        combo_log = outdir / "run.log"
        with run_log.open("a", encoding="utf-8") as file:
            file.write(
                f"\n[{datetime.now().isoformat(timespec='seconds')}] "
                f"START {index}/{len(combos)} {modality_arg}\n"
            )
        return_code = run_and_log(command, combo_log)
        with run_log.open("a", encoding="utf-8") as file:
            file.write(
                f"[{datetime.now().isoformat(timespec='seconds')}] "
                f"END {index}/{len(combos)} {modality_arg} "
                f"return_code={return_code}\n"
            )

        if return_code != 0:
            failed.append(modality_arg)
            print(f"[ERROR] Combination failed: {modality_arg}")
            if not args.continue_on_error:
                break
        else:
            completed += 1

    if not args.dry_run:
        collect_overall_metrics(args.results_root)
    print("\n" + "=" * 80)
    print(f"Completed: {completed}, skipped: {skipped}, failed: {len(failed)}")
    if failed:
        print("Failed combinations:")
        for item in failed:
            print(f"  - {item}")
        sys.exit(1)
    print(f"Results root: {args.results_root}")
    print("=" * 80)


if __name__ == "__main__":
    main()
