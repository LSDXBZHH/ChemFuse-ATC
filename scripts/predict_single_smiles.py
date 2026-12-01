from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "ATC_SMILES_full_4modality"
    / "full_model.pth"
)
DEFAULT_IMAGEMOL = PROJECT_ROOT / "pretrained" / "ImageMol" / "ImageMol.pth.tar"
DEFAULT_MOLFORMER = PROJECT_ROOT / "pretrained" / "MolFormer_XL_both_10pct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Standardize one SMILES string with RDKit, extract its molecular "
            "features and run ChemFuse-ATC inference."
        )
    )
    parser.add_argument("--smiles", required=True, help="Input SMILES string.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--outdir", type=Path, default=PROJECT_ROOT / "outputs" / "single_smiles")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--thresholds-json", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--strip-salts", action="store_true")
    parser.add_argument("--image-pretrained", type=Path, default=DEFAULT_IMAGEMOL)
    parser.add_argument("--molformer-pretrained-dir", type=Path, default=DEFAULT_MOLFORMER)
    parser.add_argument("--image-model-hint", default="ResNet18")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-length", type=int, default=202)
    parser.add_argument("--morgan-radius", type=int, default=2)
    parser.add_argument("--morgan-bits", type=int, default=2048)
    parser.add_argument("--use-chirality", action="store_true")
    return parser.parse_args()


def standardize_smiles(smiles: str, strip_salts: bool = False) -> str:
    """Validate and canonicalize a SMILES string using RDKit."""
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"RDKit could not parse the input SMILES: {smiles}")

    if strip_salts:
        chooser = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
        molecule = chooser.choose(molecule)
        if molecule is None or molecule.GetNumAtoms() == 0:
            raise ValueError("Salt removal produced an empty molecule.")

    standardized = Chem.MolToSmiles(
        molecule,
        canonical=True,
        isomericSmiles=True,
    )
    if not standardized:
        raise ValueError("RDKit returned an empty canonical SMILES.")
    return standardized


def resolve_default_threshold(args: argparse.Namespace) -> float:
    if args.threshold is not None:
        return float(args.threshold)

    checkpoint_dir = args.checkpoint.parent
    metrics_path = checkpoint_dir / "test_metrics.json"
    if metrics_path.is_file():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        level_thresholds = payload.get("thresholds", {})
        if "l1" in level_thresholds:
            return float(level_thresholds["l1"])

    config_path = checkpoint_dir / "train_config.json"
    if config_path.is_file():
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        threshold = payload.get("args", {}).get("threshold")
        if threshold is not None:
            return float(threshold)

    return 0.5


def run_command(command: list[str]) -> None:
    print("[run]", subprocess.list2cmdline(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def collect_top_predictions(outdir: Path, top_k: int) -> dict:
    results = {}
    for level_dir in sorted(path for path in outdir.iterdir() if path.is_dir()):
        level = level_dir.name
        prediction_path = level_dir / f"predictions_{level}.csv"
        label_map_path = level_dir / "label_map.csv"
        if not prediction_path.is_file() or not label_map_path.is_file():
            continue

        predictions = pd.read_csv(prediction_path)
        label_map = pd.read_csv(label_map_path, encoding="utf-8-sig").sort_values(
            "class_index"
        )
        vocab = label_map["atc_code"].astype(str).tolist()
        row = predictions.iloc[0]
        probabilities = [float(value) for value in ast.literal_eval(row["y_prob"])]
        ranked_indices = sorted(
            range(len(probabilities)),
            key=lambda index: probabilities[index],
            reverse=True,
        )[:top_k]
        results[level] = [
            {
                "atc_code": vocab[index],
                "probability": probabilities[index],
            }
            for index in ranked_indices
        ]
    return results


def main() -> None:
    args = parse_args()
    RDLogger.DisableLog("rdApp.*")
    args.outdir.mkdir(parents=True, exist_ok=True)

    standardized = standardize_smiles(args.smiles, strip_salts=args.strip_salts)
    query_csv = args.outdir / "input.csv"
    pd.DataFrame(
        [{"id": "query", "smiles": standardized, "fold": 0}]
    ).to_csv(query_csv, index=False, encoding="utf-8-sig")

    feature_dir = args.outdir / "features"
    prediction_dir = args.outdir / "predictions"
    threshold = resolve_default_threshold(args)

    extract_command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "extract_features.py"),
        "--csv",
        str(query_csv),
        "--outdir",
        str(feature_dir),
        "--modalities",
        "image,molformer,morgan",
        "--max-samples",
        "1",
        "--batch-size",
        "1",
        "--device",
        args.device,
        "--gpu",
        str(args.gpu),
        "--image-pretrained",
        str(args.image_pretrained),
        "--image-model-hint",
        args.image_model_hint,
        "--image-size",
        str(args.image_size),
        "--molformer-pretrained-dir",
        str(args.molformer_pretrained_dir),
        "--max-length",
        str(args.max_length),
        "--morgan-radius",
        str(args.morgan_radius),
        "--morgan-bits",
        str(args.morgan_bits),
    ]
    if args.use_chirality:
        extract_command.append("--use-chirality")
    run_command(extract_command)

    predict_command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "predict.py"),
        "--checkpoint",
        str(args.checkpoint),
        "--csv",
        str(query_csv),
        "--feature-dir",
        str(feature_dir),
        "--outdir",
        str(prediction_dir),
        "--threshold",
        str(threshold),
        "--allow-unlabeled",
        "--device",
        args.device,
        "--gpu",
        str(args.gpu),
    ]
    if args.thresholds_json:
        predict_command.extend(["--thresholds-json", str(args.thresholds_json)])
    run_command(predict_command)

    top_predictions = collect_top_predictions(prediction_dir, args.top_k)
    summary = {
        "input_smiles": args.smiles,
        "standardized_smiles": standardized,
        "strip_salts": bool(args.strip_salts),
        "threshold": threshold,
        "top_predictions": top_predictions,
    }
    summary_path = args.outdir / "single_smiles_prediction.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[standardized SMILES] {standardized}")
    for level, rows in top_predictions.items():
        print(f"[top predictions: {level}]")
        for row in rows:
            print(f"  {row['atc_code']}: {row['probability']:.6f}")
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
