from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize ATC_CachedGNNFusion fold metrics.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--out", default="")
    return parser.parse_args()


def flatten(prefix: str, value, out: dict) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            flatten(f"{prefix}{k}_" if prefix else f"{k}_", v, out)
    else:
        out[prefix[:-1]] = value


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    rows = []
    for path in sorted(root.glob("fold_*/metrics.json")):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        row = {"fold_dir": str(path.parent)}
        flatten("", payload, row)
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No fold_*/metrics.json files found under {root}")
    df = pd.DataFrame(rows)
    out = Path(args.out) if args.out else root / "summary_from_metrics.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()

