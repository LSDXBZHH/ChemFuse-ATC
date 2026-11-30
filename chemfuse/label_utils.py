from __future__ import annotations

import ast
from typing import Sequence

import numpy as np
import pandas as pd


LEVELS = ["l1", "l2", "l3", "l4"]
LEVEL_TO_LABEL_COL = {"l1": "l1_label", "l2": "l2_label", "l3": "l3_label", "l4": "l4_label"}
LEVEL_TO_CODE_COL = {"l1": "L1", "l2": "L2", "l3": "L3", "l4": "L4"}
ID_ALIASES = ["id", "KEGG_Drug_ID", "kegg_id", "drug_id", "DrugBank_ID", "drugbank_id"]


def parse_levels(text: str, available: Sequence[str] | None = None) -> list[str]:
    if text.lower().strip() == "all":
        if available is None:
            return list(LEVELS)
        return list(available)
    levels = [x.strip().lower() for x in text.split(",") if x.strip()]
    bad = sorted(set(levels) - set(LEVELS))
    if bad:
        raise ValueError(f"Unsupported levels: {bad}")
    return levels


def parse_multi_hot(value: object) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.astype(np.float32)
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float32)
    if pd.isna(value):
        raise ValueError("Empty label cell")
    parsed = ast.literal_eval(str(value))
    return np.asarray(parsed, dtype=np.float32)


def parse_list_cell(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if pd.isna(value):
        return []
    parsed = ast.literal_eval(str(value))
    if isinstance(parsed, list):
        return [str(x).strip() for x in parsed if str(x).strip()]
    return [str(parsed).strip()]


def resolve_id_column(df: pd.DataFrame) -> str | None:
    for col in ID_ALIASES:
        if col in df.columns:
            return col
    return None


def standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "smiles" not in df.columns:
        raise ValueError("CSV must contain a smiles column")
    if "fold" not in df.columns:
        raise ValueError("CSV must contain a fold column")
    id_col = resolve_id_column(df)
    if id_col is None:
        df["id"] = [f"row_{i:06d}" for i in range(len(df))]
    elif id_col != "id":
        df = df.rename(columns={id_col: "id"})
    df["id"] = df["id"].astype(str)
    df["smiles"] = df["smiles"].astype(str)
    df["fold"] = df["fold"].astype(int)
    return df


def available_levels_from_df(df: pd.DataFrame) -> list[str]:
    return [level for level in LEVELS if LEVEL_TO_LABEL_COL[level] in df.columns or LEVEL_TO_CODE_COL[level] in df.columns]


def build_label_vocab(df: pd.DataFrame, level: str) -> list[str]:
    code_col = LEVEL_TO_CODE_COL[level]
    label_col = LEVEL_TO_LABEL_COL[level]
    if code_col in df.columns:
        codes = sorted({code for cell in df[code_col].dropna() for code in parse_list_cell(cell)})
        if codes:
            return codes
    if label_col not in df.columns:
        raise ValueError(f"Level {level} is not available. Missing {label_col} or {code_col}.")
    first_valid = df[label_col].dropna()
    if first_valid.empty:
        raise ValueError(f"Level {level} label column is empty")
    n = len(parse_multi_hot(first_valid.iloc[0]))
    return [f"{level}_{i}" for i in range(n)]


def build_label_vocabs(df: pd.DataFrame, levels: Sequence[str]) -> dict[str, list[str]]:
    return {level: build_label_vocab(df, level) for level in levels}


def labels_for_row(row: pd.Series, level: str, vocab: Sequence[str]) -> np.ndarray:
    label_col = LEVEL_TO_LABEL_COL[level]
    code_col = LEVEL_TO_CODE_COL[level]
    if label_col in row.index and not pd.isna(row[label_col]):
        label = parse_multi_hot(row[label_col])
        if label.shape[0] != len(vocab):
            raise ValueError(f"{label_col} length {label.shape[0]} does not match vocab length {len(vocab)}")
        return label.astype(np.float32)
    if code_col in row.index and not pd.isna(row[code_col]):
        codes = set(parse_list_cell(row[code_col]))
        return np.asarray([1.0 if code in codes else 0.0 for code in vocab], dtype=np.float32)
    raise ValueError(f"Missing label for level {level}")


def codes_for_label(label: np.ndarray, vocab: Sequence[str]) -> list[str]:
    return [vocab[i] for i, v in enumerate(label.tolist()) if float(v) > 0]

