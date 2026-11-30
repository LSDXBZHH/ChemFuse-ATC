from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch

from .graph_utils import build_graph
from .label_utils import (
    LEVELS,
    available_levels_from_df,
    build_label_vocabs,
    labels_for_row,
    standardize_dataframe,
)


MODALITY_ALIASES = {
    "fp": "morgan",
    "fingerprint": "morgan",
    "morganfp": "morgan",
    "morgan": "morgan",
    "image": "image",
    "imagemol": "image",
    "molformer": "molformer",
    "smiles": "molformer",
    "gnn": "gnn",
    "graph": "gnn",
}
VECTOR_MODALITIES = ["image", "molformer", "morgan"]
ALL_MODALITIES = ["image", "molformer", "morgan", "gnn"]


def normalize_modalities(text_or_items: str | Sequence[str]) -> list[str]:
    if isinstance(text_or_items, str):
        raw = [x.strip().lower() for x in text_or_items.split(",") if x.strip()]
    else:
        raw = [str(x).strip().lower() for x in text_or_items if str(x).strip()]
    modalities = []
    for item in raw:
        if item not in MODALITY_ALIASES:
            raise ValueError(f"Unsupported modality: {item}. Supported: {sorted(MODALITY_ALIASES)}")
        name = MODALITY_ALIASES[item]
        if name not in modalities:
            modalities.append(name)
    if not modalities:
        raise ValueError("At least one modality is required")
    return modalities


def load_table(csv_path: str | Path, levels: Sequence[str], max_samples: int = 0, seed: int = 42) -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, np.ndarray]]:
    df = standardize_dataframe(pd.read_csv(csv_path))
    available = available_levels_from_df(df)
    missing_levels = sorted(set(levels) - set(available))
    if missing_levels:
        raise ValueError(f"Requested levels not available in CSV: {missing_levels}. Available levels: {available}")

    if max_samples and max_samples > 0:
        df = df.sample(n=min(max_samples, len(df)), random_state=seed).sort_values("id").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    label_vocabs = build_label_vocabs(df, levels)
    labels = {}
    valid_mask = np.ones(len(df), dtype=bool)
    level_arrays = {}
    for level in levels:
        arr = []
        ok = []
        for _, row in df.iterrows():
            try:
                y = labels_for_row(row, level, label_vocabs[level])
                arr.append(y)
                ok.append(True)
            except Exception:
                arr.append(np.zeros(len(label_vocabs[level]), dtype=np.float32))
                ok.append(False)
        level_arrays[level] = np.stack(arr, axis=0).astype(np.float32)
        valid_mask &= np.asarray(ok, dtype=bool)

    if not valid_mask.all():
        dropped = int((~valid_mask).sum())
        df = df.loc[valid_mask].reset_index(drop=True)
        level_arrays = {level: values[valid_mask] for level, values in level_arrays.items()}
        print(f"[data] dropped {dropped} rows with missing or invalid requested labels")

    for level, values in level_arrays.items():
        labels[level] = values
    return df, label_vocabs, labels


def split_indices_by_fold(folds: np.ndarray, heldout_fold: int) -> tuple[np.ndarray, np.ndarray]:
    folds = np.asarray(folds).astype(int)
    train_idx = np.flatnonzero(folds != int(heldout_fold))
    valid_idx = np.flatnonzero(folds == int(heldout_fold))
    if len(train_idx) == 0 or len(valid_idx) == 0:
        raise ValueError(f"Fold {heldout_fold} produced empty train or validation split")
    return train_idx, valid_idx


def load_feature_arrays(feature_dir: str | Path, table: pd.DataFrame, modalities: Sequence[str]) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    feature_dir = Path(feature_dir)
    arrays = {}
    dims = {}
    meta_path = feature_dir / "metadata.csv"
    if meta_path.is_file():
        meta = pd.read_csv(meta_path)
        if len(meta) != len(table):
            raise ValueError(f"Feature metadata row count {len(meta)} != CSV row count {len(table)}")
        if "id" in meta.columns and not meta["id"].astype(str).reset_index(drop=True).equals(table["id"].astype(str).reset_index(drop=True)):
            raise ValueError("Feature metadata id order does not match CSV order")

    for modality in modalities:
        if modality == "gnn":
            continue
        path = feature_dir / f"{modality}_features.npy"
        if not path.is_file():
            raise FileNotFoundError(f"Missing cached feature file for {modality}: {path}")
        arr = np.load(path).astype(np.float32)
        if arr.shape[0] != len(table):
            raise ValueError(f"{path} has {arr.shape[0]} rows but table has {len(table)} rows")
        arrays[modality] = arr
        dims[modality] = int(arr.shape[1])
    return arrays, dims


def build_graphs(table: pd.DataFrame) -> list:
    graphs = []
    bad = []
    for idx, row in table.iterrows():
        graph = build_graph(row["smiles"])
        if graph is None:
            bad.append((idx, row["id"], row["smiles"]))
        graphs.append(graph)
    if bad:
        examples = bad[:5]
        raise ValueError(f"Invalid SMILES for graph construction: {examples}")
    return graphs


class CachedGNNATCDataset(Dataset):
    def __init__(
        self,
        table: pd.DataFrame,
        labels: dict[str, np.ndarray],
        feature_arrays: dict[str, np.ndarray],
        graphs: list | None,
        indices: Sequence[int],
        modalities: Sequence[str],
        levels: Sequence[str],
    ):
        self.table = table.reset_index(drop=True)
        self.labels = labels
        self.feature_arrays = feature_arrays
        self.graphs = graphs
        self.indices = np.asarray(indices, dtype=np.int64)
        self.modalities = list(modalities)
        self.levels = list(levels)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int) -> dict:
        idx = int(self.indices[item])
        row = self.table.iloc[idx]
        sample = {
            "index": torch.tensor(idx, dtype=torch.long),
            "id": str(row["id"]),
            "smiles": str(row["smiles"]),
            "fold": int(row["fold"]),
        }
        for modality in self.modalities:
            if modality in VECTOR_MODALITIES:
                sample[modality] = torch.from_numpy(self.feature_arrays[modality][idx]).float()
            elif modality == "gnn":
                if self.graphs is None:
                    raise ValueError("GNN modality was requested but graphs were not built")
                sample["graph"] = self.graphs[idx]
        for level in self.levels:
            sample[f"y_{level}"] = torch.from_numpy(self.labels[level][idx]).float()
        return sample


def build_collate_fn(modalities: Sequence[str], levels: Sequence[str]):
    modalities = list(modalities)
    levels = list(levels)

    def collate(batch: list[dict]) -> dict:
        out = {
            "index": torch.tensor([int(item["index"]) for item in batch], dtype=torch.long),
            "id": [item["id"] for item in batch],
            "smiles": [item["smiles"] for item in batch],
            "fold": torch.tensor([item["fold"] for item in batch], dtype=torch.long),
        }
        for modality in modalities:
            if modality in VECTOR_MODALITIES:
                out[modality] = torch.stack([item[modality] for item in batch], dim=0)
            elif modality == "gnn":
                out["graph"] = Batch.from_data_list([item["graph"] for item in batch])
        for level in levels:
            out[f"y_{level}"] = torch.stack([item[f"y_{level}"] for item in batch], dim=0)
        return out

    return collate


def compute_pos_weight(y: np.ndarray, indices: Sequence[int], max_weight: float = 50.0) -> torch.Tensor:
    labels = torch.from_numpy(y[np.asarray(indices)]).float()
    pos = labels.sum(dim=0)
    neg = labels.size(0) - pos
    weight = neg / pos.clamp_min(1.0)
    weight = torch.where(pos > 0, weight, torch.ones_like(weight))
    return weight.clamp(min=1.0, max=max_weight)

