from __future__ import annotations

import warnings
from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, hamming_loss, jaccard_score, precision_score, recall_score, roc_auc_score


def _safe_metric(fn, default=np.nan):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return float(fn())
    except Exception:
        return float(default)


def _macro_auc_valid(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, int]:
    aucs = []
    for idx in range(y_true.shape[1]):
        col = y_true[:, idx]
        if np.unique(col).size == 2:
            aucs.append(roc_auc_score(col, y_prob[:, idx]))
    if not aucs:
        return float("nan"), 0
    return float(np.mean(aucs)), len(aucs)


def topk_hit_rate(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    k = min(int(k), y_true.shape[1])
    top_idx = np.argpartition(-y_prob, kth=k - 1, axis=1)[:, :k]
    hits = []
    for i, indices in enumerate(top_idx):
        positives = set(np.flatnonzero(y_true[i] > 0))
        if positives:
            hits.append(float(any(idx in positives for idx in indices)))
    return float(np.mean(hits)) if hits else float("nan")


def five_set_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    intersection = np.logical_and(y_true, y_pred).sum(axis=1).astype(float)
    union = np.logical_or(y_true, y_pred).sum(axis=1).astype(float)
    pred_count = y_pred.sum(axis=1).astype(float)
    true_count = y_true.sum(axis=1).astype(float)
    label_count = float(y_true.shape[1])
    aiming = np.divide(intersection, pred_count, out=np.zeros_like(intersection), where=pred_count > 0)
    coverage = np.divide(intersection, true_count, out=np.zeros_like(intersection), where=true_count > 0)
    accuracy = np.divide(intersection, union, out=np.ones_like(intersection), where=union > 0)
    abs_true = np.all(y_true == y_pred, axis=1).astype(float)
    abs_false = (union - intersection) / label_count
    return {
        "aiming": float(np.mean(aiming)),
        "coverage": float(np.mean(coverage)),
        "accuracy": float(np.mean(accuracy)),
        "absolute_true": float(np.mean(abs_true)),
        "absolute_false": float(np.mean(abs_false)),
    }


def multilabel_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)
    macro_auc, auc_classes = _macro_auc_valid(y_true, y_prob)
    metrics = {
        "subset_accuracy": float(accuracy_score(y_true, y_pred)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "sample_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "jaccard_micro": float(jaccard_score(y_true, y_pred, average="micro", zero_division=0)),
        "jaccard_samples": float(jaccard_score(y_true, y_pred, average="samples", zero_division=0)),
        "micro_roc_auc": _safe_metric(lambda: roc_auc_score(y_true, y_prob, average="micro")),
        "macro_roc_auc_valid": macro_auc,
        "macro_roc_auc_valid_classes": float(auc_classes),
        "micro_average_precision": _safe_metric(lambda: average_precision_score(y_true, y_prob, average="micro")),
        "macro_average_precision": _safe_metric(lambda: average_precision_score(y_true, y_prob, average="macro")),
        "top1_hit_rate": topk_hit_rate(y_true, y_prob, 1),
        "top3_hit_rate": topk_hit_rate(y_true, y_prob, 3),
        "top5_hit_rate": topk_hit_rate(y_true, y_prob, 5),
        "mean_true_label_count": float(y_true.sum(axis=1).mean()),
        "mean_pred_label_count": float(y_pred.sum(axis=1).mean()),
    }
    metrics.update(five_set_metrics(y_true, y_pred))
    return metrics


def select_best_threshold(y_true: np.ndarray, y_prob: np.ndarray, grid: np.ndarray, metric: str = "micro_f1") -> tuple[float, dict]:
    best_thr = float(grid[0])
    best_score = -float("inf")
    best_metrics = {}
    for thr in grid:
        metrics = multilabel_metrics(y_true, y_prob, float(thr))
        score = metrics.get(metric, float("nan"))
        if not np.isnan(score) and score > best_score:
            best_score = score
            best_thr = float(thr)
            best_metrics = metrics
    best_metrics["threshold"] = best_thr
    return best_thr, best_metrics
