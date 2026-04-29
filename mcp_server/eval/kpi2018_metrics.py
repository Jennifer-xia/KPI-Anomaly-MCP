from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def compute_metrics(summary: Dict[str, int]) -> Dict[str, float]:
    tp = int(summary.get("tp", 0))
    fp = int(summary.get("fp", 0))
    fn = int(summary.get("fn", 0))
    tn = int(summary.get("tn", 0))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = float((tp + tn) / max(1, tp + fp + fn + tn))

    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "accuracy": round(accuracy, 6),
    }


def spans_to_binary(spans: Sequence[Sequence[int]], length: int) -> np.ndarray:
    out = np.zeros((int(length),), dtype=np.int32)
    for span in spans:
        if not isinstance(span, (list, tuple)) or len(span) != 2:
            continue
        try:
            left = int(span[0])
            right = int(span[1])
        except Exception:
            continue
        if right < left:
            continue
        left = max(0, left)
        right = min(int(length) - 1, right)
        if left <= right:
            out[left : right + 1] = 1
    return out


def apply_observed_run_rule(
    labels_dense: np.ndarray,
    observed_mask_dense: np.ndarray,
    *,
    min_run_points: int,
) -> np.ndarray:
    labels_arr = np.asarray(labels_dense, dtype=np.int32).reshape(-1)
    observed_arr = np.asarray(observed_mask_dense, dtype=np.int32).reshape(-1)
    if labels_arr.shape != observed_arr.shape:
        raise ValueError("labels_dense and observed_mask_dense have inconsistent lengths.")

    out = np.zeros_like(labels_arr, dtype=np.int32)
    current_run: List[int] = []
    for idx, is_observed in enumerate(observed_arr.tolist()):
        if int(is_observed) != 1:
            if len(current_run) >= int(min_run_points):
                out[current_run] = 1
            current_run = []
            continue

        if int(labels_arr[idx]) == 1:
            current_run.append(idx)
        else:
            if len(current_run) >= int(min_run_points):
                out[current_run] = 1
            current_run = []

    if len(current_run) >= int(min_run_points):
        out[current_run] = 1

    return out


def new_confusion_summary() -> Dict[str, int]:
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "ignored_unknown": 0}


def compute_masked_point_confusion_summary(
    pred_labels_dense: np.ndarray,
    gt_labels_dense: np.ndarray,
    eval_mask_dense: np.ndarray,
) -> Dict[str, int]:
    pred = np.asarray(pred_labels_dense, dtype=np.int32).reshape(-1)
    gt = np.asarray(gt_labels_dense, dtype=np.int32).reshape(-1)
    mask = np.asarray(eval_mask_dense, dtype=np.int32).reshape(-1)
    if pred.shape != gt.shape or pred.shape != mask.shape:
        raise ValueError("pred/gt/mask lengths are inconsistent.")

    valid = mask == 1
    summary = new_confusion_summary()
    summary["ignored_unknown"] = int(np.sum(~valid))
    summary["tp"] = int(np.sum((pred == 1) & (gt == 1) & valid))
    summary["fp"] = int(np.sum((pred == 1) & (gt == 0) & valid))
    summary["fn"] = int(np.sum((pred == 0) & (gt == 1) & valid))
    summary["tn"] = int(np.sum((pred == 0) & (gt == 0) & valid))
    return summary


__all__ = [
    "apply_observed_run_rule",
    "compute_masked_point_confusion_summary",
    "compute_metrics",
    "new_confusion_summary",
    "spans_to_binary",
]
