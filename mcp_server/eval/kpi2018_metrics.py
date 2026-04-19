from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _iter_observed_positive_runs(gt_labels_dense: np.ndarray, eval_mask_dense: np.ndarray) -> List[Tuple[int, int]]:
    gt = np.asarray(gt_labels_dense, dtype=np.int32).reshape(-1)
    mask = np.asarray(eval_mask_dense, dtype=np.int32).reshape(-1)
    if gt.shape != mask.shape:
        raise ValueError("gt/mask lengths are inconsistent.")

    runs: List[Tuple[int, int]] = []
    in_run = False
    start_idx = 0
    for idx, flag in enumerate(((gt == 1) & (mask == 1)).tolist()):
        if bool(flag) and (not in_run):
            in_run = True
            start_idx = int(idx)
            continue
        if bool(flag):
            continue
        if in_run:
            runs.append((int(start_idx), int(idx - 1)))
            in_run = False

    if in_run:
        runs.append((int(start_idx), int(gt.shape[0] - 1)))
    return runs


def apply_canonical_kpi2018_point_adjustment(
    pred_labels_dense: np.ndarray,
    gt_labels_dense: np.ndarray,
    eval_mask_dense: np.ndarray,
) -> np.ndarray:
    pred = np.asarray(pred_labels_dense, dtype=np.int32).reshape(-1).copy()
    gt = np.asarray(gt_labels_dense, dtype=np.int32).reshape(-1)
    mask = np.asarray(eval_mask_dense, dtype=np.int32).reshape(-1)
    if pred.shape != gt.shape or pred.shape != mask.shape:
        raise ValueError("pred/gt/mask lengths are inconsistent.")

    pred[mask != 1] = 0
    for start_idx, end_idx in _iter_observed_positive_runs(gt, mask):
        if not np.any(pred[start_idx : end_idx + 1] == 1):
            continue
        pred[start_idx : end_idx + 1] = 1

    pred[mask != 1] = 0
    return pred.astype(np.int32)


def apply_canonical_kpi2018_delay_point_adjustment(
    pred_labels_dense: np.ndarray,
    gt_labels_dense: np.ndarray,
    eval_mask_dense: np.ndarray,
    *,
    allowed_delay_points: int,
) -> np.ndarray:
    pred = np.asarray(pred_labels_dense, dtype=np.int32).reshape(-1).copy()
    gt = np.asarray(gt_labels_dense, dtype=np.int32).reshape(-1)
    mask = np.asarray(eval_mask_dense, dtype=np.int32).reshape(-1)
    if pred.shape != gt.shape or pred.shape != mask.shape:
        raise ValueError("pred/gt/mask lengths are inconsistent.")

    allowed_delay_points = max(0, int(allowed_delay_points))
    pred[mask != 1] = 0

    for start_idx, end_idx in _iter_observed_positive_runs(gt, mask):
        observed_indices = np.where(mask[start_idx : end_idx + 1] == 1)[0].astype(int) + int(start_idx)
        if observed_indices.size == 0:
            continue

        delay_window = observed_indices[: min(observed_indices.size, allowed_delay_points + 1)]
        if not np.any(pred[delay_window] == 1):
            continue

        pred[start_idx : end_idx + 1] = np.where(mask[start_idx : end_idx + 1] == 1, 1, 0)

    pred[mask != 1] = 0
    return pred.astype(np.int32)


def compute_kpi2018_eval_bundle(
    *,
    pred_labels_dense: np.ndarray,
    gt_labels_dense: np.ndarray,
    eval_mask_dense: np.ndarray,
    mode: str,
    allowed_delay_points: Optional[int] = None,
) -> Dict[str, Any]:
    if mode == "point":
        final_pred = np.asarray(pred_labels_dense, dtype=np.int32).reshape(-1)
    elif mode == "canonical_pa":
        final_pred = apply_canonical_kpi2018_point_adjustment(
            pred_labels_dense=pred_labels_dense,
            gt_labels_dense=gt_labels_dense,
            eval_mask_dense=eval_mask_dense,
        )
    elif mode == "canonical_pa_delay":
        if allowed_delay_points is None:
            raise ValueError("allowed_delay_points is required for canonical_pa_delay mode")
        final_pred = apply_canonical_kpi2018_delay_point_adjustment(
            pred_labels_dense=pred_labels_dense,
            gt_labels_dense=gt_labels_dense,
            eval_mask_dense=eval_mask_dense,
            allowed_delay_points=int(allowed_delay_points),
        )
    else:
        raise ValueError(f"Unsupported KPI-2018 eval mode: {mode}")

    confusion = compute_masked_point_confusion_summary(final_pred, gt_labels_dense, eval_mask_dense)
    metrics = compute_metrics(confusion)

    summary: Dict[str, Any] = {
        "mode": str(mode),
        "predicted_positive_indices": np.where(final_pred == 1)[0].astype(int).tolist(),
        "pred_label_1d_final": final_pred.astype(int).tolist(),
        "point_confusion_summary": confusion,
        "point_metrics": metrics,
    }
    if allowed_delay_points is not None:
        summary["allowed_delay_points"] = int(allowed_delay_points)
    return summary


def compute_standard_kpi2018_bundles(
    *,
    pred_labels_dense: np.ndarray,
    gt_labels_dense: np.ndarray,
    eval_mask_dense: np.ndarray,
    delay_points: int = 7,
) -> Dict[str, Any]:
    point_bundle = compute_kpi2018_eval_bundle(
        pred_labels_dense=pred_labels_dense,
        gt_labels_dense=gt_labels_dense,
        eval_mask_dense=eval_mask_dense,
        mode="point",
    )
    pa_bundle = compute_kpi2018_eval_bundle(
        pred_labels_dense=pred_labels_dense,
        gt_labels_dense=gt_labels_dense,
        eval_mask_dense=eval_mask_dense,
        mode="canonical_pa",
    )
    delay_bundle = compute_kpi2018_eval_bundle(
        pred_labels_dense=pred_labels_dense,
        gt_labels_dense=gt_labels_dense,
        eval_mask_dense=eval_mask_dense,
        mode="canonical_pa_delay",
        allowed_delay_points=int(delay_points),
    )

    return {
        "primary_mode": "canonical_pa",
        "delay_points": int(delay_points),
        "bundles": {
            "point": point_bundle,
            "canonical_pa": pa_bundle,
            "canonical_pa_delay": delay_bundle,
        },
    }


__all__ = [
    "apply_canonical_kpi2018_delay_point_adjustment",
    "apply_canonical_kpi2018_point_adjustment",
    "apply_observed_run_rule",
    "compute_kpi2018_eval_bundle",
    "compute_standard_kpi2018_bundles",
    "compute_masked_point_confusion_summary",
    "compute_metrics",
    "new_confusion_summary",
    "spans_to_binary",
]
