from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from .kpi2018_metrics import compute_masked_point_confusion_summary, compute_metrics


def _iter_gt_runs(gt_labels_dense: np.ndarray, eval_mask_dense: np.ndarray) -> list[tuple[int, int]]:
    gt = np.asarray(gt_labels_dense, dtype=np.int32).reshape(-1)
    mask = np.asarray(eval_mask_dense, dtype=np.int32).reshape(-1)
    if gt.shape != mask.shape:
        raise ValueError("gt/mask lengths are inconsistent.")

    runs: list[tuple[int, int]] = []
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


def _clip_window(left: int, right: int, length: int) -> tuple[int, int]:
    return max(0, int(left)), min(int(length) - 1, int(right))


def apply_symmetric_tolerance_point_adjustment(
    pred_labels_dense: np.ndarray,
    gt_labels_dense: np.ndarray,
    eval_mask_dense: np.ndarray,
    *,
    tolerance_points: int,
) -> np.ndarray:
    pred = np.asarray(pred_labels_dense, dtype=np.int32).reshape(-1).copy()
    gt = np.asarray(gt_labels_dense, dtype=np.int32).reshape(-1)
    mask = np.asarray(eval_mask_dense, dtype=np.int32).reshape(-1)
    if pred.shape != gt.shape or pred.shape != mask.shape:
        raise ValueError("pred/gt/mask lengths are inconsistent.")

    tol = max(0, int(tolerance_points))
    pred[mask != 1] = 0
    n = int(pred.shape[0])

    for start_idx, end_idx in _iter_gt_runs(gt, mask):
        win_left, win_right = _clip_window(start_idx - tol, end_idx + tol, n)
        if not np.any(pred[win_left : win_right + 1] == 1):
            continue
        pred[start_idx : end_idx + 1] = np.where(mask[start_idx : end_idx + 1] == 1, 1, 0)

    pred[mask != 1] = 0
    return pred.astype(np.int32)


def apply_left_tolerance_point_adjustment(
    pred_labels_dense: np.ndarray,
    gt_labels_dense: np.ndarray,
    eval_mask_dense: np.ndarray,
    *,
    left_tolerance_points: int,
) -> np.ndarray:
    pred = np.asarray(pred_labels_dense, dtype=np.int32).reshape(-1).copy()
    gt = np.asarray(gt_labels_dense, dtype=np.int32).reshape(-1)
    mask = np.asarray(eval_mask_dense, dtype=np.int32).reshape(-1)
    if pred.shape != gt.shape or pred.shape != mask.shape:
        raise ValueError("pred/gt/mask lengths are inconsistent.")

    left_tol = max(0, int(left_tolerance_points))
    pred[mask != 1] = 0
    n = int(pred.shape[0])

    for start_idx, end_idx in _iter_gt_runs(gt, mask):
        win_left, win_right = _clip_window(start_idx - left_tol, end_idx, n)
        if not np.any(pred[win_left : win_right + 1] == 1):
            continue
        pred[start_idx : end_idx + 1] = np.where(mask[start_idx : end_idx + 1] == 1, 1, 0)

    pred[mask != 1] = 0
    return pred.astype(np.int32)


def compute_point_tolerant_eval_bundle(
    *,
    pred_labels_dense: np.ndarray,
    gt_labels_dense: np.ndarray,
    eval_mask_dense: np.ndarray,
    mode: str,
    tolerance_points: Optional[int] = None,
    left_tolerance_points: Optional[int] = None,
) -> Dict[str, Any]:
    if mode == "symmetric_tolerance_pa":
        if tolerance_points is None:
            raise ValueError("tolerance_points is required for symmetric_tolerance_pa")
        final_pred = apply_symmetric_tolerance_point_adjustment(
            pred_labels_dense=pred_labels_dense,
            gt_labels_dense=gt_labels_dense,
            eval_mask_dense=eval_mask_dense,
            tolerance_points=int(tolerance_points),
        )
    elif mode == "left_tolerance_pa":
        if left_tolerance_points is None:
            raise ValueError("left_tolerance_points is required for left_tolerance_pa")
        final_pred = apply_left_tolerance_point_adjustment(
            pred_labels_dense=pred_labels_dense,
            gt_labels_dense=gt_labels_dense,
            eval_mask_dense=eval_mask_dense,
            left_tolerance_points=int(left_tolerance_points),
        )
    else:
        raise ValueError(f"Unsupported point-tolerant eval mode: {mode}")

    confusion = compute_masked_point_confusion_summary(final_pred, gt_labels_dense, eval_mask_dense)
    metrics = compute_metrics(confusion)

    out: Dict[str, Any] = {
        "mode": str(mode),
        "predicted_positive_indices": np.where(final_pred == 1)[0].astype(int).tolist(),
        "pred_label_1d_final": final_pred.astype(int).tolist(),
        "point_confusion_summary": confusion,
        "point_metrics": metrics,
    }
    if tolerance_points is not None:
        out["tolerance_points"] = int(tolerance_points)
    if left_tolerance_points is not None:
        out["left_tolerance_points"] = int(left_tolerance_points)
    return out


__all__ = [
    "apply_left_tolerance_point_adjustment",
    "apply_symmetric_tolerance_point_adjustment",
    "compute_point_tolerant_eval_bundle",
]
