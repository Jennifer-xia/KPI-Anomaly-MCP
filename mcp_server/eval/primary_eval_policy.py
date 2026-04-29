from __future__ import annotations

from typing import Any, Dict, Mapping

import numpy as np

from .kpi2018_metrics import compute_masked_point_confusion_summary, compute_metrics, new_confusion_summary
from .point_tolerant_metrics import compute_point_tolerant_eval_bundle


PRIMARY_EVAL_MODE = "symmetric_tolerance_pa"
PRIMARY_EVAL_METRIC_NAME = "symmetric_tolerance_pa_5min"
LEFT_EVAL_MODE = "left_tolerance_pa"
LEFT_EVAL_METRIC_NAME = "left_tolerance_pa_5min"
PRIMARY_TOLERANCE_POINTS = 5
EVAL_MODES = ("point", PRIMARY_EVAL_MODE, LEFT_EVAL_MODE)


def compute_point_eval_bundle(
    *,
    pred_labels_dense: np.ndarray,
    gt_labels_dense: np.ndarray,
    eval_mask_dense: np.ndarray,
) -> Dict[str, Any]:
    pred = np.asarray(pred_labels_dense, dtype=np.int32).reshape(-1)
    confusion = compute_masked_point_confusion_summary(pred, gt_labels_dense, eval_mask_dense)
    return {
        "mode": "point",
        "predicted_positive_indices": np.where(pred == 1)[0].astype(int).tolist(),
        "pred_label_1d_final": pred.astype(int).tolist(),
        "point_confusion_summary": confusion,
        "point_metrics": compute_metrics(confusion),
    }


def compute_primary_eval_bundles(
    *,
    pred_labels_dense: np.ndarray,
    gt_labels_dense: np.ndarray,
    eval_mask_dense: np.ndarray,
) -> Dict[str, Any]:
    point_bundle = compute_point_eval_bundle(
        pred_labels_dense=pred_labels_dense,
        gt_labels_dense=gt_labels_dense,
        eval_mask_dense=eval_mask_dense,
    )
    primary_bundle = compute_point_tolerant_eval_bundle(
        pred_labels_dense=pred_labels_dense,
        gt_labels_dense=gt_labels_dense,
        eval_mask_dense=eval_mask_dense,
        mode=PRIMARY_EVAL_MODE,
        tolerance_points=PRIMARY_TOLERANCE_POINTS,
    )
    left_bundle = compute_point_tolerant_eval_bundle(
        pred_labels_dense=pred_labels_dense,
        gt_labels_dense=gt_labels_dense,
        eval_mask_dense=eval_mask_dense,
        mode=LEFT_EVAL_MODE,
        left_tolerance_points=PRIMARY_TOLERANCE_POINTS,
    )

    return {
        "primary_mode": PRIMARY_EVAL_MODE,
        "primary_metric_name": PRIMARY_EVAL_METRIC_NAME,
        "tolerance_points": PRIMARY_TOLERANCE_POINTS,
        "bundles": {
            "point": point_bundle,
            PRIMARY_EVAL_MODE: primary_bundle,
            LEFT_EVAL_MODE: left_bundle,
        },
    }


def make_empty_primary_eval_bundles() -> Dict[str, Any]:
    return {
        "primary_mode": PRIMARY_EVAL_MODE,
        "primary_metric_name": PRIMARY_EVAL_METRIC_NAME,
        "tolerance_points": PRIMARY_TOLERANCE_POINTS,
        "bundles": {
            "point": None,
            PRIMARY_EVAL_MODE: None,
            LEFT_EVAL_MODE: None,
        },
    }


def new_eval_confusion_map() -> Dict[str, Dict[str, int]]:
    return {mode: new_confusion_summary() for mode in EVAL_MODES}


def build_eval_summary(confusions_by_mode: Mapping[str, Mapping[str, int]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for mode in EVAL_MODES:
        confusion = dict(confusions_by_mode.get(mode, new_confusion_summary()))
        summary[mode] = {
            "mode": mode,
            "point_confusion_summary": confusion,
            "point_metrics": compute_metrics(confusion),
        }
        if mode == PRIMARY_EVAL_MODE:
            summary[mode]["tolerance_points"] = PRIMARY_TOLERANCE_POINTS
        if mode == LEFT_EVAL_MODE:
            summary[mode]["left_tolerance_points"] = PRIMARY_TOLERANCE_POINTS
    return summary


def extract_primary_bundle(evaluation: Mapping[str, Any] | None) -> Dict[str, Any] | None:
    if not isinstance(evaluation, Mapping):
        return None
    bundles = evaluation.get("bundles")
    if not isinstance(bundles, Mapping):
        return None
    primary = bundles.get(PRIMARY_EVAL_MODE)
    return dict(primary) if isinstance(primary, Mapping) else None


__all__ = [
    "EVAL_MODES",
    "LEFT_EVAL_METRIC_NAME",
    "LEFT_EVAL_MODE",
    "PRIMARY_EVAL_METRIC_NAME",
    "PRIMARY_EVAL_MODE",
    "PRIMARY_TOLERANCE_POINTS",
    "build_eval_summary",
    "compute_point_eval_bundle",
    "compute_primary_eval_bundles",
    "extract_primary_bundle",
    "make_empty_primary_eval_bundles",
    "new_eval_confusion_map",
]
