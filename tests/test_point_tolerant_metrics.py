from __future__ import annotations

import numpy as np

from mcp_server.eval import (
    apply_left_tolerance_point_adjustment,
    apply_symmetric_tolerance_point_adjustment,
    compute_point_tolerant_eval_bundle,
)


def test_symmetric_tolerance_expands_gt_when_hit_within_plus_minus_five() -> None:
    gt = np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    pred = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    mask = np.ones_like(gt, dtype=np.int32)

    adjusted = apply_symmetric_tolerance_point_adjustment(
        pred,
        gt,
        mask,
        tolerance_points=5,
    )
    assert adjusted.tolist() == [1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]


def test_point_tolerant_bundle_computes_point_f1() -> None:
    gt = np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    pred = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    mask = np.ones_like(gt, dtype=np.int32)

    bundle = compute_point_tolerant_eval_bundle(
        pred_labels_dense=pred,
        gt_labels_dense=gt,
        eval_mask_dense=mask,
        mode="symmetric_tolerance_pa",
        tolerance_points=5,
    )

    assert bundle["point_confusion_summary"]["tp"] == 3
    assert bundle["point_confusion_summary"]["fp"] == 1
    assert bundle["point_metrics"]["f1"] == 0.857143


def test_left_tolerance_credits_early_but_not_late_hits() -> None:
    gt = np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    early_pred = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    late_pred = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0], dtype=np.int32)
    mask = np.ones_like(gt, dtype=np.int32)

    early_adjusted = apply_left_tolerance_point_adjustment(
        early_pred,
        gt,
        mask,
        left_tolerance_points=5,
    )
    late_adjusted = apply_left_tolerance_point_adjustment(
        late_pred,
        gt,
        mask,
        left_tolerance_points=5,
    )

    assert early_adjusted.tolist() == [1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
    assert late_adjusted.tolist() == late_pred.tolist()
