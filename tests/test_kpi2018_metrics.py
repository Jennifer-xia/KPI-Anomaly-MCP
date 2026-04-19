from __future__ import annotations

import numpy as np

from mcp_server.eval import (
    apply_canonical_kpi2018_delay_point_adjustment,
    apply_canonical_kpi2018_point_adjustment,
    compute_standard_kpi2018_bundles,
)


def test_canonical_pa_expands_hit_to_full_gt_run() -> None:
    pred = np.array([0, 0, 1, 0, 0], dtype=np.int32)
    gt = np.array([0, 1, 1, 1, 0], dtype=np.int32)
    mask = np.ones_like(gt, dtype=np.int32)

    adjusted = apply_canonical_kpi2018_point_adjustment(pred, gt, mask)
    assert adjusted.tolist() == [0, 1, 1, 1, 0]


def test_delay_adjustment_only_expands_when_hit_is_early_enough() -> None:
    gt = np.array([0, 1, 1, 1, 1, 0], dtype=np.int32)
    mask = np.ones_like(gt, dtype=np.int32)

    early_pred = np.array([0, 1, 0, 0, 0, 0], dtype=np.int32)
    late_pred = np.array([0, 0, 0, 1, 0, 0], dtype=np.int32)

    early_adjusted = apply_canonical_kpi2018_delay_point_adjustment(
        early_pred,
        gt,
        mask,
        allowed_delay_points=1,
    )
    late_adjusted = apply_canonical_kpi2018_delay_point_adjustment(
        late_pred,
        gt,
        mask,
        allowed_delay_points=1,
    )

    assert early_adjusted.tolist() == [0, 1, 1, 1, 1, 0]
    assert late_adjusted.tolist() == [0, 0, 0, 1, 0, 0]


def test_standard_bundles_use_canonical_pa_as_primary() -> None:
    pred = np.array([0, 0, 1, 0, 0], dtype=np.int32)
    gt = np.array([0, 1, 1, 1, 0], dtype=np.int32)
    mask = np.ones_like(gt, dtype=np.int32)

    bundles = compute_standard_kpi2018_bundles(
        pred_labels_dense=pred,
        gt_labels_dense=gt,
        eval_mask_dense=mask,
        delay_points=7,
    )

    assert bundles["primary_mode"] == "canonical_pa"
    assert bundles["delay_points"] == 7
    assert bundles["bundles"]["canonical_pa"]["point_metrics"]["f1"] == 1.0
