from __future__ import annotations

import numpy as np

from mcp_server.eval import (
    LEFT_EVAL_METRIC_NAME,
    LEFT_EVAL_MODE,
    PRIMARY_EVAL_METRIC_NAME,
    PRIMARY_EVAL_MODE,
    apply_observed_run_rule,
    compute_primary_eval_bundles,
    spans_to_binary,
)


def test_primary_eval_exposes_point_symmetric_and_left_tolerance_metrics() -> None:
    gt = np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    pred = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    mask = np.ones_like(gt, dtype=np.int32)

    bundles = compute_primary_eval_bundles(
        pred_labels_dense=pred,
        gt_labels_dense=gt,
        eval_mask_dense=mask,
    )

    assert bundles["primary_mode"] == PRIMARY_EVAL_MODE
    assert bundles["primary_metric_name"] == PRIMARY_EVAL_METRIC_NAME
    assert set(bundles["bundles"].keys()) == {"point", PRIMARY_EVAL_MODE, LEFT_EVAL_MODE}
    assert bundles["bundles"]["point"]["point_metrics"]["f1"] == 0.0
    assert bundles["bundles"][PRIMARY_EVAL_MODE]["point_metrics"]["f1"] == 0.857143
    assert bundles["bundles"][LEFT_EVAL_MODE]["point_metrics"]["f1"] == 0.857143
    assert bundles["bundles"][LEFT_EVAL_MODE]["mode"] == LEFT_EVAL_MODE


def test_left_tolerance_metric_does_not_credit_after_interval_only_hit() -> None:
    gt = np.array([0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    pred = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0], dtype=np.int32)
    mask = np.ones_like(gt, dtype=np.int32)

    bundles = compute_primary_eval_bundles(
        pred_labels_dense=pred,
        gt_labels_dense=gt,
        eval_mask_dense=mask,
    )

    assert bundles["bundles"][PRIMARY_EVAL_MODE]["point_metrics"]["recall"] == 1.0
    assert bundles["bundles"][LEFT_EVAL_MODE]["point_metrics"]["recall"] == 0.0
    assert LEFT_EVAL_METRIC_NAME == "left_tolerance_pa_5min"


def test_observed_run_rule_keeps_only_long_enough_observed_fragments() -> None:
    labels = np.array([1, 1, 0, 1, 1, 1, 0], dtype=np.int32)
    observed = np.ones_like(labels, dtype=np.int32)

    filtered = apply_observed_run_rule(labels, observed, min_run_points=3)

    assert filtered.tolist() == [0, 0, 0, 1, 1, 1, 0]


def test_observed_run_rule_treats_unknown_points_as_run_breaks() -> None:
    labels = np.array([1, 1, 1, 1, 1, 1], dtype=np.int32)
    observed = np.array([1, 1, 0, 1, 1, 1], dtype=np.int32)

    filtered = apply_observed_run_rule(labels, observed, min_run_points=3)

    assert filtered.tolist() == [0, 0, 0, 1, 1, 1]


def test_observed_run_rule_keeps_long_run_before_unknown_break() -> None:
    labels = np.array([1, 1, 1, 1, 1], dtype=np.int32)
    observed = np.array([1, 1, 1, 0, 1], dtype=np.int32)

    filtered = apply_observed_run_rule(labels, observed, min_run_points=3)

    assert filtered.tolist() == [1, 1, 1, 0, 0]


def test_spans_to_binary_uses_closed_intervals() -> None:
    pred = spans_to_binary([[2, 4]], length=7)

    assert pred.tolist() == [0, 0, 1, 1, 1, 0, 0]
