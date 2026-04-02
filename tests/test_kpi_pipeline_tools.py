from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mcp_server.tools.preprocess.interpolate import pre_interpolate
from mcp_server.tools.recheck import history_compare
from mcp_server.tools.recheck.history_compare import fetch_same_slot_history
from mcp_server.eval.point_span_eval import aggregate_span_overlap_bundles, compute_span_overlap_bundle


def test_pre_interpolate_respects_gap_rules() -> None:
    timestamps_ms = [0, 60_000, 120_000, 180_000, 240_000, 300_000, 360_000, 420_000]
    values = [[1.0], [None], [None], [4.0], [None], [6.0], [None], [None]]

    result = pre_interpolate(timestamps_ms=timestamps_ms, values=values)

    filled = np.asarray(result["X"], dtype=float).reshape(-1)
    is_imputed = np.asarray(result["is_imputed"], dtype=np.int32)
    remaining_missing = np.asarray(result["remaining_missing_mask"], dtype=np.int32)

    np.testing.assert_allclose(filled[:6], np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), atol=1e-6)
    assert is_imputed.tolist() == [0, 1, 1, 0, 1, 0, 1, 1]
    assert remaining_missing.tolist() == [0, 0, 0, 0, 0, 0, 0, 0]


def test_pre_interpolate_keeps_long_gaps_missing() -> None:
    timestamps_ms = [idx * 60_000 for idx in range(10)]
    values = [[1.0], [None], [None], [None], [None], [None], [None], [8.0], [9.0], [10.0]]

    result = pre_interpolate(timestamps_ms=timestamps_ms, values=values)

    remaining_missing = np.asarray(result["remaining_missing_mask"], dtype=np.int32)
    assert remaining_missing.tolist() == [0, 1, 1, 1, 1, 1, 1, 0, 0, 0]
    assert result["meta"]["remaining_missing_points"] == 6


def test_fetch_same_slot_history_handles_nullable_current_values(monkeypatch: pytest.MonkeyPatch) -> None:
    series_id = "demo_kpi"
    labels = np.asarray([0, 0, 1, 1, 0], dtype=np.int32)
    observed = np.asarray([1, 1, 1, 1, 1], dtype=np.int32)
    missing = np.asarray([0, 0, 0, 0, 0], dtype=np.int32)
    history_by_date = {
        "2017-05-10": np.asarray([3.0, 4.0, 5.0, 6.0, 7.0], dtype=float),
        "2017-05-09": np.asarray([2.0, 3.0, 4.0, 5.0, 6.0], dtype=float),
        "2017-05-08": np.asarray([1.0, 2.0, 3.0, 4.0, 5.0], dtype=float),
    }

    def fake_exists(path: Path) -> bool:
        return path.stem in history_by_date

    def fake_read_kpi_day_csv(csv_path: Path) -> Path:
        return csv_path

    def fake_align_kpi_day_record(csv_path: Path) -> SimpleNamespace:
        full = np.full((1440,), np.nan, dtype=float)
        full[:5] = history_by_date[csv_path.stem]
        observed_full = np.zeros((1440,), dtype=np.int32)
        observed_full[:5] = observed
        missing_full = np.ones((1440,), dtype=np.int32)
        missing_full[:5] = missing
        return SimpleNamespace(
            values_aligned_raw=full,
            observed_mask=observed_full,
            imputed_mask=missing_full,
            point_labels_aligned=np.pad(labels, (0, 1435)),
            gt_eval_mask=np.pad(observed, (0, 1435)),
        )

    monkeypatch.setattr(Path, "exists", fake_exists)
    monkeypatch.setattr(history_compare, "read_kpi_day_csv", fake_read_kpi_day_csv)
    monkeypatch.setattr(history_compare, "align_kpi_day_record", fake_align_kpi_day_record)

    result = fetch_same_slot_history(
        series_id=series_id,
        date="2017-05-11",
        start_slot=0,
        end_slot_exclusive=5,
        current_values=[4.0, None, 8.0, None, 10.0],
        current_observed_mask=[1, 0, 1, 0, 1],
        current_imputed_mask=[0, 1, 0, 1, 0],
        dataset_root=str(Path("unused")),
        lookback_days=3,
        summary_top_k=3,
    )

    assert result["summary"]["available_history_days"] == 3
    assert result["summary"]["current_missing_points"] == 2
    assert result["history_profile_median"][:5] == [2.0, 3.0, 4.0, 5.0, 6.0]
    assert result["current_minus_history_median"][:5] == [2.0, None, 4.0, None, 4.0]
    assert len(result["top_deviation_points"]) == 3


def test_compute_span_overlap_bundle_penalizes_fragmentation() -> None:
    pred_spans = [[10, 12], [13, 15]]
    gt_spans = [[10, 15]]

    result = compute_span_overlap_bundle(pred_spans, gt_spans)

    assert result["coverage_summary"]["pred_span_count"] == 2
    assert result["coverage_summary"]["gt_span_count"] == 1
    assert result["overlap_any"]["tp"] == 1
    assert result["overlap_any"]["fp"] == 1
    assert result["overlap_any"]["fn"] == 0
    assert result["overlap_any"]["f1"] == 0.666667


def test_aggregate_span_overlap_bundles_builds_micro_and_macro_metrics() -> None:
    day_a = compute_span_overlap_bundle([[10, 20], [30, 40]], [[12, 18], [30, 35]])
    day_b = compute_span_overlap_bundle([[50, 55]], [[42, 48]])

    aggregated = aggregate_span_overlap_bundles([day_a, day_b])

    assert aggregated["coverage_summary"]["record_count"] == 2
    assert aggregated["overlap_any"]["micro_tp"] == 2
    assert aggregated["overlap_any"]["micro_fp"] == 1
    assert aggregated["overlap_any"]["micro_fn"] == 1
    assert aggregated["overlap_any"]["micro_f1"] == 0.666667
    assert "iou_at_0_3" in aggregated
