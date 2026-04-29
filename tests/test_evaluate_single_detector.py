from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from mcp_server.eval.evaluate_single_detector import evaluate_detector_ready_window
from mcp_server.eval.primary_eval_policy import LEFT_EVAL_MODE, PRIMARY_EVAL_MODE


def _timestamps(length: int) -> list[int]:
    start_sec = int(datetime(2017, 5, 9).timestamp())
    return [(start_sec + idx * 60) * 1000 for idx in range(length)]


def _evaluate(
    detector_name: str,
    series: np.ndarray,
    gt_labels: np.ndarray,
) -> dict:
    observed_mask = np.ones((series.shape[0],), dtype=np.int32)
    return evaluate_detector_ready_window(
        detector_name=detector_name,
        detector_ready_matrix=np.asarray(series, dtype=float),
        timestamps_ms_window=_timestamps(series.shape[0]),
        observed_mask_window=observed_mask,
        gt_label_window=np.asarray(gt_labels, dtype=np.int32),
    )


def _primary_metrics(result: dict) -> dict:
    return result["evaluation"]["bundles"][PRIMARY_EVAL_MODE]["point_metrics"]


def _spike_case() -> tuple[np.ndarray, np.ndarray]:
    series = np.zeros((120, 1), dtype=float)
    series[50:53, 0] = 12.0
    gt_labels = np.zeros((120,), dtype=np.int32)
    gt_labels[50:53] = 1
    return series, gt_labels


def _shift_body_case() -> tuple[np.ndarray, np.ndarray]:
    series = np.zeros((120, 1), dtype=float)
    series[60:, 0] = 6.0
    gt_labels = np.zeros((120,), dtype=np.int32)
    gt_labels[60:] = 1
    return series, gt_labels


def _left_shift_body_case() -> tuple[np.ndarray, np.ndarray]:
    series = np.zeros((120, 1), dtype=float)
    series[:60, 0] = 6.0
    gt_labels = np.zeros((120,), dtype=np.int32)
    gt_labels[:60] = 1
    return series, gt_labels


def _plateau_like_normal_case() -> tuple[np.ndarray, np.ndarray]:
    series = np.zeros((120, 1), dtype=float)
    series[20:40, 0] = 2.0
    series[40:60, 0] = 4.0
    series[60:80, 0] = 2.0
    gt_labels = np.zeros((120,), dtype=np.int32)
    return series, gt_labels


def _pattern_break_case() -> tuple[np.ndarray, np.ndarray]:
    series = np.zeros((120, 1), dtype=float)
    series[48:60, 0] = np.array([0.0, 10.0, 0.0, -10.0] * 3, dtype=float)
    gt_labels = np.zeros((120,), dtype=np.int32)
    gt_labels[48:60] = 1
    return series, gt_labels


def _change_anchor_case() -> tuple[np.ndarray, np.ndarray]:
    series = np.zeros((120, 1), dtype=float)
    series[60:, 0] = 5.0
    gt_labels = np.zeros((120,), dtype=np.int32)
    gt_labels[58:70] = 1
    return series, gt_labels


def test_evaluate_detector_ready_window_returns_zscore_fragments_and_metrics() -> None:
    series, gt_labels = _spike_case()

    result = _evaluate("detect_zscore", series, gt_labels)

    assert result["predicted_spans"]
    left, right = result["predicted_spans"][0]
    assert 50 <= right
    assert left <= 52
    assert result["evaluation"]["primary_mode"] == PRIMARY_EVAL_MODE
    assert _primary_metrics(result)["recall"] > 0.0
    assert set(result["evaluation"]["bundles"].keys()) == {"point", PRIMARY_EVAL_MODE, LEFT_EVAL_MODE}


def test_evaluate_detector_ready_window_returns_mean_shift_fragments_and_metrics() -> None:
    series, gt_labels = _shift_body_case()

    result = _evaluate("detect_mean_shift", series, gt_labels)

    assert result["predicted_spans"]
    left, right = result["predicted_spans"][0]
    assert right >= left
    assert 60 <= right
    assert left <= 100
    assert _primary_metrics(result)["recall"] > 0.0


@pytest.mark.xfail(
    reason="mean_shift still misses left-side sustained bodies in detector-ready evaluation",
    strict=False,
)
def test_evaluate_detector_ready_window_should_eventually_return_left_body_mean_shift_fragment() -> None:
    series, gt_labels = _left_shift_body_case()

    result = _evaluate("detect_mean_shift", series, gt_labels)

    assert result["predicted_spans"]
    left, right = result["predicted_spans"][0]
    assert right >= left
    assert 0 <= right
    assert left <= 40
    assert _primary_metrics(result)["recall"] > 0.0


@pytest.mark.xfail(
    reason="mean_shift still produces a false sustained body on plateau-like normal detector-ready windows",
    strict=False,
)
def test_evaluate_detector_ready_window_mean_shift_should_eventually_stay_quiet_on_plateau_like_normal_case() -> None:
    series, gt_labels = _plateau_like_normal_case()

    result = _evaluate("detect_mean_shift", series, gt_labels)

    assert result["predicted_spans"] == []
    assert _primary_metrics(result)["precision"] == 0.0
    assert _primary_metrics(result)["recall"] == 0.0


def test_evaluate_detector_ready_window_returns_matrix_profile_fragments_and_metrics() -> None:
    series, gt_labels = _pattern_break_case()

    result = _evaluate("detect_matrix_profile", series, gt_labels)

    assert result["predicted_spans"]
    left, right = result["predicted_spans"][0]
    assert right >= left
    assert 48 <= right
    assert left <= 59
    assert _primary_metrics(result)["recall"] > 0.0


def test_evaluate_detector_ready_window_returns_ruptures_fragments_and_metrics() -> None:
    series, gt_labels = _change_anchor_case()

    result = _evaluate("detect_ruptures", series, gt_labels)

    assert result["predicted_spans"]
    left, right = result["predicted_spans"][0]
    assert right >= left
    assert 58 <= right
    assert left <= 70
    assert _primary_metrics(result)["recall"] > 0.0


@pytest.mark.skipif(pytest.importorskip("prophet", reason="prophet package is unavailable") is None, reason="prophet package is unavailable")
def test_evaluate_detector_ready_window_returns_prophet_fragments_and_metrics() -> None:
    trend = np.linspace(0.0, 8.0, 120)
    series = trend.reshape(-1, 1)
    series[50:65, 0] += 8.0
    gt_labels = np.zeros((120,), dtype=np.int32)
    gt_labels[50:65] = 1

    result = _evaluate("detect_prophet", series, gt_labels)

    assert result["predicted_spans"]
    left, right = result["predicted_spans"][0]
    assert right >= left
    assert 50 <= right
    assert left <= 64
    assert result["evaluation"]["primary_mode"] == PRIMARY_EVAL_MODE
    assert result["evaluation"]["bundles"][PRIMARY_EVAL_MODE]["point_metrics"]["recall"] > 0.0
    assert set(result["evaluation"]["bundles"].keys()) == {"point", PRIMARY_EVAL_MODE, LEFT_EVAL_MODE}


def test_detector_evaluation_archetypes_cover_complementary_fragment_roles() -> None:
    archetypes = {
        "spike": ("detect_zscore",) + _spike_case(),
        "shift_body": ("detect_mean_shift",) + _shift_body_case(),
        "pattern_break": ("detect_matrix_profile",) + _pattern_break_case(),
        "change_anchor": ("detect_ruptures",) + _change_anchor_case(),
    }

    coverage = {
        "detect_zscore": set(),
        "detect_mean_shift": set(),
        "detect_matrix_profile": set(),
        "detect_ruptures": set(),
    }
    evaluated = {}
    for name, (expected_best, series, gt_labels) in archetypes.items():
        scores = {}
        for detector_name in coverage:
            result = _evaluate(detector_name, series, gt_labels)
            scores[detector_name] = _primary_metrics(result)["f1"]
            if scores[detector_name] > 0.0:
                coverage[detector_name].add(name)
        evaluated[name] = {"expected_best": expected_best, "scores": scores}

    assert evaluated["spike"]["scores"]["detect_zscore"] > 0.0
    assert evaluated["spike"]["scores"]["detect_mean_shift"] == 0.0
    assert evaluated["shift_body"]["scores"]["detect_mean_shift"] > 0.0
    assert evaluated["shift_body"]["scores"]["detect_zscore"] == 0.0
    assert evaluated["pattern_break"]["scores"]["detect_matrix_profile"] > 0.0
    assert evaluated["change_anchor"]["scores"]["detect_ruptures"] > 0.0
    assert set().union(*coverage.values()) == {"spike", "shift_body", "pattern_break", "change_anchor"}
    assert all(len(hit_set) < 4 for hit_set in coverage.values())
