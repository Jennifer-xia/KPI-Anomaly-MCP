from __future__ import annotations

import pytest

from mcp_server.eval.evaluate_batch_point_tolerant_metrics import (
    _assert_run_valid_for_formal_eval,
    _concat_day_arrays,
)


def _base_payload() -> dict:
    return {
        "kpi_id": "test-kpi",
        "date": "2017-05-09",
        "window_points": 3,
        "num_complete_windows": 1,
        "total_windows_processed": 1,
        "run_valid_for_formal_eval": True,
        "window_status_counts": {"evaluated": 1},
        "windows_results": [
            {
                "target_window_idx": 0,
                "eval_status": "evaluated",
                "ground_truth": {
                    "gt_label_1d": [0, 1, 1],
                    "eval_mask_1d": [1, 1, 1],
                },
                "llm_prediction": {
                    "pred_label_1d_final": [0, 1, 0],
                },
            }
        ],
    }


def test_concat_day_arrays_rejects_missing_evaluated_prediction() -> None:
    payload = _base_payload()
    del payload["windows_results"][0]["llm_prediction"]["pred_label_1d_final"]

    with pytest.raises(ValueError, match="llm_prediction.pred_label_1d_final"):
        _concat_day_arrays(payload)


def test_concat_day_arrays_rejects_wrong_length_evaluated_vector() -> None:
    payload = _base_payload()
    payload["windows_results"][0]["ground_truth"]["eval_mask_1d"] = [1, 1]

    with pytest.raises(ValueError, match="length 2 does not match window_points=3"):
        _concat_day_arrays(payload)


def test_concat_day_arrays_rejects_non_binary_values_before_integer_cast() -> None:
    payload = _base_payload()
    payload["windows_results"][0]["llm_prediction"]["pred_label_1d_final"] = [0, 0.5, 1]

    with pytest.raises(ValueError, match="must be binary 0/1 before casting"):
        _concat_day_arrays(payload)


def test_concat_day_arrays_rejects_missing_expected_window() -> None:
    payload = _base_payload()
    payload["num_complete_windows"] = 2
    payload["total_windows_processed"] = 2

    with pytest.raises(ValueError, match="expected 2 windows but found 1"):
        _concat_day_arrays(payload)


def test_concat_day_arrays_rejects_non_contiguous_window_indices() -> None:
    payload = _base_payload()
    payload["num_complete_windows"] = 2
    payload["total_windows_processed"] = 2
    second_window = dict(payload["windows_results"][0])
    second_window["target_window_idx"] = 2
    payload["windows_results"].append(second_window)

    with pytest.raises(ValueError, match="target_window_idx sequence must be contiguous"):
        _concat_day_arrays(payload)


def test_concat_day_arrays_rejects_inconsistent_expected_window_counts() -> None:
    payload = _base_payload()
    payload["num_complete_windows"] = 1
    payload["total_windows_processed"] = 2

    with pytest.raises(ValueError, match="inconsistent expected window counts"):
        _concat_day_arrays(payload)


def test_concat_day_arrays_requires_expected_window_count_fields() -> None:
    payload = _base_payload()
    del payload["num_complete_windows"]

    with pytest.raises(ValueError, match="missing required expected window count field"):
        _concat_day_arrays(payload)


def test_concat_day_arrays_rejects_non_integer_expected_window_counts() -> None:
    payload = _base_payload()
    payload["num_complete_windows"] = 1.5

    with pytest.raises(ValueError, match="invalid num_complete_windows"):
        _concat_day_arrays(payload)


def test_concat_day_arrays_rejects_non_integer_target_window_idx() -> None:
    payload = _base_payload()
    payload["windows_results"][0]["target_window_idx"] = 0.5

    with pytest.raises(ValueError, match=r"windows_results\[0\]\.target_window_idx"):
        _concat_day_arrays(payload)


def test_concat_day_arrays_rejects_missing_window_points() -> None:
    payload = _base_payload()
    del payload["window_points"]

    with pytest.raises(ValueError, match="window_points"):
        _concat_day_arrays(payload)


def test_concat_day_arrays_keeps_severe_gap_excluded_as_zero_mask_and_counts_status() -> None:
    payload = _base_payload()
    payload["num_complete_windows"] = 2
    payload["total_windows_processed"] = 2
    payload["window_status_counts"] = {"evaluated": 1, "severe_gap_excluded": 1}
    payload["windows_results"].append(
        {
            "target_window_idx": 1,
            "eval_status": "severe_gap_excluded",
        }
    )

    gt, pred, mask, status_counts = _concat_day_arrays(payload)

    assert gt.tolist() == [0, 1, 1, 0, 0, 0]
    assert pred.tolist() == [0, 1, 0, 0, 0, 0]
    assert mask.tolist() == [1, 1, 1, 0, 0, 0]
    assert status_counts == {"evaluated": 1, "severe_gap_excluded": 1}


def test_concat_day_arrays_rejects_blocking_excluded_window_status() -> None:
    payload = _base_payload()
    payload["windows_results"][0] = {
        "target_window_idx": 0,
        "eval_status": "incomplete_verdict_excluded",
    }

    with pytest.raises(ValueError, match="unsupported eval_status='incomplete_verdict_excluded'"):
        _concat_day_arrays(payload)


def test_assert_run_valid_for_formal_eval_rejects_invalid_runs() -> None:
    payload = _base_payload()
    payload["run_valid_for_formal_eval"] = False

    with pytest.raises(ValueError, match="run_valid_for_formal_eval=false"):
        _assert_run_valid_for_formal_eval(payload)


def test_assert_run_valid_for_formal_eval_rejects_non_boolean_valid_flag() -> None:
    payload = _base_payload()
    payload["run_valid_for_formal_eval"] = "false"

    with pytest.raises(ValueError, match="invalid run_valid_for_formal_eval"):
        _assert_run_valid_for_formal_eval(payload)


def test_assert_run_valid_for_formal_eval_rejects_blocking_excluded_statuses() -> None:
    payload = _base_payload()
    payload["window_status_counts"] = {"evaluated": 1, "incomplete_verdict_excluded": 1}

    with pytest.raises(ValueError, match="blocking excluded windows"):
        _assert_run_valid_for_formal_eval(payload)


def test_assert_run_valid_for_formal_eval_rejects_non_integer_status_counts() -> None:
    payload = _base_payload()
    payload["window_status_counts"] = {"evaluated": 1.5}

    with pytest.raises(ValueError, match="window_status_counts.evaluated"):
        _assert_run_valid_for_formal_eval(payload)
