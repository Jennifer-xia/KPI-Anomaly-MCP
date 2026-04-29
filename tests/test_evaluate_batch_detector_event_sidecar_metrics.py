from __future__ import annotations

import numpy as np

from mcp_server.eval.evaluate_batch_detector_event_sidecar_metrics import (
    _concat_day_sidecar_arrays,
)


def _base_payload() -> dict:
    return {
        "kpi_id": "test-kpi",
        "date": "2017-05-09",
        "window_points": 5,
        "num_complete_windows": 1,
        "total_windows_processed": 1,
        "run_valid_for_formal_eval": True,
        "window_status_counts": {"evaluated": 1},
        "windows_results": [
            {
                "target_window_idx": 0,
                "eval_status": "evaluated",
                "ground_truth": {
                    "gt_label_1d": [0, 1, 1, 1, 0],
                    "eval_mask_1d": [1, 1, 1, 1, 1],
                },
                "llm_prediction": {
                    "pred_label_1d_final": [0, 0, 0, 0, 0],
                },
                "agent_trace_log": [],
            }
        ],
    }


def test_sidecar_uses_raw_detector_events_not_final_llm_prediction() -> None:
    payload = _base_payload()
    payload["windows_results"][0]["agent_trace_log"] = [
        {
            "stage": "agent_call",
            "tool_name": "detect_prophet",
            "tool_result": {
                "events": [
                    {
                        "event_type": "forecast_residual_segment",
                        "span": {"start": 1, "end": 4},
                    }
                ]
            },
        }
    ]

    gt, union_pred, mask, detector_preds, _, call_counts, event_counts, sidecar_windows = _concat_day_sidecar_arrays(
        payload
    )

    assert gt.tolist() == [0, 1, 1, 1, 0]
    assert mask.tolist() == [1, 1, 1, 1, 1]
    assert union_pred.tolist() == [0, 1, 1, 1, 0]
    assert detector_preds["detect_prophet"].tolist() == [0, 1, 1, 1, 0]
    assert call_counts["detect_prophet"] == 1
    assert event_counts["detect_prophet"] == 1
    assert sidecar_windows[0]["union_event_spans"] == [[1, 3]]


def test_sidecar_ignores_review_and_final_predictions() -> None:
    payload = _base_payload()
    payload["windows_results"][0]["llm_prediction"]["pred_label_1d_final"] = [1, 1, 1, 1, 1]
    payload["windows_results"][0]["agent_trace_log"] = [
        {
            "stage": "agent_call",
            "tool_name": "review_seasonal_reference",
            "tool_result": {
                "events": [{"span": {"start": 1, "end": 4}}],
            },
        }
    ]

    _, union_pred, _, detector_preds, _, call_counts, event_counts, sidecar_windows = _concat_day_sidecar_arrays(
        payload
    )

    assert union_pred.tolist() == [0, 0, 0, 0, 0]
    assert np.sum(detector_preds["detect_prophet"]) == 0
    assert sum(call_counts.values()) == 0
    assert sum(event_counts.values()) == 0
    assert sidecar_windows[0]["union_event_spans"] == []
