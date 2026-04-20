from __future__ import annotations

from client_online_agent_mcp import (
    _build_final_turn_observed_run_hints,
    _build_detection_allowed_tool_names,
    _serialize_tool_result_for_llm,
    _sanitize_tool_result_for_llm,
    _validate_llm_span_alignment,
)
from mcp_server.tool_semantics import PRIMARY_ROUTING_DETECTORS
import numpy as np


def test_detection_allowed_tools_match_primary_routing_detectors() -> None:
    allowed = _build_detection_allowed_tool_names(turn_idx=1, review_turn_idx=3)
    assert allowed == set(PRIMARY_ROUTING_DETECTORS)


def test_validate_llm_span_alignment_accepts_minimal_valid_verdict() -> None:
    verdict = {
        "analysis_rationale": "Two detector fragments aligned and the reference window stayed stable.",
        "inferred_anomaly_types": ["level_shift_anomaly"],
        "used_tools_summary": [
            "extract_features_basic",
            "detect_prophet",
            "detect_ruptures",
            "review_seasonal_reference",
        ],
        "evidence_spans": [[40, 52]],
        "suppressed_evidence_spans": [],
        "anomalous_spans": [[40, 52]],
        "span_decisions": [
            {
                "reported_span": [40, 52],
                "basis_type": "detector_consensus",
                "supporting_tools": ["detect_prophet", "detect_ruptures"],
                "reason": "Both detector views supported the same window fragment.",
            }
        ],
    }
    trace = [
        {"stage": "agent_call", "tool_name": "extract_features_basic"},
        {"stage": "agent_call", "tool_name": "detect_prophet"},
        {"stage": "agent_call", "tool_name": "detect_ruptures"},
        {"stage": "agent_call", "tool_name": "review_seasonal_reference"},
    ]

    result = _validate_llm_span_alignment(
        verdict=verdict,
        trace=trace,
        observed_mask_window=np.ones((120,), dtype=np.int32),
    )

    assert result["passed"] is True
    assert result["errors"] == []
    assert result["normalized_final_spans"] == [[40, 52]]


def test_validate_llm_span_alignment_rejects_missing_decision_record() -> None:
    verdict = {
        "analysis_rationale": "missing decision record",
        "inferred_anomaly_types": [],
        "used_tools_summary": ["extract_features_basic", "detect_zscore", "review_seasonal_reference"],
        "evidence_spans": [[10, 12]],
        "suppressed_evidence_spans": [],
        "anomalous_spans": [[10, 12]],
        "span_decisions": [],
    }
    trace = [{"stage": "agent_call", "tool_name": "detect_zscore"}]

    result = _validate_llm_span_alignment(
        verdict=verdict,
        trace=trace,
        observed_mask_window=np.ones((120,), dtype=np.int32),
    )

    assert result["passed"] is False
    assert any("span_decisions must provide exactly one record" in err for err in result["errors"])


def test_sanitize_tool_result_for_llm_keeps_only_detector_events() -> None:
    detector_output = {
        "detector": "detect_prophet",
        "score": 9.8,
        "top_point": {"t_index": 77, "score": 9.8},
        "top_indices": [77, 78, 79],
        "top_scores": [9.8, 8.7, 7.1],
        "events": [
            {
                "event_id": "prophet-0",
                "detector": "detect_prophet",
                "event_type": "forecast_residual_segment",
                "score": 7.2,
                "span": {"start": 70, "end": 75},
                "top_point": {"t_index": 72, "score": 7.2},
                "details": {"segment_length_points": 5},
            }
        ],
        "details": {"method": "prophet_forecast_residual"},
    }

    sanitized = _sanitize_tool_result_for_llm("detect_prophet", detector_output)

    assert sanitized == {
        "detector": "detect_prophet",
        "events": [
            {
                "detector": "detect_prophet",
                "event_type": "forecast_residual_segment",
                "span": {"start": 70, "end": 75},
            }
        ],
    }


def test_sanitize_review_tool_result_for_llm_keeps_baseline_window_but_drops_derived_diagnostics() -> None:
    review_output = {
        "review_type": "seasonal_reference_review",
        "reference_window_quality": {
            "reference_csv_path": "D:/ref.csv",
            "reference_window_idx": 7,
            "observed_points": 118,
            "missing_points": 2,
            "observed_ratio": 0.9833,
            "is_severe_gap": False,
            "usable_for_reference": True,
        },
        "reference_window_stats": {"mean": 1.2, "std": 0.4},
        "reference_values": [[float(i)] for i in range(120)],
        "reference_observed_mask": [1] * 120,
        "span_reference_comparisons": [{"span": [40, 52], "mean_gap": 3.1}],
        "review_summary": "comparison summary",
        "details": {"foo": "bar"},
    }

    sanitized = _sanitize_tool_result_for_llm("review_seasonal_reference", review_output)

    assert sanitized["review_type"] == "seasonal_reference_review"
    assert sanitized["reference_window_quality"] == {
        "usable_for_reference": True,
        "observed_ratio": 0.9833,
        "is_severe_gap": False,
    }
    assert sanitized["reference_values"] == [[float(i)] for i in range(120)]
    assert sanitized["reference_observed_mask"] == [1] * 120
    assert "reference_window_stats" not in sanitized
    assert "span_reference_comparisons" not in sanitized
    assert "review_summary" not in sanitized
    assert "details" not in sanitized


def test_serialize_tool_result_for_llm_preserves_full_review_baseline_window() -> None:
    llm_visible_review = {
        "review_type": "seasonal_reference_review",
        "reference_window_quality": {
            "usable_for_reference": True,
            "observed_ratio": 1.0,
            "is_severe_gap": False,
        },
        "reference_values": [[float(i)] for i in range(120)],
        "reference_observed_mask": [1] * 120,
    }

    serialized = _serialize_tool_result_for_llm("review_seasonal_reference", llm_visible_review)

    assert "... [Payload Too Long, Truncated by System]" not in serialized
    assert '"reference_values"' in serialized
    assert '"reference_observed_mask"' in serialized


def test_build_final_turn_observed_run_hints_from_review_trace() -> None:
    trace = [
        {
            "stage": "agent_call",
            "tool_name": "review_seasonal_reference",
            "tool_arguments": {
                "final_spans": [[10, 15]],
                "raw_verdict_spans": [[10, 15], [20, 23]],
                "suppressed_evidence_spans": [[30, 31]],
                "span_decisions": [
                    {
                        "reported_span": [10, 15],
                        "basis_type": "direct_evidence",
                        "supporting_tools": ["detect_prophet"],
                        "reason": "detector-backed",
                    }
                ],
            },
        }
    ]
    observed_mask = np.ones((120,), dtype=np.int32)
    observed_mask[22:24] = 0
    observed_mask[30:32] = 0

    hints = _build_final_turn_observed_run_hints(trace, observed_mask)

    assert hints["min_observed_run_points"] == 3
    items = {tuple(item["span"]): item for item in hints["observed_run_viability"]}
    assert items[(10, 15)]["sources"] == ["final_spans", "raw_verdict_spans", "decision_spans"]
    assert items[(10, 15)]["would_survive_observed_run_rule"] is True
    assert items[(20, 23)]["observed_points_in_span"] == 2
    assert items[(20, 23)]["unknown_points_in_span"] == 2
    assert items[(20, 23)]["longest_observed_run_in_span"] == 2
    assert items[(20, 23)]["would_survive_observed_run_rule"] is False
    assert items[(30, 31)]["sources"] == ["suppressed_evidence_spans"]


def test_build_final_turn_observed_run_hints_without_review_trace_returns_empty_pool() -> None:
    hints = _build_final_turn_observed_run_hints([], np.ones((120,), dtype=np.int32))

    assert hints == {
        "min_observed_run_points": 3,
        "observed_run_viability": [],
    }
