from __future__ import annotations

from client_online_agent_mcp import (
    _build_detection_allowed_tool_names,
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
