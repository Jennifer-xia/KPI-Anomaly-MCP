from __future__ import annotations

from typing import Dict, List, TypedDict


class ToolSemantic(TypedDict):
    family: str
    best_for: str
    avoid_when: str
    primary_role: str
    default_candidate_type: str
    allowed_final_basis: List[str]
    partial_span_policy: str
    review_group: str
    second_round_allowed: bool
    routing_priority: int
    legacy_fallback: bool


TOOL_SEMANTICS: Dict[str, ToolSemantic] = {
    "detect_zscore": {
        "family": "local_spike",
        "best_for": "Single-point spikes and ultra-short burst anomalies.",
        "avoid_when": "Long regime changes or diffuse sustained anomalies.",
        "primary_role": "local_compact_evidence",
        "default_candidate_type": "top_point_fragment_candidate",
        "allowed_final_basis": ["direct_evidence", "top_point_reconstruction"],
        "partial_span_policy": "compact_top_point_fragment",
        "review_group": "local_compact",
        "second_round_allowed": True,
        "routing_priority": 10,
        "legacy_fallback": False,
    },
    "detect_matrix_profile": {
        "family": "local_compact_subsequence",
        "best_for": "One clear compact discord-like subsequence or local shape break.",
        "avoid_when": "Entire-window regime coverage or diffuse high-volatility clutter.",
        "primary_role": "local_compact_evidence",
        "default_candidate_type": "top_point_fragment_candidate",
        "allowed_final_basis": ["direct_evidence", "top_point_reconstruction"],
        "partial_span_policy": "prefer_exact_compact_event",
        "review_group": "local_compact",
        "second_round_allowed": True,
        "routing_priority": 20,
        "legacy_fallback": False,
    },
    "detect_mean_shift": {
        "family": "sustained_shift_support",
        "best_for": "Compact level shifts, plateaus, and post-change anchors.",
        "avoid_when": "Pure single-point spikes without sustained support.",
        "primary_role": "sustained_anchor_evidence",
        "default_candidate_type": "regime_fragment_candidate",
        "allowed_final_basis": ["direct_evidence", "regime_fragment_restoration"],
        "partial_span_policy": "prefer_compact_anchor_or_restoration",
        "review_group": "sustained_anchor",
        "second_round_allowed": True,
        "routing_priority": 30,
        "legacy_fallback": False,
    },
    "detect_ruptures": {
        "family": "compact_regime_anchor",
        "best_for": "Compact segment anchors for sustained breaks and regime changes.",
        "avoid_when": "Near-full-window direct evidence or arbitrary partial direct spans.",
        "primary_role": "sustained_anchor_evidence",
        "default_candidate_type": "regime_fragment_candidate",
        "allowed_final_basis": ["direct_evidence", "regime_fragment_restoration"],
        "partial_span_policy": "exact_event_or_restoration",
        "review_group": "sustained_anchor",
        "second_round_allowed": True,
        "routing_priority": 40,
        "legacy_fallback": False,
    },
    "detect_prophet": {
        "family": "forecast_residual_support",
        "best_for": "Forecast-residual mismatch and piecewise trend breakage.",
        "avoid_when": "Simple isolated spikes better handled by compact detectors.",
        "primary_role": "sustained_anchor_evidence",
        "default_candidate_type": "regime_fragment_candidate",
        "allowed_final_basis": ["direct_evidence", "regime_fragment_restoration"],
        "partial_span_policy": "prefer_compact_anchor_or_restoration",
        "review_group": "sustained_anchor",
        "second_round_allowed": True,
        "routing_priority": 50,
        "legacy_fallback": False,
    },
    "detect_sr": {
        "family": "legacy_fallback",
        "best_for": "Legacy structural-abnormality fallback when primary detectors do not fit.",
        "avoid_when": "Primary routing when clearer local or sustained detectors already fit.",
        "primary_role": "fallback_only",
        "default_candidate_type": "direct_detector_event",
        "allowed_final_basis": ["direct_evidence"],
        "partial_span_policy": "prefer_exact_event",
        "review_group": "legacy_fallback",
        "second_round_allowed": True,
        "routing_priority": 90,
        "legacy_fallback": True,
    },
    "detect_ar": {
        "family": "legacy_fallback",
        "best_for": "Legacy temporal-dynamics fallback when strong autocorrelation breakage is suspected.",
        "avoid_when": "Primary routing when sustained-anchor detectors already fit.",
        "primary_role": "fallback_only",
        "default_candidate_type": "regime_fragment_candidate",
        "allowed_final_basis": ["direct_evidence", "regime_fragment_restoration"],
        "partial_span_policy": "prefer_compact_anchor_or_restoration",
        "review_group": "legacy_fallback",
        "second_round_allowed": True,
        "routing_priority": 100,
        "legacy_fallback": True,
    },
}


def get_tool_semantic(tool_name: str) -> ToolSemantic | None:
    return TOOL_SEMANTICS.get(str(tool_name or "").strip())


def tool_is_detector(tool_name: str) -> bool:
    return get_tool_semantic(tool_name) is not None


def tool_is_legacy_fallback(tool_name: str) -> bool:
    semantic = get_tool_semantic(tool_name)
    return bool(semantic and semantic.get("legacy_fallback"))


def tool_is_primary_routing_detector(tool_name: str) -> bool:
    semantic = get_tool_semantic(tool_name)
    return bool(semantic and not semantic.get("legacy_fallback"))


def tool_is_local_compact_detector(tool_name: str) -> bool:
    semantic = get_tool_semantic(tool_name)
    return bool(semantic and semantic.get("review_group") == "local_compact")


def tool_is_sustained_anchor_detector(tool_name: str) -> bool:
    semantic = get_tool_semantic(tool_name)
    return bool(semantic and semantic.get("review_group") == "sustained_anchor")


def tool_prefers_top_point_fragment(tool_name: str) -> bool:
    semantic = get_tool_semantic(tool_name)
    return bool(semantic and semantic.get("default_candidate_type") == "top_point_fragment_candidate")


def tool_prefers_regime_fragment(tool_name: str) -> bool:
    semantic = get_tool_semantic(tool_name)
    return bool(semantic and semantic.get("default_candidate_type") == "regime_fragment_candidate")


PRIMARY_ROUTING_DETECTORS: List[str] = sorted(
    [name for name in TOOL_SEMANTICS if tool_is_primary_routing_detector(name)],
    key=lambda name: int(TOOL_SEMANTICS[name]["routing_priority"]),
)

LEGACY_FALLBACK_DETECTORS: List[str] = sorted(
    [name for name in TOOL_SEMANTICS if tool_is_legacy_fallback(name)],
    key=lambda name: int(TOOL_SEMANTICS[name]["routing_priority"]),
)


__all__ = [
    "TOOL_SEMANTICS",
    "ToolSemantic",
    "get_tool_semantic",
    "tool_is_detector",
    "tool_is_legacy_fallback",
    "tool_is_primary_routing_detector",
    "tool_is_local_compact_detector",
    "tool_is_sustained_anchor_detector",
    "tool_prefers_top_point_fragment",
    "tool_prefers_regime_fragment",
    "PRIMARY_ROUTING_DETECTORS",
    "LEGACY_FALLBACK_DETECTORS",
]
