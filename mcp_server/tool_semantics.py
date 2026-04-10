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
    max_candidates_per_window: int
    requires_structured_shift: bool
    avoid_generic_high_volatility: bool
    prefers_direct_final: bool
    requires_body_confirmation: bool
    acts_as_body_confirmer: bool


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
        "max_candidates_per_window": 2,
        "requires_structured_shift": False,
        "avoid_generic_high_volatility": False,
        "prefers_direct_final": True,
        "requires_body_confirmation": False,
        "acts_as_body_confirmer": False,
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
        "max_candidates_per_window": 1,
        "requires_structured_shift": False,
        "avoid_generic_high_volatility": True,
        "prefers_direct_final": True,
        "requires_body_confirmation": False,
        "acts_as_body_confirmer": False,
    },
    "detect_mean_shift": {
        "family": "sustained_shift_support",
        "best_for": "Diffuse sustained offsets and confirmation of a post-change body around a structured sustained anchor.",
        "avoid_when": "Pure single-point spikes or opening an unrelated second sustained segment beside a stronger anchor.",
        "primary_role": "sustained_body_confirmation",
        "default_candidate_type": "regime_fragment_candidate",
        "allowed_final_basis": ["regime_fragment_restoration"],
        "partial_span_policy": "prefer_compact_anchor_or_restoration",
        "review_group": "sustained_anchor",
        "second_round_allowed": True,
        "routing_priority": 30,
        "max_candidates_per_window": 2,
        "requires_structured_shift": False,
        "avoid_generic_high_volatility": False,
        "prefers_direct_final": False,
        "requires_body_confirmation": False,
        "acts_as_body_confirmer": True,
    },
    "detect_ruptures": {
        "family": "compact_regime_anchor",
        "best_for": "Compact segment anchors for sustained breaks and regime changes.",
        "avoid_when": "Generic high-volatility clutter, near-full-window direct evidence, or arbitrary partial direct spans.",
        "primary_role": "sustained_anchor",
        "default_candidate_type": "regime_fragment_candidate",
        "allowed_final_basis": ["direct_evidence", "regime_fragment_restoration"],
        "partial_span_policy": "exact_event_or_restoration",
        "review_group": "sustained_anchor",
        "second_round_allowed": True,
        "routing_priority": 40,
        "max_candidates_per_window": 1,
        "requires_structured_shift": True,
        "avoid_generic_high_volatility": True,
        "prefers_direct_final": False,
        "requires_body_confirmation": True,
        "acts_as_body_confirmer": False,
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
        "max_candidates_per_window": 1,
        "requires_structured_shift": False,
        "avoid_generic_high_volatility": False,
        "prefers_direct_final": False,
        "requires_body_confirmation": False,
        "acts_as_body_confirmer": False,
    },
}


def get_tool_semantic(tool_name: str) -> ToolSemantic | None:
    return TOOL_SEMANTICS.get(str(tool_name or "").strip())


def tool_is_detector(tool_name: str) -> bool:
    return get_tool_semantic(tool_name) is not None


def tool_is_primary_routing_detector(tool_name: str) -> bool:
    semantic = get_tool_semantic(tool_name)
    return bool(semantic)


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


def tool_prefers_direct_final(tool_name: str) -> bool:
    semantic = get_tool_semantic(tool_name)
    return bool(semantic and semantic.get("prefers_direct_final"))


def tool_requires_body_confirmation(tool_name: str) -> bool:
    semantic = get_tool_semantic(tool_name)
    return bool(semantic and semantic.get("requires_body_confirmation"))


def tool_is_sustained_body_confirmer(tool_name: str) -> bool:
    semantic = get_tool_semantic(tool_name)
    return bool(semantic and semantic.get("acts_as_body_confirmer"))


PRIMARY_ROUTING_DETECTORS: List[str] = sorted(
    list(TOOL_SEMANTICS.keys()),
    key=lambda name: int(TOOL_SEMANTICS[name]["routing_priority"]),
)


__all__ = [
    "TOOL_SEMANTICS",
    "ToolSemantic",
    "get_tool_semantic",
    "tool_is_detector",
    "tool_is_primary_routing_detector",
    "tool_is_local_compact_detector",
    "tool_is_sustained_anchor_detector",
    "tool_prefers_top_point_fragment",
    "tool_prefers_regime_fragment",
    "tool_prefers_direct_final",
    "tool_requires_body_confirmation",
    "tool_is_sustained_body_confirmer",
    "PRIMARY_ROUTING_DETECTORS",
]
