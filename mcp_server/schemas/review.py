from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import Literal, TypedDict


ReviewRecommendation = Literal[
    "keep_final_result",
    "override_to_empty",
    "restore_candidate_span",
    "adjust_final_span",
    "reference_unavailable",
]

ReviewVote = Literal[
    "support",
    "reject",
    "adjust_boundary",
    "uncertain",
]

ReviewCandidateType = Literal[
    "final_reported_span",
    "raw_verdict_span",
    "suppressed_formal_span",
    "top_point_fragment_candidate",
    "regime_fragment_candidate",
]

ReviewCandidateSourceLevel = Literal[
    "final_evaluated",
    "raw_verdict",
    "suppressed",
    "latent_anchor",
]

ReviewCandidateAction = Literal[
    "keep",
    "reject",
    "restore",
    "adjust_boundary",
]

RegimeSide = Literal[
    "pre_change",
    "post_change",
    "event_segment",
]


class ReferenceWindowQuality(TypedDict):
    reference_csv_path: str
    reference_window_idx: int
    observed_points: int
    missing_points: int
    observed_ratio: float
    is_severe_gap: bool
    usable_for_override: bool


class ReferenceWindowStats(TypedDict):
    mean: float
    median: float
    std: float
    iqr: float
    min: float
    max: float


class CandidateSupportStrength(TypedDict, total=False):
    primary_score: Optional[float]
    primary_z: Optional[float]
    primary_threshold: Optional[float]
    exceed_count: Optional[int]
    exceed_ratio: Optional[float]
    anchor_role: Optional[str]
    body_role: Optional[str]
    body_confirmed_by: Optional[List[str]]
    body_support_score: Optional[float]
    dominant_anchor_score: Optional[float]


class ReviewCandidateRecord(TypedDict, total=False):
    candidate_id: str
    candidate_type: ReviewCandidateType
    candidate_span: List[int]
    candidate_source_level: ReviewCandidateSourceLevel
    anchor_kind: Literal["event_span", "top_point"]
    anchor_source_tool: str
    anchor_span: Optional[List[int]]
    anchor_top_point: Optional[int]
    supporting_tools: List[str]
    basis_type: Optional[str]
    support_strength: CandidateSupportStrength
    observed_support_count: int
    eligible_review_actions: List[ReviewCandidateAction]
    origin_turn: Optional[int]
    origin_trace_stage: Optional[str]
    support_reason: str
    review_priority: int
    regime_side: Optional[RegimeSide]


class CandidatePoolSummary(TypedDict):
    candidate_count_total: int
    candidate_count_final: int
    candidate_count_raw: int
    candidate_count_suppressed: int
    candidate_count_latent_anchor: int
    has_restorable_candidate: bool
    has_adjustable_candidate: bool


class CandidateReview(TypedDict, total=False):
    candidate_id: str
    candidate_type: ReviewCandidateType
    candidate_span: List[int]
    candidate_source: str
    candidate_source_level: ReviewCandidateSourceLevel
    review_group: Optional[str]
    basis_type: Optional[str]
    anchor_source_tool: Optional[str]
    anchor_role: Optional[str]
    body_confirmed_by: Optional[List[str]]
    observed_support_count: Optional[int]
    candidate_span_width: Optional[int]
    supporting_tool_count: Optional[int]
    regime_side: Optional[RegimeSide]
    post_anchor_ratio: Optional[float]
    post_anchor_abnormal_ratio: Optional[float]
    post_anchor_shift_vs_reference: Optional[float]
    anchor_body_consistency: Optional[float]
    event_body_score: Optional[float]
    peak_deviation_vs_reference: Optional[float]
    window_level_shift_vs_reference: Optional[float]
    candidate_vs_outside_shift: Optional[float]
    shape_similarity: Optional[float]
    current_window_diff_scale: Optional[float]
    reference_window_diff_scale: Optional[float]
    volatility_ratio: Optional[float]
    local_prominence: Optional[float]
    high_volatility_guard_applied: bool
    reason_codes: List[str]
    review_vote: ReviewVote
    reason: str


class ReviewSpanAction(TypedDict, total=False):
    candidate_id: str
    candidate_type: ReviewCandidateType
    action: ReviewCandidateAction
    target_span: Optional[List[int]]
    reason: str


class SeasonalReferenceReviewResult(TypedDict, total=False):
    review_type: Literal["seasonal_reference_review"]
    reference_window_quality: ReferenceWindowQuality
    reference_window_stats: ReferenceWindowStats
    candidate_pool_summary: CandidatePoolSummary
    candidate_reviews: List[CandidateReview]
    span_actions: List[ReviewSpanAction]
    review_recommendation: ReviewRecommendation
    recommended_candidate_id: Optional[str]
    recommended_candidate_type: Optional[ReviewCandidateType]
    recommended_span: Optional[List[int]]
    review_summary: str
    details: Dict[str, Any]


__all__ = [
    "ReviewRecommendation",
    "ReviewVote",
    "ReferenceWindowQuality",
    "ReferenceWindowStats",
    "CandidateSupportStrength",
    "ReviewCandidateRecord",
    "CandidatePoolSummary",
    "CandidateReview",
    "ReviewSpanAction",
    "ReviewCandidateType",
    "ReviewCandidateSourceLevel",
    "ReviewCandidateAction",
    "RegimeSide",
    "SeasonalReferenceReviewResult",
]
