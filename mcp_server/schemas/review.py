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


class CandidateReview(TypedDict, total=False):
    candidate_span: List[int]
    candidate_source: str
    peak_deviation_vs_reference: Optional[float]
    window_level_shift_vs_reference: Optional[float]
    shape_similarity: Optional[float]
    review_vote: ReviewVote
    reason: str


class SeasonalReferenceReviewResult(TypedDict, total=False):
    review_type: Literal["seasonal_reference_review"]
    reference_window_quality: ReferenceWindowQuality
    reference_window_stats: ReferenceWindowStats
    candidate_reviews: List[CandidateReview]
    review_recommendation: ReviewRecommendation
    review_summary: str
    details: Dict[str, Any]


__all__ = [
    "ReviewRecommendation",
    "ReviewVote",
    "ReferenceWindowQuality",
    "ReferenceWindowStats",
    "CandidateReview",
    "SeasonalReferenceReviewResult",
]

