from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import Literal, TypedDict


class ReferenceWindowQuality(TypedDict):
    reference_csv_path: str
    reference_window_idx: int
    observed_points: int
    missing_points: int
    observed_ratio: float
    is_severe_gap: bool
    usable_for_reference: bool


class ReferenceWindowStats(TypedDict):
    mean: float
    median: float
    std: float
    iqr: float
    min: float
    max: float


class SpanReferenceComparison(TypedDict, total=False):
    span: List[int]
    span_source: Literal["final_spans", "raw_verdict_spans", "suppressed_evidence_spans"]
    overlap_observed_points: int
    current_mean: Optional[float]
    reference_mean: Optional[float]
    mean_gap: Optional[float]
    current_peak_abs: Optional[float]
    reference_peak_abs: Optional[float]
    peak_gap: Optional[float]
    current_shape_similarity: Optional[float]
    notes: str


class SeasonalReferenceReviewResult(TypedDict, total=False):
    review_type: Literal["seasonal_reference_review"]
    reference_window_quality: ReferenceWindowQuality
    reference_window_stats: ReferenceWindowStats
    reference_values: List[List[Optional[float]]]
    reference_observed_mask: List[int]
    span_reference_comparisons: List[SpanReferenceComparison]
    review_summary: str
    details: Dict[str, Any]


__all__ = [
    "ReferenceWindowQuality",
    "ReferenceWindowStats",
    "SpanReferenceComparison",
    "SeasonalReferenceReviewResult",
]
