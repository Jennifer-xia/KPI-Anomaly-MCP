from __future__ import annotations

from typing import Any, Dict, List
from typing_extensions import Literal, TypedDict

AnomalyType = Literal[
    "normal",
    "seasonal_anomaly",
    "trend_anomaly",
    "shapelet_anomaly",
    "missing_anomaly",
    "minor_anomaly",
    "outlier_anomaly",
    "square_anomaly",
    "drift_anomaly",
]


class ClassificationConfig(TypedDict, total=False):
    """
    Optional arguments for `classify_anomaly_event`.
    Only parameters still needed by the current protocol are retained.
    """

    max_candidates: int
    min_keep_score: float


class AnomalyClassificationResult(TypedDict, total=False):
    """
    Classification tools only return auxiliary anomaly-type suggestions.
    The result is advisory evidence rather than a final anomaly decision.
    """

    primary_anomaly_type: AnomalyType
    candidate_anomaly_types: List[AnomalyType]
    confidence: float
    details: Dict[str, Any]

    # Explicitly mark the classification result as auxiliary evidence.
    is_auxiliary: bool
    should_not_be_used_as_only_evidence: bool


__all__ = [
    "AnomalyType",
    "ClassificationConfig",
    "AnomalyClassificationResult",
]
