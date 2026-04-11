from __future__ import annotations

from typing import Any, Dict, List
from typing_extensions import Literal, TypedDict

AnomalyType = Literal[
    "normal",
    "seasonal_anomaly",
    "outlier_anomaly",
    "pattern_anomaly",
    "level_shift_anomaly",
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

    Supported formal anomaly types:
    - outlier_anomaly: isolated spike or ultra-short burst
    - seasonal_anomaly: contextual deviation from the expected recurring daily pattern
    - pattern_anomaly: composite local shape or subsequence abnormality
    - level_shift_anomaly: abrupt step / plateau / level-shift style anomaly
    - drift_anomaly: sustained drift, recovery, or gradual offset change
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
