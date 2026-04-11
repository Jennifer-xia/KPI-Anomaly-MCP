from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import Literal, TypedDict


EventType = Literal[
    "point_extreme",
    "pattern_break",
    "change_anchor",
    "sustained_segment",
    "forecast_residual_segment",
]


class EventSpan(TypedDict):
    """
    Event spans use a half-open interval: [start, end).
    - start: inclusive event start index
    - end: exclusive event end index
    """

    start: int
    end: int


class TopPoint(TypedDict, total=False):
    t_index: int
    dim_index: int
    timestamp_ms: Optional[int]
    score: float
    z: float
    z_point_max: float


class DetectionEvent(TypedDict, total=False):
    """
    Unified detector event structure consumed by the executor,
    classification helpers, and run-log analysis.

    `event_type` is detector evidence semantics rather than the final anomaly taxonomy.
    The final anomaly taxonomy is produced later by classification / verdict logic.
    """

    event_id: str
    detector: str
    event_type: EventType
    score: float
    span: EventSpan

    ts_start: Optional[int]
    ts_end: Optional[int]

    top_point: TopPoint
    details: Dict[str, Any]


class DetectionResultBase(TypedDict):
    """
    Every detector must at least return:
    - score
    - threshold
    - details

    The protocol intentionally excludes an `is_anomaly` boolean so that
    detectors remain evidence providers rather than final decision makers.
    """

    score: float
    threshold: float
    details: Dict[str, Any]


class DetectionResult(DetectionResultBase, total=False):
    """
    Formal detector output:
    - events: normalized event evidence
    - exceed_count / exceed_ratio: optional summary fields
    """

    detector: str
    events: List[DetectionEvent]

    exceed_count: int
    exceed_ratio: float

    top_indices: List[int]
    top_scores: List[float]
    top_point: TopPoint


__all__ = [
    "EventType",
    "EventSpan",
    "TopPoint",
    "DetectionEvent",
    "DetectionResultBase",
    "DetectionResult",
]
