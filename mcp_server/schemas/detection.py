from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import Literal, TypedDict


EventType = Literal[
    "outlier",
    "spike",
    "drift",
    "trend",
    "seasonal",
    "shapelet",
    "pattern",
    "square",
    "missing",
    "minor",
]


class EventSpan(TypedDict):
    """
    统一采用半开区间 [start, end)：
    - start: 事件起点（包含）
    - end  : 事件终点（不包含）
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
    detector 输出的统一事件结构。
    这是 executor / classification / run_log 后续消费的核心证据。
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
    所有 detector 至少返回：
    - score
    - threshold
    - details
    【核心修正】：彻底删除了 is_anomaly 布尔值，工具退化为纯证据提供者。
    """
    score: float
    threshold: float
    details: Dict[str, Any]


class DetectionResult(DetectionResultBase, total=False):
    """
    正式版 detector 返回：
    - events: 统一事件证据
    - exceed_count / exceed_ratio 等是可选摘要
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