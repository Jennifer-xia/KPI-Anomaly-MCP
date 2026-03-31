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
    classify_anomaly_event 的可选参数。
    当前只保留新协议下真正需要的参数。
    """
    max_candidates: int
    min_keep_score: float


class AnomalyClassificationResult(TypedDict, total=False):
    """
    新正式协议：
    分类工具只返回“辅助异常类型建议”。
    【核心修正】：彻底删除 has_anomaly，防止大模型盲从。
    """
    primary_anomaly_type: AnomalyType
    candidate_anomaly_types: List[AnomalyType]
    confidence: float
    details: Dict[str, Any]

    # 明确告诉上层：这是辅助证据，不能作为唯一裁决
    is_auxiliary: bool
    should_not_be_used_as_only_evidence: bool


__all__ = [
    "AnomalyType",
    "ClassificationConfig",
    "AnomalyClassificationResult",
]