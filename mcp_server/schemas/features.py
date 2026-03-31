from __future__ import annotations

from typing import List, Dict, Any
from typing_extensions import TypedDict


class FeatureExtractionMeta(TypedDict, total=False):
    points: int
    dims: int
    per_dim_feature_count: int
    summary: Dict[str, Any]


class FeatureExtractionResult(TypedDict):
    feature_names: List[str]
    features: List[float]
    meta: FeatureExtractionMeta