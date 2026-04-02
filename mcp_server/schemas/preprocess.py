from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict

Matrix = List[List[Optional[float]]]


class PreprocessResult(TypedDict, total=False):
    """
    Unified preprocessing output protocol for the KPI pipeline.
    - timestamps_ms: aligned timestamps after validation / interpolation
    - X: downstream signal after preprocessing
    - residual: optional residual signal after smoothing
    - is_imputed: points filled by the interpolation tool
    - remaining_missing_mask: points still missing after preprocessing
    - meta: process summary and gap strategies
    """

    timestamps_ms: List[int]
    X: Matrix
    residual: Matrix
    is_imputed: List[int]
    remaining_missing_mask: List[int]
    meta: Dict[str, Any]
