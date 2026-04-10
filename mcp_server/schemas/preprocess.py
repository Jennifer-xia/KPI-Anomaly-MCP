from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict

Matrix = List[List[Optional[float]]]


class PreprocessResult(TypedDict):
    """
    Unified preprocessing output:
    - timestamps_ms: timestamps aligned to the fixed target interval
    - X_resampled: resampled/interpolated source series
    - X: detector-facing processed series
    - residual: source minus processed series, useful for spike/change inspection
    - meta: pipeline metadata such as parameters, NaN ratio, dimensions, and point counts
    """

    timestamps_ms: List[int]
    X_resampled: Matrix
    X: Matrix
    residual: Matrix
    meta: Dict[str, Any]
