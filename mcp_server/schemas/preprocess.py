from __future__ import annotations

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict

Matrix = List[List[Optional[float]]]


class PreprocessResult(TypedDict):
    """
    统一预处理输出：
    - timestamps_ms: 统一到固定间隔后的时间戳（ms）
    - X_resampled: 插值/重采样后的原序列（可能仍含噪）
    - X: 平滑后的序列（默认作为后续检测输入）
    - residual: 原序列 - 平滑序列（用于 spike / 变化检测很有用）
    - meta: 过程元数据（pipeline 参数、nan_ratio、dims、points 等）
    """
    timestamps_ms: List[int]
    X_resampled: Matrix
    X: Matrix
    residual: Matrix
    meta: Dict[str, Any]
