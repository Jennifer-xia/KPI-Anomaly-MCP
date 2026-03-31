from __future__ import annotations

from typing import Any, Dict, List
from typing_extensions import TypedDict

Vector = List[float]
Matrix = List[List[float]]


class BaselineMeta(TypedDict, total=False):
    points: int
    dims: int
    method: str  
    forbid_nan: bool
    robust: bool
    eps: float
    regularization: float
    used_pinv: bool
    cond_number: float
    p: int
    ridge: float


class MahalanobisBaseline(TypedDict):
    baseline_mu: Vector
    baseline_inv_cov: Matrix
    meta: BaselineMeta


class ZScoreBaseline(TypedDict):
    baseline_mu: Vector
    baseline_sigma: Vector
    meta: BaselineMeta


class VarBaseline(TypedDict):
    p: int
    dims: int
    coef: Matrix
    residual_sigma: Vector
    meta: BaselineMeta