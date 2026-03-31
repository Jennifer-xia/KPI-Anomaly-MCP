from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# ============================================================
# 固定异常类型协议（正式版）
# ============================================================
NORMAL = "normal"

ALLOWED_ANOMALY_TYPES = {
    "normal",
    "seasonal_anomaly",
    "trend_anomaly",
    "shapelet_anomaly",
    "missing_anomaly",
    "minor_anomaly",
    "outlier_anomaly",
    "square_anomaly",
    "drift_anomaly",
}


# ============================================================
# Helpers
# ============================================================
def _safe_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except Exception:
        return default


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def _lower_str(v: Any) -> str:
    if v is None:
        return ""
    return str(v).strip().lower()


def _clip01(x: float) -> float:
    if x < 0:
        return 0.0
    if x > 1:
        return 1.0
    return float(x)


def _dedup_keep_order(items: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _empty_scores() -> Dict[str, float]:
    return {
        "seasonal_anomaly": 0.0,
        "trend_anomaly": 0.0,
        "shapelet_anomaly": 0.0,
        "missing_anomaly": 0.0,
        "minor_anomaly": 0.0,
        "outlier_anomaly": 0.0,
        "square_anomaly": 0.0,
        "drift_anomaly": 0.0,
    }


def _top_types(
    scores: Dict[str, float],
    *,
    max_candidates: int = 2,
    min_keep_score: float = 0.20,
) -> Tuple[str, List[str], float]:
    """
    从 score 字典中选出：
    - 1 个主类型
    - 最多 2 个候选类型
    - 1 个 confidence（归一化到 [0, 1]）
    """
    valid = [(k, float(v)) for k, v in scores.items() if k in ALLOWED_ANOMALY_TYPES and k != NORMAL]
    valid.sort(key=lambda kv: kv[1], reverse=True)

    if not valid or valid[0][1] < min_keep_score:
        return NORMAL, [], 0.50

    primary = valid[0][0]
    primary_score = _clip01(valid[0][1])

    candidates: List[str] = []
    for k, v in valid[1:]:
        if v >= min_keep_score and k != primary:
            candidates.append(k)
        if len(candidates) >= max_candidates:
            break

    return primary, candidates, primary_score


def _make_normal_result(reason: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    # 【核心修正】：移除了 has_anomaly
    return {
        "primary_anomaly_type": NORMAL,
        "candidate_anomaly_types": [],
        "confidence": 0.85,
        "details": {
            "reason": reason,
            **dict(details or {}),
        },
        "is_auxiliary": True,
        "should_not_be_used_as_only_evidence": True,
    }


def _make_result(
    *,
    primary: str,
    candidates: List[str],
    confidence: float,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if primary not in ALLOWED_ANOMALY_TYPES:
        primary = NORMAL

    if primary == NORMAL:
        return _make_normal_result(
            "primary type resolved to normal",
            details=details,
        )

    cands: List[str] = []
    for x in candidates:
        if x in ALLOWED_ANOMALY_TYPES and x != NORMAL and x != primary:
            cands.append(x)
        if len(cands) >= 2:
            break

    # 【核心修正】：移除了 has_anomaly
    return {
        "primary_anomaly_type": primary,
        "candidate_anomaly_types": _dedup_keep_order(cands),
        "confidence": _clip01(confidence),
        "details": dict(details or {}),
        "is_auxiliary": True,
        "should_not_be_used_as_only_evidence": True,
    }


# ============================================================
# Heuristic scoring: event-level
# ============================================================
def _score_from_event(event: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, Any]]:
    event_type = _lower_str(event.get("event_type"))
    detector = _lower_str(event.get("detector"))

    score_value = _safe_float(event.get("score"), 0.0)

    span = event.get("span", {})
    if not isinstance(span, dict):
        span = {}

    start_point = _safe_int(span.get("start"), 0)
    end_point = _safe_int(span.get("end"), start_point + 1)
    duration_points = max(1, end_point - start_point)

    ts_start = _safe_int(event.get("ts_start"), 0)
    ts_end = _safe_int(event.get("ts_end"), ts_start)
    duration_ms = max(0, ts_end - ts_start)

    peak_z = _safe_float(event.get("peak_z"), 0.0)
    peak_mahal = _safe_float(event.get("peak_mahal"), 0.0)
    peak_exceed_ratio = _safe_float(event.get("peak_exceed_ratio"), 0.0)

    missing_ratio = _safe_float(event.get("missing_ratio"), 0.0)
    slope_abs = _safe_float(event.get("slope_abs"), 0.0)
    trend_strength = _safe_float(event.get("trend_strength"), 0.0)
    seasonal_score = _safe_float(event.get("seasonal_score"), 0.0)
    shapelet_score = _safe_float(event.get("shapelet_score"), 0.0)
    square_score = _safe_float(event.get("square_score"), 0.0)

    scores = _empty_scores()

    if event_type in {"missing", "gap", "nan", "null", "dropout"}:
        scores["missing_anomaly"] += 0.95
    if event_type in {"seasonal"}:
        scores["seasonal_anomaly"] += 0.90
    if event_type in {"trend"}:
        scores["trend_anomaly"] += 0.85
    if event_type in {"shapelet", "pattern"}:
        scores["shapelet_anomaly"] += 0.90
    if event_type in {"collective"}:
        scores["shapelet_anomaly"] += 0.35
        scores["trend_anomaly"] += 0.25
        scores["square_anomaly"] += 0.20
    if event_type in {"minor"}:
        scores["minor_anomaly"] += 0.75
    if event_type in {"spike", "outlier", "point"}:
        scores["outlier_anomaly"] += 0.85
    if event_type in {"square", "step", "plateau"}:
        scores["square_anomaly"] += 0.90
    if event_type in {"drift"}:
        scores["drift_anomaly"] += 0.90
        scores["trend_anomaly"] += 0.35

    if detector == "zscore":
        scores["outlier_anomaly"] += 0.35
        if score_value < 0.35:
            scores["minor_anomaly"] += 0.15
    elif detector == "mean_shift":
        scores["drift_anomaly"] += 0.45
        scores["trend_anomaly"] += 0.30
    elif detector == "var":
        scores["shapelet_anomaly"] += 0.35
        scores["trend_anomaly"] += 0.25
    elif detector == "mahalanobis":
        scores["shapelet_anomaly"] += 0.25
        scores["minor_anomaly"] += 0.15
    elif detector == "iforest":
        scores["outlier_anomaly"] += 0.30
        scores["shapelet_anomaly"] += 0.10

    if peak_z >= 6.0 or peak_mahal >= 12.0 or peak_exceed_ratio >= 0.40:
        scores["outlier_anomaly"] += 0.25
    if missing_ratio >= 0.20:
        scores["missing_anomaly"] += 0.35
    if duration_ms >= 60_000:
        scores["drift_anomaly"] += 0.15
        scores["trend_anomaly"] += 0.10
    if duration_ms >= 180_000:
        scores["drift_anomaly"] += 0.15
        scores["trend_anomaly"] += 0.10
    if duration_points <= 2:
        scores["outlier_anomaly"] += 0.15
    if duration_points >= 6:
        scores["drift_anomaly"] += 0.15
        scores["trend_anomaly"] += 0.10
    if slope_abs >= 1.0 or trend_strength >= 0.50:
        scores["trend_anomaly"] += 0.20
        scores["drift_anomaly"] += 0.10
    if score_value > 0 and score_value < 0.35 and duration_points <= 2 and missing_ratio < 0.20:
        scores["minor_anomaly"] += 0.30

    if seasonal_score > 0:
        scores["seasonal_anomaly"] += min(0.40, seasonal_score)
    if shapelet_score > 0:
        scores["shapelet_anomaly"] += min(0.40, shapelet_score)
    if square_score > 0:
        scores["square_anomaly"] += min(0.40, square_score)

    details = {
        "input_mode": "event",
        "event_type": event_type,
        "detector": detector,
        "score": score_value,
        "duration_points": duration_points,
        "duration_ms": duration_ms,
        "peak_z": peak_z,
        "peak_mahal": peak_mahal,
        "peak_exceed_ratio": peak_exceed_ratio,
        "missing_ratio": missing_ratio,
        "slope_abs": slope_abs,
        "trend_strength": trend_strength,
        "seasonal_score": seasonal_score,
        "shapelet_score": shapelet_score,
        "square_score": square_score,
        "scores": dict(scores),
    }
    return scores, details


# ============================================================
# Heuristic scoring: window-level
# ============================================================
def _score_from_window(
    *,
    is_spike: bool,
    is_collective: bool,
    window_ts_start: int,
    window_ts_end: int,
    peak_z: Optional[float] = None,
    peak_mahal: Optional[float] = None,
    missing_ratio: Optional[float] = None,
    slope_abs: Optional[float] = None,
    seasonal_score: Optional[float] = None,
    shapelet_score: Optional[float] = None,
    square_score: Optional[float] = None,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    duration_ms = max(0, _safe_int(window_ts_end) - _safe_int(window_ts_start))
    peak_z_f = _safe_float(peak_z, 0.0)
    peak_mahal_f = _safe_float(peak_mahal, 0.0)
    missing_ratio_f = _safe_float(missing_ratio, 0.0)
    slope_abs_f = _safe_float(slope_abs, 0.0)
    seasonal_score_f = _safe_float(seasonal_score, 0.0)
    shapelet_score_f = _safe_float(shapelet_score, 0.0)
    square_score_f = _safe_float(square_score, 0.0)

    scores = _empty_scores()

    if missing_ratio_f >= 0.20:
        scores["missing_anomaly"] += 0.90
    if is_spike and not is_collective:
        scores["outlier_anomaly"] += 0.75
        if peak_z_f >= 6.0 or peak_mahal_f >= 12.0:
            scores["outlier_anomaly"] += 0.15
    if is_collective and not is_spike:
        scores["drift_anomaly"] += 0.45
        scores["trend_anomaly"] += 0.35
        scores["shapelet_anomaly"] += 0.15
    if is_collective and is_spike:
        scores["shapelet_anomaly"] += 0.35
        scores["drift_anomaly"] += 0.25
        scores["outlier_anomaly"] += 0.20
    if slope_abs_f >= 1.0:
        scores["trend_anomaly"] += 0.25
        scores["drift_anomaly"] += 0.15
    if duration_ms >= 60_000:
        scores["drift_anomaly"] += 0.10
        scores["trend_anomaly"] += 0.10
    if duration_ms >= 180_000:
        scores["drift_anomaly"] += 0.10
        scores["trend_anomaly"] += 0.10
    if seasonal_score_f > 0:
        scores["seasonal_anomaly"] += min(0.40, seasonal_score_f)
    if shapelet_score_f > 0:
        scores["shapelet_anomaly"] += min(0.40, shapelet_score_f)
    if square_score_f > 0:
        scores["square_anomaly"] += min(0.40, square_score_f)
    if (
        not is_spike
        and not is_collective
        and missing_ratio_f < 0.20
        and peak_z_f < 3.5
        and peak_mahal_f < 6.0
        and duration_ms > 0
    ):
        scores["minor_anomaly"] += 0.55

    details = {
        "input_mode": "window",
        "duration_ms": duration_ms,
        "is_spike": bool(is_spike),
        "is_collective": bool(is_collective),
        "peak_z": peak_z_f,
        "peak_mahal": peak_mahal_f,
        "missing_ratio": missing_ratio_f,
        "slope_abs": slope_abs_f,
        "seasonal_score": seasonal_score_f,
        "shapelet_score": shapelet_score_f,
        "square_score": square_score_f,
        "scores": dict(scores),
    }
    return scores, details


# ============================================================
# Public API
# ============================================================
def classify_from_event(
    event: Dict[str, Any],
    *,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not isinstance(event, dict) or not event:
        return _make_normal_result("empty event", details={"event": event})

    cfg = dict(config or {})
    max_candidates = max(0, _safe_int(cfg.get("max_candidates"), 2))
    min_keep_score = _safe_float(cfg.get("min_keep_score"), 0.20)

    scores, details = _score_from_event(event)
    primary, candidates, conf = _top_types(
        scores,
        max_candidates=max_candidates,
        min_keep_score=min_keep_score,
    )

    if primary == NORMAL:
        return _make_normal_result(
            "event-level evidence not strong enough",
            details=details,
        )

    return _make_result(
        primary=primary,
        candidates=candidates,
        confidence=conf,
        details=details,
    )


def classify_from_window(
    *,
    is_spike: bool,
    is_collective: bool,
    window_ts_start: int,
    window_ts_end: int,
    peak_z: Optional[float] = None,
    peak_mahal: Optional[float] = None,
    missing_ratio: Optional[float] = None,
    slope_abs: Optional[float] = None,
    seasonal_score: Optional[float] = None,
    shapelet_score: Optional[float] = None,
    square_score: Optional[float] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    cfg = dict(config or {})
    max_candidates = max(0, _safe_int(cfg.get("max_candidates"), 2))
    min_keep_score = _safe_float(cfg.get("min_keep_score"), 0.20)

    scores, details = _score_from_window(
        is_spike=is_spike,
        is_collective=is_collective,
        window_ts_start=window_ts_start,
        window_ts_end=window_ts_end,
        peak_z=peak_z,
        peak_mahal=peak_mahal,
        missing_ratio=missing_ratio,
        slope_abs=slope_abs,
        seasonal_score=seasonal_score,
        shapelet_score=shapelet_score,
        square_score=square_score,
    )

    primary, candidates, conf = _top_types(
        scores,
        max_candidates=max_candidates,
        min_keep_score=min_keep_score,
    )

    if primary == NORMAL:
        return _make_normal_result(
            "window-level evidence not strong enough",
            details=details,
        )

    return _make_result(
        primary=primary,
        candidates=candidates,
        confidence=conf,
        details=details,
    )


def classify_anomaly_event(
    event: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
     MCP 工具主入口（正式版）
    【核心修正】：不再返回 has_anomaly
    返回：
    {
      "primary_anomaly_type": str,
      "candidate_anomaly_types": list[str],
      "confidence": float,
      "details": {...},
      "is_auxiliary": true,
      "should_not_be_used_as_only_evidence": true
    }
    """
    cfg = dict(config or {})

    if isinstance(event, dict) and event:
        return classify_from_event(event, config=cfg)

    has_window_keys = any(
        k in kwargs
        for k in [
            "is_spike",
            "is_collective",
            "window_ts_start",
            "window_ts_end",
            "peak_z",
            "peak_mahal",
            "missing_ratio",
            "slope_abs",
            "seasonal_score",
            "shapelet_score",
            "square_score",
        ]
    )

    if has_window_keys:
        return classify_from_window(
            is_spike=bool(kwargs.get("is_spike", False)),
            is_collective=bool(kwargs.get("is_collective", False)),
            window_ts_start=_safe_int(kwargs.get("window_ts_start"), 0),
            window_ts_end=_safe_int(kwargs.get("window_ts_end"), 0),
            peak_z=kwargs.get("peak_z"),
            peak_mahal=kwargs.get("peak_mahal"),
            missing_ratio=kwargs.get("missing_ratio"),
            slope_abs=kwargs.get("slope_abs"),
            seasonal_score=kwargs.get("seasonal_score"),
            shapelet_score=kwargs.get("shapelet_score"),
            square_score=kwargs.get("square_score"),
            config=cfg,
        )

    return _make_normal_result(
        "missing event/window payload",
        details={
            "received_event": bool(event),
            "received_kwargs": sorted(list(kwargs.keys())),
        },
    )


__all__ = [
    "NORMAL",
    "ALLOWED_ANOMALY_TYPES",
    "classify_anomaly_event",
    "classify_from_event",
    "classify_from_window",
]