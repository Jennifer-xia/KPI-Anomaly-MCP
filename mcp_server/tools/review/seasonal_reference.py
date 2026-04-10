from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from mcp_server.config.reference_days import (
    DEFAULT_REFERENCE_OBSERVED_RATIO_THRESHOLD,
    get_reference_csv_for_kpi,
)
from mcp_server.config.runtime_defaults import DEFAULT_WINDOW_POINTS
from mcp_server.schemas.review import (
    CandidatePoolSummary,
    CandidateReview,
    ReviewCandidateRecord,
)
from mcp_server.tool_semantics import (
    get_tool_semantic,
    tool_prefers_regime_fragment,
    tool_requires_body_confirmation,
    tool_is_sustained_anchor_detector,
)
from mcp_server.tools.preprocess.interpolate import pre_resample as _LOCAL_PRE_RESAMPLE


DEFAULT_KPI_INTERVAL_SEC = 60
DEFAULT_KPI_DAY_POINTS = 1440
DEFAULT_KPI_TIMEZONE = ZoneInfo("Asia/Shanghai")
DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC = float(os.getenv("KPI_PRE_RESAMPLE_MAX_GAP_SEC", "300"))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _longest_true_run(mask_1d: np.ndarray) -> int:
    best = 0
    current = 0
    for flag in np.asarray(mask_1d, dtype=bool).reshape(-1).tolist():
        if flag:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return int(best)


def _normalize_closed_spans(spans: Any, *, window_points: int) -> List[List[int]]:
    out: List[List[int]] = []
    if not isinstance(spans, list):
        return out
    for item in spans:
        if not isinstance(item, list) or len(item) < 2:
            continue
        left = _safe_int(item[0], -1)
        right = _safe_int(item[1], -1)
        if left < 0 or right < 0:
            continue
        if left > right:
            left, right = right, left
        left = max(0, min(window_points - 1, left))
        right = max(0, min(window_points - 1, right))
        if left <= right:
            span = [int(left), int(right)]
            if span not in out:
                out.append(span)
    return out


def _normalize_candidate_record(
    candidate: Any,
    *,
    window_points: int,
) -> Optional[ReviewCandidateRecord]:
    if not isinstance(candidate, dict):
        return None
    span = _normalize_closed_spans([candidate.get("candidate_span")], window_points=window_points)
    if len(span) != 1:
        return None
    candidate_id = str(candidate.get("candidate_id", "")).strip()
    candidate_type = str(candidate.get("candidate_type", "")).strip()
    candidate_source_level = str(candidate.get("candidate_source_level", "")).strip()
    anchor_kind = str(candidate.get("anchor_kind", "")).strip()
    anchor_source_tool = str(candidate.get("anchor_source_tool", "")).strip()
    anchor_span = _normalize_closed_spans([candidate.get("anchor_span")], window_points=window_points)
    anchor_top_point = candidate.get("anchor_top_point")
    try:
        anchor_top_point = int(anchor_top_point) if anchor_top_point is not None else None
    except Exception:
        anchor_top_point = None

    supporting_tools_raw = candidate.get("supporting_tools", [])
    supporting_tools = [
        str(tool_name).strip()
        for tool_name in supporting_tools_raw
        if isinstance(tool_name, str) and str(tool_name).strip()
    ]

    eligible_actions_raw = candidate.get("eligible_review_actions", [])
    eligible_actions = [
        str(action).strip()
        for action in eligible_actions_raw
        if isinstance(action, str) and str(action).strip()
    ]

    support_strength = candidate.get("support_strength", {})
    if not isinstance(support_strength, dict):
        support_strength = {}

    origin_turn = candidate.get("origin_turn")
    try:
        origin_turn = int(origin_turn) if origin_turn is not None else None
    except Exception:
        origin_turn = None

    observed_support_count = _safe_int(candidate.get("observed_support_count"), 0)
    review_priority = _safe_int(candidate.get("review_priority"), 0)
    basis_type = candidate.get("basis_type")
    basis_type = str(basis_type).strip() if isinstance(basis_type, str) and basis_type.strip() else None
    regime_side = candidate.get("regime_side")
    regime_side = str(regime_side).strip() if isinstance(regime_side, str) and str(regime_side).strip() else None

    return {
        "candidate_id": candidate_id,
        "candidate_type": candidate_type,
        "candidate_span": span[0],
        "candidate_source_level": candidate_source_level,
        "anchor_kind": anchor_kind,
        "anchor_source_tool": anchor_source_tool,
        "anchor_span": anchor_span[0] if anchor_span else None,
        "anchor_top_point": anchor_top_point,
        "supporting_tools": supporting_tools,
        "basis_type": basis_type,
        "support_strength": support_strength,
        "observed_support_count": observed_support_count,
        "eligible_review_actions": eligible_actions,
        "origin_turn": origin_turn,
        "origin_trace_stage": str(candidate.get("origin_trace_stage", "")).strip() or None,
        "support_reason": str(candidate.get("support_reason", "")).strip(),
        "review_priority": review_priority,
        "regime_side": regime_side,
    }


def _load_reference_day_csv(reference_csv_path: Path) -> Dict[str, Any]:
    rows: List[Tuple[int, float]] = []
    with reference_csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        required = {"timestamp", "value", "KPI ID"}
        if not required.issubset(fieldnames):
            raise ValueError(
                f"reference csv missing required columns. required={sorted(required)}, actual={sorted(fieldnames)}"
            )
        for idx, row in enumerate(reader):
            try:
                ts_sec = int(row["timestamp"])
                value = float(row["value"])
            except Exception as exc:
                raise ValueError(f"failed to parse reference csv row {idx + 2}: {exc}") from exc
            rows.append((ts_sec, value))

    if not rows:
        raise ValueError(f"reference csv is empty: {reference_csv_path}")

    rows.sort(key=lambda item: item[0])
    timestamps_sec = [item[0] for item in rows]
    if len(set(timestamps_sec)) != len(timestamps_sec):
        raise ValueError(f"duplicate timestamps are not allowed in reference csv: {reference_csv_path}")

    return {
        "timestamps_sec": np.asarray(timestamps_sec, dtype=np.int64),
        "values": np.asarray([item[1] for item in rows], dtype=float).reshape(-1, 1),
        "date_str": reference_csv_path.stem,
        "csv_path": str(reference_csv_path),
    }


def _densify_reference_day(day_obj: Dict[str, Any]) -> Dict[str, Any]:
    timestamps_sec = np.asarray(day_obj["timestamps_sec"], dtype=np.int64).reshape(-1)
    values = np.asarray(day_obj["values"], dtype=float).reshape(-1, 1)
    date_str = str(day_obj["date_str"])

    day_start_sec = int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=DEFAULT_KPI_TIMEZONE).timestamp())
    dense_timestamps_sec = np.arange(
        day_start_sec,
        day_start_sec + DEFAULT_KPI_DAY_POINTS * DEFAULT_KPI_INTERVAL_SEC,
        DEFAULT_KPI_INTERVAL_SEC,
        dtype=np.int64,
    )

    dense_values = np.full((DEFAULT_KPI_DAY_POINTS, 1), np.nan, dtype=float)
    observed_mask = np.zeros((DEFAULT_KPI_DAY_POINTS,), dtype=np.int32)
    dense_lookup = {int(ts): idx for idx, ts in enumerate(dense_timestamps_sec.tolist())}

    for ts_sec, value in zip(timestamps_sec.tolist(), values[:, 0].tolist()):
        dense_idx = dense_lookup.get(int(ts_sec))
        if dense_idx is None:
            continue
        dense_values[dense_idx, 0] = float(value)
        observed_mask[dense_idx] = 1

    return {
        **day_obj,
        "timestamps_ms_dense": (dense_timestamps_sec * 1000).astype(np.int64),
        "values_dense": dense_values,
        "observed_mask_dense": observed_mask,
    }


def _slice_reference_window(
    *,
    values_dense: np.ndarray,
    observed_mask_dense: np.ndarray,
    window_idx: int,
    window_points: int,
) -> Tuple[np.ndarray, np.ndarray]:
    start = int(window_idx) * int(window_points)
    end = start + int(window_points)
    if start < 0 or end > values_dense.shape[0]:
        raise ValueError(f"window_idx={window_idx} is outside the dense reference day range")
    return (
        np.asarray(values_dense[start:end], dtype=float).reshape(-1, 1),
        np.asarray(observed_mask_dense[start:end], dtype=np.int32).reshape(-1),
    )


def _try_extract_preprocessed_window(result: Any) -> Tuple[Optional[np.ndarray], Optional[str]]:
    if not isinstance(result, dict):
        return None, "preprocessing result is not a dict"
    X = result.get("X")
    if X is None:
        return None, "preprocessing result missing key 'X'"
    try:
        X_arr = np.asarray(X, dtype=float)
    except Exception as exc:
        return None, f"failed to cast preprocessing X to ndarray: {exc}"
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    if X_arr.ndim != 2 or X_arr.shape[1] != 1:
        return None, f"preprocessing X has invalid shape: {X_arr.shape}"
    return X_arr, None


def _run_reference_pre_resample_projection(
    *,
    source_timestamps_ms: List[int],
    source_values: np.ndarray,
    target_timestamps_ms: List[int],
    expected_shape: Tuple[int, int],
    max_gap_sec: float,
) -> Tuple[Optional[np.ndarray], Dict[str, Any], Optional[str]]:
    try:
        result = _LOCAL_PRE_RESAMPLE(
            timestamps_ms=source_timestamps_ms,
            values=np.asarray(source_values, dtype=float).tolist(),
            target_interval_sec=float(DEFAULT_KPI_INTERVAL_SEC),
            max_gap_sec=float(max_gap_sec),
            target_timestamps_ms=target_timestamps_ms,
        )
    except Exception as exc:
        return None, {}, f"reference pre_resample failed: {exc}"
    new_X, preprocess_error = _try_extract_preprocessed_window(result)
    if preprocess_error is not None:
        return None, result, preprocess_error
    if new_X is None:
        return None, result, "reference pre_resample returned no X"
    if tuple(new_X.shape) != tuple(expected_shape):
        return None, result, f"reference pre_resample shape mismatch: {new_X.shape} vs {expected_shape}"
    return new_X, result, None


def _preprocess_reference_window(
    *,
    reference_day: Dict[str, Any],
    window_idx: int,
    window_points: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    raw_values_window, raw_observed_window = _slice_reference_window(
        values_dense=reference_day["values_dense"],
        observed_mask_dense=reference_day["observed_mask_dense"],
        window_idx=int(window_idx),
        window_points=int(window_points),
    )
    target_timestamps_ms = reference_day["timestamps_ms_dense"][
        int(window_idx) * int(window_points) : (int(window_idx) + 1) * int(window_points)
    ]

    processed_window = np.asarray(raw_values_window, dtype=float).copy()
    preprocess_meta: Dict[str, Any] = {
        "resample_applied": False,
        "smooth_applied": False,
        "resample_error": None,
        "smooth_error": None,
        "smooth_skipped_by_policy": True,
    }

    projected_matrix, projected_result, projected_error = _run_reference_pre_resample_projection(
        source_timestamps_ms=[int(x) for x in np.asarray(reference_day["timestamps_ms_dense"], dtype=np.int64).tolist()],
        source_values=np.asarray(reference_day["values_dense"], dtype=float),
        target_timestamps_ms=[int(x) for x in np.asarray(target_timestamps_ms, dtype=np.int64).tolist()],
        expected_shape=tuple(raw_values_window.shape),
        max_gap_sec=float(DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC),
    )
    if projected_error is None and projected_matrix is not None:
        processed_window = projected_matrix
        preprocess_meta["resample_applied"] = True
        preprocess_meta["resample_meta"] = projected_result.get("meta", {}) if isinstance(projected_result, dict) else {}
    else:
        preprocess_meta["resample_error"] = projected_error

    return processed_window, np.asarray(raw_observed_window, dtype=np.int32).reshape(-1), preprocess_meta


def _assess_reference_window_quality(
    *,
    reference_csv_path: Path,
    reference_window_idx: int,
    observed_mask_window: np.ndarray,
    observed_ratio_threshold: float,
    severe_gap_min_points: int,
) -> Dict[str, Any]:
    observed = np.asarray(observed_mask_window, dtype=np.int32).reshape(-1)
    observed_points = int(np.sum(observed == 1))
    missing_points = int(np.sum(observed == 0))
    observed_ratio = float(observed_points / max(1, observed.shape[0]))
    longest_missing_run = _longest_true_run(observed == 0)
    is_severe_gap = bool(longest_missing_run >= int(severe_gap_min_points))
    usable_for_override = bool((observed_ratio >= float(observed_ratio_threshold)) and (not is_severe_gap))

    return {
        "reference_csv_path": str(reference_csv_path),
        "reference_window_idx": int(reference_window_idx),
        "observed_points": observed_points,
        "missing_points": missing_points,
        "observed_ratio": observed_ratio,
        "is_severe_gap": is_severe_gap,
        "usable_for_override": usable_for_override,
    }


def _compute_reference_window_stats(reference_values_window: np.ndarray, reference_observed_mask: np.ndarray) -> Dict[str, float]:
    values = np.asarray(reference_values_window, dtype=float).reshape(-1)
    observed = np.asarray(reference_observed_mask, dtype=np.int32).reshape(-1) == 1
    finite = values[observed & np.isfinite(values)]
    if finite.size == 0:
        return {
            "mean": 0.0,
            "median": 0.0,
            "std": 0.0,
            "iqr": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    q1, q3 = np.percentile(finite, [25, 75])
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "std": float(np.std(finite)),
        "iqr": float(q3 - q1),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
    }


def _span_shape_similarity(current_seg: np.ndarray, reference_seg: np.ndarray) -> Optional[float]:
    if current_seg.size < 3 or reference_seg.size < 3:
        return None
    c = current_seg - np.mean(current_seg)
    r = reference_seg - np.mean(reference_seg)
    denom = float(np.linalg.norm(c) * np.linalg.norm(r))
    if denom <= 1e-12:
        return None
    return float(np.clip(np.dot(c, r) / denom, -1.0, 1.0))


def _estimate_window_diff_scale(values_1d: np.ndarray, observed_mask_1d: np.ndarray) -> float:
    values = np.asarray(values_1d, dtype=float).reshape(-1)
    observed = np.asarray(observed_mask_1d, dtype=np.int32).reshape(-1) == 1
    obs_values = values[observed & np.isfinite(values)]
    if obs_values.size < 3:
        return 1.0
    diffs = np.abs(np.diff(obs_values))
    finite_diffs = diffs[np.isfinite(diffs)]
    if finite_diffs.size == 0:
        return 1.0
    return max(float(np.nanmedian(finite_diffs)), 1.0)


def _estimate_local_span_prominence(
    values_1d: np.ndarray,
    observed_mask_1d: np.ndarray,
    left: int,
    right: int,
    *,
    diff_scale: float,
) -> float:
    values = np.asarray(values_1d, dtype=float).reshape(-1)
    observed = np.asarray(observed_mask_1d, dtype=np.int32).reshape(-1) == 1
    span_mask = np.zeros_like(observed, dtype=bool)
    span_mask[left : right + 1] = True
    span_values = values[span_mask & observed & np.isfinite(values)]
    if span_values.size == 0:
        return 0.0

    context_values: List[float] = []
    probe_left = max(0, int(left) - 8)
    probe_right = min(int(values.shape[0]) - 1, int(right) + 8)
    for idx in range(probe_left, probe_right + 1):
        if span_mask[idx]:
            continue
        if not observed[idx] or not np.isfinite(values[idx]):
            continue
        context_values.append(float(values[idx]))
    if len(context_values) < 3:
        context_values = values[observed & np.isfinite(values)].tolist()
    if len(context_values) < 3:
        return 0.0

    context_median = float(np.median(np.asarray(context_values, dtype=float)))
    return float(np.max(np.abs(span_values - context_median)) / max(float(diff_scale), 1.0))


def _candidate_review_against_reference(
    *,
    current_values_window: np.ndarray,
    current_observed_mask: np.ndarray,
    reference_values_window: np.ndarray,
    reference_observed_mask: np.ndarray,
    candidate_record: ReviewCandidateRecord,
    reference_window_stats: Dict[str, float],
    usable_for_override: bool,
    candidate_pool_summary: CandidatePoolSummary,
) -> CandidateReview:
    candidate_span = candidate_record["candidate_span"]
    candidate_source = str(candidate_record.get("candidate_type", ""))
    left, right = int(candidate_span[0]), int(candidate_span[1])
    current_values = np.asarray(current_values_window, dtype=float).reshape(-1)
    current_observed = np.asarray(current_observed_mask, dtype=np.int32).reshape(-1) == 1
    reference_values = np.asarray(reference_values_window, dtype=float).reshape(-1)
    reference_observed = np.asarray(reference_observed_mask, dtype=np.int32).reshape(-1) == 1
    candidate_basis_type = str(candidate_record.get("basis_type", "") or "")
    anchor_source_tool = str(candidate_record.get("anchor_source_tool", "") or "")
    anchor_top_point = candidate_record.get("anchor_top_point")
    observed_support_count = int(candidate_record.get("observed_support_count") or 0)
    candidate_span_width = int(max(1, right - left + 1))
    edge_distance = int(min(left, max(int(current_values.shape[0]) - 1 - right, 0)))
    supporting_tool_count = len(
        [
            tool_name
            for tool_name in candidate_record.get("supporting_tools", [])
            if isinstance(tool_name, str) and tool_name.strip()
        ]
    )
    support_strength = candidate_record.get("support_strength", {})
    if not isinstance(support_strength, dict):
        support_strength = {}
    anchor_role = str(support_strength.get("anchor_role", "") or "").strip() or None
    body_role = str(support_strength.get("body_role", "") or "").strip() or None
    body_confirmed_by = [
        str(tool_name).strip()
        for tool_name in support_strength.get("body_confirmed_by", [])
        if isinstance(tool_name, str) and str(tool_name).strip()
    ]
    body_support_score = _safe_float(support_strength.get("body_support_score"))
    dominant_anchor_score = _safe_float(support_strength.get("dominant_anchor_score"))
    dominance_ratio = _safe_float(support_strength.get("dominance_ratio"))
    secondary_score = _safe_float(support_strength.get("secondary_score"))
    is_dominant_event_raw = support_strength.get("is_dominant_event")
    is_dominant_event = bool(is_dominant_event_raw) if is_dominant_event_raw is not None else None
    requires_body_confirmation = bool(
        support_strength.get("requires_body_confirmation")
        or tool_requires_body_confirmation(anchor_source_tool)
    )

    span_mask = np.zeros_like(current_observed, dtype=bool)
    span_mask[left : right + 1] = True
    overlap_mask = span_mask & current_observed & reference_observed & np.isfinite(current_values) & np.isfinite(reference_values)

    current_span_values = current_values[span_mask & current_observed & np.isfinite(current_values)]
    reference_span_values = reference_values[span_mask & reference_observed & np.isfinite(reference_values)]
    overlap_current = current_values[overlap_mask]
    overlap_reference = reference_values[overlap_mask]
    outside_span_values = current_values[(~span_mask) & current_observed & np.isfinite(current_values)]

    robust_scale = max(
        abs(_safe_float(reference_window_stats.get("iqr", 0.0))) * 0.7413,
        abs(_safe_float(reference_window_stats.get("std", 0.0))),
        1.0,
    )
    current_window_median = float(np.median(current_values[current_observed & np.isfinite(current_values)])) if np.any(
        current_observed & np.isfinite(current_values)
    ) else 0.0
    reference_window_median = float(reference_window_stats.get("median", 0.0))
    current_window_diff_scale = _estimate_window_diff_scale(current_values, current_observed.astype(np.int32))
    reference_window_diff_scale = _estimate_window_diff_scale(reference_values, reference_observed.astype(np.int32))
    volatility_ratio = float(current_window_diff_scale / max(reference_window_diff_scale, 1.0))
    local_prominence = _estimate_local_span_prominence(
        current_values,
        current_observed.astype(np.int32),
        left,
        right,
        diff_scale=current_window_diff_scale,
    )
    candidate_median = float(np.median(current_span_values)) if current_span_values.size > 0 else current_window_median
    outside_median = (
        float(np.median(outside_span_values))
        if outside_span_values.size >= 3
        else current_window_median
    )
    candidate_vs_outside_shift = float(
        abs(candidate_median - outside_median) / max(current_window_diff_scale, 1.0)
    )
    span_observed_indices = np.flatnonzero(span_mask & current_observed & np.isfinite(current_values))
    if anchor_top_point is None or span_observed_indices.size == 0:
        post_anchor_ratio = 1.0 if str(candidate_record.get("regime_side", "") or "") == "post_change" else 0.5
    else:
        try:
            anchor_top_point = int(anchor_top_point)
        except Exception:
            anchor_top_point = None
        if anchor_top_point is None:
            post_anchor_ratio = 0.5
        else:
            post_anchor_ratio = float(
                np.sum(span_observed_indices >= int(anchor_top_point)) / max(int(span_observed_indices.size), 1)
            )

    anchor_span = candidate_record.get("anchor_span")
    if isinstance(anchor_span, list) and len(anchor_span) >= 2:
        try:
            anchor_end_idx = int(anchor_span[1])
        except Exception:
            anchor_end_idx = int(anchor_top_point) if anchor_top_point is not None else int(left)
    elif anchor_top_point is not None:
        anchor_end_idx = int(anchor_top_point)
    else:
        anchor_end_idx = int(left)

    post_anchor_mask = (
        span_mask
        & current_observed
        & np.isfinite(current_values)
        & (np.arange(current_values.shape[0]) >= int(anchor_end_idx))
    )
    post_anchor_overlap_mask = (
        post_anchor_mask
        & reference_observed
        & np.isfinite(reference_values)
    )
    post_anchor_current = current_values[post_anchor_mask]
    post_anchor_reference = reference_values[post_anchor_overlap_mask]
    post_anchor_current_overlap = current_values[post_anchor_overlap_mask]
    if post_anchor_overlap_mask.any():
        post_anchor_point_gap = np.abs(post_anchor_current_overlap - post_anchor_reference)
        post_anchor_abnormal_ratio = float(
            np.mean(post_anchor_point_gap >= max(1.15 * robust_scale, 0.7 * current_window_diff_scale, 1.0))
        )
        post_anchor_shift_vs_reference = float(
            abs(
                float(np.median(post_anchor_current_overlap))
                - float(np.median(post_anchor_reference))
            ) / robust_scale
        )
    elif post_anchor_current.size > 0:
        post_anchor_abnormal_ratio = float(
            np.mean(np.abs(post_anchor_current - reference_window_median) >= max(1.15 * robust_scale, 1.0))
        )
        post_anchor_shift_vs_reference = float(
            abs(float(np.median(post_anchor_current)) - reference_window_median) / robust_scale
        )
    else:
        post_anchor_abnormal_ratio = 0.0
        post_anchor_shift_vs_reference = 0.0

    direction = float(candidate_median - outside_median)
    if abs(direction) < 1e-9 or post_anchor_current.size == 0:
        anchor_body_consistency = 0.0
    else:
        consistency_votes: List[float] = []
        local_threshold = max(0.55 * current_window_diff_scale, 0.35 * robust_scale, 1.0)
        for value in post_anchor_current.tolist():
            signed_gap = float(value) - float(outside_median)
            if abs(signed_gap) < local_threshold:
                continue
            consistency_votes.append(1.0 if np.sign(signed_gap) == np.sign(direction) else 0.0)
        anchor_body_consistency = float(np.mean(consistency_votes)) if consistency_votes else 0.0

    if overlap_current.size > 0:
        peak_deviation = float(np.max(np.abs(overlap_current - overlap_reference)) / robust_scale)
    elif current_span_values.size > 0:
        peak_deviation = float(np.max(np.abs(current_span_values - reference_window_median)) / robust_scale)
    else:
        peak_deviation = 0.0

    window_level_shift = float(abs(current_window_median - reference_window_median) / robust_scale)
    shape_similarity = _span_shape_similarity(overlap_current, overlap_reference)

    review_vote = "uncertain"
    reason = "Reference contrast is inconclusive."
    candidate_type = str(candidate_record.get("candidate_type", "") or "")
    regime_side = candidate_record.get("regime_side")
    if isinstance(regime_side, str):
        regime_side = regime_side.strip() or None
    else:
        regime_side = None
    event_body_like = bool(
        candidate_type == "regime_fragment_candidate"
        and regime_side in {"event_segment", "post_change"}
        and tool_prefers_regime_fragment(anchor_source_tool)
    )
    review_group = (get_tool_semantic(anchor_source_tool) or {}).get("review_group")
    latent_only_window = bool(
        candidate_pool_summary.get("candidate_count_final", 0) == 0
        and candidate_pool_summary.get("candidate_count_raw", 0) == 0
        and candidate_pool_summary.get("candidate_count_suppressed", 0) == 0
        and candidate_pool_summary.get("candidate_count_latent_anchor", 0) > 0
    )
    event_body_score = float(
        0.28 * min(candidate_vs_outside_shift, 3.0)
        + 0.18 * min(local_prominence / 4.0, 3.0)
        + 0.12 * min(window_level_shift / 1.5, 3.0)
        + 0.12 * min(max(post_anchor_ratio, 0.0), 1.0) * 3.0
        + 0.16 * min(max(post_anchor_abnormal_ratio, 0.0), 1.0) * 3.0
        + 0.14 * min(post_anchor_shift_vs_reference / 1.25, 3.0)
    )
    high_volatility_guard_applied = False
    dominant_anchor_signal = False
    strong_reference_body = False
    if not usable_for_override:
        review_vote = "uncertain"
        reason = "Reference window quality is insufficient for override decisions."
    elif peak_deviation >= 3.0:
        review_vote = "support"
        reason = "Candidate span deviates strongly from the reference window."
    elif peak_deviation <= 1.5 and window_level_shift <= 1.5 and (shape_similarity is None or shape_similarity >= 0.4):
        review_vote = "reject"
        reason = "Candidate span is broadly consistent with the reference window and likely reflects normal periodic behavior."

    if (
        candidate_type == "top_point_fragment_candidate"
        and review_vote == "uncertain"
        and (
            (
                candidate_pool_summary.get("candidate_count_total", 0) <= 1
                and peak_deviation >= 2.25
            )
            or (
                candidate_span_width <= 4
                and peak_deviation >= 6.0
                and local_prominence >= 10.0
                and candidate_vs_outside_shift >= 3.0
            )
            or (
                anchor_source_tool == "detect_matrix_profile"
                and candidate_span_width <= 6
                and peak_deviation >= 5.0
                and local_prominence >= 8.0
                and candidate_vs_outside_shift >= 2.4
            )
        )
    ):
        review_vote = "support"
        reason = "Latent top-point fragment candidate remains unusually deviant relative to the fixed reference window."

    if candidate_basis_type == "direct_evidence" and anchor_source_tool == "detect_matrix_profile":
        has_multiple_finals = int(candidate_pool_summary.get("candidate_count_final", 0) or 0) > 1
        strong_local_subsequence = bool(
            candidate_span_width <= 12
            and edge_distance >= 2
            and peak_deviation >= 3.6
            and local_prominence >= 8.0
            and candidate_vs_outside_shift >= 1.4
            and (shape_similarity is None or shape_similarity <= 0.45)
        )
        exceptionally_strong_local_subsequence = bool(
            candidate_span_width <= 10
            and edge_distance >= 2
            and peak_deviation >= 5.0
            and local_prominence >= 10.5
            and candidate_vs_outside_shift >= 2.4
        )
        if has_multiple_finals and not exceptionally_strong_local_subsequence:
            review_vote = "uncertain" if review_vote == "support" else review_vote
            reason = (
                "Multiple matrix-profile subsequence alarms in one window are too ambiguous to keep as final alarms "
                "without exceptionally strong local contrast."
            )
        elif not strong_local_subsequence:
            if (
                peak_deviation <= 2.25
                or local_prominence < 6.0
                or candidate_vs_outside_shift < 1.0
                or edge_distance < 1
            ):
                review_vote = "reject"
                reason = (
                    "Compact matrix-profile subsequence is not sufficiently distinct from the window background or "
                    "reference behavior to justify a final alarm."
                )
            elif review_vote == "support":
                review_vote = "uncertain"
                reason = (
                    "Matrix-profile subsequence evidence is detector-backed but still too weak or too ambiguous to "
                    "keep as a final alarm without stronger local contrast."
                )

    if (
        candidate_basis_type == "direct_evidence"
        and anchor_source_tool == "detect_ruptures"
        and review_vote == "support"
    ):
        dominant_anchor_signal = bool(
            is_dominant_event is True
            or dominance_ratio >= 1.15
            or (
                dominant_anchor_score > 0.0
                and dominant_anchor_score >= secondary_score + 0.35
            )
        )
        strong_reference_body = bool(
            post_anchor_abnormal_ratio >= 0.52
            or post_anchor_shift_vs_reference >= 1.0
            or (
                anchor_body_consistency >= 0.68
                and post_anchor_ratio >= 0.56
                and event_body_score >= 1.55
            )
        )
        strong_compact_regime_anchor = bool(
            candidate_span_width <= 12
            and edge_distance >= 1
            and peak_deviation >= 3.2
            and local_prominence >= 6.5
            and candidate_vs_outside_shift >= 1.4
        )
        if not (
            strong_compact_regime_anchor
            and dominant_anchor_signal
            and (not requires_body_confirmation or strong_reference_body)
        ):
            review_vote = "uncertain"
            reason = (
                "Compact detect_ruptures anchor is detector-backed, but sustained direct keep still needs a dominant "
                "anchor plus clear abnormal continuation relative to the reference window."
            )

    if (
        anchor_source_tool == "detect_ruptures"
        and review_vote == "support"
        and volatility_ratio >= 1.15
        and candidate_span_width <= 14
    ):
        if not (
            peak_deviation >= 4.5
            or local_prominence >= 8.0
            or candidate_vs_outside_shift >= 1.8
            or event_body_score >= 1.9
        ):
            review_vote = "uncertain"
            reason = (
                "High-volatility window: compact detect_ruptures segment is detector-backed but not dominant enough "
                "relative to the current background to keep as a final alarm."
            )

    if (
        candidate_type == "regime_fragment_candidate"
        and anchor_source_tool == "detect_ruptures"
        and review_vote == "support"
        and candidate_pool_summary.get("candidate_count_total", 0) >= 6
    ):
        if not (
            candidate_vs_outside_shift >= 2.0
            or event_body_score >= 1.85
            or local_prominence >= 8.0
        ):
            review_vote = "uncertain"
            reason = (
                "Multiple detector-backed regime candidates are competing in this window, and this detect_ruptures "
                "fragment is not dominant enough for confident restoration."
            )

    if candidate_type == "raw_verdict_span" and review_vote == "support":
        if not (peak_deviation >= 8.0 and window_level_shift >= 4.0):
            review_vote = "uncertain"
            reason = (
                "Raw-verdict-only candidate is deviant but not strong enough for secondary restoration without "
                "additional structural support."
            )

    if (
        candidate_basis_type == "direct_evidence"
        and anchor_source_tool == "detect_ruptures"
        and candidate_span_width > 18
    ):
        if not (
            peak_deviation >= 4.5
            and local_prominence >= 7.0
            and candidate_vs_outside_shift >= 1.5
            and candidate_span_width <= 24
            and edge_distance >= 2
        ):
            review_vote = "uncertain" if review_vote == "support" else review_vote
            reason = (
                "Wide detect_ruptures direct-evidence span is too broad to keep as a final alarm without stronger "
                "local support. Prefer a compact detector-backed anchor fragment instead."
            )

    if (
        candidate_basis_type == "direct_evidence"
        and anchor_source_tool == "detect_ruptures"
        and candidate_span_width >= 32
    ):
        review_vote = "reject"
        reason = (
            "Direct-evidence span from detect_ruptures is too wide for final reporting. Long regime coverage should "
            "be represented through a compact restored anchor, not a near-full-window direct span."
        )

    if (
        candidate_basis_type == "direct_evidence"
        and anchor_source_tool == "detect_matrix_profile"
        and candidate_span_width > 18
    ):
        if not (
            peak_deviation >= 4.0
            and local_prominence >= 6.0
            and candidate_vs_outside_shift >= 1.8
            and candidate_span_width <= 20
            and edge_distance >= 1
        ):
            review_vote = "uncertain" if review_vote == "support" else review_vote
            reason = (
                "Wide detect_matrix_profile direct-evidence span is too broad for a compact subsequence alarm without "
                "stronger local support."
            )

    if (
        candidate_basis_type == "direct_evidence"
        and anchor_source_tool == "detect_matrix_profile"
        and candidate_span_width >= 24
    ):
        review_vote = "reject"
        reason = (
            "Direct-evidence span from detect_matrix_profile is too wide for final reporting. This detector should "
            "contribute compact subsequence anchors, not long-window alarms."
        )

    if candidate_type == "suppressed_formal_span" and review_vote == "support":
        if not (
            peak_deviation >= 3.25
            and candidate_vs_outside_shift >= 2.0
            and local_prominence >= 7.5
            and candidate_span_width <= 10
            and not (edge_distance <= 1 and candidate_span_width > 6)
        ):
            review_vote = "uncertain"
            reason = (
                "Suppressed formal span remains too weak or too edge-heavy for confident restoration against the "
                "reference window."
            )

    if (
        candidate_type == "suppressed_formal_span"
        and review_vote == "uncertain"
        and peak_deviation >= 4.0
        and candidate_vs_outside_shift >= 2.4
        and local_prominence >= 8.5
        and candidate_span_width <= 8
        and edge_distance >= 1
    ):
        review_vote = "support"
        reason = (
            "Suppressed formal span remains compact, locally rare, and strong enough to justify restoration."
        )

    if candidate_type == "regime_fragment_candidate" and review_vote == "support":
        if regime_side == "event_segment":
            if not (
                peak_deviation >= 1.1
                and observed_support_count >= 6
                and local_prominence >= 3.8
                and candidate_vs_outside_shift >= 0.7
                and (
                    window_level_shift >= 0.6
                    or peak_deviation >= 1.4
                    or event_body_score >= 1.35
                    or post_anchor_shift_vs_reference >= 0.95
                )
                and candidate_span_width <= 20
                and post_anchor_ratio >= 0.5
            ):
                review_vote = "uncertain"
                reason = (
                    "Latent event-body fragment is detector-backed but still too weak relative to the reference window "
                    "for confident restoration."
                )
        elif regime_side == "post_change":
            if not (
                peak_deviation >= 1.0
                and observed_support_count >= 5
                and local_prominence >= 3.4
                and candidate_vs_outside_shift >= 0.65
                and (
                    window_level_shift >= 0.5
                    or peak_deviation >= 1.25
                    or event_body_score >= 1.2
                    or post_anchor_shift_vs_reference >= 0.9
                )
                and candidate_span_width <= 18
                and post_anchor_ratio >= 0.55
            ):
                review_vote = "uncertain"
                reason = (
                    "Latent post-change regime fragment is present, but its event-body evidence is still too weak for "
                    "confident restoration."
                )
        elif not (peak_deviation >= 2.75 and window_level_shift >= 2.0 and candidate_vs_outside_shift >= 2.0):
            review_vote = "uncertain"
            reason = "Latent regime fragment does not deviate enough from the reference window for restoration."
    if (
        candidate_type == "regime_fragment_candidate"
        and regime_side == "pre_change"
        and review_vote == "support"
    ):
        pre_change_support_ok = (
            (not latent_only_window)
            and peak_deviation >= 8.0
            and window_level_shift >= 3.0
            and candidate_vs_outside_shift >= 2.5
            and local_prominence >= 8.0
        )
        if not pre_change_support_ok:
            review_vote = "uncertain"
            reason = (
                "Pre-change regime fragments are background-side candidates and require exceptionally strong corroboration "
                "before secondary review will restore them."
            )
    if (
        candidate_type == "regime_fragment_candidate"
        and regime_side == "event_segment"
        and review_vote == "uncertain"
        and tool_is_sustained_anchor_detector(anchor_source_tool)
        and observed_support_count >= 6
        and local_prominence >= 3.8
        and peak_deviation >= 1.0
        and candidate_vs_outside_shift >= 0.75
        and (
            window_level_shift >= 0.5
            or peak_deviation >= 1.25
            or event_body_score >= 1.3
            or post_anchor_shift_vs_reference >= 0.95
        )
        and candidate_span_width <= 20
        and post_anchor_ratio >= 0.5
    ):
        review_vote = "support"
        reason = (
            "Sustained event-body regime fragment remains sufficiently detector-backed and event-like relative to "
            "the reference window."
        )
    if (
        candidate_type == "regime_fragment_candidate"
        and regime_side == "post_change"
        and review_vote == "uncertain"
        and tool_is_sustained_anchor_detector(anchor_source_tool)
        and observed_support_count >= 5
        and local_prominence >= 3.4
        and peak_deviation >= 0.95
        and candidate_vs_outside_shift >= 0.65
        and (
            window_level_shift >= 0.45
            or peak_deviation >= 1.15
            or event_body_score >= 1.15
            or post_anchor_shift_vs_reference >= 0.9
        )
        and candidate_span_width <= 18
        and post_anchor_ratio >= 0.55
    ):
        review_vote = "support"
        reason = (
            "Post-change regime fragment remains event-like relative to the reference window and is strong enough "
            "to support a detector-backed anomaly alarm."
        )
    if (
        event_body_like
        and review_vote == "uncertain"
        and observed_support_count >= 6
        and local_prominence >= 3.8
        and peak_deviation >= 1.0
        and candidate_vs_outside_shift >= 0.7
        and (window_level_shift >= 0.5 or event_body_score >= 1.25)
        and candidate_span_width <= 20
        and post_anchor_ratio >= 0.5
    ):
        review_vote = "support"
        reason = (
            "Detector-backed event-body fragment is sustained enough inside the current window to justify an anomaly "
            "event alarm even though the whole-window reference shift is diffuse."
        )

    if (
        candidate_type == "regime_fragment_candidate"
        and anchor_source_tool == "detect_ruptures"
        and supporting_tool_count >= 2
        and body_confirmed_by
        and review_vote == "uncertain"
    ):
        if (
            candidate_span_width <= 22
            and observed_support_count >= 6
            and post_anchor_ratio >= 0.56
            and post_anchor_abnormal_ratio >= 0.5
            and post_anchor_shift_vs_reference >= 0.9
            and anchor_body_consistency >= 0.65
        ):
            review_vote = "support"
            reason = (
                "Structured detect_ruptures anchor is confirmed by a sustained detect_mean_shift body and remains "
                "abnormal relative to the reference baseline."
            )

    is_short_direct_burst = bool(
        candidate_type in {"final_reported_span", "raw_verdict_span"}
        and candidate_basis_type == "direct_evidence"
        and anchor_source_tool == "detect_zscore"
        and observed_support_count <= 6
    )
    if usable_for_override and is_short_direct_burst and (
        volatility_ratio >= 1.15 or local_prominence <= 7.5
    ):
        high_volatility_guard_applied = True
        if not (
            peak_deviation >= 10.0
            and local_prominence >= 8.5
            and window_level_shift >= 4.0
            and supporting_tool_count >= 1
        ):
            review_vote = "reject"
            reason = (
                "High-volatility window: this short z-score-only burst differs from the reference day but is not "
                "locally rare enough, relative to the current burst background, to qualify as an anomaly event."
            )
        elif review_vote == "support" and (local_prominence < 9.5 or window_level_shift < 4.5):
            review_vote = "uncertain"
            reason = (
                "High-volatility window: the burst is deviant, but its local prominence is still too close to the "
                "background burst scale for confident event reporting."
            )

    reason_codes: List[str] = [f"vote:{review_vote}"]
    if review_group:
        reason_codes.append(f"group:{review_group}")
    if anchor_source_tool:
        reason_codes.append(f"tool:{anchor_source_tool}")
    if candidate_basis_type:
        reason_codes.append(f"basis:{candidate_basis_type}")
    if high_volatility_guard_applied:
        reason_codes.append("guard:high_volatility")
    if anchor_source_tool == "detect_ruptures" and "competing" in str(reason):
        reason_codes.append("multi_candidate_conflict")
    if anchor_source_tool == "detect_ruptures" and "High-volatility window" in str(reason):
        reason_codes.append("high_volatility_negative_window")
    if anchor_source_tool == "detect_ruptures" and candidate_basis_type == "direct_evidence" and requires_body_confirmation:
        if not dominant_anchor_signal:
            reason_codes.append("non_dominant_anchor")
        elif not strong_reference_body:
            reason_codes.append("weak_reference_body_confirmation")
        if not body_confirmed_by and post_anchor_abnormal_ratio < 0.45 and post_anchor_shift_vs_reference < 0.9:
            reason_codes.append("body_candidate_not_available")
    if supporting_tool_count >= 2 and body_confirmed_by and review_vote == "support":
        reason_codes.append("anchor_body_confirmed")

    return {
        "candidate_id": candidate_record.get("candidate_id", ""),
        "candidate_type": candidate_type,
        "candidate_span": [left, right],
        "candidate_source": candidate_source,
        "candidate_source_level": candidate_record.get("candidate_source_level", ""),
        "review_group": review_group,
        "basis_type": candidate_basis_type or None,
        "anchor_source_tool": anchor_source_tool or None,
        "anchor_role": anchor_role,
        "body_confirmed_by": body_confirmed_by,
        "observed_support_count": int(observed_support_count),
        "candidate_span_width": int(candidate_span_width),
        "supporting_tool_count": int(supporting_tool_count),
        "regime_side": regime_side,
        "post_anchor_ratio": float(post_anchor_ratio),
        "post_anchor_abnormal_ratio": float(post_anchor_abnormal_ratio),
        "post_anchor_shift_vs_reference": float(post_anchor_shift_vs_reference),
        "anchor_body_consistency": float(anchor_body_consistency),
        "event_body_score": float(event_body_score),
        "peak_deviation_vs_reference": peak_deviation,
        "window_level_shift_vs_reference": window_level_shift,
        "candidate_vs_outside_shift": float(candidate_vs_outside_shift),
        "shape_similarity": shape_similarity,
        "current_window_diff_scale": float(current_window_diff_scale),
        "reference_window_diff_scale": float(reference_window_diff_scale),
        "volatility_ratio": float(volatility_ratio),
        "local_prominence": float(local_prominence),
        "high_volatility_guard_applied": bool(high_volatility_guard_applied),
        "reason_codes": reason_codes,
        "review_vote": review_vote,
        "reason": reason,
    }


def _build_candidate_pool(
    *,
    candidate_records: Optional[List[Dict[str, Any]]] = None,
    final_spans: Optional[List[List[int]]] = None,
    raw_verdict_spans: Optional[List[List[int]]] = None,
    suppressed_evidence_spans: Optional[List[List[int]]] = None,
    window_points: int,
) -> Tuple[List[ReviewCandidateRecord], CandidatePoolSummary]:
    normalized_records: List[ReviewCandidateRecord] = []
    seen_ids = set()
    if isinstance(candidate_records, list):
        for candidate in candidate_records:
            normalized = _normalize_candidate_record(candidate, window_points=window_points)
            if normalized is None:
                continue
            candidate_id = str(normalized.get("candidate_id", "")).strip()
            if candidate_id and candidate_id in seen_ids:
                continue
            if candidate_id:
                seen_ids.add(candidate_id)
            normalized_records.append(normalized)
    else:
        fallback_records: List[ReviewCandidateRecord] = []
        index_counters = {
            "final_reported_span": 0,
            "raw_verdict_span": 0,
            "suppressed_formal_span": 0,
        }
        for candidate_type, source_level, spans in [
            ("final_reported_span", "final_evaluated", final_spans or []),
            ("raw_verdict_span", "raw_verdict", raw_verdict_spans or []),
            ("suppressed_formal_span", "suppressed", suppressed_evidence_spans or []),
        ]:
            for span in _normalize_closed_spans(spans, window_points=window_points):
                idx = index_counters[candidate_type]
                index_counters[candidate_type] += 1
                eligible_actions = ["keep", "reject", "adjust_boundary"]
                if candidate_type != "final_reported_span":
                    eligible_actions = ["restore", "adjust_boundary"]
                if candidate_type == "suppressed_formal_span":
                    eligible_actions = ["restore", "reject"]
                fallback_records.append(
                    {
                        "candidate_id": f"{candidate_type}_{idx}",
                        "candidate_type": candidate_type,
                        "candidate_span": [int(span[0]), int(span[1])],
                        "candidate_source_level": source_level,
                        "anchor_kind": "event_span",
                        "anchor_source_tool": "",
                        "anchor_span": [int(span[0]), int(span[1])],
                        "anchor_top_point": None,
                        "supporting_tools": [],
                        "basis_type": None,
                        "support_strength": {},
                        "observed_support_count": int(span[1] - span[0] + 1),
                        "eligible_review_actions": eligible_actions,
                        "origin_turn": None,
                        "origin_trace_stage": None,
                        "support_reason": "Fallback span candidate generated from the first-stage span lists.",
                        "review_priority": 3 if candidate_type == "final_reported_span" else 2,
                    }
                )
        normalized_records = fallback_records

    summary: CandidatePoolSummary = {
        "candidate_count_total": int(len(normalized_records)),
        "candidate_count_final": int(
            sum(1 for item in normalized_records if item.get("candidate_type") == "final_reported_span")
        ),
        "candidate_count_raw": int(
            sum(1 for item in normalized_records if item.get("candidate_type") == "raw_verdict_span")
        ),
        "candidate_count_suppressed": int(
            sum(1 for item in normalized_records if item.get("candidate_type") == "suppressed_formal_span")
        ),
        "candidate_count_latent_anchor": int(
            sum(
                1
                for item in normalized_records
                if item.get("candidate_type") in {"top_point_fragment_candidate", "regime_fragment_candidate"}
            )
        ),
        "has_restorable_candidate": bool(
            any("restore" in (item.get("eligible_review_actions") or []) for item in normalized_records)
        ),
        "has_adjustable_candidate": bool(
            any("adjust_boundary" in (item.get("eligible_review_actions") or []) for item in normalized_records)
        ),
    }
    return normalized_records, summary


def _recommend_from_reviews(
    *,
    final_spans: List[List[int]],
    candidate_reviews: List[CandidateReview],
    usable_for_override: bool,
) -> Tuple[str, str, Optional[str], Optional[str], Optional[List[int]], List[Dict[str, Any]]]:
    candidate_reviews = [dict(item) for item in candidate_reviews]

    def _make_span_action(
        *,
        item: CandidateReview,
        action: str,
        reason: str,
        target_span: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "candidate_id": str(item.get("candidate_id", "") or ""),
            "candidate_type": str(item.get("candidate_type", "") or ""),
            "action": str(action),
            "reason": str(reason),
        }
        if target_span is not None:
            payload["target_span"] = [int(target_span[0]), int(target_span[1])]
        return payload

    def _vote_rank(item: CandidateReview) -> int:
        return {
            "support": 3,
            "adjust_boundary": 2,
            "uncertain": 1,
            "reject": 0,
        }.get(str(item.get("review_vote", "") or ""), 0)

    def _is_supported_restorable(item: CandidateReview) -> bool:
        return (
            str(item.get("candidate_type", "") or "") != "final_reported_span"
            and str(item.get("review_vote", "") or "") in {"support", "adjust_boundary"}
        )

    def _is_pure_latent_window(
        *,
        final_reviews: List[CandidateReview],
        non_final_reviews: List[CandidateReview],
    ) -> bool:
        if final_reviews:
            return False
        return not any(
            str(item.get("candidate_type", "") or "") in {"raw_verdict_span", "suppressed_formal_span"}
            for item in non_final_reviews
        )

    def _meets_pure_latent_restore_bar(item: CandidateReview) -> bool:
        candidate_type = str(item.get("candidate_type", "") or "")
        if candidate_type == "top_point_fragment_candidate":
            if str(item.get("anchor_source_tool", "") or "") == "detect_matrix_profile":
                return bool(
                    int(item.get("candidate_span_width") or 0) <= 6
                    and _safe_float(item.get("peak_deviation_vs_reference")) >= 5.0
                    and _safe_float(item.get("local_prominence")) >= 8.0
                    and _safe_float(item.get("candidate_vs_outside_shift")) >= 2.4
                )
            return bool(
                int(item.get("candidate_span_width") or 0) <= 4
                and _safe_float(item.get("peak_deviation_vs_reference")) >= 6.0
                and _safe_float(item.get("local_prominence")) >= 10.0
                and _safe_float(item.get("candidate_vs_outside_shift")) >= 3.0
            )
        if candidate_type == "suppressed_formal_span":
            return bool(
                int(item.get("candidate_span_width") or 0) <= 8
                and _safe_float(item.get("peak_deviation_vs_reference")) >= 4.0
                and _safe_float(item.get("local_prominence")) >= 8.5
                and _safe_float(item.get("candidate_vs_outside_shift")) >= 2.4
            )
        if candidate_type != "regime_fragment_candidate":
            return False
        if str(item.get("regime_side", "") or "") not in {"post_change", "event_segment"}:
            return False
        return bool(
            _safe_float(item.get("candidate_vs_outside_shift")) >= 1.7
            and _safe_float(item.get("event_body_score")) >= 1.7
            and _safe_float(item.get("local_prominence")) >= 5.0
            and _safe_float(item.get("post_anchor_ratio")) >= 0.58
            and (
                _safe_float(item.get("window_level_shift_vs_reference")) >= 1.2
                or _safe_float(item.get("peak_deviation_vs_reference")) >= 2.0
                or _safe_float(item.get("event_body_score")) >= 2.0
            )
        )

    def _regime_side_rank(item: CandidateReview) -> int:
        if str(item.get("candidate_type", "") or "") != "regime_fragment_candidate":
            return 3
        observed_support_count = int(item.get("observed_support_count") or 0)
        candidate_vs_outside_shift = _safe_float(item.get("candidate_vs_outside_shift"))
        post_anchor_ratio = _safe_float(item.get("post_anchor_ratio"))
        event_body_score = _safe_float(item.get("event_body_score"))
        candidate_span_width = int(item.get("candidate_span_width") or max(observed_support_count, 1))
        if str(item.get("regime_side", "") or "") == "event_segment" and (
            candidate_span_width > 20
            or post_anchor_ratio < 0.5
            or (candidate_vs_outside_shift < 0.65 and event_body_score < 1.15)
        ):
            return 1
        return {
            "post_change": 0,
            "event_segment": 0,
            "pre_change": 2,
        }.get(str(item.get("regime_side", "") or ""), 3)

    def _restore_priority(item: CandidateReview) -> Tuple[Any, ...]:
        type_order = {
            "top_point_fragment_candidate": 0,
            "regime_fragment_candidate": 1,
            "suppressed_formal_span": 2,
            "raw_verdict_span": 3,
        }
        body_confirmed_by = [
            str(tool_name).strip()
            for tool_name in (item.get("body_confirmed_by") or [])
            if isinstance(tool_name, str) and str(tool_name).strip()
        ]
        anchor_role = str(item.get("anchor_role", "") or "").strip()
        supporting_tool_count = int(item.get("supporting_tool_count") or 0)
        observed_support_count = int(item.get("observed_support_count") or 0)
        candidate_vs_outside_shift = _safe_float(item.get("candidate_vs_outside_shift"))
        event_body_score = _safe_float(item.get("event_body_score"))
        post_anchor_ratio = _safe_float(item.get("post_anchor_ratio"))
        post_anchor_abnormal_ratio = _safe_float(item.get("post_anchor_abnormal_ratio"))
        post_anchor_shift_vs_reference = _safe_float(item.get("post_anchor_shift_vs_reference"))
        anchor_body_consistency = _safe_float(item.get("anchor_body_consistency"))
        candidate_span_width = int(item.get("candidate_span_width") or max(observed_support_count, 1))
        compactness_rank = candidate_span_width
        if str(item.get("candidate_type", "") or "") != "regime_fragment_candidate":
            compactness_rank = -observed_support_count
        confirmed_body_rank = 1
        if (
            str(item.get("candidate_type", "") or "") == "regime_fragment_candidate"
            and anchor_role == "structured_anchor"
            and supporting_tool_count >= 2
            and body_confirmed_by
        ):
            confirmed_body_rank = 0
        return (
            confirmed_body_rank,
            type_order.get(str(item.get("candidate_type", "") or ""), 99),
            -supporting_tool_count,
            _regime_side_rank(item),
            -_vote_rank(item),
            -event_body_score,
            -post_anchor_abnormal_ratio,
            -post_anchor_shift_vs_reference,
            -anchor_body_consistency,
            -post_anchor_ratio,
            -candidate_vs_outside_shift,
            compactness_rank,
            -_safe_float(item.get("window_level_shift_vs_reference")),
            -_safe_float(item.get("peak_deviation_vs_reference")),
            -_safe_float(item.get("local_prominence")),
        )

    def _is_weak_final_event_candidate(item: CandidateReview) -> bool:
        candidate_type = str(item.get("candidate_type", "") or "")
        basis_type = str(item.get("basis_type", "") or "")
        anchor_source_tool = str(item.get("anchor_source_tool", "") or "")
        observed_support_count = int(item.get("observed_support_count") or 0)
        local_prominence = _safe_float(item.get("local_prominence"))
        window_level_shift = _safe_float(item.get("window_level_shift_vs_reference"))
        review_vote = str(item.get("review_vote", "") or "")
        if candidate_type != "final_reported_span":
            return False
        if review_vote not in {"support", "adjust_boundary"}:
            return True
        return bool(
            basis_type == "direct_evidence"
            and anchor_source_tool == "detect_zscore"
            and observed_support_count <= 6
            and (local_prominence < 10.0 or window_level_shift < 4.5)
        ) or bool(
            basis_type == "direct_evidence"
            and anchor_source_tool == "detect_ruptures"
            and (
                _safe_float(item.get("post_anchor_abnormal_ratio")) < 0.5
                or _safe_float(item.get("post_anchor_shift_vs_reference")) < 0.9
                or _safe_float(item.get("anchor_body_consistency")) < 0.62
            )
        )

    def _should_drop_weak_uncertain_final(item: CandidateReview) -> bool:
        if str(item.get("candidate_type", "") or "") != "final_reported_span":
            return False
        if str(item.get("anchor_source_tool", "") or "") != "detect_ruptures":
            return False
        if str(item.get("basis_type", "") or "") != "direct_evidence":
            return False
        vote = str(item.get("review_vote", "") or "")
        reason_codes = {
            str(code).strip()
            for code in (item.get("reason_codes") or [])
            if isinstance(code, str) and str(code).strip()
        }
        if vote == "reject":
            return True
        if vote != "uncertain":
            return False
        return bool(
            reason_codes.intersection(
                {
                    "non_dominant_anchor",
                    "weak_reference_body_confirmation",
                    "body_candidate_not_available",
                }
            )
        )

    def _choose_best_supported_candidate(items: List[CandidateReview]) -> Optional[CandidateReview]:
        supported = [item for item in items if _is_supported_restorable(item)]
        if not supported:
            return None
        supported.sort(key=_restore_priority)
        return supported[0]

    def _apply_standalone_body_takeover_guard(items: List[CandidateReview]) -> None:
        ruptures_anchor_present = any(
            str(item.get("anchor_source_tool", "") or "") == "detect_ruptures"
            for item in items
        )
        if not ruptures_anchor_present:
            return
        for item in items:
            if str(item.get("anchor_source_tool", "") or "") != "detect_mean_shift":
                continue
            if str(item.get("candidate_type", "") or "") != "regime_fragment_candidate":
                continue
            if str(item.get("review_vote", "") or "") not in {"support", "adjust_boundary"}:
                continue
            body_confirmed_by = [
                str(tool_name).strip()
                for tool_name in (item.get("body_confirmed_by") or [])
                if isinstance(tool_name, str) and str(tool_name).strip()
            ]
            if body_confirmed_by:
                continue
            item["review_vote"] = "reject"
            reason_codes = list(item.get("reason_codes") or [])
            if "same_anchor_confirmation_only" not in reason_codes:
                reason_codes.append("same_anchor_confirmation_only")
            item["reason_codes"] = reason_codes
            item["reason"] = (
                "Standalone detect_mean_shift body candidates cannot take over the final result when the window "
                "already contains a structured detect_ruptures anchor; they may only confirm the same event body."
            )

    def _apply_supported_conflict_guard(items: List[CandidateReview]) -> None:
        supported_ruptures = [
            item
            for item in items
            if str(item.get("candidate_type", "") or "") == "regime_fragment_candidate"
            and str(item.get("anchor_source_tool", "") or "") == "detect_ruptures"
            and str(item.get("review_vote", "") or "") == "support"
        ]
        if len(supported_ruptures) < 2:
            return
        ranked = sorted(
            supported_ruptures,
            key=lambda item: (
                -int(item.get("supporting_tool_count") or 0),
                -_safe_float(item.get("event_body_score")),
                -_safe_float(item.get("post_anchor_abnormal_ratio")),
                -_safe_float(item.get("candidate_vs_outside_shift")),
                -_safe_float(item.get("peak_deviation_vs_reference")),
                int(item.get("candidate_span_width") or 999),
            ),
        )
        top = ranked[0]
        second = ranked[1]
        dominant = bool(
            int(top.get("supporting_tool_count") or 0) >= int(second.get("supporting_tool_count") or 0) + 1
            or _safe_float(top.get("post_anchor_abnormal_ratio"))
            >= (_safe_float(second.get("post_anchor_abnormal_ratio")) + 0.18)
            or
            _safe_float(top.get("event_body_score")) >= (_safe_float(second.get("event_body_score")) + 0.45)
            or _safe_float(top.get("candidate_vs_outside_shift"))
            >= (_safe_float(second.get("candidate_vs_outside_shift")) + 0.35)
            or _safe_float(top.get("peak_deviation_vs_reference"))
            >= (_safe_float(second.get("peak_deviation_vs_reference")) + 0.5)
        )
        if dominant:
            return
        for item in supported_ruptures:
            item["review_vote"] = "uncertain"
            reason_codes = list(item.get("reason_codes") or [])
            if "multi_candidate_conflict" not in reason_codes:
                reason_codes.append("multi_candidate_conflict")
            item["reason_codes"] = reason_codes
            item["reason"] = (
                "Multiple supported detect_ruptures regime candidates compete in this window, and none is dominant "
                "enough for confident restoration."
            )

    def _should_replace_current_final(
        *,
        final_reviews: List[CandidateReview],
        best_supported: CandidateReview,
    ) -> bool:
        if str(best_supported.get("candidate_type", "") or "") != "regime_fragment_candidate":
            return False
        if str(best_supported.get("review_vote", "") or "") != "support":
            return False
        if not final_reviews:
            return True
        if not all(_is_weak_final_event_candidate(item) for item in final_reviews):
            return False
        candidate_span = best_supported.get("candidate_span") or []
        if not (isinstance(candidate_span, list) and len(candidate_span) >= 2):
            return False
        candidate_left, candidate_right = int(candidate_span[0]), int(candidate_span[1])
        same_event_neighborhood = False
        for item in final_reviews:
            final_span = item.get("candidate_span") or []
            if not (isinstance(final_span, list) and len(final_span) >= 2):
                continue
            final_left, final_right = int(final_span[0]), int(final_span[1])
            overlap = not (candidate_right < final_left or candidate_left > final_right)
            if overlap:
                same_event_neighborhood = True
                break
            gap = min(abs(candidate_left - final_right), abs(final_left - candidate_right))
            if gap <= 4:
                same_event_neighborhood = True
                break
        if not same_event_neighborhood:
            return False
        best_shift = _safe_float(best_supported.get("window_level_shift_vs_reference"))
        best_peak = _safe_float(best_supported.get("peak_deviation_vs_reference"))
        best_prominence = _safe_float(best_supported.get("local_prominence"))
        max_final_shift = max(_safe_float(item.get("window_level_shift_vs_reference")) for item in final_reviews)
        max_final_peak = max(_safe_float(item.get("peak_deviation_vs_reference")) for item in final_reviews)
        max_final_prominence = max(_safe_float(item.get("local_prominence")) for item in final_reviews)
        if str(best_supported.get("regime_side", "") or "") == "post_change":
            if (
                int(best_supported.get("supporting_tool_count") or 0) >= 2
                and _safe_float(best_supported.get("post_anchor_abnormal_ratio")) >= 0.5
                and _safe_float(best_supported.get("anchor_body_consistency")) >= 0.62
            ):
                return True
            if best_shift >= max_final_shift and best_prominence >= max_final_prominence:
                return True
        return bool(
            best_shift >= max_final_shift + 0.25
            or best_peak >= max_final_peak + 0.5
            or best_prominence >= max_final_prominence + 1.0
        )

    if not usable_for_override:
        return (
            "reference_unavailable",
            "Reference window quality is insufficient; secondary review cannot override the first-stage result.",
            None,
            None,
            None,
            [],
        )

    _apply_supported_conflict_guard(candidate_reviews)
    _apply_standalone_body_takeover_guard(candidate_reviews)

    final_reviews = [
        item
        for item in candidate_reviews
        if str(item.get("candidate_type", "") or "") == "final_reported_span"
    ]
    non_final_reviews = [
        item
        for item in candidate_reviews
        if str(item.get("candidate_type", "") or "") != "final_reported_span"
    ]
    best_supported_non_final = _choose_best_supported_candidate(non_final_reviews)
    pure_latent_window = _is_pure_latent_window(
        final_reviews=final_reviews,
        non_final_reviews=non_final_reviews,
    )
    span_actions: List[Dict[str, Any]] = []

    for item in final_reviews:
        vote = str(item.get("review_vote", "") or "")
        if vote == "reject":
            span_actions.append(
                _make_span_action(
                    item=item,
                    action="reject",
                    reason=str(item.get("reason", "") or "Secondary review rejected this current final span."),
                )
            )
        elif vote in {"support", "adjust_boundary"}:
            span_actions.append(
                _make_span_action(
                    item=item,
                    action="keep",
                    reason=str(item.get("reason", "") or "Secondary review kept this current final span."),
                )
            )

    if final_spans and final_reviews and all(item.get("review_vote") == "reject" for item in final_reviews):
        if best_supported_non_final is not None:
            if pure_latent_window and not _meets_pure_latent_restore_bar(best_supported_non_final):
                return (
                    "override_to_empty",
                    "All currently reported spans were rejected, and the remaining latent-only candidates are not strong enough for safe restoration.",
                    None,
                    None,
                    None,
                    span_actions,
                )
            chosen_span = [
                int(best_supported_non_final["candidate_span"][0]),
                int(best_supported_non_final["candidate_span"][1]),
            ]
            span_actions.append(
                _make_span_action(
                    item=best_supported_non_final,
                    action="restore",
                    reason="Secondary review restored a stronger existing candidate after rejecting all current final spans.",
                    target_span=chosen_span,
                )
            )
            return (
                "restore_candidate_span",
                "Current final spans were rejected, and secondary review supports replacing them with a stronger existing candidate from the review pool.",
                str(best_supported_non_final.get("candidate_id", "") or ""),
                str(best_supported_non_final.get("candidate_type", "") or ""),
                chosen_span,
                span_actions,
            )
        return (
            "override_to_empty",
            "All currently reported spans are inconsistent with the normal reference window.",
            None,
            None,
            None,
            span_actions,
        )

    weak_uncertain_finals = [
        item for item in final_reviews if _should_drop_weak_uncertain_final(item)
    ]
    if final_spans and weak_uncertain_finals and len(weak_uncertain_finals) == len(final_reviews):
        weak_final_ids = {str(item.get("candidate_id", "") or "") for item in weak_uncertain_finals}
        span_actions = [
            item for item in span_actions if str(item.get("candidate_id", "") or "") not in weak_final_ids
        ]
        for item in weak_uncertain_finals:
            span_actions.append(
                _make_span_action(
                    item=item,
                    action="reject",
                    reason=(
                        "Secondary review rejected this weak detect_ruptures final span because it remains "
                        "non-dominant or lacks enough body confirmation against the normal reference baseline."
                    ),
                )
            )
        if best_supported_non_final is not None:
            if pure_latent_window and not _meets_pure_latent_restore_bar(best_supported_non_final):
                return (
                    "override_to_empty",
                    "All current final spans are weak detect_ruptures anchors, and the remaining latent-only candidates are still too weak for safe restoration.",
                    None,
                    None,
                    None,
                    span_actions,
                )
            chosen_span = [
                int(best_supported_non_final["candidate_span"][0]),
                int(best_supported_non_final["candidate_span"][1]),
            ]
            span_actions.append(
                _make_span_action(
                    item=best_supported_non_final,
                    action="restore",
                    reason="Secondary review replaced weak detect_ruptures final spans with a stronger confirmed candidate from the review pool.",
                    target_span=chosen_span,
                )
            )
            return (
                "restore_candidate_span",
                "Weak detect_ruptures final spans were dropped, and a stronger confirmed candidate from the review pool was restored instead.",
                str(best_supported_non_final.get("candidate_id", "") or ""),
                str(best_supported_non_final.get("candidate_type", "") or ""),
                chosen_span,
                span_actions,
            )
        return (
            "override_to_empty",
            "Weak detect_ruptures final spans were removed because secondary review found no strong confirmed body candidate to keep.",
            None,
            None,
            None,
            span_actions,
        )

    if final_spans and best_supported_non_final is not None and _should_replace_current_final(
        final_reviews=final_reviews,
        best_supported=best_supported_non_final,
    ):
        chosen_span = [
            int(best_supported_non_final["candidate_span"][0]),
            int(best_supported_non_final["candidate_span"][1]),
        ]
        weak_final_ids = {
            str(item.get("candidate_id", "") or "")
            for item in final_reviews
            if _is_weak_final_event_candidate(item)
        }
        span_actions = [item for item in span_actions if str(item.get("candidate_id", "") or "") not in weak_final_ids]
        for item in final_reviews:
            if str(item.get("candidate_id", "") or "") in weak_final_ids:
                span_actions.append(
                    _make_span_action(
                        item=item,
                        action="reject",
                        reason="Secondary review replaced this weaker current final span with a stronger regime-fragment candidate.",
                    )
                )
        span_actions.append(
            _make_span_action(
                item=best_supported_non_final,
                action="restore",
                reason="Secondary review selected this stronger existing regime candidate as the final event alarm.",
                target_span=chosen_span,
            )
        )
        return (
            "restore_candidate_span",
            "Secondary review found a stronger event-like candidate in the existing pool and replaced the weaker current final span with that candidate.",
            str(best_supported_non_final.get("candidate_id", "") or ""),
            str(best_supported_non_final.get("candidate_type", "") or ""),
            chosen_span,
            span_actions,
        )

    if final_spans:
        for item in non_final_reviews:
            if item.get("review_vote") != "support":
                continue
            cand_left, cand_right = int(item["candidate_span"][0]), int(item["candidate_span"][1])
            for final_span in final_spans:
                final_left, final_right = int(final_span[0]), int(final_span[1])
                overlaps = not (cand_right < final_left or cand_left > final_right)
                left_gap = abs(cand_left - final_left)
                right_gap = abs(cand_right - final_right)
                if overlaps and left_gap <= 1 and right_gap <= 1 and (left_gap > 0 or right_gap > 0):
                    span_actions.append(
                        _make_span_action(
                            item=item,
                            action="adjust_boundary",
                            reason=f"Reference comparison supports a light boundary adjustment from {final_span} toward {item['candidate_span']}.",
                            target_span=[int(item["candidate_span"][0]), int(item["candidate_span"][1])],
                        )
                    )
                    return (
                        "adjust_final_span",
                        f"Reference comparison supports a light boundary adjustment from {final_span} toward {item['candidate_span']}.",
                        str(item.get("candidate_id", "") or ""),
                        str(item.get("candidate_type", "") or ""),
                        [int(item["candidate_span"][0]), int(item["candidate_span"][1])],
                        span_actions,
                    )

        if any(str(item.get("review_vote", "") or "") == "reject" for item in final_reviews) and any(
            str(item.get("review_vote", "") or "") in {"support", "adjust_boundary"}
            for item in final_reviews
        ):
            return (
                "keep_final_result",
                "Secondary review kept at least one current final span but rejected others, so only the supported current spans should remain.",
                None,
                None,
                None,
                span_actions,
            )

    if not final_spans:
        if best_supported_non_final is not None:
            if pure_latent_window and not _meets_pure_latent_restore_bar(best_supported_non_final):
                return (
                    "keep_final_result",
                    "No current span is reported, and the best latent-only candidate is still too weak for safe restoration.",
                    None,
                    None,
                    None,
                    [],
                )
            chosen = best_supported_non_final
            chosen_span = [int(chosen["candidate_span"][0]), int(chosen["candidate_span"][1])]
            span_actions.append(
                _make_span_action(
                    item=chosen,
                    action="restore",
                    reason=f"Reference comparison supports restoring existing candidate span {chosen_span} from the candidate pool.",
                    target_span=chosen_span,
                )
            )
            return (
                "restore_candidate_span",
                f"Reference comparison supports restoring existing candidate span {chosen_span} from the candidate pool.",
                str(chosen.get("candidate_id", "") or ""),
                str(chosen.get("candidate_type", "") or ""),
                chosen_span,
                span_actions,
            )
        return (
            "keep_final_result",
            "No current span is reported and the reference review does not support restoring any candidate.",
            None,
            None,
            None,
            [],
        )

    supported_non_final = [
        item
        for item in non_final_reviews
        if str(item.get("review_vote", "") or "") == "support"
    ]
    if supported_non_final and not any(
        str(item.get("review_vote", "") or "") in {"support", "adjust_boundary"}
        for item in final_reviews
    ):
        chosen = _choose_best_supported_candidate(supported_non_final)
        if chosen is not None:
            chosen_span = [int(chosen["candidate_span"][0]), int(chosen["candidate_span"][1])]
            for item in final_reviews:
                span_actions.append(
                    _make_span_action(
                        item=item,
                        action="reject",
                        reason=(
                            "Secondary review replaced the current uncertain/rejected final span set with a "
                            "stronger supported existing candidate."
                        ),
                    )
                )
            span_actions.append(
                _make_span_action(
                    item=chosen,
                    action="restore",
                    reason=f"Secondary review elevated supported latent/suppressed candidate span {chosen_span} into the final result.",
                    target_span=chosen_span,
                )
            )
            return (
                "restore_candidate_span",
                f"Secondary review elevated supported existing candidate span {chosen_span} into the final result.",
                str(chosen.get("candidate_id", "") or ""),
                str(chosen.get("candidate_type", "") or ""),
                chosen_span,
                span_actions,
            )

    for item in non_final_reviews:
        if item.get("review_vote") == "adjust_boundary":
            chosen = [int(item["candidate_span"][0]), int(item["candidate_span"][1])]
            span_actions.append(
                _make_span_action(
                    item=item,
                    action="adjust_boundary",
                    reason=f"Reference comparison supports a light boundary adjustment toward candidate span {chosen}.",
                    target_span=chosen,
                )
            )
            return (
                "adjust_final_span",
                f"Reference comparison supports a light boundary adjustment toward candidate span {chosen}.",
                str(item.get("candidate_id", "") or ""),
                str(item.get("candidate_type", "") or ""),
                chosen,
                span_actions,
            )

    return (
        "keep_final_result",
        "Reference comparison does not provide sufficient evidence to overturn the first-stage result.",
        None,
        None,
        None,
        span_actions,
    )


def review_seasonal_reference(
    *,
    kpi_id: str,
    current_csv_path: str,
    window_idx: int,
    current_values: Any,
    observed_mask: List[int],
    candidate_records: Optional[List[Dict[str, Any]]] = None,
    pool_summary: Optional[Dict[str, Any]] = None,
    final_spans: Optional[List[List[int]]] = None,
    raw_verdict_spans: Optional[List[List[int]]] = None,
    suppressed_evidence_spans: Optional[List[List[int]]] = None,
    span_decisions: Optional[List[Dict[str, Any]]] = None,
    observed_ratio_threshold: float = DEFAULT_REFERENCE_OBSERVED_RATIO_THRESHOLD,
    severe_gap_min_points: int = DEFAULT_WINDOW_POINTS // 2,
) -> Dict[str, Any]:
    current_values_arr = np.asarray(current_values, dtype=float)
    if current_values_arr.ndim == 1:
        current_values_arr = current_values_arr.reshape(-1, 1)
    if current_values_arr.ndim != 2 or current_values_arr.shape[1] != 1:
        raise ValueError(f"current_values must be a [T,1] matrix, got shape={current_values_arr.shape}")
    if current_values_arr.shape[0] != int(DEFAULT_WINDOW_POINTS):
        raise ValueError(
            f"current_values must contain exactly {DEFAULT_WINDOW_POINTS} points, got {current_values_arr.shape[0]}"
        )

    observed_mask_arr = np.asarray(observed_mask, dtype=np.int32).reshape(-1)
    if observed_mask_arr.shape[0] != int(DEFAULT_WINDOW_POINTS):
        raise ValueError(
            f"observed_mask must contain exactly {DEFAULT_WINDOW_POINTS} points, got {observed_mask_arr.shape[0]}"
        )

    normalized_final_spans = _normalize_closed_spans(final_spans or [], window_points=DEFAULT_WINDOW_POINTS)
    normalized_raw_spans = _normalize_closed_spans(raw_verdict_spans or [], window_points=DEFAULT_WINDOW_POINTS)
    normalized_suppressed_spans = _normalize_closed_spans(
        suppressed_evidence_spans or [],
        window_points=DEFAULT_WINDOW_POINTS,
    )

    reference_csv_path = get_reference_csv_for_kpi(kpi_id)
    if reference_csv_path is None:
        raise ValueError(f"no reference csv configured for kpi_id={kpi_id}")
    if not reference_csv_path.exists():
        raise FileNotFoundError(f"configured reference csv does not exist: {reference_csv_path}")

    reference_day = _densify_reference_day(_load_reference_day_csv(reference_csv_path))
    reference_values_window, reference_observed_window, reference_preprocess_meta = _preprocess_reference_window(
        reference_day=reference_day,
        window_idx=int(window_idx),
        window_points=int(DEFAULT_WINDOW_POINTS),
    )

    reference_quality = _assess_reference_window_quality(
        reference_csv_path=reference_csv_path,
        reference_window_idx=int(window_idx),
        observed_mask_window=reference_observed_window,
        observed_ratio_threshold=float(observed_ratio_threshold),
        severe_gap_min_points=int(severe_gap_min_points),
    )
    reference_stats = _compute_reference_window_stats(reference_values_window, reference_observed_window)

    candidate_pool, computed_pool_summary = _build_candidate_pool(
        candidate_records=candidate_records,
        final_spans=normalized_final_spans,
        raw_verdict_spans=normalized_raw_spans,
        suppressed_evidence_spans=normalized_suppressed_spans,
        window_points=DEFAULT_WINDOW_POINTS,
    )
    if isinstance(pool_summary, dict):
        merged_pool_summary = {
            **computed_pool_summary,
            **{k: v for k, v in pool_summary.items() if k in computed_pool_summary},
        }
    else:
        merged_pool_summary = computed_pool_summary

    candidate_reviews: List[CandidateReview] = []
    for candidate_record in candidate_pool:
        candidate_reviews.append(
            _candidate_review_against_reference(
                current_values_window=current_values_arr,
                current_observed_mask=observed_mask_arr,
                reference_values_window=reference_values_window,
                reference_observed_mask=reference_observed_window,
                candidate_record=candidate_record,
                reference_window_stats=reference_stats,
                usable_for_override=bool(reference_quality["usable_for_override"]),
                candidate_pool_summary=merged_pool_summary,
            )
        )

    recommendation, summary, recommended_candidate_id, recommended_candidate_type, recommended_span, span_actions = _recommend_from_reviews(
        final_spans=normalized_final_spans,
        candidate_reviews=candidate_reviews,
        usable_for_override=bool(reference_quality["usable_for_override"]),
    )

    return {
        "review_type": "seasonal_reference_review",
        "reference_window_quality": reference_quality,
        "reference_window_stats": reference_stats,
        "candidate_pool_summary": merged_pool_summary,
        "candidate_reviews": candidate_reviews,
        "span_actions": span_actions,
        "review_recommendation": recommendation,
        "recommended_candidate_id": recommended_candidate_id,
        "recommended_candidate_type": recommended_candidate_type,
        "recommended_span": recommended_span,
        "review_summary": summary,
        "details": {
            "kpi_id": str(kpi_id),
            "current_csv_path": str(current_csv_path),
            "window_idx": int(window_idx),
            "reference_preprocess_meta": reference_preprocess_meta,
            "candidate_pool_size": int(len(candidate_pool)),
            "final_span_count": int(len(normalized_final_spans)),
            "raw_verdict_span_count": int(len(normalized_raw_spans)),
            "suppressed_evidence_span_count": int(len(normalized_suppressed_spans)),
            "latent_anchor_candidate_count": int(
                merged_pool_summary.get("candidate_count_latent_anchor", 0)
            ),
            "span_decision_count": int(len(span_decisions or [])),
        },
    }
