from __future__ import annotations

import asyncio
import csv
import copy
import json
import os
import re
import sys
import time
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from mcp_server.config.runtime_defaults import DEFAULT_WINDOW_POINTS
from mcp_server.tool_semantics import (
    PRIMARY_ROUTING_DETECTORS,
    get_tool_semantic,
    tool_is_sustained_body_confirmer,
    tool_prefers_regime_fragment,
    tool_prefers_top_point_fragment,
    tool_requires_body_confirmation,
    tool_is_sustained_anchor_detector,
)
from mcp_server.tools.preprocess.interpolate import pre_resample as _LOCAL_PRE_RESAMPLE

PROMPT_PATH = Path(__file__).resolve().parent / "mcp_server" / "prompts" / "agent_mcp_anomaly_detection.md"

BASE_URL = "https://api.chatanywhere.tech/v1"
MODEL = "gpt-4.1"
DEFAULT_FLATLINE_STD_THRESHOLD = float(os.getenv("KPI_FLATLINE_STD_THRESHOLD", "1e-4"))
DEFAULT_KPI_ROOT = Path(r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s")
DEFAULT_EXPERIMENT_ROOT = Path(r"D:\AIOps\mcp")
DEFAULT_LOG_ROOT = DEFAULT_EXPERIMENT_ROOT / "logs"
DEFAULT_KPI_INTERVAL_SEC = 60
DEFAULT_KPI_DAY_POINTS = 1440
DEFAULT_KPI_TIMEZONE = ZoneInfo("Asia/Shanghai")
DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC = float(os.getenv("KPI_PRE_RESAMPLE_MAX_GAP_SEC", "300"))
DEFAULT_KPI_SEVERE_GAP_MIN_POINTS = int(os.getenv("KPI_SEVERE_GAP_MIN_POINTS", str(DEFAULT_WINDOW_POINTS // 2)))
DEFAULT_KPI_WINDOW_MAX_ATTEMPTS = int(os.getenv("KPI_WINDOW_MAX_ATTEMPTS", "3"))

DEFAULT_KPI_CASES: Dict[str, str] = {
    "02e99bd4f6cfb33f": "2017-05-12",
    "09513ae3e75778a3": "2017-07-15",
    "18fbb1d5a5dc099d": "2017-05-09",
    "1c35dbf57f55f5e4": "2017-06-28",
    "40e25005ff8992bd": "2017-07-26",
    "71595dd7171f4540": "2017-05-23",
    "7c189dd36f048a6c": "2017-04-14",
    "88cf3a776ba00e7c": "2017-04-26",
    "8bef9af9a922e0b3": "2017-05-23",
    "8c892e5525f3e491": "2017-04-05",
    "9bd90500bfd11edb": "2017-05-04",
    "9ee5879409dccef9": "2017-05-24",
    "a40b1df87e3f1c87": "2017-05-11",
    "a5bf5d65261d859a": "2017-05-10",
    "affb01ca2b4f0b45": "2017-05-23",
    "c58bfcbacb2822d1": "2017-07-04",
    "cff6d3c01e6a6bfa": "2017-05-23",
    "da403e4e3f87c9e0": "2017-07-08",
    "e0770391decc44ce": "2017-04-05",
}

WINDOW_GT_MIN_CONTIGUOUS_POINTS = 3


# ============================================================
# Prompt loader
# ============================================================
def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return float(default)
        return float(value)
    except Exception:
        return float(default)


# ============================================================
# Prompt loader
# ============================================================
def _load_system_prompt() -> str:
    fallback = (
        "You are an AI Ops Agent. Call the appropriate tools ONE BY ONE to analyze the data, "
        "and strictly call 'submit_final_verdict' to end the reasoning process."
    )
    try:
        if PROMPT_PATH.exists():
            content = PROMPT_PATH.read_text(encoding="utf-8").strip()
            if content:
                return content
    except Exception as exc:
        print(f"⚠️ Failed to load prompt file {PROMPT_PATH}: {exc}")
    return fallback


# ============================================================
# Final verdict schema
# ============================================================
FINAL_VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis_rationale": {
            "type": "string",
            "description": "Comprehensive sequential reasoning process performed by the LLM.",
        },
        "inferred_anomaly_types": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Inferred anomaly types (e.g., ['outlier_anomaly']).",
        },
        "used_tools_summary": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Tools actually called during this sequential analysis.",
        },
        "evidence_spans": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "integer"},
            },
            "description": "Tool-supported core evidence spans before any label-alignment adjustment. Use dense closed intervals [l, r]. Empty array [] if no formal evidence span exists.",
        },
        "suppressed_evidence_spans": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "integer"},
            },
            "description": "Tool-supported spans that were intentionally suppressed from final reporting after raw-series review. Use dense closed intervals [l, r].",
        },
        "anomalous_spans": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "integer"},
            },
            "description": "A 2D array of anomalous dense-window point intervals, e.g., [[10, 15], [99, 103]]. Indices must strictly be in [0, 119]. Empty array [] if no anomaly.",
        },
        "span_decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "reported_span": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Final reported dense closed interval [l, r].",
                    },
                    "basis_type": {
                        "type": "string",
                        "description": "One of: direct_evidence, shoulder_expansion, top_point_reconstruction, regime_fragment_restoration. For detect_ruptures, use direct_evidence only when the reported span exactly reuses a detector event span; partial segment reuse should be regime_fragment_restoration.",
                    },
                    "anchor_span": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Dense closed interval [l, r] of the tool-supported core span used as the anchor. When restoring only part of a detect_ruptures segment, anchor_span should carry the exact detector event span.",
                    },
                    "anchor_top_point": {
                        "type": "integer",
                        "description": "Dense index of the detector top point used as the anchor for top_point_reconstruction.",
                    },
                    "regime_side": {
                        "type": "string",
                        "description": "When basis_type is regime_fragment_restoration, one of: pre_change, post_change, event_segment.",
                    },
                    "supporting_tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Tools that support this final span.",
                    },
                    "left_observed_extension": {
                        "type": "integer",
                        "description": "How many observed points the final span extends to the left beyond the anchor span.",
                    },
                    "right_observed_extension": {
                        "type": "integer",
                        "description": "How many observed points the final span extends to the right beyond the anchor span.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short explanation of why this span was kept, expanded, or reconstructed.",
                    },
                },
                "required": [
                    "reported_span",
                    "basis_type",
                    "supporting_tools",
                    "reason",
                ],
            },
            "description": "Per-final-span justification records that explain how tool evidence and raw-shape review produced the reported spans.",
        },
    },
    "required": [
        "analysis_rationale",
        "inferred_anomaly_types",
        "used_tools_summary",
        "evidence_spans",
        "anomalous_spans",
        "span_decisions",
    ],
}


# ============================================================
# Utilities
# ============================================================
def _make_empty_final_verdict(
    analysis_rationale: str,
    used_tools_summary: List[str],
    *,
    inferred_anomaly_types: Optional[List[str]] = None,
    evidence_spans: Optional[List[List[int]]] = None,
    suppressed_evidence_spans: Optional[List[List[int]]] = None,
    anomalous_spans: Optional[List[List[int]]] = None,
    span_decisions: Optional[List[Dict[str, Any]]] = None,
    extra_fields: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "analysis_rationale": str(analysis_rationale),
        "inferred_anomaly_types": copy.deepcopy(inferred_anomaly_types or []),
        "used_tools_summary": copy.deepcopy(used_tools_summary),
        "evidence_spans": copy.deepcopy(evidence_spans or []),
        "suppressed_evidence_spans": copy.deepcopy(suppressed_evidence_spans or []),
        "anomalous_spans": copy.deepcopy(anomalous_spans or []),
        "span_decisions": copy.deepcopy(span_decisions or []),
    }
    if extra_fields:
        payload.update(copy.deepcopy(extra_fields))
    return payload


def _compress_top_point(top_point: Any) -> Any:
    if not isinstance(top_point, dict):
        return top_point
    out: Dict[str, Any] = {}
    for key in ["t_index", "score", "z", "timestamp_ms"]:
        if key in top_point:
            out[key] = _compress_payload(top_point[key])
    return out


def _compress_details(details: Any) -> Any:
    if not isinstance(details, dict):
        return details
    allowed_keys = {
        "segment_length_points",
        "changepoint_index",
        "delta",
        "z_threshold",
        "baseline_mode",
        "left_mean",
        "right_mean",
        "reason",
        "input_mode",
        "event_type",
        "detector",
        "duration_points",
        "duration_ms",
    }
    out: Dict[str, Any] = {}
    for key, value in details.items():
        if key in allowed_keys:
            out[key] = _compress_payload(value)
    return out


def _compress_payload(payload: Any) -> Any:
    if isinstance(payload, dict):
        keys_to_drop = {
            "X",
            "X_resampled",
            "residual",
            "features",
            "feature_names",
            "zmax_per_dim",
            "baseline_mu",
            "baseline_sigma",
            "baseline_inv_cov",
            "coef",
            "residual_sigma",
            "tail_mean",
            "z_per_dim",
        }
        out: Dict[str, Any] = {}
        for k, v in payload.items():
            if k in keys_to_drop:
                continue
            if k == "top_point":
                out[k] = _compress_top_point(v)
                continue
            if k == "details":
                out[k] = _compress_details(v)
                continue
            out[k] = _compress_payload(v)
        return out
    if isinstance(payload, list):
        if len(payload) > 10 and all(isinstance(x, (int, float)) for x in payload[:5]):
            return [_compress_payload(x) for x in payload[:5]] + [
                f"... (truncated {len(payload) - 5} numbers to save tokens) ..."
            ]
        return [_compress_payload(item) for item in payload]
    return payload


def _matrix_to_tool_payload(matrix: Any) -> List[List[Optional[float]]]:
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"matrix must be 1D or 2D, got shape={arr.shape}")
    out: List[List[Optional[float]]] = []
    for row in arr:
        out.append([None if not np.isfinite(float(v)) else float(v) for v in row.tolist()])
    return out


def _summarize_matrix_for_trace(matrix: Any) -> Dict[str, Any]:
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    T, N = arr.shape
    flat = arr[:, 0] if N > 0 else np.array([], dtype=float)
    head = [None if not np.isfinite(v) else round(float(v), 3) for v in flat[:3].tolist()]
    tail = [None if not np.isfinite(v) else round(float(v), 3) for v in flat[-3:].tolist()]
    return {
        "shape": [int(T), int(N)],
        "finite_points_dim0": int(np.sum(np.isfinite(flat))) if flat.size else 0,
        "missing_points_dim0": int(np.sum(~np.isfinite(flat))) if flat.size else 0,
        "head_dim0": head,
        "tail_dim0": tail,
    }


def _summarize_timestamps_for_trace(timestamps_ms: Optional[List[int]]) -> Optional[Dict[str, Any]]:
    if timestamps_ms is None:
        return None
    if len(timestamps_ms) == 0:
        return {"length": 0}
    return {
        "length": int(len(timestamps_ms)),
        "start": int(timestamps_ms[0]),
        "end": int(timestamps_ms[-1]),
    }


def _summarize_mask_for_trace(mask: Any) -> Dict[str, Any]:
    arr = np.asarray(mask, dtype=np.int32).reshape(-1)
    return {
        "length": int(arr.shape[0]),
        "observed_points": int(np.sum(arr == 1)),
        "missing_points": int(np.sum(arr == 0)),
        "head": arr[:5].astype(int).tolist(),
        "tail": arr[-5:].astype(int).tolist(),
    }


def _summarize_candidate_records_for_trace(candidate_records: Any) -> Dict[str, Any]:
    records = candidate_records if isinstance(candidate_records, list) else []
    preview: List[Dict[str, Any]] = []
    for item in records[:3]:
        if not isinstance(item, dict):
            continue
        preview.append(
            {
                "candidate_id": item.get("candidate_id"),
                "candidate_type": item.get("candidate_type"),
                "candidate_span": copy.deepcopy(item.get("candidate_span")),
                "anchor_source_tool": item.get("anchor_source_tool"),
                "anchor_top_point": item.get("anchor_top_point"),
                "eligible_review_actions": copy.deepcopy(item.get("eligible_review_actions", [])),
            }
        )
    return {
        "count": int(len(records)),
        "preview": preview,
    }


def _summarize_tool_arguments_for_trace(args: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in args.items():
        if key in {"X", "values", "current_values"}:
            out[key] = _summarize_matrix_for_trace(value)
        elif key in {"timestamps_ms", "target_timestamps_ms"}:
            out[key] = _summarize_timestamps_for_trace(value if isinstance(value, list) else None)
        elif key == "observed_mask":
            out[key] = _summarize_mask_for_trace(value)
        elif key == "candidate_records":
            out[key] = _summarize_candidate_records_for_trace(value)
        elif key == "pool_summary":
            out[key] = copy.deepcopy(value if isinstance(value, dict) else {})
        else:
            out[key] = copy.deepcopy(value)
    return out


def _tool_result_error_message(parsed_result: Any) -> Optional[str]:
    if not isinstance(parsed_result, dict):
        return None
    raw_error = parsed_result.get("error")
    if isinstance(raw_error, str) and raw_error.strip():
        return raw_error.strip()
    result_text = parsed_result.get("result_text")
    if isinstance(result_text, str) and result_text.strip().lower().startswith("error executing tool"):
        return result_text.strip()
    return None


def _trace_has_tool_failure(trace: List[Dict[str, Any]]) -> bool:
    control_flow_errors = {
        "no_tool_call_no_final_verdict",
    }
    non_tool_names = {
        None,
        "submit_final_verdict",
        "submit_final_verdict_recovered_from_content",
    }
    for item in trace:
        if not isinstance(item, dict):
            continue
        if item.get("stage") != "agent_call":
            continue
        tool_name = item.get("tool_name")
        if tool_name in non_tool_names:
            continue
        if _tool_result_error_message(item.get("tool_result")) is not None:
            return True
        raw_error = item.get("error")
        if not isinstance(raw_error, str):
            continue
        error_text = raw_error.strip()
        if not error_text or error_text in control_flow_errors:
            continue
        if error_text.startswith("LLM attempted to override client-owned fields"):
            continue
        if isinstance(item.get("tool_result"), dict) and item["tool_result"].get("protocol_violation"):
            continue
        if error_text:
            return True
    return False


def _extract_secondary_review_from_trace(trace: List[Dict[str, Any]]) -> Dict[str, Any]:
    for item in reversed(trace):
        if not isinstance(item, dict):
            continue
        if item.get("stage") != "agent_call":
            continue
        if item.get("tool_name") != "review_seasonal_reference":
            continue
        result = item.get("tool_result")
        return {
            "called": True,
            "latency_ms": float(item.get("latency_ms", 0.0)),
            "tool_arguments": copy.deepcopy(item.get("tool_arguments", {})),
            "tool_arguments_model": copy.deepcopy(item.get("tool_arguments_model", {})),
            "tool_result": copy.deepcopy(result if isinstance(result, dict) else {"result": result}),
            "error": item.get("error"),
        }
    return {
        "called": False,
        "latency_ms": 0.0,
        "tool_arguments": {},
        "tool_arguments_model": {},
        "tool_result": {},
        "error": None,
    }


def _longest_true_run(mask_1d: np.ndarray) -> int:
    arr = np.asarray(mask_1d, dtype=bool).reshape(-1)
    best = 0
    run = 0
    for flag in arr.tolist():
        if bool(flag):
            run += 1
            best = max(best, run)
        else:
            run = 0
    return int(best)


def _summarize_unknown_profile(unknown_mask_1d: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(unknown_mask_1d, dtype=np.int32).reshape(-1)
    missing_points = int(np.sum(arr == 1))
    length = int(arr.shape[0])
    longest_missing_run = _longest_true_run(arr == 1)
    return {
        "missing_points": missing_points,
        "missing_ratio": float(missing_points / max(1, length)),
        "longest_missing_run": longest_missing_run,
        "starts_with_missing": bool(length > 0 and arr[0] == 1),
        "ends_with_missing": bool(length > 0 and arr[-1] == 1),
        "is_severe_gap": bool(
            longest_missing_run >= DEFAULT_KPI_SEVERE_GAP_MIN_POINTS
            or missing_points >= DEFAULT_KPI_SEVERE_GAP_MIN_POINTS
        ),
    }


def _sanitize_assistant_message_for_history(message_payload: Dict[str, Any]) -> Dict[str, Any]:
    sanitized = copy.deepcopy(message_payload)
    tool_calls = sanitized.get("tool_calls")
    if not isinstance(tool_calls, list):
        return sanitized

    for tool_call in tool_calls:
        if not isinstance(tool_call, dict):
            continue
        fn_block = tool_call.get("function")
        if not isinstance(fn_block, dict):
            continue
        raw_args = fn_block.get("arguments")
        if not isinstance(raw_args, str):
            continue
        try:
            parsed_args = json.loads(raw_args)
        except Exception:
            continue
        for field in [
            "X",
            "values",
            "timestamps_ms",
            "target_timestamps_ms",
            "kpi_id",
            "current_csv_path",
            "window_idx",
            "current_values",
            "observed_mask",
            "candidate_records",
            "pool_summary",
        ]:
            parsed_args.pop(field, None)
        fn_block["arguments"] = json.dumps(parsed_args, ensure_ascii=False)

    return sanitized


def _find_unresolved_tool_call_sequence(messages: List[Dict[str, Any]]) -> Optional[str]:
    i = 0
    total = len(messages)
    while i < total:
        message = messages[i]
        if not isinstance(message, dict):
            i += 1
            continue
        if str(message.get("role", "") or "") != "assistant":
            i += 1
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            i += 1
            continue
        expected = len(tool_calls)
        seen = 0
        j = i + 1
        while j < total and isinstance(messages[j], dict) and str(messages[j].get("role", "") or "") == "tool":
            seen += 1
            j += 1
        if seen < expected:
            return (
                f"assistant message at history index {i} contains {expected} tool_call(s), "
                f"but only {seen} subsequent tool message(s) were found before the next non-tool message."
            )
        i = j
    return None


def _run_client_side_pre_resample_projection(
    *,
    source_timestamps_ms: List[int],
    source_values_payload: List[List[Optional[float]]],
    target_timestamps_ms: List[int],
    expected_shape: Tuple[int, int],
    max_gap_sec: float,
) -> Tuple[Optional[np.ndarray], Dict[str, Any], Optional[str]]:
    try:
        result = _LOCAL_PRE_RESAMPLE(
            timestamps_ms=source_timestamps_ms,
            values=source_values_payload,
            target_timestamps_ms=target_timestamps_ms,
            target_interval_sec=float(DEFAULT_KPI_INTERVAL_SEC),
            max_gap_sec=float(max_gap_sec),
        )
    except Exception as exc:
        return None, {}, f"client-side pre_resample failed: {exc}"

    new_X, _residual_unused, new_ts, preprocess_error = _try_extract_preprocessed_window(result)
    if preprocess_error is not None:
        return None, result, preprocess_error
    if new_X is None:
        return None, result, "client-side pre_resample returned no X"
    if new_X.shape != expected_shape:
        return None, result, f"client-side pre_resample shape mismatch: {new_X.shape} vs {expected_shape}"
    if new_ts is not None and len(new_ts) != expected_shape[0]:
        return None, result, f"client-side pre_resample timestamps length mismatch: {len(new_ts)} vs {expected_shape[0]}"
    return new_X, result, None


def _extract_spans(labels_1d: np.ndarray) -> List[List[int]]:
    arr = np.asarray(labels_1d, dtype=np.int32).reshape(-1)
    spans: List[List[int]] = []
    in_span = False
    start = -1
    for i, val in enumerate(arr.tolist()):
        if val == 1 and not in_span:
            in_span = True
            start = i
        elif val == 0 and in_span:
            in_span = False
            spans.append([start, i - 1])
    if in_span:
        spans.append([start, len(arr) - 1])
    return spans


def _filter_spans_by_min_len(spans: List[List[int]], min_run_points: int = WINDOW_GT_MIN_CONTIGUOUS_POINTS) -> List[List[int]]:
    out: List[List[int]] = []
    for span in spans:
        if not isinstance(span, list) or len(span) < 2:
            continue
        left = int(span[0])
        right = int(span[1])
        if (right - left + 1) >= min_run_points:
            out.append([left, right])
    return out


def _window_has_contiguous_positive_run(labels_1d: np.ndarray, min_run_points: int = WINDOW_GT_MIN_CONTIGUOUS_POINTS) -> bool:
    arr = np.asarray(labels_1d, dtype=np.int32).reshape(-1)
    run = 0
    for val in arr.tolist():
        if int(val) == 1:
            run += 1
            if run >= min_run_points:
                return True
        else:
            run = 0
    return False


def _window_has_valid_selected_dim_positive(label_window_2d: np.ndarray, min_run_points: int = WINDOW_GT_MIN_CONTIGUOUS_POINTS) -> bool:
    arr = np.asarray(label_window_2d, dtype=np.int32)
    if arr.ndim == 1:
        return _window_has_contiguous_positive_run(arr, min_run_points=min_run_points)
    for dim_idx in range(arr.shape[1]):
        if _window_has_contiguous_positive_run(arr[:, dim_idx], min_run_points=min_run_points):
            return True
    return False


def _normalize_predicted_spans_no_merge(
    raw_spans: Any,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Tuple[List[List[int]], List[str]]:
    valid_spans: List[List[int]] = []
    warnings: List[str] = []

    if not isinstance(raw_spans, list):
        return [], ["anomalous_spans is not a list"]

    for idx, span in enumerate(raw_spans):
        if not isinstance(span, list) or len(span) < 2:
            warnings.append(f"span[{idx}] is malformed: {span}")
            continue

        try:
            left = int(span[0])
            right = int(span[1])
        except Exception:
            warnings.append(f"span[{idx}] contains non-integer values: {span}")
            continue

        if left > right:
            warnings.append(f"span[{idx}] has left > right and is discarded: {span}")
            continue

        clipped_left = max(0, left)
        clipped_right = min(window_points - 1, right)

        if clipped_left != left or clipped_right != right:
            warnings.append(
                f"span[{idx}] was clipped from [{left}, {right}] to [{clipped_left}, {clipped_right}] to respect [0, {window_points - 1}]"
            )

        if clipped_left > clipped_right:
            warnings.append(f"span[{idx}] is outside the valid window range and is discarded: {span}")
            continue

        valid_spans.append([clipped_left, clipped_right])

    if not valid_spans:
        return [], warnings

    valid_spans.sort(key=lambda x: (x[0], x[1]))
    return valid_spans, warnings


def _normalize_predicted_spans(
    raw_spans: Any,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Tuple[List[List[int]], List[str]]:
    valid_spans, warnings = _normalize_predicted_spans_no_merge(
        raw_spans,
        window_points=window_points,
    )
    if not valid_spans:
        return [], warnings

    merged: List[List[int]] = [copy.deepcopy(valid_spans[0])]
    for left, right in valid_spans[1:]:
        prev = merged[-1]
        if left <= prev[1] + 1:
            prev[1] = max(prev[1], right)
        else:
            merged.append([left, right])

    return merged, warnings


def _normalize_span_decisions(
    raw_decisions: Any,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    normalized: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if raw_decisions is None:
        return [], []
    if not isinstance(raw_decisions, list):
        return [], ["span_decisions is not a list"]

    for idx, item in enumerate(raw_decisions):
        if not isinstance(item, dict):
            warnings.append(f"span_decisions[{idx}] is not a dict")
            continue

        reported_span_raw = item.get("reported_span")
        reported_span_list, reported_warnings = _normalize_predicted_spans_no_merge(
            [reported_span_raw],
            window_points=window_points,
        )
        if reported_warnings:
            warnings.extend([f"span_decisions[{idx}].reported_span: {w}" for w in reported_warnings])
        if len(reported_span_list) != 1:
            warnings.append(f"span_decisions[{idx}] has invalid reported_span")
            continue

        anchor_span_raw = item.get("anchor_span")
        anchor_span: Optional[List[int]] = None
        if anchor_span_raw is not None:
            anchor_span_list, anchor_warnings = _normalize_predicted_spans_no_merge(
                [anchor_span_raw],
                window_points=window_points,
            )
            if anchor_warnings:
                warnings.extend([f"span_decisions[{idx}].anchor_span: {w}" for w in anchor_warnings])
            if len(anchor_span_list) == 1:
                anchor_span = anchor_span_list[0]
            else:
                warnings.append(f"span_decisions[{idx}] has invalid anchor_span")

        anchor_top_point = item.get("anchor_top_point")
        if anchor_top_point is not None:
            try:
                anchor_top_point = int(anchor_top_point)
            except Exception:
                warnings.append(f"span_decisions[{idx}] has invalid anchor_top_point")
                anchor_top_point = None
            else:
                if not (0 <= int(anchor_top_point) < window_points):
                    warnings.append(f"span_decisions[{idx}] anchor_top_point is outside [0, {window_points - 1}]")
                    anchor_top_point = None

        supporting_tools_raw = item.get("supporting_tools", [])
        supporting_tools: List[str] = []
        if isinstance(supporting_tools_raw, list):
            for tool_name in supporting_tools_raw:
                if isinstance(tool_name, str) and tool_name.strip():
                    supporting_tools.append(tool_name.strip())
        else:
            warnings.append(f"span_decisions[{idx}] supporting_tools is not a list")

        try:
            left_observed_extension = int(item.get("left_observed_extension", 0))
        except Exception:
            left_observed_extension = 0
            warnings.append(f"span_decisions[{idx}] has invalid left_observed_extension")

        try:
            right_observed_extension = int(item.get("right_observed_extension", 0))
        except Exception:
            right_observed_extension = 0
            warnings.append(f"span_decisions[{idx}] has invalid right_observed_extension")

        basis_type = str(item.get("basis_type", "")).strip()
        reason = str(item.get("reason", "")).strip()
        regime_side = item.get("regime_side")
        if isinstance(regime_side, str):
            regime_side = regime_side.strip() or None
        else:
            regime_side = None
        normalized.append(
            {
                "reported_span": reported_span_list[0],
                "basis_type": basis_type,
                "anchor_span": anchor_span,
                "anchor_top_point": anchor_top_point,
                "regime_side": regime_side,
                "supporting_tools": supporting_tools,
                "left_observed_extension": left_observed_extension,
                "right_observed_extension": right_observed_extension,
                "reason": reason,
            }
        )

    return normalized, warnings


def _extract_reported_spans_from_decisions(
    span_decisions: Any,
    *,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> List[List[int]]:
    out: List[List[int]] = []
    seen: set[Tuple[int, int]] = set()
    if not isinstance(span_decisions, list):
        return out
    for item in span_decisions:
        if not isinstance(item, dict):
            continue
        reported_span = item.get("reported_span")
        normalized_spans, _warnings = _normalize_predicted_spans_no_merge(
            [reported_span],
            window_points=window_points,
        )
        if len(normalized_spans) != 1:
            continue
        span = normalized_spans[0]
        span_key = _span_key(span)
        if span_key in seen:
            continue
        seen.add(span_key)
        out.append(span)
    return out


def _strip_client_owned_tool_arguments(args: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    sanitized_args = copy.deepcopy(args if isinstance(args, dict) else {})
    removed_fields: List[str] = []
    for field in [
        "X",
        "values",
        "timestamps_ms",
        "target_timestamps_ms",
        "kpi_id",
        "current_csv_path",
        "window_idx",
        "current_values",
        "observed_mask",
        "candidate_records",
        "pool_summary",
    ]:
        if field in sanitized_args:
            removed_fields.append(field)
            sanitized_args.pop(field, None)
    return sanitized_args, removed_fields


def _resolve_candidate_layer_spans(
    spans: Any,
    span_decisions: Any,
    *,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> List[List[int]]:
    decision_spans = _extract_reported_spans_from_decisions(
        span_decisions,
        window_points=window_points,
    )
    if decision_spans:
        return decision_spans
    normalized_spans, _warnings = _normalize_predicted_spans_no_merge(
        spans,
        window_points=window_points,
    )
    return normalized_spans


def _normalize_event_span(
    raw_span: Any,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Optional[List[int]]:
    if not isinstance(raw_span, dict):
        return None
    try:
        start = int(raw_span.get("start"))
        end = int(raw_span.get("end"))
    except Exception:
        return None
    closed = [start, end - 1]
    normalized, _warnings = _normalize_predicted_spans_no_merge([closed], window_points=window_points)
    if len(normalized) != 1:
        return None
    return normalized[0]


def _span_key(span: List[int]) -> Tuple[int, int]:
    return (int(span[0]), int(span[1]))


def _extract_tool_evidence_catalog(
    trace: List[Dict[str, Any]],
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Dict[str, Any]:
    event_records: List[Dict[str, Any]] = []
    top_points: List[Dict[str, Any]] = []
    tool_names: List[str] = []

    for item in trace:
        if not isinstance(item, dict):
            continue
        if item.get("stage") != "agent_call":
            continue
        tool_name = item.get("tool_name")
        if isinstance(tool_name, str) and tool_name:
            tool_names.append(tool_name)
        tool_result = item.get("tool_result")
        if not isinstance(tool_result, dict):
            continue

        result_top_point = tool_result.get("top_point")
        if isinstance(result_top_point, dict):
            t_index = result_top_point.get("t_index")
            try:
                if t_index is not None:
                    top_points.append(
                        {
                            "tool_name": tool_name,
                            "t_index": int(t_index),
                            "score": result_top_point.get("score"),
                            "z": result_top_point.get("z"),
                        }
                    )
            except Exception:
                pass

        events = tool_result.get("events")
        if not isinstance(events, list):
            continue
        for event in events:
            if not isinstance(event, dict):
                continue
            event_span = _normalize_event_span(event.get("span"), window_points=window_points)
            event_top_point = event.get("top_point")
            event_top_index: Optional[int] = None
            if isinstance(event_top_point, dict):
                try:
                    if event_top_point.get("t_index") is not None:
                        event_top_index = int(event_top_point.get("t_index"))
                        top_points.append(
                            {
                                "tool_name": tool_name,
                                "t_index": event_top_index,
                                "score": event_top_point.get("score"),
                                "z": event_top_point.get("z"),
                            }
                        )
                except Exception:
                    event_top_index = None
            event_records.append(
                {
                    "tool_name": tool_name,
                    "span": event_span,
                    "top_point_index": event_top_index,
                    "event_type": event.get("event_type"),
                    "score": event.get("score"),
                    "details": event.get("details") if isinstance(event.get("details"), dict) else {},
                }
            )

    filtered_top_points: List[Dict[str, Any]] = []
    per_tool_candidates: Dict[str, List[Dict[str, Any]]] = {}
    seen_top_points: set[Tuple[str, int]] = set()
    for record in top_points:
        if not isinstance(record, dict):
            continue
        tool_name = str(record.get("tool_name", "") or "").strip()
        if not tool_name:
            continue
        try:
            t_index = int(record.get("t_index"))
        except Exception:
            continue
        dedupe_key = (tool_name, int(t_index))
        if dedupe_key in seen_top_points:
            continue
        seen_top_points.add(dedupe_key)
        per_tool_candidates.setdefault(tool_name, []).append(
            {
                "tool_name": tool_name,
                "t_index": int(t_index),
                "score": record.get("score"),
                "z": record.get("z"),
            }
        )

    for tool_name, records in per_tool_candidates.items():
        semantic = get_tool_semantic(tool_name) or {}
        max_candidates = int(semantic.get("max_candidates_per_window", 4) or 4)
        ranked_records = sorted(
            records,
            key=lambda item: (
                -float(item.get("score") or item.get("z") or 0.0),
                int(item.get("t_index") or 0),
            ),
        )
        for rank, record in enumerate(ranked_records[:max_candidates]):
            enriched = dict(record)
            enriched["top_point_rank"] = int(rank)
            filtered_top_points.append(enriched)
    top_points = filtered_top_points

    filtered_event_records: List[Dict[str, Any]] = []
    per_tool_event_candidates: Dict[str, List[Dict[str, Any]]] = {}
    seen_event_keys: set[Tuple[str, int, int]] = set()
    for event in event_records:
        if not isinstance(event, dict):
            continue
        tool_name = str(event.get("tool_name", "") or "").strip()
        span = event.get("span")
        if not tool_name or not isinstance(span, list) or len(span) < 2:
            continue
        event_key = (tool_name, int(span[0]), int(span[1]))
        if event_key in seen_event_keys:
            continue
        seen_event_keys.add(event_key)
        per_tool_event_candidates.setdefault(tool_name, []).append(event)
    for tool_name, records in per_tool_event_candidates.items():
        semantic = get_tool_semantic(tool_name) or {}
        max_candidates = int(semantic.get("max_candidates_per_window", 4) or 4)
        ranked_records = sorted(
            records,
            key=lambda item: (
                -float(item.get("score") or 0.0),
                int((item.get("span") or [0, 0])[0]),
            ),
        )
        filtered_event_records.extend(ranked_records[:max_candidates])
    event_records = filtered_event_records

    exact_event_spans: List[List[int]] = []
    seen_spans = set()
    for event in event_records:
        span = event.get("span")
        if not isinstance(span, list) or len(span) < 2:
            continue
        key = _span_key(span)
        if key in seen_spans:
            continue
        seen_spans.add(key)
        exact_event_spans.append([int(span[0]), int(span[1])])

    return {
        "event_records": event_records,
        "exact_event_spans": exact_event_spans,
        "top_points": top_points,
        "tool_names": sorted({name for name in tool_names if isinstance(name, str) and name}),
    }


def _count_observed_points_between(
    observed_mask_dense: np.ndarray,
    left: int,
    right: int,
) -> int:
    arr = np.asarray(observed_mask_dense, dtype=np.int32).reshape(-1)
    if left > right:
        return 0
    left = max(0, int(left))
    right = min(int(arr.shape[0]) - 1, int(right))
    if left > right:
        return 0
    return int(np.sum(arr[left : right + 1] == 1))


def _previous_observed_index(observed_mask_dense: np.ndarray, start_idx: int) -> Optional[int]:
    arr = np.asarray(observed_mask_dense, dtype=np.int32).reshape(-1)
    idx = int(start_idx)
    while idx >= 0:
        if int(arr[idx]) == 1:
            return idx
        idx -= 1
    return None


def _next_observed_index(observed_mask_dense: np.ndarray, start_idx: int) -> Optional[int]:
    arr = np.asarray(observed_mask_dense, dtype=np.int32).reshape(-1)
    idx = int(start_idx)
    while idx < int(arr.shape[0]):
        if int(arr[idx]) == 1:
            return idx
        idx += 1
    return None


def _observed_indices_within_span(
    observed_mask_dense: np.ndarray,
    left: int,
    right: int,
) -> List[int]:
    arr = np.asarray(observed_mask_dense, dtype=np.int32).reshape(-1)
    left = max(0, int(left))
    right = min(int(arr.shape[0]) - 1, int(right))
    if left > right:
        return []
    return [idx for idx in range(left, right + 1) if int(arr[idx]) == 1]


def _clip_span_to_anchor_budget(
    span: List[int],
    observed_mask_dense: np.ndarray,
    *,
    anchor_idx: int,
    min_observed: int,
    max_observed: int,
    prefer_post: bool = False,
) -> Optional[List[int]]:
    observed_indices = _observed_indices_within_span(observed_mask_dense, int(span[0]), int(span[1]))
    if len(observed_indices) < int(min_observed):
        return None
    if len(observed_indices) <= int(max_observed):
        return [int(span[0]), int(span[1])]

    anchor_idx = int(anchor_idx)
    if prefer_post:
        anchor_pos = next((idx for idx, value in enumerate(observed_indices) if int(value) >= anchor_idx), None)
        if anchor_pos is None:
            anchor_pos = min(range(len(observed_indices)), key=lambda idx: abs(int(observed_indices[idx]) - anchor_idx))
        left_budget = max(2, int(max_observed) // 3)
        right_budget = max(1, int(max_observed) - left_budget - 1)
    else:
        anchor_pos = min(range(len(observed_indices)), key=lambda idx: abs(int(observed_indices[idx]) - anchor_idx))
        left_budget = int(max_observed) // 2
        right_budget = max(1, int(max_observed) - left_budget - 1)

    start_pos = max(0, int(anchor_pos) - int(left_budget))
    end_pos = min(len(observed_indices) - 1, int(anchor_pos) + int(right_budget))

    while (end_pos - start_pos + 1) < int(min_observed):
        expanded = False
        if end_pos < len(observed_indices) - 1:
            end_pos += 1
            expanded = True
        if (end_pos - start_pos + 1) >= int(min_observed):
            break
        if start_pos > 0:
            start_pos -= 1
            expanded = True
        if not expanded:
            break

    clipped_span = [int(observed_indices[start_pos]), int(observed_indices[end_pos])]
    if _count_observed_points_between(observed_mask_dense, clipped_span[0], clipped_span[1]) < int(min_observed):
        return None
    return clipped_span


def _post_anchor_ratio_within_span(
    observed_mask_dense: np.ndarray,
    span: List[int],
    *,
    anchor_idx: int,
) -> float:
    observed_indices = _observed_indices_within_span(observed_mask_dense, int(span[0]), int(span[1]))
    if not observed_indices:
        return 0.0
    post_count = sum(1 for idx in observed_indices if int(idx) >= int(anchor_idx))
    return float(post_count / max(len(observed_indices), 1))


def _ensure_post_anchor_majority(
    span: List[int],
    observed_mask_dense: np.ndarray,
    *,
    anchor_idx: int,
    min_observed: int,
    max_observed: int,
    required_ratio: float = 0.6,
) -> Optional[List[int]]:
    observed_indices = _observed_indices_within_span(observed_mask_dense, int(span[0]), int(span[1]))
    if len(observed_indices) < int(min_observed):
        return None
    ratio = _post_anchor_ratio_within_span(observed_mask_dense, span, anchor_idx=anchor_idx)
    if ratio >= float(required_ratio):
        return [int(span[0]), int(span[1])]

    post_indices = [idx for idx in observed_indices if int(idx) >= int(anchor_idx)]
    if len(post_indices) < int(min_observed):
        return [int(span[0]), int(span[1])]

    clipped_post = post_indices[: int(max_observed)]
    tightened_span = [int(clipped_post[0]), int(clipped_post[-1])]
    if _count_observed_points_between(observed_mask_dense, tightened_span[0], tightened_span[1]) < int(min_observed):
        return None
    return tightened_span


def _estimate_observed_diff_scale(values_dense: np.ndarray, observed_mask_dense: np.ndarray) -> float:
    values = np.asarray(values_dense, dtype=float).reshape(-1)
    observed = np.asarray(observed_mask_dense, dtype=np.int32).reshape(-1) == 1
    obs_values = values[observed & np.isfinite(values)]
    if obs_values.size < 3:
        return 1.0
    diffs = np.abs(np.diff(obs_values))
    finite_diffs = diffs[np.isfinite(diffs)]
    if finite_diffs.size == 0:
        return 1.0
    scale = float(np.nanmedian(finite_diffs))
    return max(scale, 1.0)


def _estimate_observed_diff_scale_soft(values_dense: np.ndarray, observed_mask_dense: np.ndarray) -> float:
    values = np.asarray(values_dense, dtype=float).reshape(-1)
    observed = np.asarray(observed_mask_dense, dtype=np.int32).reshape(-1) == 1
    obs_values = values[observed & np.isfinite(values)]
    if obs_values.size < 3:
        return 1e-3
    diffs = np.abs(np.diff(obs_values))
    finite_diffs = diffs[np.isfinite(diffs)]
    if finite_diffs.size == 0:
        return 1e-3
    scale = float(np.nanmedian(finite_diffs))
    return max(scale, 1e-3)


def _estimate_observed_level_scale_soft(values_dense: np.ndarray, observed_mask_dense: np.ndarray) -> float:
    values = np.asarray(values_dense, dtype=float).reshape(-1)
    observed = np.asarray(observed_mask_dense, dtype=np.int32).reshape(-1) == 1
    obs_values = values[observed & np.isfinite(values)]
    if obs_values.size == 0:
        return 1e-3
    q10 = float(np.nanpercentile(obs_values, 10))
    q90 = float(np.nanpercentile(obs_values, 90))
    median = float(np.nanmedian(obs_values))
    std = float(np.nanstd(obs_values))
    return max(abs(q90 - q10), abs(median) * 0.1, std, 1e-3)


def _estimate_local_observed_baseline(
    values_dense: np.ndarray,
    observed_mask_dense: np.ndarray,
    anchor_idx: int,
    radius: int = 8,
) -> Optional[float]:
    values = np.asarray(values_dense, dtype=float).reshape(-1)
    observed = np.asarray(observed_mask_dense, dtype=np.int32).reshape(-1) == 1
    anchor_idx = int(anchor_idx)
    left = max(0, anchor_idx - int(radius))
    right = min(int(values.shape[0]) - 1, anchor_idx + int(radius))
    local_values: List[float] = []
    for idx in range(left, right + 1):
        if idx == anchor_idx:
            continue
        if not bool(observed[idx]) or not np.isfinite(values[idx]):
            continue
        local_values.append(float(values[idx]))
    if not local_values:
        return None
    return float(np.median(np.asarray(local_values, dtype=float)))


def _lookup_event_record_by_span(
    evidence_catalog: Dict[str, Any],
    span: List[int],
) -> Optional[Dict[str, Any]]:
    target_key = _span_key(span)
    for record in evidence_catalog.get("event_records", []):
        if not isinstance(record, dict):
            continue
        record_span = record.get("span")
        if not isinstance(record_span, list) or len(record_span) < 2:
            continue
        if _span_key(record_span) == target_key:
            return record
    return None


def _span_overlap_size(left_span: List[int], right_span: List[int]) -> int:
    left = max(int(left_span[0]), int(right_span[0]))
    right = min(int(left_span[1]), int(right_span[1]))
    if left > right:
        return 0
    return int(right - left + 1)


def _lookup_event_record_by_semantic_anchor(
    evidence_catalog: Dict[str, Any],
    span: List[int],
    *,
    supporting_tools: Optional[List[str]] = None,
    anchor_top_point: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    target_key = _span_key(span)
    allowed_tools = {
        str(tool_name).strip()
        for tool_name in (supporting_tools or [])
        if isinstance(tool_name, str) and str(tool_name).strip()
    }
    best_match: Optional[Dict[str, Any]] = None
    best_overlap = 0

    for record in evidence_catalog.get("event_records", []):
        if not isinstance(record, dict):
            continue
        record_span = record.get("span")
        if not isinstance(record_span, list) or len(record_span) < 2:
            continue
        record_tool = str(record.get("tool_name", "")).strip()
        if allowed_tools and record_tool and record_tool not in allowed_tools:
            continue
        if _span_key(record_span) == target_key:
            return record
        overlap = _span_overlap_size(record_span, span)
        if overlap <= 0:
            continue
        if anchor_top_point is not None:
            record_top_point = record.get("top_point_index")
            try:
                if record_top_point is not None and int(record_top_point) == int(anchor_top_point):
                    return record
            except Exception:
                pass
        if overlap > best_overlap:
            best_overlap = overlap
            best_match = record

    if best_match is not None:
        return best_match

    if anchor_top_point is not None:
        top_point_record = _lookup_top_point_record(
            evidence_catalog,
            int(anchor_top_point),
            next(iter(allowed_tools), None) if allowed_tools else None,
        )
        if isinstance(top_point_record, dict):
            return {
                "tool_name": top_point_record.get("tool_name"),
                "span": [int(span[0]), int(span[1])],
                "top_point_index": int(anchor_top_point),
                "event_type": None,
                "score": top_point_record.get("score"),
            }

    if allowed_tools:
        for tool_name in allowed_tools:
            for top_point_record in evidence_catalog.get("top_points", []):
                if not isinstance(top_point_record, dict):
                    continue
                if str(top_point_record.get("tool_name", "")).strip() != tool_name:
                    continue
                try:
                    top_idx = int(top_point_record.get("t_index"))
                except Exception:
                    continue
                if int(span[0]) <= top_idx <= int(span[1]):
                    return {
                        "tool_name": tool_name,
                        "span": [int(span[0]), int(span[1])],
                        "top_point_index": top_idx,
                        "event_type": None,
                        "score": top_point_record.get("score"),
                    }

    return None


def _lookup_event_record_by_exact_anchor(
    evidence_catalog: Dict[str, Any],
    span: List[int],
    *,
    supporting_tools: Optional[List[str]] = None,
    anchor_top_point: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    target_key = _span_key(span)
    allowed_tools = {
        str(tool_name).strip()
        for tool_name in (supporting_tools or [])
        if isinstance(tool_name, str) and str(tool_name).strip()
    }
    for record in evidence_catalog.get("event_records", []):
        if not isinstance(record, dict):
            continue
        record_span = record.get("span")
        if not isinstance(record_span, list) or len(record_span) < 2:
            continue
        if _span_key(record_span) != target_key:
            continue
        record_tool = str(record.get("tool_name", "")).strip()
        if allowed_tools and record_tool and record_tool not in allowed_tools:
            continue
        if anchor_top_point is not None:
            try:
                record_top_point = record.get("top_point_index")
                if record_top_point is not None and int(record_top_point) != int(anchor_top_point):
                    continue
            except Exception:
                continue
        return record
    return None


def _lookup_nearest_event_record_by_tool_span(
    evidence_catalog: Dict[str, Any],
    span: List[int],
    *,
    supporting_tools: Optional[List[str]] = None,
    anchor_top_point: Optional[int] = None,
    max_gap_points: int = 8,
) -> Optional[Dict[str, Any]]:
    allowed_tools = {
        str(tool_name).strip()
        for tool_name in (supporting_tools or [])
        if isinstance(tool_name, str) and str(tool_name).strip()
    }
    target_left, target_right = int(span[0]), int(span[1])
    best_record: Optional[Dict[str, Any]] = None
    best_key: Optional[Tuple[int, int, int, int]] = None

    for record in evidence_catalog.get("event_records", []):
        if not isinstance(record, dict):
            continue
        record_span = record.get("span")
        if not isinstance(record_span, list) or len(record_span) < 2:
            continue
        record_tool = str(record.get("tool_name", "")).strip()
        if allowed_tools and record_tool and record_tool not in allowed_tools:
            continue
        try:
            record_left = int(record_span[0])
            record_right = int(record_span[1])
        except Exception:
            continue
        overlap = _span_overlap_size([target_left, target_right], [record_left, record_right])
        gap = 0 if overlap > 0 else min(abs(target_left - record_right), abs(record_left - target_right))
        if gap > int(max_gap_points):
            continue
        top_point_bonus = 1
        if anchor_top_point is not None:
            try:
                record_top_point = record.get("top_point_index")
                if record_top_point is not None and int(record_top_point) == int(anchor_top_point):
                    top_point_bonus = 0
            except Exception:
                pass
        boundary_delta = abs(target_left - record_left) + abs(target_right - record_right)
        candidate_key = (-int(overlap), int(gap), int(top_point_bonus), int(boundary_delta))
        if best_key is None or candidate_key < best_key:
            best_key = candidate_key
            best_record = record
    return best_record


def _resolve_detect_ruptures_exact_anchor_record(
    evidence_catalog: Dict[str, Any],
    *,
    reported_span: Optional[List[int]],
    anchor_span: Optional[List[int]] = None,
    supporting_tools: Optional[List[str]] = None,
    anchor_top_point: Optional[int] = None,
    max_gap_points: int = 8,
) -> Optional[Dict[str, Any]]:
    allowed_tools = [
        str(tool_name).strip()
        for tool_name in (supporting_tools or [])
        if isinstance(tool_name, str) and str(tool_name).strip()
    ]
    if "detect_ruptures" not in allowed_tools:
        allowed_tools.append("detect_ruptures")

    probe_spans: List[List[int]] = []
    for candidate_span in (anchor_span, reported_span):
        if not (isinstance(candidate_span, list) and len(candidate_span) >= 2):
            continue
        normalized_candidate = [int(candidate_span[0]), int(candidate_span[1])]
        if _span_key(normalized_candidate) not in {_span_key(span) for span in probe_spans}:
            probe_spans.append(normalized_candidate)

    if not probe_spans:
        return None

    for probe_span in probe_spans:
        exact_record = _lookup_event_record_by_exact_anchor(
            evidence_catalog,
            probe_span,
            supporting_tools=allowed_tools,
            anchor_top_point=anchor_top_point,
        )
        if exact_record is not None:
            return exact_record

    for probe_span in probe_spans:
        semantic_record = _lookup_event_record_by_semantic_anchor(
            evidence_catalog,
            probe_span,
            supporting_tools=allowed_tools,
            anchor_top_point=anchor_top_point,
        )
        if not isinstance(semantic_record, dict):
            continue
        semantic_span = semantic_record.get("span")
        if not (isinstance(semantic_span, list) and len(semantic_span) >= 2):
            continue
        exact_record = _lookup_event_record_by_exact_anchor(
            evidence_catalog,
            [int(semantic_span[0]), int(semantic_span[1])],
            supporting_tools=allowed_tools,
            anchor_top_point=anchor_top_point,
        )
        if exact_record is not None:
            return exact_record

    for probe_span in probe_spans:
        nearest_record = _lookup_nearest_event_record_by_tool_span(
            evidence_catalog,
            probe_span,
            supporting_tools=allowed_tools,
            anchor_top_point=anchor_top_point,
            max_gap_points=max_gap_points,
        )
        if not isinstance(nearest_record, dict):
            continue
        nearest_span = nearest_record.get("span")
        if not (isinstance(nearest_span, list) and len(nearest_span) >= 2):
            continue
        exact_record = _lookup_event_record_by_exact_anchor(
            evidence_catalog,
            [int(nearest_span[0]), int(nearest_span[1])],
            supporting_tools=allowed_tools,
            anchor_top_point=anchor_top_point,
        )
        if exact_record is not None:
            return exact_record

    return None


def _lookup_top_point_record(
    evidence_catalog: Dict[str, Any],
    top_point_index: int,
    tool_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    for record in evidence_catalog.get("top_points", []):
        if not isinstance(record, dict):
            continue
        if record.get("t_index") is None:
            continue
        try:
            record_idx = int(record.get("t_index"))
        except Exception:
            continue
        if record_idx != int(top_point_index):
            continue
        record_tool_name = str(record.get("tool_name", "")).strip()
        if tool_name and record_tool_name and record_tool_name != str(tool_name):
            continue
        return record
    return None


def _get_primary_detect_ruptures_anchor_hint(
    evidence_catalog: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    best_event: Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]] = None
    for record in evidence_catalog.get("event_records", []):
        if not isinstance(record, dict):
            continue
        if str(record.get("tool_name", "") or "").strip() != "detect_ruptures":
            continue
        span = record.get("span")
        if not (isinstance(span, list) and len(span) >= 2):
            continue
        try:
            normalized_span = [int(span[0]), int(span[1])]
        except Exception:
            continue
        details = record.get("details") if isinstance(record.get("details"), dict) else {}
        top_point_index = record.get("top_point_index")
        try:
            top_point_index = int(top_point_index) if top_point_index is not None else int(
                (normalized_span[0] + normalized_span[1]) // 2
            )
        except Exception:
            top_point_index = int((normalized_span[0] + normalized_span[1]) // 2)
        is_dominant = bool(details.get("is_dominant_event"))
        dominance_ratio = _safe_float(details.get("dominance_ratio"))
        primary_score = _safe_float(record.get("score"))
        ranking = (
            0 if is_dominant else 1,
            -dominance_ratio,
            -primary_score,
            int(max(1, normalized_span[1] - normalized_span[0] + 1)),
        )
        payload = {
            "anchor_span": normalized_span,
            "anchor_top_point": int(top_point_index),
            "is_dominant_event": is_dominant,
            "dominance_ratio": dominance_ratio,
            "primary_score": primary_score,
        }
        if best_event is None or ranking < best_event[0]:
            best_event = (ranking, payload)
    if best_event is not None:
        return best_event[1]

    best_top_point: Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]] = None
    for record in evidence_catalog.get("top_points", []):
        if not isinstance(record, dict):
            continue
        if str(record.get("tool_name", "") or "").strip() != "detect_ruptures":
            continue
        try:
            top_point_index = int(record.get("t_index"))
        except Exception:
            continue
        ranking = (
            int(record.get("top_point_rank") or 999),
            -_safe_float(record.get("score")),
        )
        payload = {
            "anchor_span": [int(top_point_index), int(top_point_index)],
            "anchor_top_point": int(top_point_index),
            "is_dominant_event": int(record.get("top_point_rank") or 999) == 0,
            "dominance_ratio": 0.0,
            "primary_score": _safe_float(record.get("score")),
        }
        if best_top_point is None or ranking < best_top_point[0]:
            best_top_point = (ranking, payload)
    return best_top_point[1] if best_top_point is not None else None


def _get_primary_detect_ruptures_anchor_hint_from_candidates(
    candidate_records: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    best_candidate: Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]] = None
    type_rank = {
        "final_reported_span": 0,
        "raw_verdict_span": 1,
        "suppressed_formal_span": 2,
        "regime_fragment_candidate": 3,
    }
    for item in candidate_records:
        if not isinstance(item, dict):
            continue
        if str(item.get("anchor_source_tool", "") or "").strip() != "detect_ruptures":
            continue
        span = item.get("anchor_span") if isinstance(item.get("anchor_span"), list) else item.get("candidate_span")
        if not (isinstance(span, list) and len(span) >= 2):
            continue
        try:
            normalized_span = [int(span[0]), int(span[1])]
        except Exception:
            continue
        anchor_top_point = item.get("anchor_top_point")
        try:
            anchor_top_point = (
                int(anchor_top_point)
                if anchor_top_point is not None
                else int((normalized_span[0] + normalized_span[1]) // 2)
            )
        except Exception:
            anchor_top_point = int((normalized_span[0] + normalized_span[1]) // 2)
        support_strength = item.get("support_strength") if isinstance(item.get("support_strength"), dict) else {}
        ranking = (
            type_rank.get(str(item.get("candidate_type", "") or ""), 99),
            0 if bool(support_strength.get("is_dominant_event")) else 1,
            -_safe_float(support_strength.get("dominance_ratio")),
            -_safe_float(support_strength.get("primary_score")),
            int(max(1, normalized_span[1] - normalized_span[0] + 1)),
        )
        payload = {
            "anchor_span": normalized_span,
            "anchor_top_point": int(anchor_top_point),
            "is_dominant_event": bool(support_strength.get("is_dominant_event")) if support_strength.get("is_dominant_event") is not None else None,
            "dominance_ratio": _safe_float(support_strength.get("dominance_ratio")),
            "primary_score": _safe_float(support_strength.get("primary_score")),
        }
        if best_candidate is None or ranking < best_candidate[0]:
            best_candidate = (ranking, payload)
    return best_candidate[1] if best_candidate is not None else None


def _make_candidate_record(
    *,
    candidate_id: str,
    candidate_type: str,
    candidate_span: List[int],
    candidate_source_level: str,
    anchor_kind: str,
    anchor_source_tool: str,
    anchor_span: Optional[List[int]],
    anchor_top_point: Optional[int],
    supporting_tools: List[str],
    basis_type: Optional[str],
    support_strength: Dict[str, Any],
    observed_support_count: int,
    eligible_review_actions: List[str],
    support_reason: str,
    review_priority: int,
    origin_turn: Optional[int] = None,
    origin_trace_stage: Optional[str] = "agent_call",
    regime_side: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "candidate_id": str(candidate_id),
        "candidate_type": str(candidate_type),
        "candidate_span": [int(candidate_span[0]), int(candidate_span[1])],
        "candidate_source_level": str(candidate_source_level),
        "anchor_kind": str(anchor_kind),
        "anchor_source_tool": str(anchor_source_tool),
        "anchor_span": [int(anchor_span[0]), int(anchor_span[1])] if anchor_span else None,
        "anchor_top_point": int(anchor_top_point) if anchor_top_point is not None else None,
        "supporting_tools": [str(tool_name) for tool_name in supporting_tools if str(tool_name).strip()],
        "basis_type": str(basis_type) if isinstance(basis_type, str) and basis_type.strip() else None,
        "support_strength": copy.deepcopy(support_strength),
        "observed_support_count": int(observed_support_count),
        "eligible_review_actions": [str(action) for action in eligible_review_actions if str(action).strip()],
        "origin_turn": int(origin_turn) if origin_turn is not None else None,
        "origin_trace_stage": origin_trace_stage,
        "support_reason": str(support_reason),
        "review_priority": int(review_priority),
        "regime_side": str(regime_side).strip() if isinstance(regime_side, str) and str(regime_side).strip() else None,
    }


def _build_detection_allowed_tool_names(
    *,
    turn_idx: int,
    review_turn_idx: Optional[int],
) -> set[str]:
    """
    Conservative detector routing policy.
    - Detection turns before review: primary routing detectors only.
    - Second-round cross-validation remains conservative, but no legacy detectors remain in the framework.
    """
    allowed_names = set(PRIMARY_ROUTING_DETECTORS)
    allowed_names.add("classify_anomaly_event")
    return allowed_names


def _build_top_point_fragment_candidate(
    *,
    top_point_record: Dict[str, Any],
    values_window: np.ndarray,
    observed_mask_window: np.ndarray,
    existing_span_keys: set[Tuple[int, int]],
    existing_anchor_keys: set[Tuple[str, int]],
    evidence_catalog: Dict[str, Any],
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Optional[Dict[str, Any]]:
    tool_name = str(top_point_record.get("tool_name", "") or "")
    if not tool_prefers_top_point_fragment(tool_name):
        return None
    try:
        anchor_idx = int(top_point_record.get("t_index"))
    except Exception:
        return None
    if not (0 <= anchor_idx < int(window_points)):
        return None
    if tool_name == "detect_matrix_profile" and (anchor_idx < 2 or anchor_idx > int(window_points) - 3):
        return None
    if (tool_name, anchor_idx) in existing_anchor_keys:
        return None

    values = np.asarray(values_window, dtype=float).reshape(-1)
    observed = np.asarray(observed_mask_window, dtype=np.int32).reshape(-1)
    if not np.isfinite(values[anchor_idx]) or int(observed[anchor_idx]) != 1:
        return None

    for event_record in evidence_catalog.get("event_records", []):
        if not isinstance(event_record, dict):
            continue
        event_top_point = event_record.get("top_point_index")
        try:
            if event_top_point is None or int(event_top_point) != anchor_idx:
                continue
        except Exception:
            continue
        event_span = event_record.get("span")
        if isinstance(event_span, list) and len(event_span) >= 2:
            return None

    score_value = top_point_record.get("z")
    if score_value is None:
        score_value = top_point_record.get("score")
    try:
        score_value = float(score_value)
    except Exception:
        return None
    min_score = 10.0 if tool_name == "detect_zscore" else 6.0
    if abs(float(score_value)) < min_score:
        return None

    diff_scale = _estimate_observed_diff_scale(values, observed)
    hard_jump = max(4.0 * diff_scale, 400.0) if tool_name == "detect_zscore" else max(3.75 * diff_scale, 300.0)
    baseline = _estimate_local_observed_baseline(values, observed, anchor_idx)
    if baseline is None:
        return None
    anchor_deviation = abs(float(values[anchor_idx]) - float(baseline))
    deviation_floor = max(5.0 * diff_scale, 600.0) if tool_name == "detect_zscore" else max(4.25 * diff_scale, 360.0)
    if anchor_deviation < deviation_floor:
        return None

    prev_idx = _previous_observed_index(observed, anchor_idx - 1)
    next_idx = _next_observed_index(observed, anchor_idx + 1)
    if prev_idx is None or next_idx is None:
        return None
    if not np.isfinite(values[prev_idx]) or not np.isfinite(values[next_idx]):
        return None
    if abs(float(values[anchor_idx] - values[prev_idx])) < hard_jump:
        return None
    if abs(float(values[next_idx] - values[anchor_idx])) < hard_jump:
        return None

    left = int(prev_idx)
    right = int(next_idx)
    next2_idx = _next_observed_index(observed, next_idx + 1)
    if next2_idx is not None and np.isfinite(values[next2_idx]):
        first_recovery = float(values[next_idx] - values[anchor_idx])
        second_recovery = float(values[next2_idx] - values[next_idx])
        if (
            first_recovery != 0.0
            and second_recovery != 0.0
            and np.sign(first_recovery) == np.sign(second_recovery)
            and abs(second_recovery) >= max(2.5 * diff_scale, 400.0)
        ):
            right = int(next2_idx)

    span = [int(left), int(right)]
    normalized_spans, _warnings = _normalize_predicted_spans_no_merge([span], window_points=window_points)
    if len(normalized_spans) != 1:
        return None
    span = normalized_spans[0]
    span_key = _span_key(span)
    if span_key in existing_span_keys:
        return None

    observed_support_count = _count_observed_points_between(observed, span[0], span[1])
    max_support_points = 4 if tool_name == "detect_zscore" else 6
    if observed_support_count < 3 or observed_support_count > max_support_points:
        return None

    return _make_candidate_record(
        candidate_id=f"latent_top_point_{anchor_idx}",
        candidate_type="top_point_fragment_candidate",
        candidate_span=span,
        candidate_source_level="latent_anchor",
        anchor_kind="top_point",
        anchor_source_tool=str(top_point_record.get("tool_name", "") or ""),
        anchor_span=None,
        anchor_top_point=anchor_idx,
        supporting_tools=[str(top_point_record.get("tool_name", "") or "")],
        basis_type="top_point_reconstruction",
        support_strength={
            "primary_score": top_point_record.get("score"),
            "primary_z": top_point_record.get("z"),
            "primary_threshold": None,
            "exceed_count": None,
            "exceed_ratio": None,
        },
        observed_support_count=observed_support_count,
        eligible_review_actions=["restore", "adjust_boundary"],
        support_reason=(
            "Strong detector top_point remains available as a short latent fragment candidate for secondary review."
        ),
        review_priority=1,
    )


def _build_regime_fragment_candidate(
    *,
    event_record: Dict[str, Any],
    values_window: np.ndarray,
    observed_mask_window: np.ndarray,
    existing_span_keys: set[Tuple[int, int]],
    structured_anchor_hint: Optional[Dict[str, Any]] = None,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Optional[Dict[str, Any]]:
    if not isinstance(event_record, dict):
        return None
    tool_name = str(event_record.get("tool_name", "") or "")
    if not tool_prefers_regime_fragment(tool_name):
        return None
    if tool_is_sustained_body_confirmer(tool_name) and structured_anchor_hint is not None:
        return None
    semantic = get_tool_semantic(tool_name) or {}
    event_span = event_record.get("span")
    if not isinstance(event_span, list) or len(event_span) < 2:
        return None
    normalized_spans, _warnings = _normalize_predicted_spans_no_merge([event_span], window_points=window_points)
    if len(normalized_spans) != 1:
        return None
    span = normalized_spans[0]
    event_details = event_record.get("details") if isinstance(event_record.get("details"), dict) else {}
    if tool_name == "detect_ruptures" and event_details:
        if event_details.get("is_dominant_event") is False:
            return None

    event_anchor_idx: Optional[int] = None
    if event_record.get("top_point_index") is not None:
        try:
            event_anchor_idx = int(event_record.get("top_point_index"))
        except Exception:
            event_anchor_idx = None
    if event_anchor_idx is None:
        event_anchor_idx = int((int(span[0]) + int(span[1])) // 2)

    observed_support_count = _count_observed_points_between(observed_mask_window, span[0], span[1])
    if observed_support_count > 24:
        clipped_span = _clip_span_to_anchor_budget(
            span,
            observed_mask_window,
            anchor_idx=event_anchor_idx,
            min_observed=8,
            max_observed=20,
            prefer_post=True,
        )
        if clipped_span is None:
            return None
        span = clipped_span
    span = _ensure_post_anchor_majority(
        span,
        observed_mask_window,
        anchor_idx=event_anchor_idx,
        min_observed=6,
        max_observed=20,
        required_ratio=0.6,
    ) or span
    observed_support_count = _count_observed_points_between(observed_mask_window, span[0], span[1])
    if observed_support_count < 4 or observed_support_count > 24:
        return None
    span_key = _span_key(span)
    if span_key in existing_span_keys:
        return None

    values = np.asarray(values_window, dtype=float).reshape(-1)
    observed = np.asarray(observed_mask_window, dtype=np.int32).reshape(-1)
    span_mask = np.zeros_like(observed, dtype=bool)
    span_mask[int(span[0]) : int(span[1]) + 1] = True
    span_values = values[span_mask & (observed == 1) & np.isfinite(values)]
    if span_values.size < 4:
        return None

    context_values: List[float] = []
    left_probe = max(0, int(span[0]) - 6)
    right_probe = min(int(values.shape[0]) - 1, int(span[1]) + 6)
    for idx in range(left_probe, right_probe + 1):
        if span_mask[idx]:
            continue
        if int(observed[idx]) != 1 or not np.isfinite(values[idx]):
            continue
        context_values.append(float(values[idx]))
    if len(context_values) < 3:
        context_values = values[(~span_mask) & (observed == 1) & np.isfinite(values)].tolist()
    if len(context_values) < 3:
        return None

    diff_scale = _estimate_observed_diff_scale_soft(values, observed)
    value_scale = _estimate_observed_level_scale_soft(values, observed)
    span_median = float(np.median(span_values))
    context_median = float(np.median(np.asarray(context_values, dtype=float)))
    regime_shift = abs(span_median - context_median)
    scale_floor = max(abs(span_median), abs(context_median), value_scale, 1e-3)
    if regime_shift < max(1.8 * diff_scale, 0.14 * value_scale, 0.01 * scale_floor):
        return None

    event_score = event_record.get("score")
    try:
        event_score = float(event_score) if event_score is not None else None
    except Exception:
        event_score = None
    support_strength = {
        "primary_score": event_score,
        "primary_z": None,
        "primary_threshold": None,
        "exceed_count": None,
        "exceed_ratio": None,
        "anchor_role": "structured_anchor" if tool_requires_body_confirmation(tool_name) else "sustained_anchor",
        "body_role": None,
        "body_confirmed_by": [],
        "body_support_score": None,
        "dominant_anchor_score": event_score,
        "is_dominant_event": (
            bool(event_details.get("is_dominant_event"))
            if event_details.get("is_dominant_event") is not None
            else None
        ),
        "dominance_ratio": event_details.get("dominance_ratio"),
        "secondary_score": event_details.get("secondary_score"),
        "requires_body_confirmation": bool(semantic.get("requires_body_confirmation")),
    }

    return _make_candidate_record(
        candidate_id=f"latent_regime_{tool_name}_{span[0]}_{span[1]}",
        candidate_type="regime_fragment_candidate",
        candidate_span=span,
        candidate_source_level="latent_anchor",
        anchor_kind="event_span",
        anchor_source_tool=tool_name,
        anchor_span=span,
        anchor_top_point=event_anchor_idx,
        supporting_tools=[tool_name],
        basis_type="regime_fragment_restoration",
        support_strength=support_strength,
        observed_support_count=observed_support_count,
        eligible_review_actions=["restore", "adjust_boundary"],
        support_reason="Detector-backed short regime fragment remains available as a latent candidate for secondary review.",
        review_priority=2,
        regime_side="event_segment",
    )


def _build_window_body_candidate_from_top_point(
    *,
    top_point_record: Dict[str, Any],
    values_window: np.ndarray,
    observed_mask_window: np.ndarray,
    existing_span_keys: set[Tuple[int, int]],
    existing_anchor_keys: set[Tuple[str, int]],
    structured_anchor_hint: Optional[Dict[str, Any]] = None,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Optional[Dict[str, Any]]:
    if not isinstance(top_point_record, dict):
        return None
    tool_name = str(top_point_record.get("tool_name", "") or "")
    if not tool_prefers_regime_fragment(tool_name):
        return None
    if tool_requires_body_confirmation(tool_name):
        return None
    if tool_is_sustained_body_confirmer(tool_name) and structured_anchor_hint is not None:
        return None
    try:
        anchor_idx = int(top_point_record.get("t_index"))
    except Exception:
        return None
    if not (0 <= anchor_idx < int(window_points)):
        return None
    if (tool_name, anchor_idx) in existing_anchor_keys:
        return None
    if tool_name == "detect_ruptures":
        try:
            if int(top_point_record.get("top_point_rank") or 0) > 0:
                return None
        except Exception:
            return None

    values = np.asarray(values_window, dtype=float).reshape(-1)
    observed = np.asarray(observed_mask_window, dtype=np.int32).reshape(-1)
    if int(observed[anchor_idx]) != 1 or not np.isfinite(values[anchor_idx]):
        return None

    diff_scale = _estimate_observed_diff_scale_soft(values, observed)
    value_scale = _estimate_observed_level_scale_soft(values, observed)
    body_shift_threshold = max(
        (0.9 if tool_name == "detect_mean_shift" else 1.0) * diff_scale,
        (0.065 if tool_name == "detect_mean_shift" else 0.075) * value_scale,
        0.006 * max(abs(float(values[anchor_idx])), value_scale, 1e-3),
    )
    local_body_threshold = max(
        (0.65 if tool_name == "detect_mean_shift" else 0.75) * diff_scale,
        (0.045 if tool_name == "detect_mean_shift" else 0.05) * value_scale,
        1e-3,
    )

    body_mask = np.zeros_like(observed, dtype=np.int32)
    left_probe = max(0, anchor_idx - 48)
    right_probe = min(int(values.shape[0]) - 1, anchor_idx + 48)
    local_baseline = _estimate_local_observed_baseline(values, observed, anchor_idx, radius=12)
    if local_baseline is None:
        local_baseline = float(values[anchor_idx])

    for idx in range(left_probe, right_probe + 1):
        if int(observed[idx]) != 1 or not np.isfinite(values[idx]):
            continue
        deviation = abs(float(values[idx]) - float(local_baseline))
        if deviation >= local_body_threshold:
            body_mask[idx] = 1

    body_spans = _extract_spans(body_mask)
    if not body_spans:
        return None
    containing_anchor = [
        span
        for span in body_spans
        if int(span[0]) <= int(anchor_idx) <= int(span[1])
    ]
    if containing_anchor:
        body_span = containing_anchor[0]
    else:
        body_span = min(body_spans, key=lambda span: min(abs(int(span[0]) - anchor_idx), abs(int(span[1]) - anchor_idx)))
    body_span = _clip_span_to_anchor_budget(
        body_span,
        observed,
        anchor_idx=anchor_idx,
        min_observed=6,
        max_observed=18,
        prefer_post=True,
    )
    if body_span is None:
        return None
    body_span = _ensure_post_anchor_majority(
        body_span,
        observed,
        anchor_idx=anchor_idx,
        min_observed=6,
        max_observed=18,
        required_ratio=0.7,
    ) or body_span
    normalized_spans, _warnings = _normalize_predicted_spans_no_merge([body_span], window_points=window_points)
    if len(normalized_spans) != 1:
        return None
    body_span = normalized_spans[0]
    body_key = _span_key(body_span)
    if body_key in existing_span_keys:
        return None

    observed_support_count = _count_observed_points_between(observed, body_span[0], body_span[1])
    if observed_support_count < 6 or observed_support_count > 72:
        return None

    span_mask = np.zeros_like(observed, dtype=bool)
    span_mask[int(body_span[0]) : int(body_span[1]) + 1] = True
    span_values = values[span_mask & (observed == 1) & np.isfinite(values)]
    if span_values.size < 6:
        return None

    context_values: List[float] = []
    for idx in range(max(0, int(body_span[0]) - 8), min(int(values.shape[0]) - 1, int(body_span[1]) + 8) + 1):
        if span_mask[idx]:
            continue
        if int(observed[idx]) != 1 or not np.isfinite(values[idx]):
            continue
        context_values.append(float(values[idx]))
    if len(context_values) < 4:
        context_values = values[(~span_mask) & (observed == 1) & np.isfinite(values)].tolist()
    if len(context_values) < 4:
        return None

    body_median = float(np.median(span_values))
    context_median = float(np.median(np.asarray(context_values, dtype=float)))
    if abs(body_median - context_median) < body_shift_threshold:
        return None

    return _make_candidate_record(
        candidate_id=f"latent_body_{tool_name}_tp_{anchor_idx}",
        candidate_type="regime_fragment_candidate",
        candidate_span=body_span,
        candidate_source_level="latent_anchor",
        anchor_kind="top_point",
        anchor_source_tool=tool_name,
        anchor_span=None,
        anchor_top_point=anchor_idx,
        supporting_tools=[tool_name],
        basis_type="regime_fragment_restoration",
        support_strength={
            "primary_score": top_point_record.get("score"),
            "primary_z": top_point_record.get("z"),
            "primary_threshold": None,
            "exceed_count": None,
            "exceed_ratio": None,
            "anchor_role": None,
            "body_role": "body_support" if tool_is_sustained_body_confirmer(tool_name) else "sustained_body",
            "body_confirmed_by": [],
            "body_support_score": top_point_record.get("score"),
        },
        observed_support_count=observed_support_count,
        eligible_review_actions=["restore", "adjust_boundary"],
        support_reason=(
            "Detector-backed sustained body candidate remains available as an event-body fragment for secondary review."
        ),
        review_priority=1,
        regime_side="event_segment",
    )


def _collect_regime_side_candidate_points(
    *,
    ordered_indices: List[int],
    values: np.ndarray,
    compare_median: float,
    target_median: float,
    sustain_threshold: float,
    regime_shift_abs: float,
) -> List[int]:
    candidate_points: List[int] = []
    target_tolerance = max(regime_shift_abs * 0.75, sustain_threshold * 2.0)
    for idx in ordered_indices:
        deviation_from_compare = abs(float(values[idx] - compare_median))
        deviation_from_target = abs(float(values[idx] - target_median))
        if deviation_from_compare < sustain_threshold:
            if len(candidate_points) >= 4:
                break
            return []
        if deviation_from_target > target_tolerance:
            if len(candidate_points) >= 4:
                break
            return []
        candidate_points.append(int(idx))
        if len(candidate_points) >= 24:
            break
    return candidate_points


def _build_regime_fragment_candidates_from_top_point(
    *,
    top_point_record: Dict[str, Any],
    values_window: np.ndarray,
    observed_mask_window: np.ndarray,
    existing_span_keys: set[Tuple[int, int]],
    existing_anchor_keys: set[Tuple[str, int]],
    structured_anchor_hint: Optional[Dict[str, Any]] = None,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> List[Dict[str, Any]]:
    if not isinstance(top_point_record, dict):
        return []
    tool_name = str(top_point_record.get("tool_name", "") or "")
    if not tool_prefers_regime_fragment(tool_name):
        return []
    if tool_is_sustained_body_confirmer(tool_name) and structured_anchor_hint is not None:
        return []
    semantic = get_tool_semantic(tool_name) or {}
    try:
        anchor_idx = int(top_point_record.get("t_index"))
    except Exception:
        return []
    if not (0 <= anchor_idx < int(window_points)):
        return []
    if (tool_name, anchor_idx) in existing_anchor_keys:
        return []
    if tool_name == "detect_ruptures":
        try:
            if int(top_point_record.get("top_point_rank") or 0) > 0:
                return []
        except Exception:
            return []

    structured_anchor_span: Optional[List[int]] = None
    structured_anchor_top_point: Optional[int] = None
    if tool_is_sustained_body_confirmer(tool_name) and structured_anchor_hint is not None:
        hint_span = structured_anchor_hint.get("anchor_span")
        if isinstance(hint_span, list) and len(hint_span) >= 2:
            try:
                structured_anchor_span = [int(hint_span[0]), int(hint_span[1])]
            except Exception:
                structured_anchor_span = None
        try:
            structured_anchor_top_point = (
                int(structured_anchor_hint.get("anchor_top_point"))
                if structured_anchor_hint.get("anchor_top_point") is not None
                else None
            )
        except Exception:
            structured_anchor_top_point = None
        if structured_anchor_top_point is not None and abs(int(anchor_idx) - int(structured_anchor_top_point)) > 12:
            return []
        if structured_anchor_span is not None:
            anchor_gap = 0
            if int(anchor_idx) < int(structured_anchor_span[0]):
                anchor_gap = int(structured_anchor_span[0]) - int(anchor_idx)
            elif int(anchor_idx) > int(structured_anchor_span[1]):
                anchor_gap = int(anchor_idx) - int(structured_anchor_span[1])
            if anchor_gap > 10:
                return []

    values = np.asarray(values_window, dtype=float).reshape(-1)
    observed = np.asarray(observed_mask_window, dtype=np.int32).reshape(-1)
    if int(observed[anchor_idx]) != 1 or not np.isfinite(values[anchor_idx]):
        return []

    diff_scale = _estimate_observed_diff_scale_soft(values, observed)
    value_scale = _estimate_observed_level_scale_soft(values, observed)
    magnitude_scale = max(abs(float(values[anchor_idx])), value_scale, 1e-3)
    shift_threshold = max(
        (1.6 if tool_name == "detect_mean_shift" else 1.9) * diff_scale,
        (0.11 if tool_name == "detect_mean_shift" else 0.14) * value_scale,
        (0.011 if tool_name == "detect_mean_shift" else 0.014) * magnitude_scale,
    )
    sustain_threshold = max(
        (1.0 if tool_name == "detect_mean_shift" else 1.25) * diff_scale,
        (0.06 if tool_name == "detect_mean_shift" else 0.08) * value_scale,
        (0.006 if tool_name == "detect_mean_shift" else 0.008) * magnitude_scale,
    )

    pre_indices_desc: List[int] = []
    probe_idx = anchor_idx - 1
    while probe_idx >= 0 and len(pre_indices_desc) < 16:
        if int(observed[probe_idx]) == 1 and np.isfinite(values[probe_idx]):
            pre_indices_desc.append(int(probe_idx))
        probe_idx -= 1
    post_indices: List[int] = []
    probe_idx = anchor_idx
    while probe_idx < int(values.shape[0]) and len(post_indices) < 16:
        if int(observed[probe_idx]) == 1 and np.isfinite(values[probe_idx]):
            post_indices.append(int(probe_idx))
        probe_idx += 1

    if len(pre_indices_desc) < 4 or len(post_indices) < 4:
        return []

    pre_values = np.asarray([values[idx] for idx in reversed(pre_indices_desc[:6])], dtype=float)
    post_values = np.asarray([values[idx] for idx in post_indices[:6]], dtype=float)
    pre_median = float(np.median(pre_values))
    post_median = float(np.median(post_values))
    regime_shift_abs = abs(float(post_median - pre_median))
    if regime_shift_abs < shift_threshold:
        return []

    side_specs: List[Tuple[str, List[int], float, float, str]] = []
    if tool_name != "detect_ruptures" and not (
        tool_is_sustained_body_confirmer(tool_name) and structured_anchor_hint is not None
    ):
        side_specs.append(
            (
                "pre_change",
                list(reversed(pre_indices_desc)),
                post_median,
                pre_median,
                "Detector-backed regime-change top_point produced a sustained pre-change fragment candidate for secondary review.",
            )
        )
    side_specs.append(
        (
            "post_change",
            post_indices,
            pre_median,
            post_median,
            "Detector-backed regime-change top_point produced a sustained post-change fragment candidate for secondary review.",
        )
    )

    out: List[Dict[str, Any]] = []
    for regime_side, ordered_indices, compare_median, target_median, support_reason in side_specs:
        candidate_points = _collect_regime_side_candidate_points(
            ordered_indices=ordered_indices,
            values=values,
            compare_median=compare_median,
            target_median=target_median,
            sustain_threshold=sustain_threshold,
            regime_shift_abs=regime_shift_abs,
        )
        if len(candidate_points) < 4:
            continue

        candidate_span = [int(candidate_points[0]), int(candidate_points[-1])]
        normalized_spans, _warnings = _normalize_predicted_spans_no_merge(
            [candidate_span],
            window_points=window_points,
        )
        if len(normalized_spans) != 1:
            continue
        candidate_span = normalized_spans[0]
        span_key = _span_key(candidate_span)
        if span_key in existing_span_keys:
            continue

        observed_support_count = _count_observed_points_between(observed, candidate_span[0], candidate_span[1])
        if observed_support_count < 4 or observed_support_count > 24:
            continue

        if tool_is_sustained_body_confirmer(tool_name) and structured_anchor_span is not None:
            span_gap = 0
            if int(candidate_span[1]) < int(structured_anchor_span[0]):
                span_gap = int(structured_anchor_span[0]) - int(candidate_span[1])
            elif int(structured_anchor_span[1]) < int(candidate_span[0]):
                span_gap = int(candidate_span[0]) - int(structured_anchor_span[1])
            if span_gap > 4:
                continue
            if regime_side != "post_change":
                continue
            if int(candidate_span[1]) <= int(structured_anchor_span[1]):
                continue

        out.append(
            _make_candidate_record(
                candidate_id=f"latent_regime_{tool_name}_tp_{anchor_idx}_{regime_side}",
                candidate_type="regime_fragment_candidate",
                candidate_span=candidate_span,
                candidate_source_level="latent_anchor",
                anchor_kind="top_point",
                anchor_source_tool=tool_name,
                anchor_span=None,
                anchor_top_point=anchor_idx,
                supporting_tools=[tool_name],
                basis_type="regime_fragment_restoration",
                support_strength={
                    "primary_score": top_point_record.get("score"),
                    "primary_z": top_point_record.get("z"),
                    "primary_threshold": None,
                    "exceed_count": None,
                    "exceed_ratio": None,
                    "anchor_role": "structured_anchor" if tool_requires_body_confirmation(tool_name) else "sustained_anchor",
                    "body_role": "body_support" if tool_is_sustained_body_confirmer(tool_name) else None,
                    "body_confirmed_by": [],
                    "body_support_score": top_point_record.get("score") if tool_is_sustained_body_confirmer(tool_name) else None,
                    "requires_body_confirmation": bool(semantic.get("requires_body_confirmation")),
                },
                observed_support_count=observed_support_count,
                eligible_review_actions=["restore", "adjust_boundary"],
                support_reason=support_reason,
                review_priority=2,
                regime_side=regime_side,
            )
        )

    if tool_requires_body_confirmation(tool_name) or (
        tool_is_sustained_body_confirmer(tool_name) and structured_anchor_hint is not None
    ):
        return out

    preferred_side = "post_change"
    preferred_indices = post_indices if preferred_side == "post_change" else list(reversed(pre_indices_desc))
    body_candidate_points = _collect_regime_side_candidate_points(
        ordered_indices=preferred_indices,
        values=values,
        compare_median=(pre_median if preferred_side == "post_change" else post_median),
        target_median=(post_median if preferred_side == "post_change" else pre_median),
        sustain_threshold=max(
            (1.15 if tool_name == "detect_mean_shift" else 1.5) * diff_scale,
            (0.07 if tool_name == "detect_mean_shift" else 0.1) * value_scale,
            0.01 * magnitude_scale,
        ),
        regime_shift_abs=regime_shift_abs,
    )
    if len(body_candidate_points) >= 6:
        body_span = [int(body_candidate_points[0]), int(body_candidate_points[-1])]
        body_span = _clip_span_to_anchor_budget(
            body_span,
            observed,
            anchor_idx=anchor_idx,
            min_observed=6,
            max_observed=16,
            prefer_post=(preferred_side == "post_change"),
        )
        if body_span is None:
            return out
        body_span = _ensure_post_anchor_majority(
            body_span,
            observed,
            anchor_idx=anchor_idx,
            min_observed=6,
            max_observed=16,
            required_ratio=0.7 if preferred_side == "post_change" else 0.55,
        ) or body_span
        normalized_body_spans, _warnings = _normalize_predicted_spans_no_merge(
            [body_span],
            window_points=window_points,
        )
        if len(normalized_body_spans) == 1:
            body_span = normalized_body_spans[0]
            body_key = _span_key(body_span)
            if body_key not in existing_span_keys:
                observed_support_count = _count_observed_points_between(observed, body_span[0], body_span[1])
                if 6 <= observed_support_count <= 20:
                    out.append(
                        _make_candidate_record(
                            candidate_id=f"latent_regime_{tool_name}_tp_{anchor_idx}_event_segment",
                            candidate_type="regime_fragment_candidate",
                            candidate_span=body_span,
                            candidate_source_level="latent_anchor",
                            anchor_kind="top_point",
                            anchor_source_tool=tool_name,
                            anchor_span=None,
                            anchor_top_point=anchor_idx,
                            supporting_tools=[tool_name],
                            basis_type="regime_fragment_restoration",
                            support_strength={
                                "primary_score": top_point_record.get("score"),
                                "primary_z": top_point_record.get("z"),
                                "primary_threshold": None,
                                "exceed_count": None,
                                "exceed_ratio": None,
                                "anchor_role": None,
                                "body_role": "body_support" if tool_is_sustained_body_confirmer(tool_name) else "sustained_body",
                                "body_confirmed_by": [],
                                "body_support_score": top_point_record.get("score"),
                            },
                            observed_support_count=observed_support_count,
                            eligible_review_actions=["restore", "adjust_boundary"],
                            support_reason=(
                                "Detector-backed regime-change top_point produced a sustained event-body fragment candidate "
                                "for secondary review."
                            ),
                            review_priority=1,
                            regime_side="event_segment",
                        )
                    )
    return out


def _build_anchor_confirmed_body_candidate(
    *,
    candidate_records: List[Dict[str, Any]],
    evidence_catalog: Dict[str, Any],
    values_window: np.ndarray,
    observed_mask_window: np.ndarray,
    existing_span_keys: set[Tuple[int, int]],
    structured_anchor_hint: Optional[Dict[str, Any]] = None,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Optional[Dict[str, Any]]:
    def _as_span(item: Dict[str, Any]) -> Optional[List[int]]:
        span = item.get("candidate_span")
        if not isinstance(span, list) or len(span) < 2:
            return None
        try:
            return [int(span[0]), int(span[1])]
        except Exception:
            return None

    def _span_gap(a: List[int], b: List[int]) -> int:
        if a[1] < b[0]:
            return int(b[0] - a[1])
        if b[1] < a[0]:
            return int(a[0] - b[1])
        return 0

    hint_span: Optional[List[int]] = None
    hint_top_point: Optional[int] = None
    if structured_anchor_hint is not None:
        raw_hint_span = structured_anchor_hint.get("anchor_span")
        if isinstance(raw_hint_span, list) and len(raw_hint_span) >= 2:
            try:
                hint_span = [int(raw_hint_span[0]), int(raw_hint_span[1])]
            except Exception:
                hint_span = None
        try:
            hint_top_point = (
                int(structured_anchor_hint.get("anchor_top_point"))
                if structured_anchor_hint.get("anchor_top_point") is not None
                else None
            )
        except Exception:
            hint_top_point = None

    def _make_synthetic_anchor_candidate() -> Optional[Dict[str, Any]]:
        if hint_span is None:
            return None
        anchor_top_point = (
            int(hint_top_point)
            if hint_top_point is not None
            else int((int(hint_span[0]) + int(hint_span[1])) // 2)
        )
        return {
            "candidate_id": f"synthetic_ruptures_anchor_{hint_span[0]}_{hint_span[1]}",
            "candidate_type": "regime_fragment_candidate",
            "candidate_span": [int(hint_span[0]), int(hint_span[1])],
            "anchor_source_tool": "detect_ruptures",
            "anchor_span": [int(hint_span[0]), int(hint_span[1])],
            "anchor_top_point": anchor_top_point,
            "support_strength": {
                "primary_score": _safe_float(structured_anchor_hint.get("primary_score")),
                "dominance_ratio": _safe_float(structured_anchor_hint.get("dominance_ratio")),
                "is_dominant_event": structured_anchor_hint.get("is_dominant_event"),
                "anchor_role": "structured_anchor",
                "requires_body_confirmation": True,
            },
        }

    def _harvest_mean_shift_body_candidates() -> List[Dict[str, Any]]:
        harvested: List[Dict[str, Any]] = []
        top_points = evidence_catalog.get("top_points") if isinstance(evidence_catalog, dict) else None
        if not isinstance(top_points, list):
            return harvested
        if hint_span is None and hint_top_point is None:
            return harvested
        for top_point_record in top_points:
            if not isinstance(top_point_record, dict):
                continue
            if str(top_point_record.get("tool_name", "") or "") != "detect_mean_shift":
                continue
            try:
                top_idx = int(top_point_record.get("t_index"))
            except Exception:
                continue
            if hint_top_point is not None and abs(int(top_idx) - int(hint_top_point)) > 10:
                continue
            body_candidate = _build_window_body_candidate_from_top_point(
                top_point_record=top_point_record,
                values_window=values_window,
                observed_mask_window=observed_mask_window,
                existing_span_keys=set(),
                existing_anchor_keys=set(),
                structured_anchor_hint=None,
                window_points=window_points,
            )
            if body_candidate is None:
                continue
            candidate_span = body_candidate.get("candidate_span")
            if not (isinstance(candidate_span, list) and len(candidate_span) >= 2):
                continue
            try:
                candidate_span = [int(candidate_span[0]), int(candidate_span[1])]
            except Exception:
                continue
            if hint_span is not None:
                if candidate_span[1] < int(hint_span[0]):
                    continue
                if _span_gap(candidate_span, hint_span) > 6:
                    continue
                if int(candidate_span[1]) <= int(hint_span[1]):
                    continue
            harvested.append(body_candidate)
        return harvested

    anchor_candidates: List[Dict[str, Any]] = []
    body_candidates: List[Dict[str, Any]] = []
    for item in candidate_records:
        if not isinstance(item, dict):
            continue
        if str(item.get("candidate_type", "") or "") != "regime_fragment_candidate":
            continue
        tool_name = str(item.get("anchor_source_tool", "") or "")
        if tool_name == "detect_ruptures":
            anchor_candidates.append(item)
        elif tool_is_sustained_body_confirmer(tool_name):
            body_candidates.append(item)

    if not anchor_candidates:
        synthetic_anchor_candidate = _make_synthetic_anchor_candidate()
        if synthetic_anchor_candidate is not None:
            anchor_candidates.append(synthetic_anchor_candidate)
    if not body_candidates:
        body_candidates.extend(_harvest_mean_shift_body_candidates())

    if not anchor_candidates or not body_candidates:
        return None

    best_pair: Optional[Tuple[Dict[str, Any], Dict[str, Any], Tuple[Any, ...]]] = None
    for anchor_candidate in anchor_candidates:
        anchor_span = _as_span(anchor_candidate)
        if anchor_span is None:
            continue
        anchor_top_point = anchor_candidate.get("anchor_top_point")
        try:
            anchor_top_point = int(anchor_top_point) if anchor_top_point is not None else int((anchor_span[0] + anchor_span[1]) // 2)
        except Exception:
            anchor_top_point = int((anchor_span[0] + anchor_span[1]) // 2)

        anchor_strength = anchor_candidate.get("support_strength", {})
        if not isinstance(anchor_strength, dict):
            anchor_strength = {}
        if anchor_strength.get("is_dominant_event") is False:
            continue
        if hint_top_point is not None and abs(int(anchor_top_point) - int(hint_top_point)) > 8:
            continue
        if hint_span is not None and _span_gap(anchor_span, hint_span) > 4:
            continue

        for body_candidate in body_candidates:
            body_span = _as_span(body_candidate)
            if body_span is None:
                continue
            body_top_point = body_candidate.get("anchor_top_point")
            try:
                body_top_point = int(body_top_point) if body_top_point is not None else None
            except Exception:
                body_top_point = None

            gap = _span_gap(anchor_span, body_span)
            if gap > 6:
                continue
            if body_span[1] < anchor_span[0]:
                continue
            if body_top_point is not None and abs(int(body_top_point) - int(anchor_top_point)) > 8:
                continue
            if body_span[1] <= anchor_span[1]:
                continue

            body_strength = body_candidate.get("support_strength", {})
            if not isinstance(body_strength, dict):
                body_strength = {}

            merged_span = [int(min(anchor_span[0], body_span[0])), int(max(anchor_span[1], body_span[1]))]
            merged_span = _clip_span_to_anchor_budget(
                merged_span,
                observed_mask_window,
                anchor_idx=int(anchor_top_point),
                min_observed=6,
                max_observed=22,
                prefer_post=True,
            )
            if merged_span is None:
                continue
            merged_span = _ensure_post_anchor_majority(
                merged_span,
                observed_mask_window,
                anchor_idx=int(anchor_top_point),
                min_observed=6,
                max_observed=22,
                required_ratio=0.58,
            ) or merged_span
            normalized_spans, _warnings = _normalize_predicted_spans_no_merge([merged_span], window_points=window_points)
            if len(normalized_spans) != 1:
                continue
            merged_span = normalized_spans[0]
            merged_key = _span_key(merged_span)
            if merged_key in existing_span_keys:
                continue
            observed_support_count = _count_observed_points_between(observed_mask_window, merged_span[0], merged_span[1])
            if observed_support_count < 6 or observed_support_count > 22:
                continue

            body_support_score = _safe_float(body_strength.get("primary_score"))
            anchor_score = _safe_float(anchor_strength.get("primary_score"))
            ranking = (
                -observed_support_count,
                -_safe_float(anchor_strength.get("dominance_ratio"), 0.0),
                -(anchor_score + body_support_score),
                gap,
            )
            pair = (anchor_candidate, body_candidate, ranking)
            if best_pair is None or ranking < best_pair[2]:
                best_pair = pair

    if best_pair is None:
        return None

    anchor_candidate, body_candidate, _ranking = best_pair
    anchor_span = _as_span(anchor_candidate)
    body_span = _as_span(body_candidate)
    if anchor_span is None or body_span is None:
        return None
    anchor_top_point = anchor_candidate.get("anchor_top_point")
    try:
        anchor_top_point = int(anchor_top_point) if anchor_top_point is not None else int((anchor_span[0] + anchor_span[1]) // 2)
    except Exception:
        anchor_top_point = int((anchor_span[0] + anchor_span[1]) // 2)
    merged_span = [int(min(anchor_span[0], body_span[0])), int(max(anchor_span[1], body_span[1]))]
    merged_span = _clip_span_to_anchor_budget(
        merged_span,
        observed_mask_window,
        anchor_idx=int(anchor_top_point),
        min_observed=6,
        max_observed=22,
        prefer_post=True,
    )
    if merged_span is None:
        return None
    merged_span = _ensure_post_anchor_majority(
        merged_span,
        observed_mask_window,
        anchor_idx=int(anchor_top_point),
        min_observed=6,
        max_observed=22,
        required_ratio=0.58,
    ) or merged_span
    normalized_spans, _warnings = _normalize_predicted_spans_no_merge([merged_span], window_points=window_points)
    if len(normalized_spans) != 1:
        return None
    merged_span = normalized_spans[0]
    merged_key = _span_key(merged_span)
    if merged_key in existing_span_keys:
        return None

    anchor_strength = anchor_candidate.get("support_strength", {})
    body_strength = body_candidate.get("support_strength", {})
    if not isinstance(anchor_strength, dict):
        anchor_strength = {}
    if not isinstance(body_strength, dict):
        body_strength = {}

    observed_support_count = _count_observed_points_between(observed_mask_window, merged_span[0], merged_span[1])
    if observed_support_count < 6 or observed_support_count > 22:
        return None

    return _make_candidate_record(
        candidate_id=f"latent_anchor_body_detect_ruptures_{merged_span[0]}_{merged_span[1]}",
        candidate_type="regime_fragment_candidate",
        candidate_span=merged_span,
        candidate_source_level="latent_anchor",
        anchor_kind="event_span",
        anchor_source_tool="detect_ruptures",
        anchor_span=anchor_span,
        anchor_top_point=anchor_top_point,
        supporting_tools=["detect_ruptures", "detect_mean_shift"],
        basis_type="regime_fragment_restoration",
        support_strength={
            "primary_score": anchor_strength.get("primary_score"),
            "primary_z": anchor_strength.get("primary_z"),
            "primary_threshold": None,
            "exceed_count": None,
            "exceed_ratio": None,
            "anchor_role": "structured_anchor",
            "body_role": "confirmed_body",
            "body_confirmed_by": ["detect_mean_shift"],
            "body_support_score": body_strength.get("primary_score"),
            "dominant_anchor_score": anchor_strength.get("primary_score"),
            "dominance_ratio": anchor_strength.get("dominance_ratio"),
            "is_dominant_event": anchor_strength.get("is_dominant_event"),
            "requires_body_confirmation": True,
        },
        observed_support_count=observed_support_count,
        eligible_review_actions=["restore", "adjust_boundary"],
        support_reason=(
            "Structured detect_ruptures anchor is corroborated by a nearby detect_mean_shift sustained body, so "
            "secondary review may restore this merged event-body candidate."
        ),
        review_priority=0,
        regime_side="post_change",
    )


def _build_secondary_review_candidate_pool(
    *,
    final_spans: List[List[int]],
    raw_verdict_spans: List[List[int]],
    suppressed_evidence_spans: List[List[int]],
    span_decisions: List[Dict[str, Any]],
    evidence_catalog: Dict[str, Any],
    values_window: np.ndarray,
    observed_mask_window: np.ndarray,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    candidate_records: List[Dict[str, Any]] = []
    existing_span_keys: set[Tuple[int, int]] = set()
    existing_anchor_keys: set[Tuple[str, int]] = set()
    primary_ruptures_anchor_hint = _get_primary_detect_ruptures_anchor_hint(evidence_catalog)

    raw_decision_by_span = {
        _span_key(item["reported_span"]): item
        for item in span_decisions
        if isinstance(item, dict) and isinstance(item.get("reported_span"), list) and len(item["reported_span"]) >= 2
    }

    type_specs = [
        ("final_reported_span", "final_evaluated", final_spans, 3),
        ("raw_verdict_span", "raw_verdict", raw_verdict_spans, 2),
        ("suppressed_formal_span", "suppressed", suppressed_evidence_spans, 2),
    ]
    type_counters: Dict[str, int] = {item[0]: 0 for item in type_specs}

    for candidate_type, source_level, spans, priority in type_specs:
        for span in spans:
            span_key = _span_key(span)
            decision = raw_decision_by_span.get(span_key)
            anchor_span = None
            anchor_top_point = None
            basis_type = None
            supporting_tools: List[str] = []
            support_reason = f"Structured first-stage candidate preserved as {candidate_type}."
            anchor_source_tool = ""
            support_strength = {
                "primary_score": None,
                "primary_z": None,
                "primary_threshold": None,
                "exceed_count": None,
                "exceed_ratio": None,
            }

            if isinstance(decision, dict):
                basis_type = decision.get("basis_type")
                anchor_span = decision.get("anchor_span") if isinstance(decision.get("anchor_span"), list) else None
                anchor_top_point = _infer_anchor_top_point(decision, evidence_catalog)
                supporting_tools = [
                    str(tool_name)
                    for tool_name in decision.get("supporting_tools", [])
                    if isinstance(tool_name, str) and str(tool_name).strip()
                ]
                support_reason = str(decision.get("reason", support_reason))
                if supporting_tools:
                    anchor_source_tool = supporting_tools[0]

            event_record = _lookup_event_record_by_span(evidence_catalog, anchor_span or span)
            if isinstance(event_record, dict):
                anchor_source_tool = str(event_record.get("tool_name", "") or anchor_source_tool)
                support_strength["primary_score"] = event_record.get("score")
                if anchor_top_point is None and event_record.get("top_point_index") is not None:
                    try:
                        anchor_top_point = int(event_record.get("top_point_index"))
                    except Exception:
                        anchor_top_point = None

            if anchor_top_point is not None:
                top_point_record = _lookup_top_point_record(evidence_catalog, anchor_top_point, anchor_source_tool or None)
                if isinstance(top_point_record, dict):
                    support_strength["primary_score"] = top_point_record.get("score", support_strength["primary_score"])
                    support_strength["primary_z"] = top_point_record.get("z")

            eligible_actions = ["restore", "adjust_boundary"]
            if candidate_type == "final_reported_span":
                eligible_actions = ["keep", "reject", "adjust_boundary"]
            elif candidate_type == "suppressed_formal_span":
                eligible_actions = ["restore", "reject"]

            candidate_records.append(
                _make_candidate_record(
                    candidate_id=f"{candidate_type}_{type_counters[candidate_type]}",
                    candidate_type=candidate_type,
                    candidate_span=span,
                    candidate_source_level=source_level,
                    anchor_kind=(
                        "top_point"
                        if basis_type in {"top_point_reconstruction", "regime_fragment_restoration"} and anchor_top_point is not None and not anchor_span
                        else "event_span"
                    ),
                    anchor_source_tool=anchor_source_tool,
                    anchor_span=anchor_span or (span if candidate_type == "suppressed_formal_span" else None),
                    anchor_top_point=anchor_top_point,
                    supporting_tools=supporting_tools,
                    basis_type=basis_type,
                    support_strength=support_strength,
                    observed_support_count=_count_observed_points_between(observed_mask_window, span[0], span[1]),
                    eligible_review_actions=eligible_actions,
                    support_reason=support_reason,
                    review_priority=priority,
                    regime_side=decision.get("regime_side") if isinstance(decision, dict) else None,
                )
            )
            type_counters[candidate_type] += 1
            existing_span_keys.add(span_key)
            if anchor_top_point is not None:
                existing_anchor_keys.add((str(anchor_source_tool or ""), int(anchor_top_point)))

    candidate_based_anchor_hint = _get_primary_detect_ruptures_anchor_hint_from_candidates(candidate_records)
    if candidate_based_anchor_hint is not None:
        primary_ruptures_anchor_hint = candidate_based_anchor_hint

    for top_point_record in evidence_catalog.get("top_points", []):
        if not isinstance(top_point_record, dict):
            continue
        latent_candidate = _build_top_point_fragment_candidate(
            top_point_record=top_point_record,
            values_window=values_window,
            observed_mask_window=observed_mask_window,
            existing_span_keys=existing_span_keys,
            existing_anchor_keys=existing_anchor_keys,
            evidence_catalog=evidence_catalog,
            window_points=window_points,
        )
        if latent_candidate is None:
            continue
        candidate_records.append(latent_candidate)
        existing_span_keys.add(_span_key(latent_candidate["candidate_span"]))
        if latent_candidate.get("anchor_top_point") is not None:
            existing_anchor_keys.add(
                (str(latent_candidate.get("anchor_source_tool", "") or ""), int(latent_candidate["anchor_top_point"]))
            )

    for top_point_record in evidence_catalog.get("top_points", []):
        body_candidate = _build_window_body_candidate_from_top_point(
            top_point_record=top_point_record,
            values_window=values_window,
            observed_mask_window=observed_mask_window,
            existing_span_keys=existing_span_keys,
            existing_anchor_keys=existing_anchor_keys,
            structured_anchor_hint=primary_ruptures_anchor_hint,
            window_points=window_points,
        )
        if body_candidate is not None:
            candidate_records.append(body_candidate)
            existing_span_keys.add(_span_key(body_candidate["candidate_span"]))

    for top_point_record in evidence_catalog.get("top_points", []):
        latent_candidates = _build_regime_fragment_candidates_from_top_point(
            top_point_record=top_point_record,
            values_window=values_window,
            observed_mask_window=observed_mask_window,
            existing_span_keys=existing_span_keys,
            existing_anchor_keys=existing_anchor_keys,
            structured_anchor_hint=primary_ruptures_anchor_hint,
            window_points=window_points,
        )
        for latent_candidate in latent_candidates:
            candidate_records.append(latent_candidate)
            existing_span_keys.add(_span_key(latent_candidate["candidate_span"]))
            if latent_candidate.get("anchor_top_point") is not None:
                existing_anchor_keys.add(
                    (str(latent_candidate.get("anchor_source_tool", "") or ""), int(latent_candidate["anchor_top_point"]))
                )

    for event_record in evidence_catalog.get("event_records", []):
        latent_candidate = _build_regime_fragment_candidate(
            event_record=event_record,
            values_window=values_window,
            observed_mask_window=observed_mask_window,
            existing_span_keys=existing_span_keys,
            structured_anchor_hint=primary_ruptures_anchor_hint,
            window_points=window_points,
        )
        if latent_candidate is None:
            continue
        candidate_records.append(latent_candidate)
        existing_span_keys.add(_span_key(latent_candidate["candidate_span"]))
        if latent_candidate.get("anchor_top_point") is not None:
            existing_anchor_keys.add(
                (str(latent_candidate.get("anchor_source_tool", "") or ""), int(latent_candidate["anchor_top_point"]))
            )

    candidate_based_anchor_hint = _get_primary_detect_ruptures_anchor_hint_from_candidates(candidate_records)
    if candidate_based_anchor_hint is not None:
        primary_ruptures_anchor_hint = candidate_based_anchor_hint

    merged_body_candidate = _build_anchor_confirmed_body_candidate(
        candidate_records=candidate_records,
        evidence_catalog=evidence_catalog,
        values_window=values_window,
        observed_mask_window=observed_mask_window,
        existing_span_keys=existing_span_keys,
        structured_anchor_hint=primary_ruptures_anchor_hint,
        window_points=window_points,
    )
    if merged_body_candidate is not None:
        candidate_records.append(merged_body_candidate)
        existing_span_keys.add(_span_key(merged_body_candidate["candidate_span"]))

    pool_summary = {
        "candidate_count_total": int(len(candidate_records)),
        "candidate_count_final": int(
            sum(1 for item in candidate_records if item.get("candidate_type") == "final_reported_span")
        ),
        "candidate_count_raw": int(
            sum(1 for item in candidate_records if item.get("candidate_type") == "raw_verdict_span")
        ),
        "candidate_count_suppressed": int(
            sum(1 for item in candidate_records if item.get("candidate_type") == "suppressed_formal_span")
        ),
        "candidate_count_latent_anchor": int(
            sum(
                1
                for item in candidate_records
                if item.get("candidate_type") in {"top_point_fragment_candidate", "regime_fragment_candidate"}
            )
        ),
        "has_restorable_candidate": bool(
            any("restore" in (item.get("eligible_review_actions") or []) for item in candidate_records)
        ),
        "has_adjustable_candidate": bool(
            any("adjust_boundary" in (item.get("eligible_review_actions") or []) for item in candidate_records)
        ),
    }
    return candidate_records, pool_summary


def _candidate_record_to_span_decision(
    candidate_record: Dict[str, Any],
    *,
    reported_span: List[int],
    review_summary: str,
) -> Dict[str, Any]:
    candidate_type = str(candidate_record.get("candidate_type", "") or "")
    basis_type = candidate_record.get("basis_type")
    if not isinstance(basis_type, str) or not basis_type.strip():
        if candidate_type == "top_point_fragment_candidate":
            basis_type = "top_point_reconstruction"
        elif candidate_type == "regime_fragment_candidate":
            basis_type = "regime_fragment_restoration"
        else:
            basis_type = "direct_evidence"
    anchor_span = candidate_record.get("anchor_span") if isinstance(candidate_record.get("anchor_span"), list) else None
    anchor_top_point = candidate_record.get("anchor_top_point")
    try:
        anchor_top_point = int(anchor_top_point) if anchor_top_point is not None else None
    except Exception:
        anchor_top_point = None
    anchor_source_tool = str(candidate_record.get("anchor_source_tool", "") or "").strip()
    supporting_tools = [
        str(tool_name)
        for tool_name in candidate_record.get("supporting_tools", [])
        if isinstance(tool_name, str) and str(tool_name).strip()
    ]
    support_reason = str(candidate_record.get("support_reason", "") or "").strip()
    regime_side = candidate_record.get("regime_side")
    if isinstance(regime_side, str):
        regime_side = regime_side.strip() or None
    else:
        regime_side = None
    uses_detect_ruptures = bool(
        anchor_source_tool == "detect_ruptures" or any(tool_name == "detect_ruptures" for tool_name in supporting_tools)
    )
    if (
        uses_detect_ruptures
        and str(basis_type) == "direct_evidence"
        and anchor_span is not None
        and _span_key(anchor_span) != _span_key(reported_span)
    ):
        basis_type = "regime_fragment_restoration"
        if regime_side not in {"pre_change", "post_change", "event_segment"}:
            regime_side = "event_segment"
    combined_reason = review_summary.strip()
    if support_reason:
        combined_reason = f"{review_summary.strip()} Original anchor: {support_reason}".strip()
    return {
        "reported_span": [int(reported_span[0]), int(reported_span[1])],
        "basis_type": str(basis_type),
        "anchor_span": [int(anchor_span[0]), int(anchor_span[1])] if anchor_span else None,
        "anchor_top_point": anchor_top_point,
        "regime_side": regime_side,
        "supporting_tools": supporting_tools,
        "left_observed_extension": 0,
        "right_observed_extension": 0,
        "reason": combined_reason,
    }


def _normalize_detect_ruptures_verdict_semantics(
    *,
    evidence_spans: List[List[int]],
    suppressed_evidence_spans: List[List[int]],
    final_spans: List[List[int]],
    span_decisions: List[Dict[str, Any]],
    evidence_catalog: Dict[str, Any],
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Tuple[List[List[int]], List[List[int]], List[List[int]], List[Dict[str, Any]], List[str]]:
    adjusted_evidence_spans = copy.deepcopy(evidence_spans)
    adjusted_suppressed_evidence_spans = copy.deepcopy(suppressed_evidence_spans)
    adjusted_final_spans = copy.deepcopy(final_spans)
    adjusted_span_decisions = copy.deepcopy(span_decisions)
    warnings: List[str] = []

    def _replace_final_span(old_span: List[int], new_span: List[int]) -> None:
        replaced = False
        for idx, span in enumerate(adjusted_final_spans):
            if _span_key(span) == _span_key(old_span):
                adjusted_final_spans[idx] = [int(new_span[0]), int(new_span[1])]
                replaced = True
        if not replaced and _span_key(new_span) not in {_span_key(span) for span in adjusted_final_spans}:
            adjusted_final_spans.append([int(new_span[0]), int(new_span[1])])

    for item in adjusted_span_decisions:
        if not isinstance(item, dict):
            continue
        reported_span = item.get("reported_span")
        if not (isinstance(reported_span, list) and len(reported_span) >= 2):
            continue
        supporting_tools = [
            str(tool_name).strip()
            for tool_name in item.get("supporting_tools", [])
            if isinstance(tool_name, str) and str(tool_name).strip()
        ]
        if "detect_ruptures" not in supporting_tools:
            continue
        basis_type = str(item.get("basis_type", "") or "").strip()
        anchor_top_point = item.get("anchor_top_point")
        try:
            anchor_top_point = int(anchor_top_point) if anchor_top_point is not None else None
        except Exception:
            anchor_top_point = None
        anchor_span = item.get("anchor_span")
        if isinstance(anchor_span, list) and len(anchor_span) >= 2:
            anchor_span = [int(anchor_span[0]), int(anchor_span[1])]
        else:
            anchor_span = None

        if basis_type == "direct_evidence":
            exact_report_anchor = _lookup_event_record_by_exact_anchor(
                evidence_catalog,
                reported_span,
                supporting_tools=supporting_tools,
                anchor_top_point=anchor_top_point,
            )
            if exact_report_anchor is not None:
                continue

            exact_anchor_record = _resolve_detect_ruptures_exact_anchor_record(
                evidence_catalog,
                reported_span=reported_span,
                anchor_span=anchor_span,
                supporting_tools=supporting_tools,
                anchor_top_point=anchor_top_point,
                max_gap_points=8,
            )
            if isinstance(exact_anchor_record, dict):
                record_span = exact_anchor_record.get("span")
                if isinstance(record_span, list) and len(record_span) >= 2:
                    anchor_span = [int(record_span[0]), int(record_span[1])]
                    item["anchor_span"] = [int(record_span[0]), int(record_span[1])]
            if exact_anchor_record is None or not (isinstance(anchor_span, list) and len(anchor_span) >= 2):
                warnings.append(
                    f"detect_ruptures direct_evidence reported_span {reported_span} has no exact event anchor for coercion"
                )
                continue

            item["basis_type"] = "regime_fragment_restoration"
            if str(item.get("regime_side", "") or "").strip() not in {"pre_change", "post_change", "event_segment"}:
                item["regime_side"] = "event_segment"
            left_delta = abs(int(reported_span[0]) - int(anchor_span[0]))
            right_delta = abs(int(reported_span[1]) - int(anchor_span[1]))
            if left_delta > 2 or right_delta > 2:
                item["reported_span"] = [int(anchor_span[0]), int(anchor_span[1])]
                _replace_final_span(reported_span, anchor_span)
                reported_span = [int(anchor_span[0]), int(anchor_span[1])]
            replaced = False
            for idx, span in enumerate(adjusted_evidence_spans):
                if _span_key(span) == _span_key(reported_span):
                    adjusted_evidence_spans[idx] = [int(anchor_span[0]), int(anchor_span[1])]
                    replaced = True
            if not replaced and _span_key(anchor_span) not in {_span_key(span) for span in adjusted_evidence_spans}:
                adjusted_evidence_spans.append([int(anchor_span[0]), int(anchor_span[1])])
            warnings.append(
                f"coerced detect_ruptures direct_evidence reported_span {reported_span} into regime_fragment_restoration anchored by {anchor_span}"
            )
            continue

        if (
            basis_type == "regime_fragment_restoration"
            and "detect_ruptures" in supporting_tools
        ):
            exact_anchor_record = _resolve_detect_ruptures_exact_anchor_record(
                evidence_catalog,
                reported_span=reported_span,
                anchor_span=anchor_span,
                supporting_tools=supporting_tools,
                anchor_top_point=anchor_top_point,
                max_gap_points=8,
            )
            if isinstance(exact_anchor_record, dict):
                record_span = exact_anchor_record.get("span")
                if isinstance(record_span, list) and len(record_span) >= 2:
                    anchor_span = [int(record_span[0]), int(record_span[1])]
                    item["anchor_span"] = [int(record_span[0]), int(record_span[1])]
            if exact_anchor_record is None:
                continue
            regime_side = str(item.get("regime_side", "") or "").strip()
            left_delta = abs(int(reported_span[0]) - int(anchor_span[0]))
            right_delta = abs(int(reported_span[1]) - int(anchor_span[1]))
            if regime_side == "event_segment":
                if left_delta > 1 or right_delta > 1:
                    item["reported_span"] = [int(anchor_span[0]), int(anchor_span[1])]
                    _replace_final_span(reported_span, anchor_span)
                    warnings.append(
                        f"tightened detect_ruptures event_segment restoration {reported_span} back to exact anchor {anchor_span}"
                    )
            elif anchor_span is None:
                continue

    for idx, span in enumerate(list(adjusted_suppressed_evidence_spans)):
        if _lookup_event_record_by_exact_anchor(
            evidence_catalog,
            span,
            supporting_tools=["detect_ruptures"],
        ) is not None:
            continue
        exact_anchor_record = _resolve_detect_ruptures_exact_anchor_record(
            evidence_catalog,
            reported_span=span,
            anchor_span=None,
            supporting_tools=["detect_ruptures"],
            anchor_top_point=None,
            max_gap_points=3,
        )
        if not isinstance(exact_anchor_record, dict):
            continue
        record_span = exact_anchor_record.get("span")
        if not (isinstance(record_span, list) and len(record_span) >= 2):
            continue
        adjusted_suppressed_evidence_spans[idx] = [int(record_span[0]), int(record_span[1])]
        warnings.append(
            f"coerced detect_ruptures suppressed_evidence_span {span} to exact anchor {[int(record_span[0]), int(record_span[1])]}"
        )

    adjusted_evidence_spans, span_warnings = _normalize_predicted_spans_no_merge(
        adjusted_evidence_spans,
        window_points=window_points,
    )
    warnings.extend([f"detect_ruptures_semantics: {w}" for w in span_warnings])
    adjusted_suppressed_evidence_spans, suppressed_warnings = _normalize_predicted_spans_no_merge(
        adjusted_suppressed_evidence_spans,
        window_points=window_points,
    )
    warnings.extend([f"detect_ruptures_semantics: {w}" for w in suppressed_warnings])
    adjusted_final_spans, final_warnings = _normalize_predicted_spans_no_merge(
        adjusted_final_spans,
        window_points=window_points,
    )
    warnings.extend([f"detect_ruptures_semantics: {w}" for w in final_warnings])
    adjusted_span_decisions, decision_warnings = _normalize_span_decisions(
        adjusted_span_decisions,
        window_points=window_points,
    )
    warnings.extend([f"detect_ruptures_semantics: {w}" for w in decision_warnings])
    return adjusted_evidence_spans, adjusted_suppressed_evidence_spans, adjusted_final_spans, adjusted_span_decisions, warnings


def _apply_secondary_review_recommendation(
    *,
    final_spans: List[List[int]],
    span_decisions: List[Dict[str, Any]],
    review_tool_output: Dict[str, Any],
    candidate_records: List[Dict[str, Any]],
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Tuple[List[List[int]], List[Dict[str, Any]], Dict[str, Any]]:
    def _coerce_detect_ruptures_target_span(
        candidate: Optional[Dict[str, Any]],
        target_span: Optional[List[int]],
    ) -> Optional[List[int]]:
        if target_span is None or candidate is None or not isinstance(candidate, dict):
            return target_span
        anchor_source_tool = str(candidate.get("anchor_source_tool", "") or "").strip()
        if anchor_source_tool != "detect_ruptures":
            return target_span
        anchor_span = candidate.get("anchor_span")
        if not (isinstance(anchor_span, list) and len(anchor_span) >= 2):
            return target_span
        basis_type = str(candidate.get("basis_type", "") or "").strip()
        regime_side = str(candidate.get("regime_side", "") or "").strip()
        left_delta = abs(int(target_span[0]) - int(anchor_span[0]))
        right_delta = abs(int(target_span[1]) - int(anchor_span[1]))
        if basis_type == "direct_evidence":
            if left_delta > 0 or right_delta > 0:
                return [int(anchor_span[0]), int(anchor_span[1])]
            return [int(target_span[0]), int(target_span[1])]
        if basis_type == "regime_fragment_restoration" and regime_side == "event_segment":
            if left_delta > 1 or right_delta > 1:
                return [int(anchor_span[0]), int(anchor_span[1])]
        return [int(target_span[0]), int(target_span[1])]

    def _remove_span_and_decision(
        spans_in: List[List[int]],
        decisions_in: List[Dict[str, Any]],
        span_key: Tuple[int, int],
    ) -> Tuple[List[List[int]], List[Dict[str, Any]], bool]:
        new_spans = [copy.deepcopy(span) for span in spans_in if _span_key(span) != span_key]
        removed = len(new_spans) != len(spans_in)
        new_decisions: List[Dict[str, Any]] = []
        for item in decisions_in:
            if not isinstance(item, dict):
                continue
            reported_span = item.get("reported_span")
            if isinstance(reported_span, list) and len(reported_span) >= 2 and _span_key(reported_span) == span_key:
                removed = True
                continue
            new_decisions.append(copy.deepcopy(item))
        return new_spans, new_decisions, removed

    def _upsert_candidate_span(
        spans_in: List[List[int]],
        decisions_in: List[Dict[str, Any]],
        *,
        candidate: Optional[Dict[str, Any]],
        target_span: List[int],
        review_summary_text: str,
    ) -> Tuple[List[List[int]], List[Dict[str, Any]], bool]:
        target_key = _span_key(target_span)
        new_spans = [copy.deepcopy(span) for span in spans_in if _span_key(span) != target_key]
        new_spans.append([int(target_span[0]), int(target_span[1])])

        replacement_decision = (
            _candidate_record_to_span_decision(
                candidate,
                reported_span=target_span,
                review_summary=review_summary_text,
            )
            if candidate is not None
            else {
                "reported_span": [int(target_span[0]), int(target_span[1])],
                "basis_type": "direct_evidence",
                "anchor_span": [int(target_span[0]), int(target_span[1])],
                "anchor_top_point": None,
                "supporting_tools": [],
                "left_observed_extension": 0,
                "right_observed_extension": 0,
                "reason": review_summary_text,
            }
        )
        new_decisions: List[Dict[str, Any]] = []
        replaced = False
        for item in decisions_in:
            if not isinstance(item, dict):
                continue
            reported_span = item.get("reported_span")
            if isinstance(reported_span, list) and len(reported_span) >= 2 and _span_key(reported_span) == target_key:
                if not replaced:
                    new_decisions.append(copy.deepcopy(replacement_decision))
                    replaced = True
                continue
            new_decisions.append(copy.deepcopy(item))
        if not replaced:
            new_decisions.append(copy.deepcopy(replacement_decision))
        changed_local = (new_spans != spans_in) or (new_decisions != decisions_in)
        return new_spans, new_decisions, changed_local

    def _replace_best_overlapping_span(
        spans_in: List[List[int]],
        decisions_in: List[Dict[str, Any]],
        *,
        candidate: Optional[Dict[str, Any]],
        target_span: List[int],
        review_summary_text: str,
    ) -> Tuple[List[List[int]], List[Dict[str, Any]], bool]:
        if not spans_in:
            return _upsert_candidate_span(
                spans_in,
                decisions_in,
                candidate=candidate,
                target_span=target_span,
                review_summary_text=review_summary_text,
            )
        replace_idx = 0
        best_overlap = -1
        for idx, span in enumerate(spans_in):
            overlap = _span_overlap_size(span, target_span)
            if overlap > best_overlap:
                best_overlap = overlap
                replace_idx = idx
        old_key = _span_key(spans_in[replace_idx])
        new_spans = [copy.deepcopy(span) for span in spans_in]
        new_spans[replace_idx] = [int(target_span[0]), int(target_span[1])]
        replacement_decision = (
            _candidate_record_to_span_decision(
                candidate,
                reported_span=target_span,
                review_summary=review_summary_text,
            )
            if candidate is not None
            else {
                "reported_span": [int(target_span[0]), int(target_span[1])],
                "basis_type": "direct_evidence",
                "anchor_span": [int(target_span[0]), int(target_span[1])],
                "anchor_top_point": None,
                "supporting_tools": [],
                "left_observed_extension": 0,
                "right_observed_extension": 0,
                "reason": review_summary_text,
            }
        )
        new_decisions: List[Dict[str, Any]] = []
        replaced = False
        for item in decisions_in:
            if not isinstance(item, dict):
                continue
            reported_span = item.get("reported_span")
            if isinstance(reported_span, list) and len(reported_span) >= 2 and _span_key(reported_span) == old_key and not replaced:
                new_decisions.append(copy.deepcopy(replacement_decision))
                replaced = True
            else:
                new_decisions.append(copy.deepcopy(item))
        if not replaced:
            new_decisions.append(copy.deepcopy(replacement_decision))
        changed_local = (new_spans != spans_in) or (new_decisions != decisions_in)
        return new_spans, new_decisions, changed_local

    before_spans = copy.deepcopy(final_spans)
    before_decisions = copy.deepcopy(span_decisions)
    recommendation = str(review_tool_output.get("review_recommendation", "") or "").strip()
    review_summary = str(review_tool_output.get("review_summary", "") or "").strip()
    recommended_candidate_id = str(review_tool_output.get("recommended_candidate_id", "") or "").strip() or None
    recommended_candidate_type = str(review_tool_output.get("recommended_candidate_type", "") or "").strip() or None
    recommended_span_raw = review_tool_output.get("recommended_span")
    recommended_span_list, _warnings = _normalize_predicted_spans_no_merge(
        [recommended_span_raw] if recommended_span_raw is not None else [],
        window_points=window_points,
    )
    recommended_span = recommended_span_list[0] if len(recommended_span_list) == 1 else None

    candidate_by_id = {
        str(item.get("candidate_id", "")): item
        for item in candidate_records
        if isinstance(item, dict) and str(item.get("candidate_id", "")).strip()
    }
    selected_candidate: Optional[Dict[str, Any]] = None
    if recommended_candidate_id and recommended_candidate_id in candidate_by_id:
        selected_candidate = candidate_by_id[recommended_candidate_id]
    elif recommended_span is not None:
        for item in candidate_records:
            if not isinstance(item, dict):
                continue
            candidate_span = item.get("candidate_span")
            if not isinstance(candidate_span, list) or len(candidate_span) < 2:
                continue
            if _span_key(candidate_span) != _span_key(recommended_span):
                continue
            if recommended_candidate_type and str(item.get("candidate_type", "")).strip() != recommended_candidate_type:
                continue
            selected_candidate = item
            break
    recommended_span = _coerce_detect_ruptures_target_span(selected_candidate, recommended_span)

    adjusted_spans = copy.deepcopy(before_spans)
    adjusted_decisions = copy.deepcopy(before_decisions)
    applied = False
    span_actions = review_tool_output.get("span_actions", [])
    span_action_count = 0

    if isinstance(span_actions, list) and span_actions:
        for action_record in span_actions:
            if not isinstance(action_record, dict):
                continue
            action_name = str(action_record.get("action", "") or "").strip()
            action_candidate_id = str(action_record.get("candidate_id", "") or "").strip()
            action_candidate = candidate_by_id.get(action_candidate_id) if action_candidate_id else None
            action_target_span_raw = action_record.get("target_span")
            action_target_span_list, _ = _normalize_predicted_spans_no_merge(
                [action_target_span_raw] if action_target_span_raw is not None else [],
                window_points=window_points,
            )
            action_target_span = action_target_span_list[0] if len(action_target_span_list) == 1 else None
            action_reason = str(action_record.get("reason", "") or "").strip() or review_summary

            if action_name == "keep":
                span_action_count += 1
                continue

            if action_name == "reject":
                candidate_span = None
                if isinstance(action_candidate, dict):
                    candidate_span = action_candidate.get("candidate_span")
                if not (isinstance(candidate_span, list) and len(candidate_span) >= 2):
                    candidate_span = action_target_span
                if isinstance(candidate_span, list) and len(candidate_span) >= 2:
                    adjusted_spans, adjusted_decisions, removed = _remove_span_and_decision(
                        adjusted_spans,
                        adjusted_decisions,
                        _span_key(candidate_span),
                    )
                    applied = applied or removed
                    span_action_count += 1
                continue

            if action_name == "restore":
                candidate_span = None
                if isinstance(action_candidate, dict):
                    candidate_span = action_candidate.get("candidate_span")
                if not (isinstance(candidate_span, list) and len(candidate_span) >= 2):
                    candidate_span = action_target_span
                if isinstance(candidate_span, list) and len(candidate_span) >= 2:
                    adjusted_spans, adjusted_decisions, changed_local = _upsert_candidate_span(
                        adjusted_spans,
                        adjusted_decisions,
                        candidate=action_candidate,
                        target_span=[int(candidate_span[0]), int(candidate_span[1])],
                        review_summary_text=action_reason,
                    )
                    applied = applied or changed_local
                    span_action_count += 1
                continue

            if action_name == "adjust_boundary" and action_target_span is not None:
                adjusted_spans, adjusted_decisions, changed_local = _replace_best_overlapping_span(
                    adjusted_spans,
                    adjusted_decisions,
                    candidate=action_candidate,
                    target_span=action_target_span,
                    review_summary_text=action_reason,
                )
                applied = applied or changed_local
                span_action_count += 1

    if span_action_count > 0:
        recommendation = recommendation or "keep_final_result"

    if span_action_count == 0 and recommendation == "override_to_empty":
        adjusted_spans = []
        adjusted_decisions = []
        applied = True
    elif span_action_count == 0 and recommendation == "restore_candidate_span" and recommended_span is not None:
        adjusted_spans = [recommended_span]
        if selected_candidate is not None:
            adjusted_decisions = [
                _candidate_record_to_span_decision(
                    selected_candidate,
                    reported_span=recommended_span,
                    review_summary=review_summary,
                )
            ]
        else:
            adjusted_decisions = [
                {
                    "reported_span": [int(recommended_span[0]), int(recommended_span[1])],
                    "basis_type": "direct_evidence",
                    "anchor_span": [int(recommended_span[0]), int(recommended_span[1])],
                    "anchor_top_point": None,
                    "supporting_tools": [],
                    "left_observed_extension": 0,
                    "right_observed_extension": 0,
                    "reason": review_summary,
                }
            ]
        applied = True
    elif span_action_count == 0 and recommendation == "adjust_final_span" and recommended_span is not None:
        old_span_key: Optional[Tuple[int, int]] = None
        if adjusted_spans:
            replace_idx = 0
            best_overlap = -1
            for idx, span in enumerate(adjusted_spans):
                overlap = _span_overlap_size(span, recommended_span)
                if overlap > best_overlap:
                    best_overlap = overlap
                    replace_idx = idx
            old_span_key = _span_key(adjusted_spans[replace_idx])
            adjusted_spans[replace_idx] = [int(recommended_span[0]), int(recommended_span[1])]
        else:
            adjusted_spans = [[int(recommended_span[0]), int(recommended_span[1])]]
        if selected_candidate is not None:
            replacement_decision = _candidate_record_to_span_decision(
                selected_candidate,
                reported_span=recommended_span,
                review_summary=review_summary,
            )
        else:
            replacement_decision = {
                "reported_span": [int(recommended_span[0]), int(recommended_span[1])],
                "basis_type": "direct_evidence",
                "anchor_span": [int(recommended_span[0]), int(recommended_span[1])],
                "anchor_top_point": None,
                "supporting_tools": [],
                "left_observed_extension": 0,
                "right_observed_extension": 0,
                    "reason": review_summary,
                }
        updated_decisions: List[Dict[str, Any]] = []
        replaced = False
        for item in adjusted_decisions:
            if not isinstance(item, dict):
                continue
            reported_span = item.get("reported_span")
            if (
                old_span_key is not None
                and isinstance(reported_span, list)
                and len(reported_span) >= 2
                and _span_key(reported_span) == old_span_key
                and not replaced
            ):
                updated_decisions.append(replacement_decision)
                replaced = True
            else:
                updated_decisions.append(copy.deepcopy(item))
        if not replaced:
            updated_decisions.append(replacement_decision)
        adjusted_decisions = updated_decisions
        applied = True

    adjusted_spans, _span_warnings = _normalize_predicted_spans_no_merge(adjusted_spans, window_points=window_points)
    adjusted_decisions, _decision_warnings = _normalize_span_decisions(adjusted_decisions, window_points=window_points)
    changed = adjusted_spans != before_spans

    return adjusted_spans, adjusted_decisions, {
        "recommendation": recommendation or None,
        "summary": review_summary,
        "recommended_candidate_id": recommended_candidate_id,
        "recommended_candidate_type": recommended_candidate_type,
        "recommended_span": [int(recommended_span[0]), int(recommended_span[1])] if recommended_span is not None else None,
        "span_actions": copy.deepcopy(span_actions) if isinstance(span_actions, list) else [],
        "span_actions_applied": int(span_action_count),
        "applied": bool(applied),
        "changed": bool(changed),
        "final_spans_before_review": copy.deepcopy(before_spans),
        "final_spans_after_review": copy.deepcopy(adjusted_spans),
        "span_decisions_before_review": copy.deepcopy(before_decisions),
        "span_decisions_after_review": copy.deepcopy(adjusted_decisions),
    }


def _is_alignment_recovered_by_review(
    *,
    alignment_validation: Dict[str, Any],
    review_adjusted_spans: List[List[int]],
    review_adjusted_span_decisions: List[Dict[str, Any]],
    secondary_review_execution_meta: Dict[str, Any],
    candidate_records: List[Dict[str, Any]],
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> bool:
    if bool(alignment_validation.get("passed", False)):
        return False
    if not isinstance(secondary_review_execution_meta, dict):
        return False

    normalized_spans, _ = _normalize_predicted_spans_no_merge(review_adjusted_spans, window_points=window_points)
    normalized_decisions, _ = _normalize_span_decisions(review_adjusted_span_decisions, window_points=window_points)

    if not normalized_spans and not normalized_decisions:
        recommendation = str(secondary_review_execution_meta.get("recommendation", "") or "").strip()
        if recommendation in {"override_to_empty", "keep_final_result", "reference_unavailable", ""}:
            return True
        if bool(secondary_review_execution_meta.get("applied", False)):
            return True
        return False

    if not bool(secondary_review_execution_meta.get("applied", False)):
        return False

    span_keys = {_span_key(span) for span in normalized_spans}
    decision_keys = {
        _span_key(item["reported_span"])
        for item in normalized_decisions
        if isinstance(item, dict) and isinstance(item.get("reported_span"), list) and len(item["reported_span"]) >= 2
    }
    if span_keys != decision_keys:
        return False

    candidate_keys = {
        _span_key(item.get("candidate_span"))
        for item in candidate_records
        if isinstance(item, dict) and isinstance(item.get("candidate_span"), list) and len(item.get("candidate_span")) >= 2
    }
    if not span_keys.issubset(candidate_keys):
        return False

    for decision in normalized_decisions:
        if not isinstance(decision, dict):
            return False
        reported_span = decision.get("reported_span")
        if not isinstance(reported_span, list) or len(reported_span) < 2:
            return False
        matching_candidates = [
            item
            for item in candidate_records
            if isinstance(item, dict)
            and isinstance(item.get("candidate_span"), list)
            and len(item.get("candidate_span")) >= 2
            and _span_key(item.get("candidate_span")) == _span_key(reported_span)
        ]
        if not matching_candidates:
            return False
    return True


def _infer_anchor_top_point(
    span_decision: Dict[str, Any],
    evidence_catalog: Dict[str, Any],
) -> Optional[int]:
    anchor_top_point = span_decision.get("anchor_top_point")
    if anchor_top_point is not None:
        try:
            return int(anchor_top_point)
        except Exception:
            return None
    anchor_span = span_decision.get("anchor_span")
    if not isinstance(anchor_span, list) or len(anchor_span) < 2:
        return None
    anchor_key = _span_key(anchor_span)
    for record in evidence_catalog.get("event_records", []):
        if not isinstance(record, dict):
            continue
        span = record.get("span")
        if not isinstance(span, list) or len(span) < 2:
            continue
        if _span_key(span) != anchor_key:
            continue
        top_point_index = record.get("top_point_index")
        if top_point_index is None:
            continue
        try:
            return int(top_point_index)
        except Exception:
            return None
    return None


def _apply_deterministic_boundary_suppression(
    *,
    evidence_spans: List[List[int]],
    suppressed_evidence_spans: List[List[int]],
    final_spans: List[List[int]],
    span_decisions: List[Dict[str, Any]],
    observed_mask_window: np.ndarray,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Tuple[List[List[int]], List[List[int]], List[List[int]], List[Dict[str, Any]], Dict[str, Any]]:
    observed = np.asarray(observed_mask_window, dtype=np.int32).reshape(-1)
    evidence_spans_out = copy.deepcopy(evidence_spans)
    suppressed_evidence_spans_out = copy.deepcopy(suppressed_evidence_spans)
    final_spans_out = copy.deepcopy(final_spans)
    suppressed_keys = set()
    suppression_records: List[Dict[str, Any]] = []

    evidence_keys = {_span_key(span) for span in evidence_spans_out}
    existing_suppressed_keys = {_span_key(span) for span in suppressed_evidence_spans_out}

    for decision in span_decisions:
        if not isinstance(decision, dict):
            continue
        reported_span = decision.get("reported_span")
        if not isinstance(reported_span, list) or len(reported_span) < 2:
            continue
        left = int(reported_span[0])
        right = int(reported_span[1])
        touches_boundary = left == 0 or right == (window_points - 1)
        observed_len = _count_observed_points_between(observed, left, right)
        supporting_tools = [
            str(name).strip()
            for name in (decision.get("supporting_tools") or [])
            if isinstance(name, str) and str(name).strip()
        ]
        detector_tools = [name for name in supporting_tools if name.startswith("detect_")]
        has_classifier_support = "classify_anomaly_event" in supporting_tools
        if (
            touches_boundary
            and observed_len <= 3
            and len(set(detector_tools)) == 1
            and not has_classifier_support
        ):
            reported_key = _span_key([left, right])
            suppressed_keys.add(reported_key)
            anchor_span = decision.get("anchor_span")
            suppressed_candidate = anchor_span if isinstance(anchor_span, list) and len(anchor_span) >= 2 else [left, right]
            candidate_key = _span_key(suppressed_candidate)
            if candidate_key not in existing_suppressed_keys:
                suppressed_evidence_spans_out.append([int(suppressed_candidate[0]), int(suppressed_candidate[1])])
                existing_suppressed_keys.add(candidate_key)
            suppression_records.append(
                {
                    "reported_span": [left, right],
                    "reason": "deterministic_boundary_suppression",
                    "observed_points": int(observed_len),
                    "supporting_tools": supporting_tools,
                }
            )

    if suppressed_keys:
        final_spans_out = [span for span in final_spans_out if _span_key(span) not in suppressed_keys]
        filtered_evidence_spans: List[List[int]] = []
        for span in evidence_spans_out:
            if _span_key(span) not in suppressed_keys:
                filtered_evidence_spans.append(span)
        evidence_spans_out = filtered_evidence_spans

    final_decisions_out: List[Dict[str, Any]] = []
    for decision in span_decisions:
        if not isinstance(decision, dict):
            continue
        reported_span = decision.get("reported_span")
        if not isinstance(reported_span, list) or len(reported_span) < 2:
            final_decisions_out.append(copy.deepcopy(decision))
            continue
        if _span_key(reported_span) in suppressed_keys:
            continue
        final_decisions_out.append(copy.deepcopy(decision))

    evidence_spans_out, _ = _normalize_predicted_spans_no_merge(evidence_spans_out, window_points=window_points)
    suppressed_evidence_spans_out, _ = _normalize_predicted_spans_no_merge(
        suppressed_evidence_spans_out,
        window_points=window_points,
    )
    final_spans_out, _ = _normalize_predicted_spans_no_merge(final_spans_out, window_points=window_points)
    return (
        evidence_spans_out,
        suppressed_evidence_spans_out,
        final_spans_out,
        final_decisions_out,
        {
            "applied": bool(suppression_records),
            "suppressed_records": suppression_records,
        },
    )


def _apply_single_point_label_fill(
    *,
    final_spans: List[List[int]],
    span_decisions: List[Dict[str, Any]],
    values_window: np.ndarray,
    observed_mask_window: np.ndarray,
    evidence_catalog: Dict[str, Any],
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Tuple[List[List[int]], List[Dict[str, Any]], Dict[str, Any]]:
    adjusted_spans = copy.deepcopy(final_spans)
    adjusted_decisions = copy.deepcopy(span_decisions)
    decision_by_key = {
        _span_key(item["reported_span"]): item
        for item in span_decisions
        if isinstance(item, dict) and isinstance(item.get("reported_span"), list) and len(item["reported_span"]) >= 2
    }
    adjusted_decision_by_key = {
        _span_key(item["reported_span"]): item
        for item in adjusted_decisions
        if isinstance(item, dict) and isinstance(item.get("reported_span"), list) and len(item["reported_span"]) >= 2
    }
    values = np.asarray(values_window, dtype=float).reshape(-1)
    observed = np.asarray(observed_mask_window, dtype=np.int32).reshape(-1)
    diff_scale = _estimate_observed_diff_scale(values, observed)
    jump_threshold = max(3.0 * diff_scale, 400.0)
    recovery_threshold = max(2.5 * diff_scale, 400.0)

    left_fill_points: List[int] = []
    right_fill_points: List[int] = []

    for span in adjusted_spans:
        span_key_before = _span_key(span)
        decision = decision_by_key.get(span_key_before)
        adjusted_decision = adjusted_decision_by_key.get(span_key_before)
        if not decision:
            continue
        basis_type = str(decision.get("basis_type", "")).strip()
        if basis_type not in {"direct_evidence", "top_point_reconstruction"}:
            continue

        anchor_top_point = _infer_anchor_top_point(decision, evidence_catalog)

        if basis_type == "direct_evidence" and anchor_top_point is not None and int(anchor_top_point) == int(span[0]):
            prev_idx = _previous_observed_index(observed, int(span[0]) - 1)
            if prev_idx is not None and np.isfinite(values[prev_idx]) and np.isfinite(values[int(span[0])]):
                boundary_jump = abs(float(values[int(span[0])] - values[prev_idx]))
                if boundary_jump >= jump_threshold:
                    span[0] = int(prev_idx)
                    if adjusted_decision is not None:
                        adjusted_decision["reported_span"] = [int(span[0]), int(span[1])]
                        adjusted_decision["left_observed_extension"] = int(
                            adjusted_decision.get("left_observed_extension", 0)
                        ) + 1
                    left_fill_points.append(int(prev_idx))

        if basis_type == "top_point_reconstruction" and anchor_top_point is not None and int(span[1]) >= int(anchor_top_point):
            next_idx = _next_observed_index(observed, int(span[1]) + 1)
            prev_idx = _previous_observed_index(observed, int(span[1]) - 1)
            if (
                next_idx is not None
                and prev_idx is not None
                and np.isfinite(values[next_idx])
                and np.isfinite(values[int(span[1])])
                and np.isfinite(values[prev_idx])
            ):
                step_into_edge = float(values[int(span[1])] - values[prev_idx])
                step_out_of_edge = float(values[next_idx] - values[int(span[1])])
                if (
                    step_into_edge != 0.0
                    and step_out_of_edge != 0.0
                    and np.sign(step_into_edge) == np.sign(step_out_of_edge)
                    and abs(step_out_of_edge) >= recovery_threshold
                ):
                    span[1] = int(next_idx)
                    if adjusted_decision is not None:
                        adjusted_decision["reported_span"] = [int(span[0]), int(span[1])]
                        adjusted_decision["right_observed_extension"] = int(
                            adjusted_decision.get("right_observed_extension", 0)
                        ) + 1
                    right_fill_points.append(int(next_idx))

    normalized_spans, _warnings = _normalize_predicted_spans_no_merge(adjusted_spans, window_points=window_points)
    return normalized_spans, adjusted_decisions, {
        "applied": bool(left_fill_points or right_fill_points),
        "left_fill_points": left_fill_points,
        "right_fill_points": right_fill_points,
        "jump_threshold": float(jump_threshold),
        "recovery_threshold": float(recovery_threshold),
    }


def _validate_llm_span_alignment(
    *,
    verdict: Dict[str, Any],
    trace: List[Dict[str, Any]],
    observed_mask_window: np.ndarray,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Dict[str, Any]:
    warnings: List[str] = []
    errors: List[str] = []
    catalog = _extract_tool_evidence_catalog(trace, window_points=window_points)

    for required_key in [
        "analysis_rationale",
        "inferred_anomaly_types",
        "used_tools_summary",
        "evidence_spans",
        "anomalous_spans",
        "span_decisions",
    ]:
        if required_key not in verdict:
            errors.append(f"final verdict is missing required field '{required_key}'")

    evidence_spans, evidence_warnings = _normalize_predicted_spans_no_merge(
        verdict.get("evidence_spans", []),
        window_points=window_points,
    )
    suppressed_evidence_spans, suppressed_warnings = _normalize_predicted_spans_no_merge(
        verdict.get("suppressed_evidence_spans", []),
        window_points=window_points,
    )
    final_spans, final_warnings = _normalize_predicted_spans_no_merge(
        verdict.get("anomalous_spans", []),
        window_points=window_points,
    )
    span_decisions, decision_warnings = _normalize_span_decisions(
        verdict.get("span_decisions", []),
        window_points=window_points,
    )

    warnings.extend([f"evidence_spans: {w}" for w in evidence_warnings])
    warnings.extend([f"suppressed_evidence_spans: {w}" for w in suppressed_warnings])
    warnings.extend([f"anomalous_spans: {w}" for w in final_warnings])
    warnings.extend([f"span_decisions: {w}" for w in decision_warnings])

    evidence_spans, suppressed_evidence_spans, final_spans, span_decisions, detect_ruptures_semantic_warnings = _normalize_detect_ruptures_verdict_semantics(
        evidence_spans=evidence_spans,
        suppressed_evidence_spans=suppressed_evidence_spans,
        final_spans=final_spans,
        span_decisions=span_decisions,
        evidence_catalog=catalog,
        window_points=window_points,
    )
    warnings.extend(detect_ruptures_semantic_warnings)

    allowed_basis_types = {
        "direct_evidence",
        "shoulder_expansion",
        "top_point_reconstruction",
        "regime_fragment_restoration",
    }
    top_point_indices = {
        int(item["t_index"])
        for item in catalog["top_points"]
        if isinstance(item, dict) and item.get("t_index") is not None
    }
    tool_names = set(catalog["tool_names"])

    for span in evidence_spans:
        if _lookup_event_record_by_exact_anchor(catalog, span) is None:
            errors.append(f"evidence_span {span} is not anchored to any detector event span")

    for span in suppressed_evidence_spans:
        if _lookup_event_record_by_exact_anchor(catalog, span) is None:
            errors.append(f"suppressed_evidence_span {span} is not anchored to any detector event span")

    final_span_keys = [_span_key(span) for span in final_spans]
    decision_span_keys = [_span_key(item["reported_span"]) for item in span_decisions]
    if (not final_spans) and evidence_spans:
        errors.append("when anomalous_spans is empty, tool-supported spans should be reported in suppressed_evidence_spans, not evidence_spans")
    if len(final_span_keys) != len(set(final_span_keys)):
        errors.append("anomalous_spans contains duplicate spans")
    if len(decision_span_keys) != len(set(decision_span_keys)):
        errors.append("span_decisions contains duplicate reported_span entries")
    if set(final_span_keys) != set(decision_span_keys):
        errors.append("span_decisions must provide exactly one record for each anomalous_span")

    for item in span_decisions:
        basis_type = item.get("basis_type")
        reported_span = item.get("reported_span")
        anchor_span = item.get("anchor_span")
        anchor_top_point = item.get("anchor_top_point")
        regime_side = item.get("regime_side")
        supporting_tools = item.get("supporting_tools", [])
        reason = item.get("reason", "")

        if basis_type not in allowed_basis_types:
            errors.append(f"reported_span {reported_span} has invalid basis_type '{basis_type}'")
            continue
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"reported_span {reported_span} is missing a non-empty reason")
        if not isinstance(supporting_tools, list) or not supporting_tools:
            errors.append(f"reported_span {reported_span} is missing supporting_tools")
        else:
            unknown_tools = [name for name in supporting_tools if name not in tool_names]
            if unknown_tools:
                errors.append(
                    f"reported_span {reported_span} references supporting_tools not present in trace: {unknown_tools}"
                )

        if basis_type == "direct_evidence":
            if _span_key(reported_span) not in {_span_key(span) for span in evidence_spans}:
                errors.append(
                    f"direct_evidence reported_span {reported_span} must exactly match one evidence_span"
                )
            if _lookup_event_record_by_exact_anchor(
                catalog,
                reported_span,
                supporting_tools=supporting_tools,
                anchor_top_point=anchor_top_point,
            ) is None:
                errors.append(
                    f"direct_evidence reported_span {reported_span} is not semantically anchored to supporting detector evidence"
                )
            if anchor_span is not None and _span_key(anchor_span) != _span_key(reported_span):
                errors.append(
                    f"direct_evidence reported_span {reported_span} must not change span boundaries relative to anchor_span"
                )

        elif basis_type == "shoulder_expansion":
            if anchor_span is None:
                errors.append(f"shoulder_expansion reported_span {reported_span} requires anchor_span")
                continue
            if _span_key(anchor_span) not in {_span_key(span) for span in evidence_spans}:
                errors.append(
                    f"shoulder_expansion anchor_span {anchor_span} is not present in evidence_spans"
                )
                continue
            if _lookup_event_record_by_exact_anchor(
                catalog,
                anchor_span,
                supporting_tools=supporting_tools,
                anchor_top_point=anchor_top_point,
            ) is None:
                errors.append(
                    f"shoulder_expansion anchor_span {anchor_span} is not semantically anchored to supporting detector evidence"
                )
                continue
            if not (reported_span[0] <= anchor_span[0] and reported_span[1] >= anchor_span[1]):
                errors.append(
                    f"shoulder_expansion reported_span {reported_span} must contain anchor_span {anchor_span}"
                )
                continue
            left_extension = _count_observed_points_between(
                observed_mask_window,
                reported_span[0],
                anchor_span[0] - 1,
            )
            right_extension = _count_observed_points_between(
                observed_mask_window,
                anchor_span[1] + 1,
                reported_span[1],
            )
            if left_extension > 2 or right_extension > 2:
                errors.append(
                    f"shoulder_expansion reported_span {reported_span} extends too far beyond anchor_span {anchor_span}"
                )

        elif basis_type == "top_point_reconstruction":
            if anchor_top_point is None:
                errors.append(f"top_point_reconstruction reported_span {reported_span} requires anchor_top_point")
                continue
            if int(anchor_top_point) not in top_point_indices:
                errors.append(
                    f"top_point_reconstruction reported_span {reported_span} anchor_top_point={anchor_top_point} "
                    "is not anchored to any detector top_point"
                )
            if not (reported_span[0] <= int(anchor_top_point) <= reported_span[1]):
                errors.append(
                    f"top_point_reconstruction reported_span {reported_span} must contain anchor_top_point={anchor_top_point}"
                )
            if _count_observed_points_between(observed_mask_window, reported_span[0], reported_span[1]) > 4:
                errors.append(
                    f"top_point_reconstruction reported_span {reported_span} is too long for a short-fragment reconstruction"
                )

        elif basis_type == "regime_fragment_restoration":
            if regime_side not in {"pre_change", "post_change", "event_segment"}:
                errors.append(
                    f"regime_fragment_restoration reported_span {reported_span} requires regime_side in "
                    "{pre_change, post_change, event_segment}"
                )
                continue
            observed_support = _count_observed_points_between(
                observed_mask_window,
                reported_span[0],
                reported_span[1],
            )
            if observed_support < 4 or observed_support > 24:
                errors.append(
                    f"regime_fragment_restoration reported_span {reported_span} must contain between 4 and 24 observed points"
                )
            anchored = False
            if anchor_span is not None and _lookup_event_record_by_exact_anchor(
                catalog,
                anchor_span,
                supporting_tools=supporting_tools,
                anchor_top_point=anchor_top_point,
            ) is not None:
                anchored = True
            if not anchored and "detect_ruptures" in supporting_tools:
                resolved_anchor_record = _resolve_detect_ruptures_exact_anchor_record(
                    catalog,
                    reported_span=reported_span,
                    anchor_span=anchor_span if isinstance(anchor_span, list) and len(anchor_span) >= 2 else None,
                    supporting_tools=supporting_tools,
                    anchor_top_point=anchor_top_point,
                    max_gap_points=6,
                )
                if isinstance(resolved_anchor_record, dict):
                    resolved_anchor_span = resolved_anchor_record.get("span")
                    if isinstance(resolved_anchor_span, list) and len(resolved_anchor_span) >= 2:
                        anchor_span = [int(resolved_anchor_span[0]), int(resolved_anchor_span[1])]
                        anchored = True
            if not anchored and anchor_top_point is not None:
                for top_point in catalog["top_points"]:
                    if not isinstance(top_point, dict):
                        continue
                    try:
                        if int(top_point.get("t_index")) != int(anchor_top_point):
                            continue
                    except Exception:
                        continue
                    tool_name = str(top_point.get("tool_name", "") or "")
                    if supporting_tools and tool_name not in supporting_tools:
                        continue
                    if tool_prefers_regime_fragment(tool_name):
                        anchored = True
                        break
            if not anchored:
                errors.append(
                    f"regime_fragment_restoration reported_span {reported_span} is not anchored to regime-style detector evidence"
                )
                continue
            if regime_side == "pre_change" and anchor_top_point is not None:
                if reported_span[1] > int(anchor_top_point):
                    errors.append(
                        f"pre_change regime_fragment_restoration reported_span {reported_span} must not extend beyond anchor_top_point={anchor_top_point}"
                    )
                if int(anchor_top_point) - reported_span[1] > 1:
                    errors.append(
                        f"pre_change regime_fragment_restoration reported_span {reported_span} must terminate adjacent to anchor_top_point={anchor_top_point}"
                    )
            elif regime_side == "post_change" and anchor_top_point is not None:
                if reported_span[0] < int(anchor_top_point):
                    errors.append(
                        f"post_change regime_fragment_restoration reported_span {reported_span} must start at or after anchor_top_point={anchor_top_point}"
                    )
                if reported_span[0] - int(anchor_top_point) > 1:
                    errors.append(
                        f"post_change regime_fragment_restoration reported_span {reported_span} must start adjacent to anchor_top_point={anchor_top_point}"
                    )
            elif regime_side == "event_segment":
                if anchor_span is None:
                    errors.append(
                        f"event_segment regime_fragment_restoration reported_span {reported_span} requires anchor_span"
                    )
                else:
                    left_extension = _count_observed_points_between(
                        observed_mask_window,
                        min(reported_span[0], anchor_span[0]),
                        max(reported_span[0], anchor_span[0]) - 1,
                    )
                    right_extension = _count_observed_points_between(
                        observed_mask_window,
                        min(reported_span[1], anchor_span[1]) + 1,
                        max(reported_span[1], anchor_span[1]),
                    )
                    allowed_extension = 1 if "detect_ruptures" in supporting_tools else 2
                    if left_extension > allowed_extension or right_extension > allowed_extension:
                        errors.append(
                            f"event_segment regime_fragment_restoration reported_span {reported_span} extends too far beyond anchor_span {anchor_span}"
                        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "normalized_evidence_spans": evidence_spans,
        "normalized_suppressed_evidence_spans": suppressed_evidence_spans,
        "normalized_final_spans": final_spans,
        "normalized_span_decisions": span_decisions,
        "tool_evidence_catalog": catalog,
    }


def _try_extract_preprocessed_window(
    parsed_result: Any,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[int]], Optional[str]]:
    if not isinstance(parsed_result, dict):
        return None, None, None, "preprocessing result is not a dict"

    X_candidate = parsed_result.get("X")
    residual_candidate = parsed_result.get("residual")

    if X_candidate is None and residual_candidate is None:
        return None, None, None, "preprocessing result does not contain key 'X' or 'residual'"

    X_arr: Optional[np.ndarray] = None
    if X_candidate is not None:
        try:
            X_arr = np.asarray(X_candidate, dtype=float)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(-1, 1)
            if X_arr.ndim != 2:
                return None, None, None, f"preprocessing X has invalid shape: {X_arr.shape}"
        except Exception as exc:
            return None, None, None, f"failed to cast preprocessing X to ndarray: {exc}"

    residual_arr: Optional[np.ndarray] = None
    if residual_candidate is not None:
        try:
            residual_arr = np.asarray(residual_candidate, dtype=float)
            if residual_arr.ndim == 1:
                residual_arr = residual_arr.reshape(-1, 1)
            if residual_arr.ndim != 2:
                return None, None, None, f"preprocessing residual has invalid shape: {residual_arr.shape}"
        except Exception as exc:
            return None, None, None, f"failed to cast preprocessing residual to ndarray: {exc}"

    ref_rows = None
    if X_arr is not None:
        ref_rows = X_arr.shape[0]
    elif residual_arr is not None:
        ref_rows = residual_arr.shape[0]

    ts_candidate = parsed_result.get("timestamps_ms")
    ts_list: Optional[List[int]] = None
    if ts_candidate is not None:
        try:
            ts_list = [int(x) for x in ts_candidate]
        except Exception as exc:
            return None, None, None, f"failed to parse preprocessing timestamps_ms: {exc}"
        if ref_rows is not None and len(ts_list) != ref_rows:
            return None, None, None, (
                f"preprocessing timestamps length {len(ts_list)} does not match rows {ref_rows}"
            )

    return X_arr, residual_arr, ts_list, None


def _extract_json_candidate_blocks(content: str) -> List[str]:
    if not content:
        return []
    out: List[str] = []
    stack = 0
    start_idx: Optional[int] = None
    for idx, ch in enumerate(content):
        if ch == "{":
            if stack == 0:
                start_idx = idx
            stack += 1
        elif ch == "}":
            if stack > 0:
                stack -= 1
                if stack == 0 and start_idx is not None:
                    out.append(content[start_idx : idx + 1])
                    start_idx = None
    fenced = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", content)
    out.extend(fenced)
    return list(dict.fromkeys(out))


def _try_parse_final_verdict_from_content(content: Any) -> Optional[Dict[str, Any]]:
    if content is None:
        return None
    if isinstance(content, list):
        text = ""
        for item in content:
            if isinstance(item, dict):
                text += str(item.get("text", "")) + "\n"
            else:
                text += str(item) + "\n"
    else:
        text = str(content)

    for candidate in _extract_json_candidate_blocks(text):
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if not isinstance(parsed, dict):
            continue
        required = {
            "analysis_rationale",
            "inferred_anomaly_types",
            "used_tools_summary",
            "evidence_spans",
            "anomalous_spans",
            "span_decisions",
        }
        if required.issubset(set(parsed.keys())):
            return parsed
    return None


def _parse_int_csv(raw: str) -> List[int]:
    raw = (raw or "").strip()
    if not raw:
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _resolve_kpi_csv_path() -> Path:
    kpi_root = Path(os.getenv("KPI_DATA_ROOT", str(DEFAULT_KPI_ROOT))).resolve()
    csv_override = os.getenv("KPI_CSV_PATH", "").strip()

    if csv_override:
        csv_path = Path(csv_override).resolve()
    else:
        kpi_id = os.getenv("KPI_ID", "").strip()
        if not kpi_id:
            raise ValueError("Specify a single KPI CSV by setting either KPI_CSV_PATH or KPI_ID.")

        date_str = os.getenv("KPI_DATE", "").strip() or DEFAULT_KPI_CASES.get(kpi_id, "")
        if not date_str:
            raise ValueError(f"KPI_ID={kpi_id} does not have a configured default anomaly date; provide KPI_DATE explicitly.")

        csv_path = (kpi_root / kpi_id / f"{date_str}.csv").resolve()

    if csv_path.suffix.lower() != ".csv":
        raise ValueError(f"KPI_CSV_PATH must point to a single CSV file: {csv_path}")

    if kpi_root != csv_path and kpi_root not in csv_path.parents:
        raise ValueError(f"KPI CSV files must be loaded from under {kpi_root}; illegal path: {csv_path}")

    if not csv_path.exists():
        raise FileNotFoundError(f"KPI CSV file was not found: {csv_path}")

    return csv_path


def _load_single_kpi_day_csv(csv_path: Path) -> Dict[str, Any]:
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        required = {"timestamp", "value", "label", "KPI ID"}
        if not required.issubset(set(fieldnames)):
            raise ValueError(f"CSV columns are incomplete: required={sorted(required)}, actual={fieldnames}")
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError(f"CSV file is empty: {csv_path}")

    parsed_rows: List[Tuple[int, float, int, str]] = []
    for idx, row in enumerate(rows):
        try:
            ts_sec = int(row["timestamp"])
            value = float(row["value"])
            label = int(float(row["label"]))
            kpi_id = str(row["KPI ID"]).strip()
        except Exception as exc:
            raise ValueError(f"Failed to parse CSV row {idx + 2}: {exc}") from exc
        if label not in {0, 1}:
            raise ValueError(f"CSV row {idx + 2} has an invalid label (expected 0 or 1): {label}")
        parsed_rows.append((ts_sec, value, label, kpi_id))

    parsed_rows.sort(key=lambda x: x[0])

    timestamps_sec = [row[0] for row in parsed_rows]
    if len(set(timestamps_sec)) != len(timestamps_sec):
        raise ValueError(f"CSV contains duplicate timestamps, which this version does not accept: {csv_path}")

    kpi_ids = {row[3] for row in parsed_rows}
    if len(kpi_ids) != 1:
        raise ValueError(f"CSV contains multiple KPI IDs: {sorted(kpi_ids)}")

    return {
        "kpi_id": parsed_rows[0][3],
        "timestamps_sec": np.asarray(timestamps_sec, dtype=np.int64),
        "values": np.asarray([row[1] for row in parsed_rows], dtype=float).reshape(-1, 1),
        "labels": np.asarray([row[2] for row in parsed_rows], dtype=np.int32),
        "csv_path": str(csv_path),
        "date_str": csv_path.stem,
    }


def _densify_single_kpi_day(day_obj: Dict[str, Any]) -> Dict[str, Any]:
    timestamps_sec = np.asarray(day_obj["timestamps_sec"], dtype=np.int64).reshape(-1)
    values = np.asarray(day_obj["values"], dtype=float).reshape(-1, 1)
    labels = np.asarray(day_obj["labels"], dtype=np.int32).reshape(-1)

    if timestamps_sec.shape[0] != values.shape[0] or timestamps_sec.shape[0] != labels.shape[0]:
        raise ValueError("timestamp/value/label lengths are inconsistent.")

    date_str = str(day_obj["date_str"])
    try:
        day_start_sec = int(datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=DEFAULT_KPI_TIMEZONE).timestamp())
    except Exception as exc:
        raise ValueError(f"Could not parse the calendar date from the file name: {date_str}") from exc
    dense_timestamps_sec = np.arange(
        day_start_sec,
        day_start_sec + DEFAULT_KPI_DAY_POINTS * DEFAULT_KPI_INTERVAL_SEC,
        DEFAULT_KPI_INTERVAL_SEC,
        dtype=np.int64,
    )

    dense_values = np.full((DEFAULT_KPI_DAY_POINTS, 1), np.nan, dtype=float)
    dense_labels = np.zeros((DEFAULT_KPI_DAY_POINTS,), dtype=np.int32)
    observed_mask = np.zeros((DEFAULT_KPI_DAY_POINTS,), dtype=np.int32)

    dense_lookup = {int(ts): idx for idx, ts in enumerate(dense_timestamps_sec.tolist())}
    for ts_sec, value, label in zip(timestamps_sec.tolist(), values[:, 0].tolist(), labels.tolist()):
        if ts_sec not in dense_lookup:
            raise ValueError(f"Timestamp falls outside the current calendar-day 1440-point timeline: {ts_sec}")
        dense_idx = dense_lookup[ts_sec]
        dense_values[dense_idx, 0] = float(value)
        dense_labels[dense_idx] = int(label)
        observed_mask[dense_idx] = 1

    unknown_mask = 1 - observed_mask
    timestamps_ms = (dense_timestamps_sec * 1000).astype(np.int64)

    return {
        **day_obj,
        "day_start_sec": day_start_sec,
        "timestamps_ms_dense": timestamps_ms,
        "values_dense": dense_values,
        "labels_dense": dense_labels,
        "observed_mask_dense": observed_mask,
        "unknown_mask_dense": unknown_mask,
        "missing_points": int(np.sum(unknown_mask)),
        "observed_points": int(np.sum(observed_mask)),
        "positive_points_observed_raw": int(np.sum(labels)),
    }


def _spans_to_binary(spans: List[List[int]], length: int) -> np.ndarray:
    arr = np.zeros((length,), dtype=np.int32)
    for span in spans:
        if not isinstance(span, list) or len(span) < 2:
            continue
        left = max(0, int(span[0]))
        right = min(length - 1, int(span[1]))
        if left <= right:
            arr[left : right + 1] = 1
    return arr


def _apply_observed_run_rule(
    labels_dense: np.ndarray,
    observed_mask_dense: np.ndarray,
    min_run_points: int = WINDOW_GT_MIN_CONTIGUOUS_POINTS,
) -> np.ndarray:
    labels_arr = np.asarray(labels_dense, dtype=np.int32).reshape(-1)
    observed_arr = np.asarray(observed_mask_dense, dtype=np.int32).reshape(-1)
    if labels_arr.shape != observed_arr.shape:
        raise ValueError("labels_dense and observed_mask_dense have inconsistent lengths.")

    out = np.zeros_like(labels_arr, dtype=np.int32)
    current_run: List[int] = []
    for idx, is_observed in enumerate(observed_arr.tolist()):
        if int(is_observed) != 1:
            continue

        if int(labels_arr[idx]) == 1:
            current_run.append(idx)
        else:
            if len(current_run) >= min_run_points:
                out[current_run] = 1
            current_run = []

    if len(current_run) >= min_run_points:
        out[current_run] = 1

    return out


def _compute_masked_point_confusion_summary(
    pred_labels_dense: np.ndarray,
    gt_labels_dense: np.ndarray,
    eval_mask_dense: np.ndarray,
) -> Dict[str, int]:
    pred = np.asarray(pred_labels_dense, dtype=np.int32).reshape(-1)
    gt = np.asarray(gt_labels_dense, dtype=np.int32).reshape(-1)
    mask = np.asarray(eval_mask_dense, dtype=np.int32).reshape(-1)
    if pred.shape != gt.shape or pred.shape != mask.shape:
        raise ValueError("pred/gt/mask lengths are inconsistent.")

    valid = mask == 1
    summary = _new_confusion_summary()
    summary["ignored_unknown"] = int(np.sum(~valid))
    summary["tp"] = int(np.sum((pred == 1) & (gt == 1) & valid))
    summary["fp"] = int(np.sum((pred == 1) & (gt == 0) & valid))
    summary["fn"] = int(np.sum((pred == 0) & (gt == 1) & valid))
    summary["tn"] = int(np.sum((pred == 0) & (gt == 0) & valid))
    return summary


def _new_confusion_summary() -> Dict[str, int]:
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "ignored_unknown": 0}


def _accumulate_token_usage(dst: Dict[str, int], src: Dict[str, int]) -> None:
    dst["prompt_tokens"] += int(src.get("prompt_tokens", 0))
    dst["completion_tokens"] += int(src.get("completion_tokens", 0))
    dst["total_tokens"] += int(src.get("total_tokens", 0))


def _update_confusion_summary(summary: Dict[str, int], pred: bool, gt: bool) -> None:
    if pred and gt:
        summary["tp"] += 1
    elif pred and (not gt):
        summary["fp"] += 1
    elif (not pred) and gt:
        summary["fn"] += 1
    else:
        summary["tn"] += 1


def save_run_log(payload: Dict[str, Any], log_dir: str, prefix: str) -> str:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = Path(log_dir) / f"{prefix}_{ts}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


# ============================================================
# Main agent runner
# ============================================================
class QwenMCPAgentRunner:
    def __init__(self) -> None:
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()

        load_dotenv()
        api_key = os.getenv("CHATANYWHERE_API_KEY")
        if not api_key:
            raise RuntimeError("Missing CHATANYWHERE_API_KEY in .env configuration.")

        self.llm = AsyncOpenAI(api_key=api_key, base_url=BASE_URL, timeout=180.0)

    async def connect_mcp(self) -> None:
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server.server"],
            env=None,
        )
        read, write = await self.exit_stack.enter_async_context(stdio_client(server_params))
        self.session = await self.exit_stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()

    async def get_openai_tools(self) -> List[Dict[str, Any]]:
        assert self.session is not None, "MCP session is not connected."
        tools_response = await self.session.list_tools()

        openai_tools = []
        for t in tools_response.tools:
            schema = copy.deepcopy(t.inputSchema)

            keys_to_remove = [
                "X",
                "values",
                "timestamps_ms",
                "target_timestamps_ms",
                "baseline",
                "kpi_id",
                "current_csv_path",
                "window_idx",
                "current_values",
                "observed_mask",
                "candidate_records",
                "pool_summary",
            ]
            if "properties" in schema:
                for k in keys_to_remove:
                    schema["properties"].pop(k, None)

            if "required" in schema:
                schema["required"] = [r for r in schema["required"] if r not in keys_to_remove]

            if "properties" not in schema:
                schema["properties"] = {}
            if "required" not in schema:
                schema["required"] = []

            schema["properties"]["thought_process"] = {
                "type": "string",
                "description": "(MANDATORY) Detail your diagnostic hypothesis, evidence analysis, and reason for this tool call before proceeding.",
            }
            if "thought_process" not in schema["required"]:
                schema["required"].insert(0, "thought_process")

            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description or "",
                        "parameters": schema,
                    },
                }
            )

        final_schema = copy.deepcopy(FINAL_VERDICT_SCHEMA)
        if "properties" not in final_schema:
            final_schema["properties"] = {}
        if "required" not in final_schema:
            final_schema["required"] = []

        final_schema["properties"]["thought_process"] = {
            "type": "string",
            "description": "(MANDATORY) Detail your final diagnostic conclusion before submitting the verdict.",
        }
        if "thought_process" not in final_schema["required"]:
            final_schema["required"].insert(0, "thought_process")

        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": "submit_final_verdict",
                    "description": "Submit your final conclusion after sufficient sequential analysis and immediately stop execution.",
                    "parameters": final_schema,
                },
            }
        )
        return openai_tools

    async def run_sequential_state_machine(
        self,
        data_matrix: np.ndarray,
        timestamps_ms: List[int],
        config: dict,
    ) -> dict:
        T_total, N = data_matrix.shape
        window_points = int(config.get("window_points", DEFAULT_WINDOW_POINTS))
        step_points = int(config.get("step_points", DEFAULT_WINDOW_POINTS))
        max_turns = int(config.get("max_turns", 5))
        target_dim = config.get("target_dim", "Unknown")
        target_dim_display = config.get("target_dim_display", target_dim)
        target_machine = config.get("target_machine", "Unknown")
        window_idx_offset = int(config.get("window_idx_offset", 0))
        enable_secondary_review = bool(config.get("enable_secondary_review", False))
        secondary_review_config = copy.deepcopy(config.get("secondary_review_config", {}))
        current_csv_path = str(config.get("current_csv_path", "")).strip()
        feature_data_matrix = np.asarray(config.get("feature_data_matrix", data_matrix), dtype=float)
        detector_data_matrix = np.asarray(config.get("detector_data_matrix", data_matrix), dtype=float)
        preprocess_source_matrix = np.asarray(config.get("preprocess_source_matrix", data_matrix), dtype=float)
        preprocess_source_timestamps_ms = [
            int(x) for x in config.get("preprocess_source_timestamps_ms", timestamps_ms or [])
        ]
        preprocess_max_gap_sec = float(config.get("preprocess_max_gap_sec", DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC))
        client_preprocess_note = str(config.get("client_preprocess_note", "")).strip()
        initial_preprocess_context_policy = str(config.get("initial_preprocess_context_policy", "window_self"))
        client_preprocessing_applied = bool(config.get("client_preprocessing_applied", False))
        client_preprocessing_meta = copy.deepcopy(config.get("client_preprocessing_meta", {}))
        client_preprocessing_error_raw = config.get("client_preprocessing_error", None)
        client_preprocessing_latency_ms = float(config.get("client_preprocessing_latency_ms", 0.0))
        client_preprocessing_error = (
            str(client_preprocessing_error_raw).strip() if client_preprocessing_error_raw is not None else None
        )
        if client_preprocessing_error == "":
            client_preprocessing_error = None
        if preprocess_source_timestamps_ms and preprocess_source_matrix.shape[0] != len(preprocess_source_timestamps_ms):
            raise ValueError(
                "preprocess_source_matrix rows must match preprocess_source_timestamps_ms length: "
                f"{preprocess_source_matrix.shape[0]} vs {len(preprocess_source_timestamps_ms)}"
            )
        if feature_data_matrix.shape != data_matrix.shape:
            raise ValueError(
                f"feature_data_matrix shape must match data_matrix shape: {feature_data_matrix.shape} vs {data_matrix.shape}"
            )
        if detector_data_matrix.shape != data_matrix.shape:
            raise ValueError(
                f"detector_data_matrix shape must match data_matrix shape: {detector_data_matrix.shape} vs {data_matrix.shape}"
            )

        mcp_tools_schema = await self.get_openai_tools()
        system_prompt = _load_system_prompt()

        cycles = []
        run_start_time = time.perf_counter()

        if T_total < window_points:
            return {
                "cycles": [],
                "full_run_runtime_ms": round((time.perf_counter() - run_start_time) * 1000.0, 3),
            }

        for start in range(0, T_total - window_points + 1, step_points):
            end = start + window_points
            current_window_idx = window_idx_offset + (start // step_points)

            X_window = data_matrix[start:end]
            feature_window = feature_data_matrix[start:end]
            detector_window = detector_data_matrix[start:end]
            ts_window = timestamps_ms[start:end] if timestamps_ms else None
            raw_observed_mask_window = np.asarray(np.isfinite(np.asarray(X_window[:, 0], dtype=float)), dtype=np.int32)
            current_X_window = np.asarray(detector_window, dtype=float).copy()
            current_ts_window = list(ts_window) if ts_window is not None else None
            raw_missing_points = int(np.sum(~np.isfinite(np.asarray(X_window, dtype=float)[:, 0])))
            preprocess_required = raw_missing_points > 0
            preprocessing_applied = bool(client_preprocessing_applied)
            in_llm_preprocessing_applied = False
            preprocess_context_policy = initial_preprocess_context_policy
            manual_data_override_attempts = 0
            tool_failure_count = 0
            protocol_violation_count = 0
            protocol_violation_reason: Optional[str] = None
            verdict_submitted = False
            verdict_source: Optional[str] = None
            incomplete_verdict_reason: Optional[str] = None

            current_std = float(np.nanstd(feature_window[:, 0]))
            if current_std <= DEFAULT_FLATLINE_STD_THRESHOLD:
                print(
                    f"   [System] 🛡️ Zero-Variance Short-Circuit Triggered: Flatline or micro-noise detected "
                    f"(std={current_std:.2e}, threshold={DEFAULT_FLATLINE_STD_THRESHOLD:.2e}). "
                    "Bypassing LLM to prevent hallucination."
                )

                final_verdict = _make_empty_final_verdict(
                    "System Auto-Verdict: Near-zero variance flatline detected. No temporal dynamics available for anomaly detection.",
                    ["system_variance_short_circuit"],
                    extra_fields={
                        "thought_process": (
                            "System bypassed LLM: The univariate data window exhibits a standard deviation "
                            f"below the configured flatline threshold ({DEFAULT_FLATLINE_STD_THRESHOLD:.2e}), "
                            "indicating a near-flatline or micro-noise state. In server metrics, this is treated "
                            "as a normal dormant or inactive regime unless stronger external evidence exists."
                        )
                    },
                )

                cycles.append(
                    {
                        "cycle_idx": current_window_idx,
                        "span": {"start": start, "end": end},
                        "agent_result": {
                            "final_verdict": final_verdict,
                            "verdict_submitted": True,
                            "verdict_source": "system_bypass",
                            "incomplete_verdict_reason": None,
                            "run_log_trace": [{"stage": "system_bypass", "note": "Micro-noise flatline intercepted"}],
                            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                            "final_data_state": {
                                "raw_missing_points": int(raw_missing_points),
                                "postprocess_missing_points": int(np.sum(~np.isfinite(current_X_window[:, 0]))),
                                "preprocess_required": bool(preprocess_required),
                                "preprocessing_applied": bool(preprocessing_applied),
                                "in_llm_preprocessing_applied": False,
                                "preprocess_context_policy": preprocess_context_policy,
                                "client_preprocessing_applied": bool(client_preprocessing_applied),
                                "client_preprocessing_meta": client_preprocessing_meta,
                                "client_preprocessing_error": client_preprocessing_error,
                                "client_preprocessing_latency_ms": float(client_preprocessing_latency_ms),
                                "client_preprocess_note": client_preprocess_note,
                                "protocol_violation_count": int(protocol_violation_count),
                                "protocol_violation_reason": protocol_violation_reason,
                                "tool_failure_count": 0,
                                "manual_data_override_attempts": 0,
                            },
                            "latency_ms": 0.0,
                        },
                    }
                )
                continue

            valid_dims = [d for d in range(N) if float(np.nanstd(feature_window[:, d])) > 1e-8]
            diff_stds = [float(np.nanstd(np.diff(feature_window[:, d]))) for d in range(N)]
            diff_std_mean = float(np.mean(diff_stds)) if diff_stds else 0.0
            missing_profile = _summarize_unknown_profile(~np.isfinite(X_window[:, 0]))
            analysis_series_flat = [
                None if not np.isfinite(v)
                else round(float(v), 3)
                for v in np.asarray(current_X_window[:, 0], dtype=float).tolist()
            ]
            analysis_view_note = (
                client_preprocess_note
                if client_preprocess_note
                else "Client passed the detector-ready preprocessed series directly; no interpolation or smoothing changed this window."
            )

            summary = (
                f"### Window Data Profile (Series: {target_machine}, Window Index: {current_window_idx}, "
                f"Single Dimension: {target_dim_display})\n"
            )
            summary += f"- Data shape: [{end - start} points x 1 dims]\n"
            summary += f"- Valid dimensions (std > 1e-8): {len(valid_dims)}\n"
            summary += f"- Mean of diff-std (volatility): {diff_std_mean:.4f}\n\n"
            summary += f"- Missing placeholder points: {missing_profile['missing_points']}\n"
            summary += f"- Missing ratio: {missing_profile['missing_ratio']:.4f}\n"
            summary += f"- Longest missing run: {missing_profile['longest_missing_run']}\n"
            summary += f"- Starts with missing: {missing_profile['starts_with_missing']}\n"
            summary += f"- Ends with missing: {missing_profile['ends_with_missing']}\n\n"
            summary += f"- Client Detector-Ready Preprocessing: {analysis_view_note}\n\n"
            summary += "### Analysis Value Series (Client-Preprocessed Detector-Ready View)\n"
            summary += (
                "Below is the only 1D series you should analyze. It is the client-owned detector-ready view after "
                "deterministic preprocessing. null means an unresolved unknown placeholder, and if any remain you must not call detectors.\n"
            )
            summary += "```json\n"
            summary += json.dumps(analysis_series_flat, ensure_ascii=False)
            summary += "\n```\n"

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Analyze the following univariate time-series window:\n{summary}"},
            ]

            window_start_time = time.perf_counter()
            run_log_trace = []
            token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            final_verdict = {"error": "Max turns reached without verdict"}

            for turn in range(max_turns):
                current_tools: List[Dict[str, Any]] = []
                current_missing_points = int(np.sum(~np.isfinite(current_X_window[:, 0])))
                review_turn_idx = (max_turns - 2) if enable_secondary_review else None
                final_turn_idx = max_turns - 1
                if turn == 0:
                    allowed_names = {"extract_features_basic"}
                    current_tools = [t for t in mcp_tools_schema if t["function"]["name"] in allowed_names]
                elif current_missing_points > 0:
                    allowed_names = {"submit_final_verdict"}
                    current_tools = [t for t in mcp_tools_schema if t["function"]["name"] in allowed_names]
                    print("   [Agent] ⚠️ Detection disabled: unresolved missing points remain after client-side preprocessing.")
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "System Directive: Missing placeholders still remain unresolved after client-side preprocessing. "
                                "Detection tools are disabled because downstream detectors must only see detector-ready finite inputs. "
                                "You MUST call 'submit_final_verdict' now. Return evidence_spans=[], suppressed_evidence_spans=[], "
                                "anomalous_spans=[], span_decisions=[] and explain that this window is excluded from formal point-level "
                                "evaluation due unresolved missing points. Do NOT invent or overwrite X/values/timestamps."
                            ),
                        }
                    )
                elif enable_secondary_review and review_turn_idx is not None and turn == review_turn_idx:
                    allowed_names = {"review_seasonal_reference"}
                    current_tools = [t for t in mcp_tools_schema if t["function"]["name"] in allowed_names]
                    print("   [Agent] Phase 4 Gate: Forcing mandatory seasonal reference review.")
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "System Directive: You are now at the mandatory seasonal reference review phase. "
                                "You MUST call 'review_seasonal_reference' exactly once before the final verdict. "
                                "Pass your current candidate pool through final_spans, raw_verdict_spans, "
                                "suppressed_evidence_spans, and span_decisions. This review step may only keep the "
                                "current result, override it to empty, restore an existing candidate from the pool, "
                                "or lightly adjust an existing span boundary. It must not invent a brand-new span."
                            ),
                        }
                    )
                elif turn == final_turn_idx:
                    allowed_names = {"submit_final_verdict"}
                    current_tools = [t for t in mcp_tools_schema if t["function"]["name"] in allowed_names]
                    print("   [Agent] ⚠️ Injecting final turn mandatory submission warning. All other tools masked.")
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "System Warning: This is your FINAL turn. You have exhausted your investigation quota. "
                                "You MUST call 'submit_final_verdict' now based on the gathered evidence. All other tools are physically disabled. "
                                "IMPORTANT SPAN RULE: detector tool event spans use half-open format [start, end), but your final "
                                "evidence_spans and anomalous_spans must use closed intervals [l, r]. If you reuse a detector event span, "
                                "convert [start, end) into [start, end-1]. Your final verdict must include evidence_spans, anomalous_spans, "
                                "and span_decisions."
                            ),
                        }
                    )
                else:
                    allowed_names = _build_detection_allowed_tool_names(
                        turn_idx=turn,
                        review_turn_idx=review_turn_idx,
                    )
                    if not enable_secondary_review:
                        allowed_names.add("submit_final_verdict")
                    current_tools = [t for t in mcp_tools_schema if t["function"]["name"] in allowed_names]

                print(f"   [Agent Turn {turn + 1}/{max_turns}] 🧠 Reasoning and deciding...")
                max_retries = 3
                retry_delay = 5.0
                resp = None

                t_llm_start = time.perf_counter()
                llm_call_fatal_error: Optional[str] = None
                for attempt in range(max_retries):
                    history_error = _find_unresolved_tool_call_sequence(messages)
                    if history_error is not None:
                        llm_call_fatal_error = f"message_sequence_preflight_failed: {history_error}"
                        print(f"   [Agent] ❌ Preflight blocked invalid tool-call history: {history_error}")
                        break
                    try:
                        resp = await self.llm.chat.completions.create(
                            model=MODEL,
                            messages=messages,
                            tools=current_tools,
                            tool_choice="auto",
                            temperature=0.0,
                            parallel_tool_calls=False,
                        )
                        break
                    except Exception as e:
                        if attempt == max_retries - 1:
                            llm_call_fatal_error = str(e)
                            print(f"   [Agent] ❌ LLM API call fatally failed: {e}")
                            break
                        wait_time = retry_delay * (2 ** attempt)
                        print(f"   [Agent] ⚠️ API Timeout or Error. Retrying in {wait_time}s...")
                        await asyncio.sleep(wait_time)

                if resp is None:
                    final_verdict = _make_empty_final_verdict(
                        f"Window-level runtime failure: LLM API connection or completion error: {llm_call_fatal_error}",
                        ["runtime_error_llm_api"],
                        extra_fields={"runtime_error": llm_call_fatal_error or "unknown_llm_api_error"},
                    )
                    run_log_trace.append(
                        {
                            "stage": "runtime_error",
                            "turn": turn + 1,
                            "llm_content_rationale": "",
                            "tool_name": None,
                            "tool_arguments": None,
                            "tool_result": None,
                            "error": llm_call_fatal_error or "unknown_llm_api_error",
                            "latency_ms": round((time.perf_counter() - t_llm_start) * 1000.0, 3),
                        }
                    )
                    break

                print(f"   [Agent] ⏱️ LLM Reasoning finished in {time.perf_counter() - t_llm_start:.2f} seconds.")

                if hasattr(resp, "usage") and resp.usage:
                    token_usage["prompt_tokens"] += resp.usage.prompt_tokens
                    token_usage["completion_tokens"] += resp.usage.completion_tokens
                    token_usage["total_tokens"] += resp.usage.total_tokens

                msg = resp.choices[0].message
                messages.append(_sanitize_assistant_message_for_history(msg.model_dump(exclude_none=True)))

                turn_trace = {
                    "stage": "agent_call",
                    "turn": turn + 1,
                    "llm_content_rationale": "",
                    "tool_name": None,
                    "tool_arguments": None,
                    "tool_result": None,
                    "error": None,
                    "latency_ms": 0.0,
                }

                tool_calls = getattr(msg, "tool_calls", None)
                if not tool_calls:
                    parsed_verdict = _try_parse_final_verdict_from_content(msg.content)
                    if parsed_verdict is not None and "submit_final_verdict" in allowed_names:
                        print("   [Agent] ✅ Recovered final verdict from plain content without explicit tool_call.")
                        turn_trace["llm_content_rationale"] = msg.content or ""
                        turn_trace["tool_name"] = "submit_final_verdict_recovered_from_content"
                        turn_trace["tool_arguments"] = copy.deepcopy(parsed_verdict)
                        run_log_trace.append(turn_trace)
                        final_verdict = parsed_verdict
                        verdict_submitted = True
                        verdict_source = "recovered_from_content"
                        incomplete_verdict_reason = None
                        break

                    print("   [Agent] ⚠️ LLM stopped issuing tool calls without submitting verdict.")
                    turn_trace["llm_content_rationale"] = msg.content or ""
                    turn_trace["error"] = "no_tool_call_no_final_verdict"
                    run_log_trace.append(turn_trace)
                    if turn < max_turns - 1:
                        print("   [Agent] LLM stopped issuing tool calls without submitting verdict. Forcing protocol recovery.")
                        if allowed_names == {"review_seasonal_reference"}:
                            recovery_message = (
                                "System Protocol Warning: Plain text is not a valid termination action in this environment. "
                                "You are currently in the mandatory seasonal reference review phase. "
                                "You must call exactly one tool now: 'review_seasonal_reference'. "
                                "Provide final_spans, raw_verdict_spans, suppressed_evidence_spans, and span_decisions."
                            )
                        elif allowed_names == {"submit_final_verdict"}:
                            recovery_message = (
                                "System Protocol Warning: Plain text is not a valid termination action in this environment. "
                                "You must call exactly one tool now: 'submit_final_verdict'. "
                                "Return evidence_spans, suppressed_evidence_spans, anomalous_spans, and span_decisions."
                            )
                        else:
                            if "submit_final_verdict" in allowed_names:
                                recovery_message = (
                                    "System Protocol Warning: Plain text is not a valid termination action in this environment. "
                                    "You must continue the state machine by calling exactly one tool. "
                                    "If you have enough evidence, call 'submit_final_verdict' with evidence_spans, anomalous_spans, and "
                                    "span_decisions. Otherwise call one detector or classifier tool."
                                )
                            else:
                                recovery_message = (
                                    "System Protocol Warning: Plain text is not a valid termination action in this environment. "
                                    "You must continue the state machine by calling exactly one detector or classifier tool. "
                                    "Do not submit the final verdict yet because the mandatory review step has not finished."
                                )
                        messages.append(
                            {
                                "role": "system",
                                "content": recovery_message,
                            }
                        )
                        continue

                    print("   [Agent] Final turn ended without any valid tool call or final verdict.")
                    incomplete_verdict_reason = "llm_stopped_without_tool_call_or_final_verdict"
                    final_verdict = _make_empty_final_verdict(
                        (
                            "Window excluded because the LLM stopped issuing tool calls and did not submit a valid final verdict "
                            "within the allowed turns."
                        ),
                        ["incomplete_verdict"],
                        extra_fields={"incomplete_verdict": incomplete_verdict_reason},
                    )
                    break

                if len(tool_calls) > 1:
                    print(
                        f"   [Agent] 🛑 SHOTGUN INTERCEPTED: LLM attempted to call {len(tool_calls)} tools. Forcing single execution."
                    )
                    tool_calls = [tool_calls[0]]
                    deferred_system_messages = [
                        {
                            "role": "system",
                            "content": (
                                "System Override: You attempted to call multiple tools concurrently. Parallel tool calling is strictly FORBIDDEN in this environment. "
                                "Only the FIRST tool you requested was executed. You must analyze its result before deciding your next single action."
                            ),
                        }
                    ]
                else:
                    deferred_system_messages = []

                tool_call = tool_calls[0]
                func_name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    args = {}

                extracted_thought = args.pop("thought_process", "")
                turn_trace["llm_content_rationale"] = extracted_thought if extracted_thought else (msg.content or "")
                turn_trace["tool_name"] = func_name
                turn_trace["tool_arguments_model"] = _summarize_tool_arguments_for_trace(copy.deepcopy(args))

                if func_name == "submit_final_verdict":
                    turn_trace["tool_arguments"] = _summarize_tool_arguments_for_trace(copy.deepcopy(args))
                    print(f"   [Agent Turn {turn + 1}] ✅ Evidence gathered, submitting final verdict!")
                    final_verdict = args
                    verdict_submitted = True
                    verdict_source = "submit_final_verdict"
                    incomplete_verdict_reason = None
                    run_log_trace.append(turn_trace)
                    break

                t0 = time.perf_counter()

                if func_name == "skip_preprocessing":
                    turn_trace["tool_arguments"] = {}
                    print("   [Agent] 🛡️ Client-side interception: LLM opted to skip preprocessing.")
                    parsed_result = {"result": "Preprocessing explicitly skipped by agent. Proceeding to Phase 3."}
                    ok = True
                    error = None
                else:
                    args, client_owned_fields = _strip_client_owned_tool_arguments(args)
                    if client_owned_fields:
                        manual_data_override_attempts += 1
                        protocol_warning_reason = (
                            f"LLM attempted to override client-owned fields {client_owned_fields} "
                            f"while calling tool '{func_name}', and those fields were ignored by the client."
                        )
                        turn_trace["client_ignored_owned_fields"] = client_owned_fields
                        turn_trace["tool_arguments"] = _summarize_tool_arguments_for_trace(copy.deepcopy(args))
                        turn_trace["tool_result_warning"] = protocol_warning_reason
                        print(f"   [Agent] Client-owned tool arguments ignored: {client_owned_fields}")
                    turn_trace["client_ignored_owned_fields"] = client_owned_fields

                    if func_name == "extract_features_basic":
                        args["X"] = _matrix_to_tool_payload(feature_window)
                        if current_ts_window is not None:
                            args["timestamps_ms"] = list(current_ts_window)
                    elif func_name == "pre_resample":
                        args["values"] = _matrix_to_tool_payload(preprocess_source_matrix)
                        args["timestamps_ms"] = list(preprocess_source_timestamps_ms)
                        if current_ts_window is not None:
                            args["target_timestamps_ms"] = list(current_ts_window)
                        args.setdefault("max_gap_sec", preprocess_max_gap_sec)
                        preprocess_context_policy = "same_day_context_projection"
                    elif func_name.startswith("pre_"):
                        args["values"] = _matrix_to_tool_payload(current_X_window)
                        if current_ts_window is not None:
                            args["timestamps_ms"] = list(current_ts_window)
                        preprocess_context_policy = "window_self"
                    elif func_name == "review_seasonal_reference":
                        review_span_decisions, _ = _normalize_span_decisions(
                            args.get("span_decisions", []),
                            window_points=DEFAULT_WINDOW_POINTS,
                        )
                        review_final_spans = _resolve_candidate_layer_spans(
                            args.get("final_spans", []),
                            review_span_decisions,
                            window_points=DEFAULT_WINDOW_POINTS,
                        )
                        review_raw_spans, _ = _normalize_predicted_spans_no_merge(
                            args.get("raw_verdict_spans", []),
                            window_points=DEFAULT_WINDOW_POINTS,
                        )
                        review_suppressed_spans, _ = _normalize_predicted_spans_no_merge(
                            args.get("suppressed_evidence_spans", []),
                            window_points=DEFAULT_WINDOW_POINTS,
                        )
                        review_candidate_records, review_pool_summary = _build_secondary_review_candidate_pool(
                            final_spans=review_final_spans,
                            raw_verdict_spans=review_raw_spans,
                            suppressed_evidence_spans=review_suppressed_spans,
                            span_decisions=review_span_decisions,
                            evidence_catalog=_extract_tool_evidence_catalog(
                                run_log_trace,
                                window_points=DEFAULT_WINDOW_POINTS,
                            ),
                            values_window=current_X_window,
                            observed_mask_window=raw_observed_mask_window,
                            window_points=DEFAULT_WINDOW_POINTS,
                        )
                        args["final_spans"] = review_final_spans
                        args["raw_verdict_spans"] = review_raw_spans
                        args["suppressed_evidence_spans"] = review_suppressed_spans
                        args["span_decisions"] = review_span_decisions
                        args["candidate_records"] = review_candidate_records
                        args["pool_summary"] = review_pool_summary
                        args["kpi_id"] = str(target_machine)
                        args["current_csv_path"] = current_csv_path
                        args["window_idx"] = int(current_window_idx)
                        args["current_values"] = _matrix_to_tool_payload(current_X_window)
                        args["observed_mask"] = raw_observed_mask_window.astype(int).tolist()
                        if secondary_review_config and "config" not in args:
                            args["config"] = copy.deepcopy(secondary_review_config)
                    else:
                        args["X"] = _matrix_to_tool_payload(current_X_window)
                        if current_ts_window is not None:
                            args["timestamps_ms"] = list(current_ts_window)

                    turn_trace["tool_arguments"] = _summarize_tool_arguments_for_trace(copy.deepcopy(args))

                    try:
                        assert self.session is not None, "MCP session is not connected."
                        raw_tool_result = await self.session.call_tool(func_name, args)
                        parsed_result = {}
                        for content in raw_tool_result.content:
                            if isinstance(content, types.TextContent):
                                try:
                                    parsed_result = json.loads(content.text)
                                except Exception:
                                    parsed_result = {"result_text": content.text}
                                break
                        error = _tool_result_error_message(parsed_result)
                        ok = error is None
                    except Exception as e:
                        parsed_result = {"error": str(e)}
                        ok = False
                        error = str(e)

                t_cost = round((time.perf_counter() - t0) * 1000.0, 3)
                turn_trace["latency_ms"] = t_cost
                compressed_result = _compress_payload(parsed_result)
                turn_trace["tool_result"] = compressed_result
                turn_trace["error"] = error
                run_log_trace.append(turn_trace)
                if not ok:
                    tool_failure_count += 1
                    deferred_system_messages.append(
                        {
                            "role": "system",
                            "content": (
                                f"System Notice: Tool '{func_name}' failed and produced no valid evidence. "
                                f"Failure reason: {error}"
                            ),
                        }
                    )

                if ok and func_name == "pre_smooth":
                    new_X, residual_X, new_ts, preprocess_error = _try_extract_preprocessed_window(parsed_result)
                    use_residual = bool(args.get("return_residual", False))
                    candidate_X = residual_X if use_residual and residual_X is not None else new_X
                    candidate_name = "residual" if use_residual and residual_X is not None else "smoothed_X"

                    if preprocess_error is None and candidate_X is not None and candidate_X.shape == current_X_window.shape:
                        current_X_window = candidate_X
                        if new_ts is not None:
                            current_ts_window = new_ts
                        preprocessing_applied = True
                        in_llm_preprocessing_applied = True
                        apply_note = (
                            f"Preprocessing applied successfully. Downstream detectors will use {candidate_name} "
                            f"with shape={tuple(current_X_window.shape)}."
                        )
                        print(f"   [Agent] ✅ {apply_note}")
                        deferred_system_messages.append({"role": "system", "content": apply_note})
                    else:
                        warn_msg = (
                            "Preprocessing note: smoothing result was NOT applied to downstream detection context "
                            f"because it was invalid or shape-mismatched. reason={preprocess_error}, "
                            f"candidate={candidate_name}, returned_shape={None if candidate_X is None else tuple(candidate_X.shape)}, "
                            f"expected_shape={tuple(current_X_window.shape)}"
                        )
                        print(f"   [Agent] ⚠️ {warn_msg}")
                        deferred_system_messages.append({"role": "system", "content": warn_msg})

                if ok and func_name == "pre_resample":
                    new_X, _residual_unused, new_ts, preprocess_error = _try_extract_preprocessed_window(parsed_result)
                    if preprocess_error is None and new_X is not None and new_X.shape == current_X_window.shape:
                        current_X_window = new_X
                        current_ts_window = new_ts if new_ts is not None else current_ts_window
                        preprocessing_applied = True
                        in_llm_preprocessing_applied = True
                        remaining_missing_after_resample = int(np.sum(~np.isfinite(current_X_window[:, 0])))
                        print(
                            "   [Agent] ✅ Applied resampling result to downstream detection context without index drift: "
                            f"shape={tuple(current_X_window.shape)}"
                        )
                        deferred_system_messages.append(
                            {
                                "role": "system",
                                "content": (
                                    "Preprocessing applied successfully. Downstream detectors will use the resampled window "
                                    f"with shape={tuple(current_X_window.shape)}. Remaining unresolved missing points: "
                                    f"{remaining_missing_after_resample}."
                                ),
                            }
                        )
                    else:
                        warn_msg = (
                            "Preprocessing note: resampling evidence was recorded but NOT applied to downstream detection context "
                            "because the current experiment requires final indices to remain in the original 120-point window domain. "
                            f"reason={preprocess_error}, returned_shape={None if new_X is None else tuple(new_X.shape)}, "
                            f"expected_shape={tuple(current_X_window.shape)}"
                        )
                        print(f"   [Agent] ⚠️ {warn_msg}")
                        deferred_system_messages.append({"role": "system", "content": warn_msg})

                result_str = json.dumps(compressed_result, ensure_ascii=False)
                if len(result_str) > 800:
                    result_str = result_str[:600] + "... [Payload Too Long, Truncated by System]"

                print(f"   [Agent] 🛠️ Tool '{func_name}' completed. Safe payload size: {len(result_str)} chars.")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": func_name,
                        "content": result_str,
                    }
                )
                for deferred_message in deferred_system_messages:
                    messages.append(deferred_message)

            if (
                not verdict_submitted
                and protocol_violation_reason is None
                and not (isinstance(final_verdict, dict) and final_verdict.get("runtime_error"))
                and incomplete_verdict_reason is None
            ):
                incomplete_verdict_reason = "max_turns_reached_without_valid_final_verdict"
                final_verdict = _make_empty_final_verdict(
                    "Window excluded because the state machine exhausted the allowed turns without receiving a valid final verdict.",
                    ["incomplete_verdict"],
                    extra_fields={"incomplete_verdict": incomplete_verdict_reason},
                )

            cycles.append(
                {
                    "cycle_idx": current_window_idx,
                    "span": {"start": start, "end": end},
                    "agent_result": {
                        "final_verdict": final_verdict,
                        "verdict_submitted": bool(verdict_submitted),
                        "verdict_source": verdict_source,
                        "incomplete_verdict_reason": incomplete_verdict_reason,
                        "run_log_trace": run_log_trace,
                        "token_usage": token_usage,
                        "final_data_state": {
                            "raw_missing_points": int(raw_missing_points),
                            "postprocess_missing_points": int(np.sum(~np.isfinite(current_X_window[:, 0]))),
                            "preprocess_required": bool(preprocess_required),
                            "preprocessing_applied": bool(preprocessing_applied),
                            "in_llm_preprocessing_applied": bool(in_llm_preprocessing_applied),
                            "preprocess_context_policy": preprocess_context_policy,
                            "client_preprocessing_applied": bool(client_preprocessing_applied),
                            "client_preprocessing_meta": client_preprocessing_meta,
                            "client_preprocessing_error": client_preprocessing_error,
                            "client_preprocessing_latency_ms": float(client_preprocessing_latency_ms),
                            "client_preprocess_note": client_preprocess_note,
                            "protocol_violation_count": int(protocol_violation_count),
                            "protocol_violation_reason": protocol_violation_reason,
                            "tool_failure_count": int(tool_failure_count),
                            "manual_data_override_attempts": int(manual_data_override_attempts),
                        },
                        "latency_ms": round((time.perf_counter() - window_start_time) * 1000.0, 3),
                    },
                }
            )

        return {
            "cycles": cycles,
            "full_run_runtime_ms": round((time.perf_counter() - run_start_time) * 1000.0, 3),
        }

    async def close(self) -> None:
        await self.exit_stack.aclose()


async def _run_single_kpi_csv_experiment(runner: QwenMCPAgentRunner) -> None:
    csv_path = _resolve_kpi_csv_path()
    log_dir = Path(os.getenv("KPI_RUN_LOG_DIR", str(DEFAULT_LOG_ROOT)))
    log_dir.mkdir(parents=True, exist_ok=True)

    raw_day = _load_single_kpi_day_csv(csv_path)
    dense_day = _densify_single_kpi_day(raw_day)

    kpi_id = str(dense_day["kpi_id"])
    date_str = str(dense_day["date_str"])
    values_dense = np.asarray(dense_day["values_dense"], dtype=float)
    labels_dense_raw = np.asarray(dense_day["labels_dense"], dtype=np.int32)
    observed_mask_dense = np.asarray(dense_day["observed_mask_dense"], dtype=np.int32)
    unknown_mask_dense = np.asarray(dense_day["unknown_mask_dense"], dtype=np.int32)
    timestamps_ms_dense = [int(x) for x in np.asarray(dense_day["timestamps_ms_dense"], dtype=np.int64).tolist()]
    labels_dense_masked = _apply_observed_run_rule(
        labels_dense_raw,
        observed_mask_dense,
        min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS,
    )

    total_points = int(values_dense.shape[0])
    num_complete_windows = total_points // DEFAULT_WINDOW_POINTS
    usable_points = num_complete_windows * DEFAULT_WINDOW_POINTS
    if num_complete_windows <= 0:
        raise ValueError(f"Single-day KPI points are insufficient to form one complete window: total_points={total_points}")
    if usable_points != total_points:
        values_dense = values_dense[:usable_points]
        labels_dense_raw = labels_dense_raw[:usable_points]
        labels_dense_masked = labels_dense_masked[:usable_points]
        observed_mask_dense = observed_mask_dense[:usable_points]
        unknown_mask_dense = unknown_mask_dense[:usable_points]
        timestamps_ms_dense = timestamps_ms_dense[:usable_points]

    values_dense_payload = _matrix_to_tool_payload(values_dense)
    max_window_attempts = max(1, DEFAULT_KPI_WINDOW_MAX_ATTEMPTS)
    enable_secondary_review = True
    secondary_review_config = {
        "observed_ratio_threshold": 0.95,
        "severe_gap_min_points": DEFAULT_KPI_SEVERE_GAP_MIN_POINTS,
    }

    def _make_final_data_state(
        *,
        raw_missing_points: int,
        postprocess_missing_points: int,
        preprocess_context_policy: str,
        client_preprocessing_applied: bool,
        client_preprocessing_meta: Optional[Dict[str, Any]] = None,
        client_preprocessing_error: Optional[str] = None,
        client_preprocessing_latency_ms: float = 0.0,
        client_preprocess_note: str = "",
    ) -> Dict[str, Any]:
        return {
            "raw_missing_points": int(raw_missing_points),
            "postprocess_missing_points": int(postprocess_missing_points),
            "preprocess_required": bool(raw_missing_points > 0),
            "preprocessing_applied": bool(client_preprocessing_applied),
            "in_llm_preprocessing_applied": False,
            "preprocess_context_policy": str(preprocess_context_policy),
            "client_preprocessing_applied": bool(client_preprocessing_applied),
            "client_preprocessing_meta": copy.deepcopy(client_preprocessing_meta or {}),
            "client_preprocessing_error": client_preprocessing_error,
            "client_preprocessing_latency_ms": float(client_preprocessing_latency_ms),
            "client_preprocess_note": str(client_preprocess_note),
            "protocol_violation_count": 0,
            "protocol_violation_reason": None,
            "tool_failure_count": 0,
            "manual_data_override_attempts": 0,
        }

    def _build_runtime_result(
        *,
        runtime_error: str,
        final_data_state: Dict[str, Any],
        detail_prefix: str,
        cycle_idx: int,
    ) -> Dict[str, Any]:
        return {
            "cycles": [
                {
                    "cycle_idx": int(cycle_idx),
                    "span": {"start": 0, "end": DEFAULT_WINDOW_POINTS},
                    "agent_result": {
                        "final_verdict": _make_empty_final_verdict(
                            f"{detail_prefix}: {runtime_error}",
                            ["runtime_error_client"],
                            extra_fields={"runtime_error": str(runtime_error)},
                        ),
                        "verdict_submitted": False,
                        "verdict_source": None,
                        "incomplete_verdict_reason": None,
                        "run_log_trace": [
                            {
                                "stage": "runtime_error",
                                "turn": 0,
                                "llm_content_rationale": "",
                                "tool_name": None,
                                "tool_arguments": None,
                                "tool_result": None,
                                "error": str(runtime_error),
                                "latency_ms": 0.0,
                            }
                        ],
                        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        "final_data_state": copy.deepcopy(final_data_state),
                        "latency_ms": 0.0,
                    },
                }
            ],
            "full_run_runtime_ms": 0.0,
        }

    batch_summary: Dict[str, Any] = {
        "dataset_mode": "kpi_single_csv",
        "csv_path": str(csv_path),
        "kpi_id": kpi_id,
        "date": date_str,
        "window_points": int(DEFAULT_WINDOW_POINTS),
        "step_points": int(DEFAULT_WINDOW_POINTS),
        "window_max_attempts": int(max_window_attempts),
        "num_complete_windows": int(num_complete_windows),
        "observed_points": int(np.sum(observed_mask_dense)),
        "missing_points": int(np.sum(unknown_mask_dense)),
        "positive_points_observed_raw": int(np.sum(labels_dense_raw)),
        "positive_points_masked_gt": int(np.sum(labels_dense_masked)),
        "evaluated_observed_points": 0,
        "evaluated_observed_ratio": 0.0,
        "evaluated_positive_points": 0,
        "evaluated_positive_ratio": 0.0,
        "total_windows_processed": 0,
        "evaluated_windows": 0,
        "excluded_windows": 0,
        "incomplete_verdict_windows": 0,
        "window_status_counts": {},
        "excluded_reason_counts": {},
        "run_valid_for_formal_eval": False,
        "total_latency_ms": 0.0,
        "total_token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "point_confusion_summary": _new_confusion_summary(),
        "point_metrics": {},
        "windows_results": [],
    }

    print("\n" + "#" * 100)
    print("KPI Single-CSV Experiment Mode")
    print(f"KPI ID             : {kpi_id}")
    print(f"Date               : {date_str}")
    print(f"CSV Path           : {csv_path}")
    print(f"Window / Step      : {DEFAULT_WINDOW_POINTS} / {DEFAULT_WINDOW_POINTS}")
    print(f"Observed / Missing : {batch_summary['observed_points']} / {batch_summary['missing_points']}")
    print(f"Raw Positive Points: {batch_summary['positive_points_observed_raw']}")
    print("#" * 100)

    session_start_time = time.perf_counter()

    for window_idx in range(num_complete_windows):
        start_pt = window_idx * DEFAULT_WINDOW_POINTS
        end_pt = start_pt + DEFAULT_WINDOW_POINTS
        print(
            "\n"
            + _build_progress_line(
                processed_pairs=window_idx,
                total_pairs=num_complete_windows,
                dim_done=window_idx,
                dim_total=num_complete_windows,
                machine_name=kpi_id,
                dim_1based=1,
                session_start_time=session_start_time,
            )
        )
        print(f"KPI Window {window_idx + 1}/{num_complete_windows} -> point_range=[{start_pt}, {end_pt})")

        data_matrix_1d = values_dense[start_pt:end_pt]
        gt_label_window = labels_dense_masked[start_pt:end_pt].astype(np.int32)
        observed_mask_window = observed_mask_dense[start_pt:end_pt].astype(np.int32)
        unknown_mask_window = unknown_mask_dense[start_pt:end_pt].astype(np.int32)
        timestamps_ms_window = timestamps_ms_dense[start_pt:end_pt]
        unknown_profile = _summarize_unknown_profile(unknown_mask_window)
        raw_missing_points = int(np.sum(unknown_mask_window))
        detector_matrix_1d = np.asarray(data_matrix_1d, dtype=float).copy()
        client_preprocess_note = ""
        client_preprocessing_applied = False
        client_preprocessing_meta: Dict[str, Any] = {}
        client_preprocessing_error: Optional[str] = None
        client_preprocessing_latency_ms = 0.0
        initial_preprocess_context_policy = "window_self"
        window_attempt_summaries: List[Dict[str, Any]] = []

        if unknown_profile["is_severe_gap"]:
            eval_status = "severe_gap_excluded"
            trace = [
                {
                    "stage": "system_excluded",
                    "turn": 0,
                    "llm_content_rationale": "",
                    "tool_name": None,
                    "tool_arguments": None,
                    "tool_result": {
                        "reason": (
                            "Window excluded before LLM execution because the missing gap is severe enough to change "
                            "window semantics under the current protocol."
                        )
                    },
                    "error": None,
                    "latency_ms": 0.0,
                }
            ]
            severe_gap_final_data_state = _make_final_data_state(
                raw_missing_points=raw_missing_points,
                postprocess_missing_points=raw_missing_points,
                preprocess_context_policy="excluded_severe_gap",
                client_preprocessing_applied=False,
                client_preprocessing_meta={},
                client_preprocessing_error=None,
                client_preprocessing_latency_ms=0.0,
                client_preprocess_note="",
            )
            window_result = {
                "kpi_id": kpi_id,
                "date": date_str,
                "target_window_idx": int(window_idx),
                "window_range": [int(start_pt), int(end_pt)],
                "window_timestamp_range_ms": [int(timestamps_ms_window[0]), int(timestamps_ms_window[-1])],
                "observed_points": int(np.sum(observed_mask_window)),
                "missing_points": int(np.sum(unknown_mask_window)),
                "eval_status": eval_status,
                "missing_profile": unknown_profile,
                "window_attempt_count": 0,
                "window_attempt_summaries": [],
                "latency_ms": 0.0,
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "tools_called": [],
                "final_data_state": severe_gap_final_data_state,
                "llm_prediction": {
                    "evidence_spans": [],
                    "suppressed_evidence_spans": [],
                    "anomalous_spans": [],
                    "span_decisions": [],
                    "secondary_review_applied": False,
                    "secondary_review_trace": {
                        "called": False,
                        "latency_ms": 0.0,
                        "tool_arguments": {},
                        "tool_arguments_model": {},
                        "tool_result": {},
                        "error": None,
                    },
                    "secondary_review_tool_output": {},
                    "secondary_review_recommendation": None,
                    "secondary_review_recommended_candidate_id": None,
                    "secondary_review_recommended_candidate_type": None,
                    "secondary_review_recommended_span": None,
                    "secondary_review_summary": None,
                    "secondary_review_candidate_pool_summary": {},
                    "secondary_review_candidate_records_trace": {},
                    "secondary_review_execution_meta": {},
                    "secondary_review_final_spans_before_review": [],
                    "secondary_review_final_spans_after_review": [],
                    "secondary_review_changed_result": False,
                    "evidence_positive_indices": [],
                    "predicted_positive_indices": [],
                    "pred_label_1d_evidence": [0] * DEFAULT_WINDOW_POINTS,
                    "pred_label_1d_final": [0] * DEFAULT_WINDOW_POINTS,
                    "pred_label_1d": [0] * DEFAULT_WINDOW_POINTS,
                    "span_warnings": [],
                    "alignment_validation_passed": False,
                    "alignment_validation_errors": ["window excluded before LLM execution"],
                    "alignment_validation_warnings": [],
                    "analysis_rationale": (
                        "System exclusion: severe missing gap detected. This window is excluded from formal point-level "
                        "evaluation and no anomaly spans are reported."
                    ),
                    "inferred_anomaly_types": [],
                    "used_tools_summary": ["system_severe_gap_exclusion"],
                    "runtime_error": None,
                    "verdict_submitted": False,
                    "verdict_source": None,
                    "incomplete_verdict_reason": None,
                    "protocol_violation_reason": None,
                },
                "ground_truth": {
                    "positive_indices": np.where(gt_label_window == 1)[0].astype(int).tolist(),
                    "gt_label_1d": gt_label_window.astype(int).tolist(),
                    "eval_mask_1d": observed_mask_window.astype(int).tolist(),
                    "unknown_mask_1d": unknown_mask_window.astype(int).tolist(),
                },
                "point_confusion_summary": None,
                "point_metrics": None,
                "agent_trace_log": trace,
            }
            batch_summary["windows_results"].append(window_result)
            batch_summary["total_windows_processed"] += 1
            batch_summary["excluded_windows"] += 1
            batch_summary["window_status_counts"][eval_status] = int(batch_summary["window_status_counts"].get(eval_status, 0)) + 1
            batch_summary["excluded_reason_counts"][eval_status] = int(
                batch_summary["excluded_reason_counts"].get(eval_status, 0)
            ) + 1
            print("----------------------------------------")
            print(
                f"KPI: {kpi_id} | Window {window_idx} | Eval: {eval_status} | "
                f"missing_points={unknown_profile['missing_points']} | longest_gap={unknown_profile['longest_missing_run']}"
            )
            continue

        if raw_missing_points > 0:
            t_client_preprocess = time.perf_counter()
            projected_matrix, projected_result, projected_error = _run_client_side_pre_resample_projection(
                source_timestamps_ms=timestamps_ms_dense,
                source_values_payload=values_dense_payload,
                target_timestamps_ms=timestamps_ms_window,
                expected_shape=tuple(data_matrix_1d.shape),
                max_gap_sec=DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC,
            )
            client_preprocessing_latency_ms = round((time.perf_counter() - t_client_preprocess) * 1000.0, 3)
            client_preprocessing_meta = _compress_payload(projected_result) if projected_result else {}
            client_preprocessing_error = projected_error
            initial_preprocess_context_policy = (
                "client_same_day_projection" if projected_error is None else "client_same_day_projection_failed"
            )
            if projected_matrix is not None:
                detector_matrix_1d = projected_matrix
            client_post_missing_points = int(np.sum(~np.isfinite(detector_matrix_1d[:, 0])))
            client_preprocessing_applied = projected_error is None and projected_matrix is not None
            client_preprocess_note = (
                "Client deterministically projected same-day observed context onto the current 120-point window "
                f"before the LLM run. raw_missing_points={raw_missing_points}, "
                f"detector_ready_missing_points={client_post_missing_points}, "
                f"max_gap_sec={DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC:g}."
            )

            if projected_error is not None or client_post_missing_points > 0:
                eval_status = "preprocess_unresolved_missing_excluded"
                exclusion_reason = (
                    projected_error
                    if projected_error is not None
                    else (
                        "Client-side deterministic missing-value correction still left unresolved placeholders in "
                        "detector-ready input."
                    )
                )
                exclusion_trace = [
                    {
                        "stage": "client_preprocessing",
                        "turn": 0,
                        "llm_content_rationale": "",
                        "tool_name": "client_pre_resample_projection",
                        "tool_arguments": {
                            "max_gap_sec": float(DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC),
                            "target_window_points": int(DEFAULT_WINDOW_POINTS),
                        },
                        "tool_result": client_preprocessing_meta,
                        "error": exclusion_reason,
                        "latency_ms": float(client_preprocessing_latency_ms),
                    }
                ]
                unresolved_state = _make_final_data_state(
                    raw_missing_points=raw_missing_points,
                    postprocess_missing_points=client_post_missing_points,
                    preprocess_context_policy=initial_preprocess_context_policy,
                    client_preprocessing_applied=client_preprocessing_applied,
                    client_preprocessing_meta=client_preprocessing_meta,
                    client_preprocessing_error=client_preprocessing_error,
                    client_preprocessing_latency_ms=client_preprocessing_latency_ms,
                    client_preprocess_note=client_preprocess_note,
                )
                window_result = {
                    "kpi_id": kpi_id,
                    "date": date_str,
                    "target_window_idx": int(window_idx),
                    "window_range": [int(start_pt), int(end_pt)],
                    "window_timestamp_range_ms": [int(timestamps_ms_window[0]), int(timestamps_ms_window[-1])],
                    "observed_points": int(np.sum(observed_mask_window)),
                    "missing_points": int(np.sum(unknown_mask_window)),
                    "eval_status": eval_status,
                    "missing_profile": unknown_profile,
                    "window_attempt_count": 0,
                    "window_attempt_summaries": [],
                    "latency_ms": float(client_preprocessing_latency_ms),
                    "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    "tools_called": ["client_pre_resample_projection"],
                    "final_data_state": unresolved_state,
                    "llm_prediction": {
                        "evidence_spans": [],
                        "suppressed_evidence_spans": [],
                        "anomalous_spans": [],
                        "span_decisions": [],
                        "secondary_review_applied": False,
                        "secondary_review_trace": {
                            "called": False,
                            "latency_ms": 0.0,
                            "tool_arguments": {},
                            "tool_arguments_model": {},
                            "tool_result": {},
                            "error": None,
                        },
                        "secondary_review_tool_output": {},
                        "secondary_review_recommendation": None,
                        "secondary_review_recommended_candidate_id": None,
                        "secondary_review_recommended_candidate_type": None,
                        "secondary_review_recommended_span": None,
                        "secondary_review_summary": None,
                        "secondary_review_candidate_pool_summary": {},
                        "secondary_review_candidate_records_trace": {},
                        "secondary_review_execution_meta": {},
                        "secondary_review_final_spans_before_review": [],
                        "secondary_review_final_spans_after_review": [],
                        "secondary_review_changed_result": False,
                        "evidence_positive_indices": [],
                        "predicted_positive_indices": [],
                        "pred_label_1d_evidence": [0] * DEFAULT_WINDOW_POINTS,
                        "pred_label_1d_final": [0] * DEFAULT_WINDOW_POINTS,
                        "pred_label_1d": [0] * DEFAULT_WINDOW_POINTS,
                        "span_warnings": [],
                        "alignment_validation_passed": False,
                        "alignment_validation_errors": ["window excluded because detector-ready input still has unresolved missing values"],
                        "alignment_validation_warnings": [],
                        "analysis_rationale": (
                            "System exclusion: deterministic client-side missing-value correction did not produce "
                            "a fully detector-ready window, so this window is excluded from formal point-level "
                            "evaluation."
                        ),
                        "inferred_anomaly_types": [],
                        "used_tools_summary": ["client_pre_resample_projection"],
                        "runtime_error": None,
                        "verdict_submitted": False,
                        "verdict_source": None,
                        "incomplete_verdict_reason": None,
                        "protocol_violation_reason": None,
                    },
                    "ground_truth": {
                        "positive_indices": np.where(gt_label_window == 1)[0].astype(int).tolist(),
                        "gt_label_1d": gt_label_window.astype(int).tolist(),
                        "eval_mask_1d": observed_mask_window.astype(int).tolist(),
                        "unknown_mask_1d": unknown_mask_window.astype(int).tolist(),
                    },
                    "point_confusion_summary": None,
                    "point_metrics": None,
                    "agent_trace_log": exclusion_trace,
                }
                batch_summary["windows_results"].append(window_result)
                batch_summary["total_windows_processed"] += 1
                batch_summary["excluded_windows"] += 1
                batch_summary["total_latency_ms"] += float(client_preprocessing_latency_ms)
                batch_summary["window_status_counts"][eval_status] = int(batch_summary["window_status_counts"].get(eval_status, 0)) + 1
                batch_summary["excluded_reason_counts"][eval_status] = int(
                    batch_summary["excluded_reason_counts"].get(eval_status, 0)
                ) + 1
                print("----------------------------------------")
                print(
                    f"KPI: {kpi_id} | Window {window_idx} | Eval: {eval_status} | "
                    f"raw_missing={raw_missing_points} | detector_ready_missing={client_post_missing_points}"
                )
                continue

        base_final_data_state = _make_final_data_state(
            raw_missing_points=raw_missing_points,
            postprocess_missing_points=int(np.sum(~np.isfinite(detector_matrix_1d[:, 0]))),
            preprocess_context_policy=initial_preprocess_context_policy,
            client_preprocessing_applied=client_preprocessing_applied,
            client_preprocessing_meta=client_preprocessing_meta,
            client_preprocessing_error=client_preprocessing_error,
            client_preprocessing_latency_ms=client_preprocessing_latency_ms,
            client_preprocess_note=client_preprocess_note,
        )

        last_result: Optional[Dict[str, Any]] = None
        cycle: Optional[Dict[str, Any]] = None
        for attempt_idx in range(max_window_attempts):
            if attempt_idx > 0:
                print(
                    f"   [Retry] Re-running KPI window {window_idx} from a fresh LLM state "
                    f"(attempt {attempt_idx + 1}/{max_window_attempts})."
                )
            try:
                current_result = await runner.run_sequential_state_machine(
                    data_matrix_1d,
                    timestamps_ms_window,
                    {
                        "window_points": DEFAULT_WINDOW_POINTS,
                        "step_points": DEFAULT_WINDOW_POINTS,
                        # State machine contract:
                        # 1) feature profiling
                        # 2) first detector round
                        # 3) conservative second detector round (optional/fallback)
                        # 4) mandatory seasonal review
                        # 5) final verdict
                        "max_turns": 5,
                        "target_machine": kpi_id,
                        "target_dim": 0,
                        "target_dim_display": "value",
                        "window_idx_offset": window_idx,
                        "enable_secondary_review": enable_secondary_review,
                        "secondary_review_config": copy.deepcopy(secondary_review_config),
                        "current_csv_path": str(csv_path),
                        "feature_data_matrix": detector_matrix_1d,
                        "detector_data_matrix": detector_matrix_1d,
                        "preprocess_source_matrix": values_dense,
                        "preprocess_source_timestamps_ms": timestamps_ms_dense,
                        "preprocess_max_gap_sec": DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC,
                        "client_preprocess_note": client_preprocess_note,
                        "initial_preprocess_context_policy": initial_preprocess_context_policy,
                        "client_preprocessing_applied": client_preprocessing_applied,
                        "client_preprocessing_meta": client_preprocessing_meta,
                        "client_preprocessing_error": client_preprocessing_error,
                        "client_preprocessing_latency_ms": client_preprocessing_latency_ms,
                    },
                )
            except Exception as exc:
                current_result = _build_runtime_result(
                    runtime_error=str(exc),
                    final_data_state=base_final_data_state,
                    detail_prefix="Window-level runtime failure in client",
                    cycle_idx=window_idx,
                )

            cycles = current_result.get("cycles", [])
            if cycles:
                current_cycle = cycles[0]
            else:
                current_result = _build_runtime_result(
                    runtime_error="no_cycle_returned",
                    final_data_state=base_final_data_state,
                    detail_prefix="Window-level runtime failure in client",
                    cycle_idx=window_idx,
                )
                current_cycle = current_result["cycles"][0]

            current_agent_result = current_cycle.get("agent_result", {}) or {}
            current_verdict = current_agent_result.get("final_verdict", {}) or {}
            current_trace = current_agent_result.get("run_log_trace", []) or []
            current_token_usage = current_agent_result.get("token_usage", {}) or {}
            current_verdict_submitted = bool(current_agent_result.get("verdict_submitted", False))
            current_incomplete_verdict_reason = current_agent_result.get("incomplete_verdict_reason")
            current_final_data_state = current_agent_result.get("final_data_state", {}) or {}
            current_tool_failure = _trace_has_tool_failure(current_trace)
            current_runtime_error = bool(isinstance(current_verdict, dict) and current_verdict.get("runtime_error"))
            current_protocol_violation = bool(
                int(current_final_data_state.get("protocol_violation_count", 0)) > 0
                or current_final_data_state.get("protocol_violation_reason")
            )
            current_alignment_validation = (
                _validate_llm_span_alignment(
                    verdict=current_verdict,
                    trace=current_trace,
                    observed_mask_window=observed_mask_window,
                    window_points=DEFAULT_WINDOW_POINTS,
                )
                if current_verdict_submitted and (not current_runtime_error) and (not current_protocol_violation)
                else {
                    "passed": False,
                    "errors": [],
                    "warnings": [],
                    "normalized_evidence_spans": [],
                    "normalized_suppressed_evidence_spans": [],
                    "normalized_final_spans": [],
                    "normalized_span_decisions": [],
                    "tool_evidence_catalog": {
                        "event_records": [],
                        "exact_event_spans": [],
                        "top_points": [],
                        "tool_names": [],
                    },
                }
            )
            current_alignment_invalid = bool(
                current_verdict_submitted
                and (not current_runtime_error)
                and (not current_protocol_violation)
                and (not current_tool_failure)
                and (not current_alignment_validation.get("passed", False))
            )
            current_attempt_status = (
                "runtime_error"
                if current_runtime_error
                else (
                    "protocol_violation"
                    if current_protocol_violation
                    else (
                        "incomplete_verdict"
                        if not current_verdict_submitted
                        else (
                            "tool_failure"
                            if current_tool_failure
                            else ("alignment_invalid" if current_alignment_invalid else "completed")
                        )
                    )
                )
            )

            window_attempt_summaries.append(
                {
                    "attempt_index": int(attempt_idx + 1),
                    "status": current_attempt_status,
                    "runtime_error": current_verdict.get("runtime_error"),
                    "verdict_submitted": bool(current_verdict_submitted),
                    "verdict_source": current_agent_result.get("verdict_source"),
                    "incomplete_verdict_reason": current_incomplete_verdict_reason,
                    "protocol_violation": bool(current_protocol_violation),
                    "protocol_violation_reason": current_final_data_state.get("protocol_violation_reason"),
                    "tool_failure": bool(current_tool_failure),
                    "alignment_validation_passed": bool(current_alignment_validation.get("passed", False)),
                    "alignment_validation_errors": copy.deepcopy(current_alignment_validation.get("errors", [])),
                    "alignment_validation_warnings": copy.deepcopy(current_alignment_validation.get("warnings", [])),
                    "latency_ms": float(current_agent_result.get("latency_ms", 0.0)),
                    "token_usage": copy.deepcopy(current_token_usage),
                }
            )

            last_result = current_result
            cycle = current_cycle
            if current_attempt_status == "completed":
                break

        assert cycle is not None and last_result is not None

        agent_result = cycle.get("agent_result", {}) or {}
        verdict = agent_result.get("final_verdict", {}) or {}
        final_data_state = agent_result.get("final_data_state", {}) or {}
        window_total_latency_ms = float(client_preprocessing_latency_ms) + float(
            sum(float(item.get("latency_ms", 0.0)) for item in window_attempt_summaries)
        )
        window_total_token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for item in window_attempt_summaries:
            _accumulate_token_usage(window_total_token_usage, item.get("token_usage", {}) or {})

        trace = agent_result.get("run_log_trace", []) or []
        tools_called = [t.get("tool_name") for t in trace if isinstance(t, dict) and t.get("stage") == "agent_call"]
        secondary_review_trace = _extract_secondary_review_from_trace(trace)
        verdict_submitted = bool(agent_result.get("verdict_submitted", False))
        verdict_source = agent_result.get("verdict_source")
        incomplete_verdict_reason = agent_result.get("incomplete_verdict_reason")
        runtime_error = bool(isinstance(verdict, dict) and verdict.get("runtime_error"))
        tool_failure = _trace_has_tool_failure(trace)
        protocol_violation = bool(
            int(final_data_state.get("protocol_violation_count", 0)) > 0
            or final_data_state.get("protocol_violation_reason")
        )
        alignment_validation = (
            _validate_llm_span_alignment(
                verdict=verdict,
                trace=trace,
                observed_mask_window=observed_mask_window,
                window_points=DEFAULT_WINDOW_POINTS,
            )
            if verdict_submitted and (not runtime_error) and (not protocol_violation)
            else {
                "passed": False,
                "errors": [],
                "warnings": [],
                "normalized_evidence_spans": [],
                "normalized_suppressed_evidence_spans": [],
                "normalized_final_spans": [],
                "normalized_span_decisions": [],
                "tool_evidence_catalog": {
                    "event_records": [],
                    "exact_event_spans": [],
                    "top_points": [],
                    "tool_names": [],
                },
            }
        )
        final_data_state = {
            **copy.deepcopy(final_data_state),
            "alignment_validation_passed": bool(alignment_validation.get("passed", False)),
            "alignment_validation_errors": copy.deepcopy(alignment_validation.get("errors", [])),
            "alignment_validation_warnings": copy.deepcopy(alignment_validation.get("warnings", [])),
            "alignment_validation_scope": "raw_verdict",
            "secondary_review_enabled": bool(enable_secondary_review),
            "secondary_review_called": bool(secondary_review_trace.get("called", False)),
        }
        evidence_spans_raw_verdict = copy.deepcopy(alignment_validation.get("normalized_evidence_spans", []))
        suppressed_evidence_spans_raw_verdict = copy.deepcopy(
            alignment_validation.get("normalized_suppressed_evidence_spans", [])
        )
        valid_spans_raw_verdict = copy.deepcopy(alignment_validation.get("normalized_final_spans", []))
        normalized_span_decisions_raw_verdict = copy.deepcopy(
            alignment_validation.get("normalized_span_decisions", [])
        )
        span_warnings = copy.deepcopy(alignment_validation.get("warnings", []))
        alignment_validation_errors = copy.deepcopy(alignment_validation.get("errors", []))
        (
            evidence_spans,
            suppressed_evidence_spans,
            boundary_suppression_spans,
            normalized_span_decisions_presinglefill,
            deterministic_boundary_suppression_meta,
        ) = _apply_deterministic_boundary_suppression(
            evidence_spans=evidence_spans_raw_verdict,
            suppressed_evidence_spans=suppressed_evidence_spans_raw_verdict,
            final_spans=valid_spans_raw_verdict,
            span_decisions=normalized_span_decisions_raw_verdict,
            observed_mask_window=observed_mask_window,
            window_points=DEFAULT_WINDOW_POINTS,
        )
        first_stage_candidate_spans = _resolve_candidate_layer_spans(
            boundary_suppression_spans,
            normalized_span_decisions_presinglefill,
            window_points=DEFAULT_WINDOW_POINTS,
        )
        evidence_label_dense_raw = _spans_to_binary(evidence_spans, DEFAULT_WINDOW_POINTS)
        evidence_label_window = _apply_observed_run_rule(
            evidence_label_dense_raw,
            observed_mask_window,
            min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS,
        )
        review_tool_arguments = secondary_review_trace.get("tool_arguments", {}) if isinstance(secondary_review_trace, dict) else {}
        review_tool_output = secondary_review_trace.get("tool_result", {}) if isinstance(secondary_review_trace, dict) else {}
        review_candidate_records_exec: List[Dict[str, Any]] = []
        review_pool_summary_exec: Dict[str, Any] = {}
        if isinstance(review_tool_arguments, dict):
            review_span_decisions_exec, _ = _normalize_span_decisions(
                review_tool_arguments.get("span_decisions", []),
                window_points=DEFAULT_WINDOW_POINTS,
            )
            review_final_spans_exec = _resolve_candidate_layer_spans(
                review_tool_arguments.get("final_spans", []),
                review_span_decisions_exec,
                window_points=DEFAULT_WINDOW_POINTS,
            )
            review_raw_spans_exec, _ = _normalize_predicted_spans_no_merge(
                review_tool_arguments.get("raw_verdict_spans", []),
                window_points=DEFAULT_WINDOW_POINTS,
            )
            review_suppressed_spans_exec, _ = _normalize_predicted_spans_no_merge(
                review_tool_arguments.get("suppressed_evidence_spans", []),
                window_points=DEFAULT_WINDOW_POINTS,
            )
            review_candidate_records_exec, review_pool_summary_exec = _build_secondary_review_candidate_pool(
                final_spans=review_final_spans_exec,
                raw_verdict_spans=review_raw_spans_exec,
                suppressed_evidence_spans=review_suppressed_spans_exec,
                span_decisions=review_span_decisions_exec,
                evidence_catalog=alignment_validation.get("tool_evidence_catalog", {}),
                values_window=data_matrix_1d,
                observed_mask_window=observed_mask_window,
                window_points=DEFAULT_WINDOW_POINTS,
            )

        review_adjusted_spans, review_adjusted_span_decisions, secondary_review_execution_meta = _apply_secondary_review_recommendation(
            final_spans=first_stage_candidate_spans,
            span_decisions=normalized_span_decisions_presinglefill,
            review_tool_output=review_tool_output if isinstance(review_tool_output, dict) else {},
            candidate_records=review_candidate_records_exec,
            window_points=DEFAULT_WINDOW_POINTS,
        )
        alignment_recovered_by_review = _is_alignment_recovered_by_review(
            alignment_validation=alignment_validation,
            review_adjusted_spans=review_adjusted_spans,
            review_adjusted_span_decisions=review_adjusted_span_decisions,
            secondary_review_execution_meta=secondary_review_execution_meta,
            candidate_records=review_candidate_records_exec,
            window_points=DEFAULT_WINDOW_POINTS,
        )
        final_spans, normalized_span_decisions, single_point_fill_meta = _apply_single_point_label_fill(
            final_spans=review_adjusted_spans,
            span_decisions=review_adjusted_span_decisions,
            values_window=data_matrix_1d,
            observed_mask_window=observed_mask_window,
            evidence_catalog=alignment_validation.get("tool_evidence_catalog", {}),
            window_points=DEFAULT_WINDOW_POINTS,
        )
        pred_label_dense_raw = _spans_to_binary(final_spans, DEFAULT_WINDOW_POINTS)
        pred_label_window = _apply_observed_run_rule(
            pred_label_dense_raw,
            observed_mask_window,
            min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS,
        )
        postprocess_missing_points = int(
            final_data_state.get("postprocess_missing_points", int(np.sum(~np.isfinite(data_matrix_1d[:, 0]))))
        )
        if runtime_error:
            eval_status = "runtime_error_excluded"
        elif protocol_violation:
            eval_status = "protocol_violation_excluded"
        elif not verdict_submitted:
            eval_status = "incomplete_verdict_excluded"
        elif postprocess_missing_points > 0:
            eval_status = "preprocess_unresolved_missing_excluded"
        elif tool_failure:
            eval_status = "tool_failure_excluded"
        elif not bool(alignment_validation.get("passed", False)) and (not alignment_recovered_by_review):
            eval_status = "alignment_invalid_excluded"
        else:
            eval_status = "evaluated"

        final_data_state = {
            **copy.deepcopy(final_data_state),
            "alignment_invalid_recovered_by_review": bool(alignment_recovered_by_review),
        }

        point_confusion = (
            _compute_masked_point_confusion_summary(
                pred_label_window,
                gt_label_window,
                observed_mask_window,
            )
            if eval_status == "evaluated"
            else None
        )
        point_metrics = _compute_metrics(point_confusion) if point_confusion is not None else None

        window_result = {
            "kpi_id": kpi_id,
            "date": date_str,
            "target_window_idx": int(window_idx),
            "window_range": [int(start_pt), int(end_pt)],
            "window_timestamp_range_ms": [int(timestamps_ms_window[0]), int(timestamps_ms_window[-1])],
            "observed_points": int(np.sum(observed_mask_window)),
            "missing_points": int(np.sum(unknown_mask_window)),
            "eval_status": eval_status,
            "missing_profile": unknown_profile,
            "window_attempt_count": int(len(window_attempt_summaries)),
            "window_attempt_summaries": window_attempt_summaries,
            "latency_ms": window_total_latency_ms,
            "token_usage": window_total_token_usage,
            "tools_called": tools_called,
            "final_data_state": final_data_state,
            "llm_prediction": {
                "evidence_spans_raw_verdict": evidence_spans_raw_verdict,
                "suppressed_evidence_spans_raw_verdict": suppressed_evidence_spans_raw_verdict,
                "evidence_spans": evidence_spans,
                "suppressed_evidence_spans": suppressed_evidence_spans,
                "anomalous_spans_raw_verdict": valid_spans_raw_verdict,
                "anomalous_spans": final_spans,
                "anomalous_spans_first_stage_candidate": first_stage_candidate_spans,
                "anomalous_spans_first_stage_final": first_stage_candidate_spans,
                "anomalous_spans_review_adjusted": review_adjusted_spans,
                "span_decisions_raw_verdict": normalized_span_decisions_raw_verdict,
                "span_decisions": normalized_span_decisions,
                "span_decisions_first_stage_candidate": normalized_span_decisions_presinglefill,
                "span_decisions_first_stage_final": normalized_span_decisions_presinglefill,
                "span_decisions_review_adjusted": review_adjusted_span_decisions,
                "deterministic_boundary_suppression_meta": deterministic_boundary_suppression_meta,
                "single_point_fill_meta": single_point_fill_meta,
                "secondary_review_applied": bool(secondary_review_trace.get("called", False)),
                "secondary_review_trace": secondary_review_trace,
                "secondary_review_tool_output": copy.deepcopy(review_tool_output if isinstance(review_tool_output, dict) else {}),
                "secondary_review_recommendation": (
                    review_tool_output if isinstance(review_tool_output, dict) else {}
                ).get("review_recommendation"),
                "secondary_review_recommended_candidate_id": (
                    review_tool_output if isinstance(review_tool_output, dict) else {}
                ).get("recommended_candidate_id"),
                "secondary_review_recommended_candidate_type": (
                    review_tool_output if isinstance(review_tool_output, dict) else {}
                ).get("recommended_candidate_type"),
                "secondary_review_recommended_span": (
                    review_tool_output if isinstance(review_tool_output, dict) else {}
                ).get("recommended_span"),
                "secondary_review_summary": (
                    review_tool_output if isinstance(review_tool_output, dict) else {}
                ).get("review_summary"),
                "secondary_review_candidate_pool_summary": (
                    review_tool_arguments if isinstance(review_tool_arguments, dict) else {}
                ).get("pool_summary", review_pool_summary_exec),
                "secondary_review_candidate_records_trace": _summarize_candidate_records_for_trace(
                    review_candidate_records_exec
                ),
                "secondary_review_execution_meta": secondary_review_execution_meta,
                "secondary_review_final_spans_before_review": secondary_review_execution_meta.get("final_spans_before_review", []),
                "secondary_review_final_spans_after_review": secondary_review_execution_meta.get("final_spans_after_review", []),
                "secondary_review_changed_result": bool(secondary_review_execution_meta.get("changed", False)),
                "evidence_positive_indices": np.where(evidence_label_window == 1)[0].astype(int).tolist(),
                "predicted_positive_indices": np.where(pred_label_window == 1)[0].astype(int).tolist(),
                "pred_label_1d_evidence": evidence_label_window.astype(int).tolist(),
                "pred_label_1d_final_before_single_point_fill": _apply_observed_run_rule(
                    _spans_to_binary(review_adjusted_spans, DEFAULT_WINDOW_POINTS),
                    observed_mask_window,
                    min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS,
                ).astype(int).tolist(),
                "pred_label_1d_final": pred_label_window.astype(int).tolist(),
                "pred_label_1d": pred_label_window.astype(int).tolist(),
                "span_warnings": span_warnings,
                "alignment_validation_passed": bool(alignment_validation.get("passed", False)),
                "alignment_validation_errors": alignment_validation_errors,
                "alignment_validation_warnings": span_warnings,
                "alignment_invalid_recovered_by_review": bool(alignment_recovered_by_review),
                "analysis_rationale": verdict.get("analysis_rationale", "N/A"),
                "inferred_anomaly_types": verdict.get("inferred_anomaly_types", []),
                "used_tools_summary": verdict.get("used_tools_summary", []),
                "runtime_error": verdict.get("runtime_error"),
                "verdict_submitted": bool(verdict_submitted),
                "verdict_source": verdict_source,
                "incomplete_verdict_reason": incomplete_verdict_reason,
                "protocol_violation_reason": final_data_state.get("protocol_violation_reason"),
            },
            "ground_truth": {
                "positive_indices": np.where(gt_label_window == 1)[0].astype(int).tolist(),
                "gt_label_1d": gt_label_window.astype(int).tolist(),
                "eval_mask_1d": observed_mask_window.astype(int).tolist(),
                "unknown_mask_1d": unknown_mask_window.astype(int).tolist(),
            },
            "point_confusion_summary": point_confusion,
            "point_metrics": point_metrics,
            "agent_trace_log": trace,
        }

        batch_summary["windows_results"].append(window_result)
        batch_summary["total_windows_processed"] += 1
        batch_summary["total_latency_ms"] += float(window_total_latency_ms)
        _accumulate_token_usage(batch_summary["total_token_usage"], window_total_token_usage)
        batch_summary["window_status_counts"][eval_status] = int(batch_summary["window_status_counts"].get(eval_status, 0)) + 1
        if eval_status != "evaluated":
            batch_summary["excluded_reason_counts"][eval_status] = int(
                batch_summary["excluded_reason_counts"].get(eval_status, 0)
            ) + 1
        if eval_status == "incomplete_verdict_excluded":
            batch_summary["incomplete_verdict_windows"] += 1
        if eval_status == "evaluated" and point_confusion is not None:
            batch_summary["evaluated_windows"] += 1
            for key in ["tp", "fp", "fn", "tn", "ignored_unknown"]:
                batch_summary["point_confusion_summary"][key] += int(point_confusion.get(key, 0))
        else:
            batch_summary["excluded_windows"] += 1

        print("----------------------------------------")
        print(
            f"KPI: {kpi_id} | Window {window_idx} | Eval: {eval_status} | "
            f"pred_points={int(np.sum(pred_label_window))} | gt_points={int(np.sum(gt_label_window))}"
        )
        print(f"[LLM] Spans: {final_spans}")
        if span_warnings:
            print(f"[LLM] Span Warnings: {span_warnings}")
        print(f"[GT ] Positive Indices: {window_result['ground_truth']['positive_indices']}")
        print(f"[LLM] Positive Indices: {window_result['llm_prediction']['predicted_positive_indices']}")

    batch_summary["point_metrics"] = _compute_metrics(batch_summary["point_confusion_summary"])
    evaluated_observed_points = int(
        batch_summary["point_confusion_summary"]["tp"]
        + batch_summary["point_confusion_summary"]["fp"]
        + batch_summary["point_confusion_summary"]["fn"]
        + batch_summary["point_confusion_summary"]["tn"]
    )
    evaluated_positive_points = int(
        batch_summary["point_confusion_summary"]["tp"] + batch_summary["point_confusion_summary"]["fn"]
    )
    batch_summary["evaluated_observed_points"] = evaluated_observed_points
    batch_summary["evaluated_observed_ratio"] = round(
        float(evaluated_observed_points / max(1, batch_summary["observed_points"])),
        6,
    )
    batch_summary["evaluated_positive_points"] = evaluated_positive_points
    batch_summary["evaluated_positive_ratio"] = round(
        float(evaluated_positive_points / max(1, batch_summary["positive_points_masked_gt"])),
        6,
    )
    blocking_exclusion_statuses = [
        "runtime_error_excluded",
        "tool_failure_excluded",
        "preprocess_unresolved_missing_excluded",
        "incomplete_verdict_excluded",
        "protocol_violation_excluded",
        "alignment_invalid_excluded",
    ]
    batch_summary["run_valid_for_formal_eval"] = bool(
        all(int(batch_summary["window_status_counts"].get(status, 0)) == 0 for status in blocking_exclusion_statuses)
    )
    final_log_path = save_run_log(
        batch_summary,
        log_dir=str(log_dir),
        prefix=f"run_kpi_{kpi_id}_{date_str}",
    )

    print("\nPoint-Level Confusion Summary:", batch_summary["point_confusion_summary"])
    print("Point-Level Metrics:", batch_summary["point_metrics"])
    print(
        "Evaluated Coverage:",
        {
            "evaluated_windows": batch_summary["evaluated_windows"],
            "evaluated_observed_ratio": batch_summary["evaluated_observed_ratio"],
            "evaluated_positive_ratio": batch_summary["evaluated_positive_ratio"],
            "run_valid_for_formal_eval": batch_summary["run_valid_for_formal_eval"],
        },
    )
    print("Window Status Counts:", batch_summary["window_status_counts"])
    print("Excluded Reason Counts:", batch_summary["excluded_reason_counts"])
    print(f"Experiment completed. Log saved to: {final_log_path}")



# ============================================================
# Checkpoint / progress helpers
# ============================================================
def _compute_metrics(summary: Dict[str, int]) -> Dict[str, float]:
    tp = int(summary.get("tp", 0))
    fp = int(summary.get("fp", 0))
    fn = int(summary.get("fn", 0))
    tn = int(summary.get("tn", 0))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = float((tp + tn) / max(1, tp + fp + fn + tn))
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "accuracy": round(accuracy, 6),
    }


def _format_seconds(total_seconds: float) -> str:
    if total_seconds < 0:
        total_seconds = 0.0
    total_seconds = int(total_seconds)
    h = total_seconds // 3600
    m = (total_seconds % 3600) // 60
    s = total_seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"



def _render_progress_bar(done: int, total: int, width: int = 28) -> str:
    total = max(1, int(total))
    done = min(max(0, int(done)), total)
    filled = int(round(width * done / total))
    filled = min(width, max(0, filled))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"



def _build_progress_line(
    *,
    processed_pairs: int,
    total_pairs: int,
    dim_done: int,
    dim_total: int,
    machine_name: str,
    dim_1based: int,
    session_start_time: float,
) -> str:
    elapsed = max(0.0, time.perf_counter() - session_start_time)
    rate = (processed_pairs / elapsed) if elapsed > 1e-9 else 0.0
    eta = ((total_pairs - processed_pairs) / rate) if rate > 1e-9 else -1.0
    overall_pct = 100.0 * float(processed_pairs) / float(max(1, total_pairs))
    dim_pct = 100.0 * float(dim_done) / float(max(1, dim_total))
    eta_str = _format_seconds(eta) if eta >= 0 else "--:--:--"
    return (
        f"🌐 Overall {_render_progress_bar(processed_pairs, total_pairs)} {overall_pct:6.2f}% "
        f"({processed_pairs}/{total_pairs}) | "
        f"🧩 Dim {dim_1based} {_render_progress_bar(dim_done, dim_total, width=18)} {dim_pct:6.2f}% "
        f"({dim_done}/{dim_total}) | "
        f"⏱ Elapsed={_format_seconds(elapsed)} | ETA={eta_str} | Machine={machine_name}"
    )



# ============================================================
# Execution entry point
# ============================================================
async def main() -> None:
    runner = QwenMCPAgentRunner()

    try:
        await runner.connect_mcp()
        print("✅ Connected: LLM Agent + MCP Toolbox")
        await _run_single_kpi_csv_experiment(runner)
    except Exception as e:
        print(f"❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        await runner.close()


if __name__ == "__main__":
    asyncio.run(main())
