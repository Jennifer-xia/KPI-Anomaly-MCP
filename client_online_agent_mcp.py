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

from mcp_server.eval import (
    apply_observed_run_rule as _eval_apply_observed_run_rule,
    compute_metrics as _eval_compute_metrics,
    compute_primary_eval_bundles as _compute_primary_eval_bundles,
    extract_primary_bundle as _extract_primary_bundle,
    LEFT_EVAL_METRIC_NAME,
    LEFT_EVAL_MODE,
    make_empty_primary_eval_bundles as _make_empty_primary_eval_bundles,
    new_confusion_summary as _new_confusion_summary,
    PRIMARY_EVAL_METRIC_NAME,
    PRIMARY_EVAL_MODE,
    PRIMARY_TOLERANCE_POINTS,
    spans_to_binary as _spans_to_binary,
)
from mcp_server.config.runtime_defaults import DEFAULT_WINDOW_POINTS
from mcp_server.tool_semantics import (
    PRIMARY_ROUTING_DETECTORS,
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
DEFAULT_DETECTOR_SLOT_TEXT_RETRY_LIMIT = int(os.getenv("KPI_DETECTOR_SLOT_TEXT_RETRY_LIMIT", "1"))

DEFAULT_KPI_CASES: Dict[str, str] = {
    "02e99bd4f6cfb33f": "2017-05-12",
    "09513ae3e75778a3": "2017-07-06",
    "18fbb1d5a5dc099d": "2017-05-09",
    "1c35dbf57f55f5e4": "2017-06-28",
    "40e25005ff8992bd": "2017-07-26",
    "71595dd7171f4540": "2017-05-23",
    "7c189dd36f048a6c": "2017-04-14",
    "88cf3a776ba00e7c": "2017-04-26",
    "8bef9af9a922e0b3": "2017-05-23",
    "8c892e5525f3e491": "2017-04-05",
    "9bd90500bfd11edb": "2017-05-04",
    "9ee5879409dccef9": "2017-05-19",
    "a40b1df87e3f1c87": "2017-05-11",
    "a5bf5d65261d859a": "2017-05-10",
    "affb01ca2b4f0b45": "2017-05-23",
    "c58bfcbacb2822d1": "2017-07-17",
    "cff6d3c01e6a6bfa": "2017-05-23",
    "da403e4e3f87c9e0": "2017-07-08",
    "e0770391decc44ce": "2017-04-05",
}

WINDOW_GT_MIN_CONTIGUOUS_POINTS = 3
PREFERRED_BASIS_TYPES = {
    "direct_evidence",
    "detector_consensus",
    "reference_supported",
}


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
            "description": "Tool-backed anomaly fragments accepted as formal evidence. Use dense closed intervals [l, r].",
        },
        "suppressed_evidence_spans": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "integer"},
            },
            "description": "Tool-backed anomaly fragments that were reviewed but intentionally not kept in the final result. Use dense closed intervals [l, r].",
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
                        "description": "Short label describing why the span is kept. Preferred values are direct_evidence, detector_consensus, or reference_supported.",
                    },
                    "supporting_tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Tools that support this final span.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short explanation of why this span was kept.",
                    },
                },
                "required": [
                    "reported_span",
                    "basis_type",
                    "supporting_tools",
                    "reason",
                ],
            },
            "description": "Per-final-span justification records that explain how detector evidence and review reference produced the reported spans.",
        },
    },
    "required": [
        "analysis_rationale",
        "inferred_anomaly_types",
        "used_tools_summary",
        "evidence_spans",
        "suppressed_evidence_spans",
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


def _summarize_tool_arguments_for_trace(args: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in args.items():
        if key in {"X", "values", "current_values"}:
            out[key] = _summarize_matrix_for_trace(value)
        elif key in {"timestamps_ms", "target_timestamps_ms"}:
            out[key] = _summarize_timestamps_for_trace(value if isinstance(value, list) else None)
        elif key == "observed_mask":
            out[key] = _summarize_mask_for_trace(value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _compress_detector_event_for_llm(event: Any) -> Any:
    if not isinstance(event, dict):
        return event
    out: Dict[str, Any] = {}
    detector = event.get("detector")
    if detector is not None:
        out["detector"] = detector
    event_type = event.get("event_type")
    if event_type is not None:
        out["event_type"] = event_type
    span = event.get("span")
    if isinstance(span, dict):
        try:
            start = int(span.get("start"))
            end = int(span.get("end"))
            if start >= 0 and end > start:
                out["span"] = {"start": start, "end": end}
        except Exception:
            pass
    return out


def _sanitize_tool_result_for_llm(tool_name: str, parsed_result: Any) -> Any:
    if tool_name == "review_seasonal_reference" and isinstance(parsed_result, dict):
        raw_error = parsed_result.get("error")
        if isinstance(raw_error, str) and raw_error.strip():
            return {"error": raw_error.strip()}

        sanitized_quality: Dict[str, Any] = {}
        raw_quality = parsed_result.get("reference_window_quality")
        if isinstance(raw_quality, dict):
            for key in ["usable_for_reference", "observed_ratio", "is_severe_gap"]:
                if key in raw_quality:
                    sanitized_quality[key] = _compress_payload(raw_quality[key])

        return {
            "review_type": parsed_result.get("review_type", "seasonal_reference_review"),
            "reference_window_quality": sanitized_quality,
            "reference_values": copy.deepcopy(parsed_result.get("reference_values", [])),
            "reference_observed_mask": copy.deepcopy(parsed_result.get("reference_observed_mask", [])),
        }

    compressed = _compress_payload(parsed_result)
    if not isinstance(compressed, dict):
        return compressed

    raw_error = compressed.get("error")
    if isinstance(raw_error, str) and raw_error.strip():
        return {"error": raw_error.strip()}

    if tool_name.startswith("detect_"):
        sanitized_events: List[Dict[str, Any]] = []
        for event in list(compressed.get("events") or []):
            sanitized_event = _compress_detector_event_for_llm(event)
            if isinstance(sanitized_event, dict) and sanitized_event:
                sanitized_events.append(sanitized_event)
        return {
            "detector": compressed.get("detector", tool_name),
            "events": sanitized_events,
        }

    return compressed


def _serialize_tool_result_for_llm(tool_name: str, llm_visible_result: Any) -> str:
    result_str = json.dumps(llm_visible_result, ensure_ascii=False)
    max_chars = 12000 if tool_name == "review_seasonal_reference" else 800
    if len(result_str) > max_chars:
        keep_chars = 9000 if tool_name == "review_seasonal_reference" else 600
        result_str = result_str[:keep_chars] + "... [Payload Too Long, Truncated by System]"
    return result_str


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

    new_X, new_ts, preprocess_error = _try_extract_preprocessed_window(result)
    if preprocess_error is not None:
        return None, result, preprocess_error
    if new_X is None:
        return None, result, "client-side pre_resample returned no X"
    if new_X.shape != expected_shape:
        return None, result, f"client-side pre_resample shape mismatch: {new_X.shape} vs {expected_shape}"
    if new_ts is not None and len(new_ts) != expected_shape[0]:
        return None, result, f"client-side pre_resample timestamps length mismatch: {len(new_ts)} vs {expected_shape[0]}"
    return new_X, result, None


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

        supporting_tools_raw = item.get("supporting_tools", [])
        supporting_tools: List[str] = []
        if isinstance(supporting_tools_raw, list):
            for tool_name in supporting_tools_raw:
                if isinstance(tool_name, str) and tool_name.strip():
                    supporting_tools.append(tool_name.strip())
        else:
            warnings.append(f"span_decisions[{idx}] supporting_tools is not a list")

        basis_type = str(item.get("basis_type", "")).strip()
        reason = str(item.get("reason", "")).strip()
        normalized.append(
            {
                "reported_span": reported_span_list[0],
                "basis_type": basis_type,
                "supporting_tools": supporting_tools,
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
    ]:
        if field in sanitized_args:
            removed_fields.append(field)
            sanitized_args.pop(field, None)
    return sanitized_args, removed_fields


def _resolve_review_final_spans(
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


def _collect_final_turn_candidate_spans_from_trace(
    trace: List[Dict[str, Any]],
    *,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> List[Dict[str, Any]]:
    for item in reversed(trace):
        if not isinstance(item, dict):
            continue
        if item.get("stage") != "agent_call":
            continue
        if item.get("tool_name") != "review_seasonal_reference":
            continue

        tool_arguments = item.get("tool_arguments", {})
        if not isinstance(tool_arguments, dict):
            break

        span_sources: Dict[Tuple[int, int], Dict[str, Any]] = {}

        final_spans = _resolve_review_final_spans(
            tool_arguments.get("final_spans", []),
            tool_arguments.get("span_decisions", []),
            window_points=window_points,
        )
        raw_verdict_spans, _ = _normalize_predicted_spans_no_merge(
            tool_arguments.get("raw_verdict_spans", []),
            window_points=window_points,
        )
        suppressed_evidence_spans, _ = _normalize_predicted_spans_no_merge(
            tool_arguments.get("suppressed_evidence_spans", []),
            window_points=window_points,
        )
        decision_spans = _extract_reported_spans_from_decisions(
            tool_arguments.get("span_decisions", []),
            window_points=window_points,
        )

        for source_name, spans in [
            ("final_spans", final_spans),
            ("raw_verdict_spans", raw_verdict_spans),
            ("suppressed_evidence_spans", suppressed_evidence_spans),
            ("decision_spans", decision_spans),
        ]:
            for span in spans:
                span_key = _span_key(span)
                record = span_sources.setdefault(
                    span_key,
                    {"span": [int(span[0]), int(span[1])], "sources": []},
                )
                if source_name not in record["sources"]:
                    record["sources"].append(source_name)

        return list(span_sources.values())

    return []


def _build_final_turn_observed_run_hints(
    trace: List[Dict[str, Any]],
    observed_mask_window: np.ndarray,
    *,
    window_points: int = DEFAULT_WINDOW_POINTS,
    min_run_points: int = WINDOW_GT_MIN_CONTIGUOUS_POINTS,
) -> Dict[str, Any]:
    observed_arr = np.asarray(observed_mask_window, dtype=np.int32).reshape(-1)
    candidate_spans = _collect_final_turn_candidate_spans_from_trace(
        trace,
        window_points=window_points,
    )

    hints: List[Dict[str, Any]] = []
    for candidate in candidate_spans:
        span = candidate.get("span")
        normalized_spans, _ = _normalize_predicted_spans_no_merge(
            [span],
            window_points=min(int(window_points), int(observed_arr.shape[0])),
        )
        if len(normalized_spans) != 1:
            continue
        left, right = normalized_spans[0]
        span_mask = observed_arr[left : right + 1]
        observed_points = int(np.sum(span_mask == 1))
        unknown_points = int(np.sum(span_mask != 1))
        longest_observed_run = _longest_true_run(span_mask == 1)
        hints.append(
            {
                "span": [int(left), int(right)],
                "sources": list(candidate.get("sources", [])),
                "observed_points_in_span": observed_points,
                "unknown_points_in_span": unknown_points,
                "longest_observed_run_in_span": int(longest_observed_run),
                "would_survive_observed_run_rule": bool(longest_observed_run >= int(min_run_points)),
            }
        )

    return {
        "min_observed_run_points": int(min_run_points),
        "observed_run_viability": hints,
    }


def _span_key(span: List[int]) -> Tuple[int, int]:
    return (int(span[0]), int(span[1]))


def _extract_trace_tool_names(trace: List[Dict[str, Any]]) -> List[str]:
    tool_names: List[str] = []
    seen: set[str] = set()
    for item in trace:
        if not isinstance(item, dict):
            continue
        if item.get("stage") != "agent_call":
            continue
        tool_name = item.get("tool_name")
        if isinstance(tool_name, str) and tool_name:
            tool_name = tool_name.strip()
        else:
            continue
        if not tool_name or tool_name in seen:
            continue
        seen.add(tool_name)
        tool_names.append(tool_name)
    return tool_names


def _build_detection_allowed_tool_names(
    *,
    turn_idx: int,
    review_turn_idx: Optional[int],
) -> set[str]:
    _ = turn_idx
    _ = review_turn_idx
    return set(PRIMARY_ROUTING_DETECTORS)


def _sort_detection_tools(tool_schemas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    detector_rank = {name: idx for idx, name in enumerate(PRIMARY_ROUTING_DETECTORS)}
    return sorted(
        tool_schemas,
        key=lambda schema: (
            detector_rank.get(schema.get("function", {}).get("name", ""), len(detector_rank)),
            schema.get("function", {}).get("name", ""),
        ),
    )



def _validate_llm_span_alignment(
    *,
    verdict: Dict[str, Any],
    trace: List[Dict[str, Any]],
    observed_mask_window: np.ndarray,
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> Dict[str, Any]:
    _ = observed_mask_window
    warnings: List[str] = []
    errors: List[str] = []
    tool_names = set(_extract_trace_tool_names(trace))

    for required_key in [
        "analysis_rationale",
        "inferred_anomaly_types",
        "used_tools_summary",
        "evidence_spans",
        "suppressed_evidence_spans",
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

    final_span_keys = [_span_key(span) for span in final_spans]
    decision_span_keys = [_span_key(item["reported_span"]) for item in span_decisions]
    if len(final_span_keys) != len(set(final_span_keys)):
        errors.append("anomalous_spans contains duplicate spans")
    if len(decision_span_keys) != len(set(decision_span_keys)):
        errors.append("span_decisions contains duplicate reported_span entries")
    if set(final_span_keys) != set(decision_span_keys):
        errors.append("span_decisions must provide exactly one record for each anomalous_span")

    for item in span_decisions:
        reported_span = item.get("reported_span")
        basis_type = item.get("basis_type")
        supporting_tools = item.get("supporting_tools", [])
        reason = item.get("reason", "")

        if not isinstance(basis_type, str) or not basis_type.strip():
            errors.append(f"reported_span {reported_span} is missing a non-empty basis_type")
        elif basis_type.strip() not in PREFERRED_BASIS_TYPES:
            warnings.append(
                f"reported_span {reported_span} uses basis_type '{basis_type}', which is outside the preferred set "
                f"{sorted(PREFERRED_BASIS_TYPES)}"
            )
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"reported_span {reported_span} is missing a non-empty reason")
        if not isinstance(supporting_tools, list) or not supporting_tools:
            errors.append(f"reported_span {reported_span} is missing supporting_tools")
            continue

        unknown_tools = [name for name in supporting_tools if name not in tool_names]
        if unknown_tools:
            warnings.append(
                f"reported_span {reported_span} references supporting_tools not present in trace: {unknown_tools}"
            )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "normalized_evidence_spans": evidence_spans,
        "normalized_suppressed_evidence_spans": suppressed_evidence_spans,
        "normalized_final_spans": final_spans,
        "normalized_span_decisions": span_decisions,
    }



def _try_extract_preprocessed_window(
    parsed_result: Any,
) -> Tuple[Optional[np.ndarray], Optional[List[int]], Optional[str]]:
    if not isinstance(parsed_result, dict):
        return None, None, "preprocessing result is not a dict"

    X_candidate = parsed_result.get("X")
    if X_candidate is None:
        return None, None, "preprocessing result does not contain key 'X'"

    X_arr: Optional[np.ndarray] = None
    try:
        X_arr = np.asarray(X_candidate, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.ndim != 2:
            return None, None, f"preprocessing X has invalid shape: {X_arr.shape}"
    except Exception as exc:
        return None, None, f"failed to cast preprocessing X to ndarray: {exc}"

    ref_rows = X_arr.shape[0]

    ts_candidate = parsed_result.get("timestamps_ms")
    ts_list: Optional[List[int]] = None
    if ts_candidate is not None:
        try:
            ts_list = [int(x) for x in ts_candidate]
        except Exception as exc:
            return None, None, f"failed to parse preprocessing timestamps_ms: {exc}"
        if ref_rows is not None and len(ts_list) != ref_rows:
            return None, None, (
                f"preprocessing timestamps length {len(ts_list)} does not match rows {ref_rows}"
            )

    return X_arr, ts_list, None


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
            "suppressed_evidence_spans",
            "anomalous_spans",
            "span_decisions",
        }
        if required.issubset(set(parsed.keys())):
            return parsed
    return None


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

def _accumulate_token_usage(dst: Dict[str, int], src: Dict[str, int]) -> None:
    dst["prompt_tokens"] += int(src.get("prompt_tokens", 0))
    dst["completion_tokens"] += int(src.get("completion_tokens", 0))
    dst["total_tokens"] += int(src.get("total_tokens", 0))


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
                else "Client passed the detector-ready preprocessed series directly; no interpolation changed this window."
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
            detector_slot_text_retry_counts: Dict[int, int] = {}
            detector_slot_text_retry_total = 0
            detector_slot_plain_text_prevented = False

            turn = 0
            while turn < max_turns:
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
                                "anomalous_spans=[], span_decisions=[] and explain that this window is excluded from formal KPI-2018 "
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
                                "Pass your current result through final_spans, raw_verdict_spans, suppressed_evidence_spans, "
                                "and span_decisions. Use the returned baseline window values and minimal reference quality flags "
                                "only to sanity-check existing detector fragments. Do not create, expand, or rescue spans from "
                                "review output."
                            ),
                        }
                    )
                elif turn == final_turn_idx:
                    allowed_names = {"submit_final_verdict"}
                    current_tools = [t for t in mcp_tools_schema if t["function"]["name"] in allowed_names]
                    print("   [Agent] ⚠️ Injecting final turn mandatory submission warning. All other tools masked.")
                    observed_run_hints = _build_final_turn_observed_run_hints(
                        run_log_trace,
                        raw_observed_mask_window,
                        window_points=DEFAULT_WINDOW_POINTS,
                        min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS,
                    )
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
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "Observed-run viability hints for currently reviewed candidate spans. "
                                "Unknown points do not count toward observed support. "
                                "A final span that would be erased by the observed-run rule is not a viable final report "
                                "unless you instead choose a smaller still-anchored detector fragment that survives. "
                                f"{json.dumps(observed_run_hints, ensure_ascii=False)}"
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
                    current_tools = _sort_detection_tools(
                        [t for t in mcp_tools_schema if t["function"]["name"] in allowed_names]
                    )
                is_detector_slot = bool(set(allowed_names) & set(PRIMARY_ROUTING_DETECTORS)) and not (
                    "submit_final_verdict" in allowed_names
                    or "review_seasonal_reference" in allowed_names
                    or "extract_features_basic" in allowed_names
                )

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
                                    "span_decisions. Otherwise call one detector tool."
                                )
                            else:
                                recovery_message = (
                                    "System Protocol Warning: Plain text is not a valid termination action in this environment. "
                                    "You must continue the state machine by calling exactly one detector tool. "
                                    "Do not submit the final verdict yet because the mandatory review step has not finished."
                                )
                        retry_count = int(detector_slot_text_retry_counts.get(turn, 0))
                        can_retry_same_detector_slot = (
                            is_detector_slot
                            and retry_count < max(0, int(DEFAULT_DETECTOR_SLOT_TEXT_RETRY_LIMIT))
                        )
                        if can_retry_same_detector_slot:
                            retry_count += 1
                            detector_slot_text_retry_counts[turn] = retry_count
                            detector_slot_text_retry_total += 1
                            detector_slot_plain_text_prevented = True
                            turn_trace["error"] = "detector_slot_plain_text_no_tool_call_retried"
                            turn_trace["detector_slot_retry_count"] = retry_count
                            recovery_message += (
                                " This detector slot has not been consumed yet. Your next response must call exactly one "
                                "currently available detector tool; explanatory text alone will be ignored and retried only "
                                "within the configured retry limit."
                            )
                        run_log_trace.append(turn_trace)
                        messages.append(
                            {
                                "role": "system",
                                "content": recovery_message,
                            }
                        )
                        if can_retry_same_detector_slot:
                            continue
                        turn += 1
                        continue

                    print("   [Agent] Final turn ended without any valid tool call or final verdict.")
                    run_log_trace.append(turn_trace)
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
                elif func_name == "review_seasonal_reference":
                    review_span_decisions, _ = _normalize_span_decisions(
                        args.get("span_decisions", []),
                        window_points=DEFAULT_WINDOW_POINTS,
                    )
                    review_final_spans = _resolve_review_final_spans(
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
                    args["final_spans"] = review_final_spans
                    args["raw_verdict_spans"] = review_raw_spans
                    args["suppressed_evidence_spans"] = review_suppressed_spans
                    args["span_decisions"] = review_span_decisions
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
                llm_visible_result = _sanitize_tool_result_for_llm(func_name, parsed_result)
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

                result_str = _serialize_tool_result_for_llm(func_name, llm_visible_result)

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
                turn += 1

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
                            "detector_slot_text_retry_total": int(detector_slot_text_retry_total),
                            "detector_slot_plain_text_prevented": bool(detector_slot_plain_text_prevented),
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
    labels_dense_masked = _eval_apply_observed_run_rule(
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

    def _make_empty_window_evaluation() -> Dict[str, Any]:
        return _make_empty_primary_eval_bundles()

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
        "primary_eval_mode": PRIMARY_EVAL_MODE,
        "primary_metric_name": PRIMARY_EVAL_METRIC_NAME,
        "primary_metrics": {},
        "primary_point_confusion_summary": _new_confusion_summary(),
        "evaluation_summary": {
            "primary_mode": PRIMARY_EVAL_MODE,
            "primary_metric_name": PRIMARY_EVAL_METRIC_NAME,
            "tolerance_points": int(PRIMARY_TOLERANCE_POINTS),
            "bundles": {
                "point": {
                    "mode": "point",
                    "point_confusion_summary": _new_confusion_summary(),
                    "point_metrics": {},
                },
                PRIMARY_EVAL_MODE: {
                    "mode": PRIMARY_EVAL_MODE,
                    "tolerance_points": int(PRIMARY_TOLERANCE_POINTS),
                    "point_confusion_summary": _new_confusion_summary(),
                    "point_metrics": {},
                },
                LEFT_EVAL_MODE: {
                    "mode": LEFT_EVAL_MODE,
                    "display_name": LEFT_EVAL_METRIC_NAME,
                    "left_tolerance_points": int(PRIMARY_TOLERANCE_POINTS),
                    "point_confusion_summary": _new_confusion_summary(),
                    "point_metrics": {},
                },
            },
        },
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
                "secondary_review_called": False,
                    "secondary_review_trace": {
                        "called": False,
                        "latency_ms": 0.0,
                        "tool_arguments": {},
                        "tool_arguments_model": {},
                        "tool_result": {},
                        "error": None,
                    },
                    "secondary_review_tool_output": {},
                    "secondary_review_reference_quality": {},
                    "secondary_review_span_comparisons": [],
                    "secondary_review_summary": None,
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
                        "System exclusion: severe missing gap detected. This window is excluded from formal KPI-2018 "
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
                "primary_eval_mode": PRIMARY_EVAL_MODE,
                "primary_metric_name": PRIMARY_EVAL_METRIC_NAME,
                "primary_point_confusion_summary": None,
                "primary_metrics": None,
                "evaluation": _make_empty_window_evaluation(),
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
                    "secondary_review_called": False,
                        "secondary_review_trace": {
                            "called": False,
                            "latency_ms": 0.0,
                            "tool_arguments": {},
                            "tool_arguments_model": {},
                            "tool_result": {},
                            "error": None,
                        },
                        "secondary_review_tool_output": {},
                        "secondary_review_reference_quality": {},
                        "secondary_review_span_comparisons": [],
                        "secondary_review_summary": None,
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
                            "a fully detector-ready window, so this window is excluded from formal KPI-2018 "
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
                    "primary_eval_mode": PRIMARY_EVAL_MODE,
                    "primary_metric_name": PRIMARY_EVAL_METRIC_NAME,
                    "primary_point_confusion_summary": None,
                    "primary_metrics": None,
                    "evaluation": _make_empty_window_evaluation(),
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
        evidence_spans = copy.deepcopy(evidence_spans_raw_verdict)
        suppressed_evidence_spans = copy.deepcopy(suppressed_evidence_spans_raw_verdict)
        final_spans = copy.deepcopy(valid_spans_raw_verdict)
        normalized_span_decisions = copy.deepcopy(normalized_span_decisions_raw_verdict)
        evidence_label_dense_raw = _spans_to_binary(evidence_spans, DEFAULT_WINDOW_POINTS)
        evidence_label_window = _eval_apply_observed_run_rule(
            evidence_label_dense_raw,
            observed_mask_window,
            min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS,
        )
        review_tool_output = secondary_review_trace.get("tool_result", {}) if isinstance(secondary_review_trace, dict) else {}
        pred_label_dense_raw = _spans_to_binary(final_spans, DEFAULT_WINDOW_POINTS)
        pred_label_window = _eval_apply_observed_run_rule(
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
        elif not bool(alignment_validation.get("passed", False)):
            eval_status = "alignment_invalid_excluded"
        else:
            eval_status = "evaluated"

        evaluation = (
            _compute_primary_eval_bundles(
                pred_labels_dense=pred_label_window,
                gt_labels_dense=gt_label_window,
                eval_mask_dense=observed_mask_window,
            )
            if eval_status == "evaluated"
            else None
        )
        primary_bundle = _extract_primary_bundle(evaluation)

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
                "span_decisions_raw_verdict": normalized_span_decisions_raw_verdict,
                "span_decisions": normalized_span_decisions,
                "secondary_review_called": bool(secondary_review_trace.get("called", False)),
                "secondary_review_trace": secondary_review_trace,
                "secondary_review_tool_output": copy.deepcopy(review_tool_output if isinstance(review_tool_output, dict) else {}),
                "secondary_review_reference_quality": (
                    review_tool_output if isinstance(review_tool_output, dict) else {}
                ).get("reference_window_quality"),
                "secondary_review_span_comparisons": (
                    review_tool_output if isinstance(review_tool_output, dict) else {}
                ).get("span_reference_comparisons", []),
                "secondary_review_summary": (
                    review_tool_output if isinstance(review_tool_output, dict) else {}
                ).get("review_summary"),
                "evidence_positive_indices": np.where(evidence_label_window == 1)[0].astype(int).tolist(),
                "predicted_positive_indices": np.where(pred_label_window == 1)[0].astype(int).tolist(),
                "pred_label_1d_evidence": evidence_label_window.astype(int).tolist(),
                "pred_label_1d_final": pred_label_window.astype(int).tolist(),
                "pred_label_1d": pred_label_window.astype(int).tolist(),
                "span_warnings": span_warnings,
                "alignment_validation_passed": bool(alignment_validation.get("passed", False)),
                "alignment_validation_errors": alignment_validation_errors,
                "alignment_validation_warnings": span_warnings,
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
            "primary_eval_mode": PRIMARY_EVAL_MODE,
            "primary_metric_name": PRIMARY_EVAL_METRIC_NAME,
            "primary_point_confusion_summary": (
                copy.deepcopy(primary_bundle.get("point_confusion_summary"))
                if isinstance(primary_bundle, dict)
                else None
            ),
            "primary_metrics": (
                copy.deepcopy(primary_bundle.get("point_metrics"))
                if isinstance(primary_bundle, dict)
                else None
            ),
            "evaluation": copy.deepcopy(evaluation) if isinstance(evaluation, dict) else _make_empty_window_evaluation(),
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
        if eval_status == "evaluated" and isinstance(evaluation, dict):
            batch_summary["evaluated_windows"] += 1
            for mode_name, mode_bundle in evaluation.get("bundles", {}).items():
                if not isinstance(mode_bundle, dict):
                    continue
                batch_bundle = batch_summary["evaluation_summary"]["bundles"].get(mode_name, {})
                batch_confusion = batch_bundle.get("point_confusion_summary", {})
                mode_confusion = mode_bundle.get("point_confusion_summary", {})
                for key in ["tp", "fp", "fn", "tn", "ignored_unknown"]:
                    batch_confusion[key] = int(batch_confusion.get(key, 0)) + int(mode_confusion.get(key, 0))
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

    for mode_name, mode_bundle in batch_summary["evaluation_summary"]["bundles"].items():
        confusion = mode_bundle.get("point_confusion_summary", {})
        mode_bundle["point_metrics"] = _eval_compute_metrics(confusion) if isinstance(confusion, dict) else {}

    primary_bundle = batch_summary["evaluation_summary"]["bundles"][PRIMARY_EVAL_MODE]
    batch_summary["primary_point_confusion_summary"] = copy.deepcopy(primary_bundle.get("point_confusion_summary", {}))
    batch_summary["primary_metrics"] = copy.deepcopy(primary_bundle.get("point_metrics", {}))

    primary_confusion = batch_summary["primary_point_confusion_summary"]
    evaluated_observed_points = int(
        primary_confusion.get("tp", 0)
        + primary_confusion.get("fp", 0)
        + primary_confusion.get("fn", 0)
        + primary_confusion.get("tn", 0)
    )
    evaluated_positive_points = int(primary_confusion.get("tp", 0) + primary_confusion.get("fn", 0))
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

    print(f"\nPrimary Confusion Summary ({PRIMARY_EVAL_METRIC_NAME}):", batch_summary["primary_point_confusion_summary"])
    print(f"Primary Metrics ({PRIMARY_EVAL_METRIC_NAME}):", batch_summary["primary_metrics"])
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


