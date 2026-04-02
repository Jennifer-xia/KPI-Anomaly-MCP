from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from dataset.build_experiment_manifest import build_experiment_manifest
from mcp_server.config.runtime_defaults import (
    DEFAULT_DAY_SLOT_COUNT,
    DEFAULT_LOCAL_TIMEZONE_NAME,
    DEFAULT_MIN_PREDICTED_SPAN_POINTS,
    DEFAULT_SAMPLING_INTERVAL_SEC,
    DEFAULT_SPAN_IOU_THRESHOLDS,
    DEFAULT_SPAN_MATCH_MODE,
    DEFAULT_STEP_POINTS,
    DEFAULT_WINDOW_POINTS,
)
from mcp_server.data.kpi_day_aligner import align_kpi_day_record
from mcp_server.data.kpi_day_reader import read_kpi_day_csv
from mcp_server.data.windowing import AlignedKpiWindow, iter_aligned_day_windows
from mcp_server.eval.point_span_eval import (
    aggregate_span_overlap_bundles,
    compute_span_overlap_bundle,
    compute_point_level_metrics,
    extract_spans_from_point_labels,
    local_spans_to_global,
    normalize_local_spans,
    spans_to_point_mask,
)


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = REPO_ROOT / "dataset" / "experiment_manifest.json"
DEFAULT_LOG_ROOT = REPO_ROOT / "logs" / "kpi_daylevel_v1"


def _safe_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(__import__("json").dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _append_jsonl_record(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(__import__("json").dumps(record, ensure_ascii=False) + "\n")


def _load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = __import__("json").loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return __import__("json").loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _compute_precision_recall_f1(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _load_manifest_payload(manifest_path: Path, rebuild_manifest: bool = False) -> Dict[str, Any]:
    if rebuild_manifest or not manifest_path.exists():
        build_experiment_manifest(output_path=manifest_path)
    payload = _load_json_if_exists(manifest_path)
    if not payload:
        raise FileNotFoundError(f"Missing or empty experiment manifest: {manifest_path}")
    selected_series_days = payload.get("selected_series_days")
    if not isinstance(selected_series_days, list) or not selected_series_days:
        raise ValueError(f"Manifest missing selected_series_days: {manifest_path}")
    return payload


def _json_safe_float_list(values_1d: np.ndarray) -> List[Optional[float]]:
    arr = np.asarray(values_1d, dtype=float).reshape(-1)
    out: List[Optional[float]] = []
    for value in arr.tolist():
        out.append(None if not np.isfinite(value) else float(value))
    return out


def _build_mask_spans(mask_1d: np.ndarray) -> List[List[int]]:
    arr = np.asarray(mask_1d, dtype=np.int32).reshape(-1)
    spans: List[List[int]] = []
    start = -1
    in_span = False
    for idx, flag in enumerate(arr.tolist()):
        if flag == 1 and not in_span:
            start = idx
            in_span = True
        elif flag == 0 and in_span:
            spans.append([start, idx - 1])
            in_span = False
    if in_span:
        spans.append([start, len(arr) - 1])
    return spans


def _labels_with_nulls(labels_1d: np.ndarray, eval_mask_1d: np.ndarray) -> List[Optional[int]]:
    labels = np.asarray(labels_1d, dtype=np.int32).reshape(-1)
    eval_mask = np.asarray(eval_mask_1d, dtype=np.int32).reshape(-1)
    return [int(label) if int(keep) == 1 else None for label, keep in zip(labels.tolist(), eval_mask.tolist())]


def _build_day_output_paths(log_root: Path, series_id: str, date: str) -> Dict[str, Path]:
    day_dir = log_root / series_id / date
    return {
        "day_dir": day_dir,
        "resume_json": day_dir / "resume.json",
        "windows_infer_jsonl": day_dir / "windows_infer.jsonl",
        "windows_eval_jsonl": day_dir / "windows_eval.jsonl",
        "summary_json": day_dir / "summary.json",
    }


def _build_runtime_error_result(window_idx: int, error_text: str) -> Dict[str, Any]:
    return {
        "cycles": [
            {
                "cycle_idx": int(window_idx),
                "span": {"start": 0, "end": DEFAULT_WINDOW_POINTS},
                "agent_result": {
                    "final_verdict": {
                        "analysis_rationale": f"Window-level runtime failure in client: {error_text}",
                        "inferred_anomaly_types": [],
                        "used_tools_summary": ["runtime_error_client"],
                        "anomalous_spans": [],
                        "runtime_error": error_text,
                    },
                    "run_log_trace": [
                        {
                            "stage": "runtime_error",
                            "turn": 0,
                            "llm_content_rationale": "",
                            "tool_name": None,
                            "tool_arguments": None,
                            "tool_result": None,
                            "error": error_text,
                            "latency_ms": 0.0,
                        }
                    ],
                    "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    "latency_ms": 0.0,
                    "data_state": {
                        "active_signal_source": "raw",
                        "original_missing_points": 0,
                        "remaining_missing_points": 0,
                        "interpolation_applied": False,
                        "smoothing_applied": False,
                        "interpolated_points": 0,
                    },
                },
            }
        ],
        "full_run_runtime_ms": 0.0,
    }


def _extract_single_cycle(result: Dict[str, Any], window_idx: int) -> Dict[str, Any]:
    cycles = result.get("cycles", []) or []
    if cycles:
        return cycles[0]
    return _build_runtime_error_result(window_idx, "no_cycle_returned")["cycles"][0]


def _build_window_infer_record(
    experiment_id: str,
    window: AlignedKpiWindow,
    cycle: Dict[str, Any],
) -> Dict[str, Any]:
    agent_result = cycle.get("agent_result", {}) or {}
    verdict = agent_result.get("final_verdict", {}) or {}
    trace = agent_result.get("run_log_trace", []) or []
    token_usage = agent_result.get("token_usage", {}) or {}
    data_state = agent_result.get("data_state", {}) or {}
    runtime_error = verdict.get("runtime_error")
    raw_spans = verdict.get("anomalous_spans", [])
    valid_spans, span_warnings = normalize_local_spans(
        raw_spans,
        window_points=DEFAULT_WINDOW_POINTS,
        min_span_points=DEFAULT_MIN_PREDICTED_SPAN_POINTS,
    )
    pred_point_mask = spans_to_point_mask(valid_spans, window_points=DEFAULT_WINDOW_POINTS)

    return {
        "experiment_id": experiment_id,
        "series_id": window.series_id,
        "date": window.date,
        "source_csv_path": window.source_csv_path,
        "window_idx": int(window.window_idx),
        "window_slot_range_day_global_closed": [int(window.start_slot), int(window.end_slot_exclusive - 1)],
        "window_slot_range_local_closed": [0, int(DEFAULT_WINDOW_POINTS - 1)],
        "window_ts_range_ms_closed": [int(window.timestamps_ms[0]), int(window.timestamps_ms[-1])],
        "model_visible_payload": {
            "values_raw_with_nulls": _json_safe_float_list(window.values_raw),
            "observed_mask": [int(x) for x in window.observed_mask.tolist()],
            "imputed_mask": [int(x) for x in window.imputed_mask.tolist()],
            "missing_local_indices": np.flatnonzero(window.imputed_mask == 1).astype(int).tolist(),
            "missing_local_spans": _build_mask_spans(window.imputed_mask),
        },
        "window_data_summary": {
            "expected_slot_count": int(DEFAULT_WINDOW_POINTS),
            "raw_observed_count": int(np.sum(window.observed_mask)),
            "missing_slot_count": int(np.sum(window.imputed_mask)),
            "raw_nan_count": int(np.sum(np.isnan(window.values_raw))),
        },
        "preprocess_summary": {
            "missing_detected": bool(int(np.sum(window.imputed_mask)) > 0),
            "timestamp_irregularity_detected": bool(int(np.sum(window.imputed_mask)) > 0),
            "interpolation_applied": bool(data_state.get("interpolation_applied", False)),
            "smoothing_applied": bool(data_state.get("smoothing_applied", False)),
            "active_signal_source": data_state.get("active_signal_source", "raw"),
            "interpolated_points": int(data_state.get("interpolated_points", 0)),
            "remaining_missing_points_after_preprocess": int(
                data_state.get("remaining_missing_points", int(np.sum(window.imputed_mask)))
            ),
        },
        "llm_prediction": {
            "anomalous_spans_raw": raw_spans,
            "anomalous_spans_filtered_ge5": valid_spans,
            "pred_point_mask": [int(x) for x in pred_point_mask.tolist()],
            "span_warnings": span_warnings,
            "analysis_rationale": verdict.get("analysis_rationale", ""),
            "inferred_anomaly_types": verdict.get("inferred_anomaly_types", []),
            "used_tools_summary": verdict.get("used_tools_summary", []),
            "runtime_error": runtime_error,
        },
        "agent_trace_log": trace,
        "agent_data_state": data_state,
        "token_usage": {
            "prompt_tokens": int(token_usage.get("prompt_tokens", 0)),
            "completion_tokens": int(token_usage.get("completion_tokens", 0)),
            "total_tokens": int(token_usage.get("total_tokens", 0)),
        },
        "latency_ms": float(agent_result.get("latency_ms", 0.0)),
        "runtime_status": "runtime_error" if runtime_error else "completed",
    }


def _build_window_eval_record(experiment_id: str, window: AlignedKpiWindow, infer_record: Dict[str, Any]) -> Dict[str, Any]:
    pred_spans_local = ((infer_record.get("llm_prediction", {}) or {}).get("anomalous_spans_filtered_ge5", [])) or []
    pred_point_mask = np.asarray(
        ((infer_record.get("llm_prediction", {}) or {}).get("pred_point_mask", [])) or [],
        dtype=np.int32,
    ).reshape(-1)
    if pred_point_mask.shape[0] != DEFAULT_WINDOW_POINTS:
        pred_point_mask = spans_to_point_mask(pred_spans_local, window_points=DEFAULT_WINDOW_POINTS)

    gt_spans_local = extract_spans_from_point_labels(window.point_labels, window.gt_eval_mask)
    point_metrics = compute_point_level_metrics(pred_point_mask, window.point_labels, window.gt_eval_mask)
    span_overlap_eval = compute_span_overlap_bundle(pred_spans_local, gt_spans_local)

    return {
        "experiment_id": experiment_id,
        "series_id": window.series_id,
        "date": window.date,
        "window_idx": int(window.window_idx),
        "window_slot_range_day_global_closed": [int(window.start_slot), int(window.end_slot_exclusive - 1)],
        "prediction": {
            "anomalous_spans_local": pred_spans_local,
            "anomalous_spans_global": local_spans_to_global(pred_spans_local, start_slot=window.start_slot),
            "pred_point_mask": [int(x) for x in pred_point_mask.tolist()],
        },
        "ground_truth": {
            "gt_point_label_aligned": _labels_with_nulls(window.point_labels, window.gt_eval_mask),
            "gt_eval_mask": [int(x) for x in window.gt_eval_mask.tolist()],
            "gt_spans_local": gt_spans_local,
            "gt_spans_global": local_spans_to_global(gt_spans_local, start_slot=window.start_slot),
        },
        "point_level_eval": point_metrics,
        "span_level_eval": span_overlap_eval,
        "span_level_artifacts": {
            "pred_span_count": int(len(pred_spans_local)),
            "gt_span_count": int(len(gt_spans_local)),
            "match_mode": DEFAULT_SPAN_MATCH_MODE,
            "iou_thresholds": [float(x) for x in DEFAULT_SPAN_IOU_THRESHOLDS],
        },
    }


def _build_resume_payload(
    experiment_id: str,
    series_id: str,
    date: str,
    input_csv_path: str,
    total_windows: int,
    completed_windows: int,
    last_completed_window_idx: Optional[int],
    paths: Dict[str, Path],
    raw_observed_point_count: int,
    expected_day_slot_count: int,
    status: str,
) -> Dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "series_id": series_id,
        "date": date,
        "input_csv_path": input_csv_path,
        "status": status,
        "local_timezone_name": DEFAULT_LOCAL_TIMEZONE_NAME,
        "sampling_interval_sec": int(DEFAULT_SAMPLING_INTERVAL_SEC),
        "expected_day_slot_count": int(expected_day_slot_count),
        "raw_observed_point_count": int(raw_observed_point_count),
        "window_points": int(DEFAULT_WINDOW_POINTS),
        "step_points": int(DEFAULT_STEP_POINTS),
        "total_windows": int(total_windows),
        "completed_windows": int(completed_windows),
        "last_completed_window_idx": None if last_completed_window_idx is None else int(last_completed_window_idx),
        "windows_infer_jsonl_path": str(paths["windows_infer_jsonl"]),
        "windows_eval_jsonl_path": str(paths["windows_eval_jsonl"]),
        "summary_json_path": str(paths["summary_json"]),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _build_day_summary(
    experiment_id: str,
    aligned_day_record: Any,
    windows: List[AlignedKpiWindow],
    infer_records: List[Dict[str, Any]],
    eval_records: List[Dict[str, Any]],
    paths: Dict[str, Path],
) -> Dict[str, Any]:
    pred_point_mask_day = np.zeros((int(aligned_day_record.expected_day_slot_count),), dtype=np.int32)
    pred_spans_day_global: List[List[int]] = []
    total_latency_ms = 0.0
    total_token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    runtime_error_window_count = 0

    window_lookup = {int(window.window_idx): window for window in windows}
    for infer_record in infer_records:
        total_latency_ms += float(infer_record.get("latency_ms", 0.0))
        token_usage = infer_record.get("token_usage", {}) or {}
        total_token_usage["prompt_tokens"] += int(token_usage.get("prompt_tokens", 0))
        total_token_usage["completion_tokens"] += int(token_usage.get("completion_tokens", 0))
        total_token_usage["total_tokens"] += int(token_usage.get("total_tokens", 0))
        if str(infer_record.get("runtime_status", "")) == "runtime_error":
            runtime_error_window_count += 1

    for eval_record in eval_records:
        window_idx = int(eval_record.get("window_idx", -1))
        window = window_lookup.get(window_idx)
        if window is None:
            continue
        pred_point_mask = np.asarray(
            ((eval_record.get("prediction", {}) or {}).get("pred_point_mask", [])) or [],
            dtype=np.int32,
        ).reshape(-1)
        if pred_point_mask.shape[0] != DEFAULT_WINDOW_POINTS:
            pred_point_mask = np.zeros((DEFAULT_WINDOW_POINTS,), dtype=np.int32)
        pred_point_mask_day[window.start_slot : window.end_slot_exclusive] = pred_point_mask
        pred_spans_day_global.extend(((eval_record.get("prediction", {}) or {}).get("anomalous_spans_global", [])) or [])

    gt_spans_day_global = extract_spans_from_point_labels(aligned_day_record.point_labels_aligned, aligned_day_record.gt_eval_mask)
    point_level_metrics_day = compute_point_level_metrics(
        pred_point_mask_day,
        aligned_day_record.point_labels_aligned,
        aligned_day_record.gt_eval_mask,
    )
    span_level_eval_day = compute_span_overlap_bundle(pred_spans_day_global, gt_spans_day_global)

    return {
        "experiment_id": experiment_id,
        "series_id": aligned_day_record.series_id,
        "date": aligned_day_record.date,
        "input_csv_path": aligned_day_record.source_csv_path,
        "local_timezone_name": DEFAULT_LOCAL_TIMEZONE_NAME,
        "sampling_interval_sec": int(aligned_day_record.sampling_interval_sec),
        "expected_day_slot_count": int(aligned_day_record.expected_day_slot_count),
        "raw_observed_point_count": int(np.sum(aligned_day_record.observed_mask)),
        "imputed_point_count": int(np.sum(aligned_day_record.imputed_mask)),
        "window_points": int(DEFAULT_WINDOW_POINTS),
        "step_points": int(DEFAULT_STEP_POINTS),
        "total_windows": int(len(windows)),
        "day_level_prediction": {
            "pred_point_mask_day": [int(x) for x in pred_point_mask_day.tolist()],
            "pred_spans_day_global": pred_spans_day_global,
        },
        "day_level_ground_truth": {
            "gt_point_label_day": _labels_with_nulls(aligned_day_record.point_labels_aligned, aligned_day_record.gt_eval_mask),
            "gt_eval_mask_day": [int(x) for x in aligned_day_record.gt_eval_mask.tolist()],
            "gt_spans_day_global": gt_spans_day_global,
        },
        "point_level_metrics_day": point_level_metrics_day,
        "span_level_eval_day": span_level_eval_day,
        "span_level_artifacts_day": {
            "pred_span_count": int(len(pred_spans_day_global)),
            "gt_span_count": int(len(gt_spans_day_global)),
            "pred_spans_day_global": pred_spans_day_global,
            "gt_spans_day_global": gt_spans_day_global,
            "match_mode": DEFAULT_SPAN_MATCH_MODE,
            "iou_thresholds": [float(x) for x in DEFAULT_SPAN_IOU_THRESHOLDS],
        },
        "runtime_totals": {
            "total_latency_ms": round(total_latency_ms, 3),
            "total_token_usage": total_token_usage,
            "runtime_error_window_count": int(runtime_error_window_count),
        },
        "paths": {
            "resume_json": str(paths["resume_json"]),
            "windows_infer_jsonl": str(paths["windows_infer_jsonl"]),
            "windows_eval_jsonl": str(paths["windows_eval_jsonl"]),
            "summary_json": str(paths["summary_json"]),
        },
    }


def _build_experiment_summary(experiment_id: str, log_root: Path, day_summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_tp = total_fp = total_fn = 0
    total_latency_ms = 0.0
    total_prompt_tokens = total_completion_tokens = total_tokens = 0
    macro_precision = macro_recall = macro_f1 = 0.0
    total_pred_span_count = 0
    total_gt_span_count = 0
    series_day_results: List[Dict[str, Any]] = []
    span_eval_records: List[Dict[str, Any]] = []

    for summary in day_summaries:
        metrics = summary.get("point_level_metrics_day", {}) or {}
        runtime_totals = summary.get("runtime_totals", {}) or {}
        token_usage = runtime_totals.get("total_token_usage", {}) or {}
        span_artifacts = summary.get("span_level_artifacts_day", {}) or {}
        span_eval_day = summary.get("span_level_eval_day", {}) or {}

        total_tp += int(metrics.get("tp", 0))
        total_fp += int(metrics.get("fp", 0))
        total_fn += int(metrics.get("fn", 0))
        total_latency_ms += float(runtime_totals.get("total_latency_ms", 0.0))
        total_prompt_tokens += int(token_usage.get("prompt_tokens", 0))
        total_completion_tokens += int(token_usage.get("completion_tokens", 0))
        total_tokens += int(token_usage.get("total_tokens", 0))
        total_pred_span_count += int(span_artifacts.get("pred_span_count", 0))
        total_gt_span_count += int(span_artifacts.get("gt_span_count", 0))
        macro_precision += float(metrics.get("precision", 0.0))
        macro_recall += float(metrics.get("recall", 0.0))
        macro_f1 += float(metrics.get("f1", 0.0))
        if span_eval_day:
            span_eval_records.append(span_eval_day)

        series_day_results.append(
            {
                "series_id": summary.get("series_id"),
                "date": summary.get("date"),
                "summary_json_path": str((summary.get("paths", {}) or {}).get("summary_json", "")),
                "point_level_metrics_day": {
                    "precision": float(metrics.get("precision", 0.0)),
                    "recall": float(metrics.get("recall", 0.0)),
                    "f1": float(metrics.get("f1", 0.0)),
                },
                "span_level_counts": {
                    "pred_span_count": int(span_artifacts.get("pred_span_count", 0)),
                    "gt_span_count": int(span_artifacts.get("gt_span_count", 0)),
                },
                "span_level_metrics_day": {
                    "overlap_any_f1": float(((span_eval_day.get("overlap_any", {}) or {}).get("f1", 0.0))),
                    "iou_at_0_3_f1": float(((span_eval_day.get("iou_at_0_3", {}) or {}).get("f1", 0.0))),
                    "iou_at_0_5_f1": float(((span_eval_day.get("iou_at_0_5", {}) or {}).get("f1", 0.0))),
                },
            }
        )

    macro_den = max(1, len(day_summaries))
    micro_metrics = _compute_precision_recall_f1(total_tp, total_fp, total_fn)
    global_span_metrics = aggregate_span_overlap_bundles(span_eval_records)

    return {
        "experiment_id": experiment_id,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "local_timezone_name": DEFAULT_LOCAL_TIMEZONE_NAME,
        "series_day_count": int(len(day_summaries)),
        "config_ref": {
            "sampling_interval_sec": int(DEFAULT_SAMPLING_INTERVAL_SEC),
            "expected_day_slot_count": int(DEFAULT_DAY_SLOT_COUNT),
            "window_points": int(DEFAULT_WINDOW_POINTS),
            "step_points": int(DEFAULT_STEP_POINTS),
            "prediction_min_span_points": int(DEFAULT_MIN_PREDICTED_SPAN_POINTS),
            "span_match_mode": DEFAULT_SPAN_MATCH_MODE,
            "span_iou_thresholds": [float(x) for x in DEFAULT_SPAN_IOU_THRESHOLDS],
        },
        "series_day_results": series_day_results,
        "global_point_level_metrics": {
            "micro_precision": micro_metrics["precision"],
            "micro_recall": micro_metrics["recall"],
            "micro_f1": micro_metrics["f1"],
            "macro_precision": round(macro_precision / macro_den, 6),
            "macro_recall": round(macro_recall / macro_den, 6),
            "macro_f1": round(macro_f1 / macro_den, 6),
        },
        "global_span_level_metrics": global_span_metrics,
        "global_span_level_artifacts": {
            "total_pred_span_count": int(total_pred_span_count),
            "total_gt_span_count": int(total_gt_span_count),
        },
        "runtime_totals": {
            "total_latency_ms": round(total_latency_ms, 3),
            "total_prompt_tokens": int(total_prompt_tokens),
            "total_completion_tokens": int(total_completion_tokens),
            "total_tokens": int(total_tokens),
        },
        "output_root": str(log_root),
    }


async def run_kpi_day_experiment(
    runner_factory: Callable[[], Any],
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    log_root: Path = DEFAULT_LOG_ROOT,
    rebuild_manifest: bool = False,
    series_id_filter: str = "",
    date_filter: str = "",
) -> Path:
    log_root.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest_payload(manifest_path, rebuild_manifest=rebuild_manifest)
    experiment_id = str(manifest.get("experiment_id", "kpi19_daylevel_v1"))
    selected_series_days = list(manifest.get("selected_series_days", []))

    if series_id_filter:
        selected_series_days = [item for item in selected_series_days if str(item.get("series_id")) == series_id_filter]
    if date_filter:
        selected_series_days = [item for item in selected_series_days if str(item.get("date")) == date_filter]
    if not selected_series_days:
        raise ValueError("No series-day items remain after applying filters.")

    runner = runner_factory()
    day_summaries: List[Dict[str, Any]] = []
    try:
        await runner.connect_mcp()
        print("Connected: LLM Agent + MCP Toolbox")
        print(f"Manifest: {manifest_path}")
        print(f"Log root: {log_root}")
        print(f"Timezone: {DEFAULT_LOCAL_TIMEZONE_NAME}")
        print(f"Series-day count: {len(selected_series_days)}")

        for item in selected_series_days:
            series_id = str(item["series_id"])
            date = str(item["date"])
            input_csv_path = str(item["input_csv_path"])
            csv_path = Path(input_csv_path)
            paths = _build_day_output_paths(log_root, series_id, date)

            raw_day_record = read_kpi_day_csv(csv_path)
            aligned_day_record = align_kpi_day_record(
                raw_day_record,
                sampling_interval_sec=int(manifest.get("sampling_interval_sec", DEFAULT_SAMPLING_INTERVAL_SEC)),
                day_slot_count=int(manifest.get("expected_day_slot_count", DEFAULT_DAY_SLOT_COUNT)),
            )
            windows = list(
                iter_aligned_day_windows(
                    aligned_day_record,
                    window_points=int(manifest.get("window_points", DEFAULT_WINDOW_POINTS)),
                    step_points=int(manifest.get("step_points", DEFAULT_STEP_POINTS)),
                )
            )

            infer_by_idx = {
                int(record.get("window_idx", -1)): record
                for record in _load_jsonl_records(paths["windows_infer_jsonl"])
                if isinstance(record, dict) and "window_idx" in record
            }
            eval_by_idx = {
                int(record.get("window_idx", -1)): record
                for record in _load_jsonl_records(paths["windows_eval_jsonl"])
                if isinstance(record, dict) and "window_idx" in record
            }

            for window in windows:
                if window.window_idx in infer_by_idx and window.window_idx not in eval_by_idx:
                    eval_record = _build_window_eval_record(experiment_id, window, infer_by_idx[window.window_idx])
                    _append_jsonl_record(paths["windows_eval_jsonl"], eval_record)
                    eval_by_idx[window.window_idx] = eval_record

            _safe_write_json(
                paths["resume_json"],
                _build_resume_payload(
                    experiment_id,
                    series_id,
                    date,
                    input_csv_path,
                    len(windows),
                    len(eval_by_idx),
                    max(eval_by_idx.keys()) if eval_by_idx else None,
                    paths,
                    int(np.sum(aligned_day_record.observed_mask)),
                    int(aligned_day_record.expected_day_slot_count),
                    "running",
                ),
            )

            for window in windows:
                if window.window_idx in eval_by_idx:
                    continue

                try:
                    result = await runner.run_sequential_state_machine(
                        window.values_raw.reshape(-1, 1),
                        [int(x) for x in window.timestamps_ms.tolist()],
                        {
                            "window_points": DEFAULT_WINDOW_POINTS,
                            "step_points": DEFAULT_STEP_POINTS,
                            "max_turns": 6,
                            "target_machine": series_id,
                            "target_dim": 0,
                            "target_dim_display": "value",
                            "target_series_id": series_id,
                            "target_date": date,
                            "source_csv_path": input_csv_path,
                            "window_idx_offset": window.window_idx,
                            "window_start_slot": window.start_slot,
                            "window_end_slot_exclusive": window.end_slot_exclusive,
                            "observed_mask": [int(x) for x in window.observed_mask.tolist()],
                            "imputed_mask": [int(x) for x in window.imputed_mask.tolist()],
                        },
                    )
                except Exception as exc:
                    result = _build_runtime_error_result(window.window_idx, str(exc))

                cycle = _extract_single_cycle(result, window.window_idx)
                infer_record = _build_window_infer_record(experiment_id, window, cycle)
                _append_jsonl_record(paths["windows_infer_jsonl"], infer_record)
                infer_by_idx[window.window_idx] = infer_record

                eval_record = _build_window_eval_record(experiment_id, window, infer_record)
                _append_jsonl_record(paths["windows_eval_jsonl"], eval_record)
                eval_by_idx[window.window_idx] = eval_record

                _safe_write_json(
                    paths["resume_json"],
                    _build_resume_payload(
                        experiment_id,
                        series_id,
                        date,
                        input_csv_path,
                        len(windows),
                        len(eval_by_idx),
                        window.window_idx,
                        paths,
                        int(np.sum(aligned_day_record.observed_mask)),
                        int(aligned_day_record.expected_day_slot_count),
                        "running",
                    ),
                )

                pred_spans = ((infer_record.get("llm_prediction", {}) or {}).get("anomalous_spans_filtered_ge5", [])) or []
                gt_spans = ((eval_record.get("ground_truth", {}) or {}).get("gt_spans_local", [])) or []
                print(
                    f"{series_id}/{date} | window={window.window_idx + 1}/{len(windows)} | "
                    f"observed={int(np.sum(window.observed_mask))}/{DEFAULT_WINDOW_POINTS} | "
                    f"pred_spans={pred_spans} | gt_spans={gt_spans}"
                )

            infer_records = [infer_by_idx[idx] for idx in sorted(infer_by_idx)]
            eval_records = [eval_by_idx[idx] for idx in sorted(eval_by_idx)]
            day_summary = _build_day_summary(experiment_id, aligned_day_record, windows, infer_records, eval_records, paths)
            _safe_write_json(paths["summary_json"], day_summary)
            _safe_write_json(
                paths["resume_json"],
                _build_resume_payload(
                    experiment_id,
                    series_id,
                    date,
                    input_csv_path,
                    len(windows),
                    len(eval_records),
                    (len(windows) - 1) if windows else None,
                    paths,
                    int(np.sum(aligned_day_record.observed_mask)),
                    int(aligned_day_record.expected_day_slot_count),
                    "completed",
                ),
            )
            day_summaries.append(day_summary)
            print(
                f"Completed {series_id}/{date} | day_f1={day_summary['point_level_metrics_day']['f1']} | "
                f"pred_span_count={day_summary['span_level_artifacts_day']['pred_span_count']} | "
                f"gt_span_count={day_summary['span_level_artifacts_day']['gt_span_count']}"
            )

        experiment_summary = _build_experiment_summary(experiment_id, log_root, day_summaries)
        experiment_summary_path = log_root / "experiment_summary.json"
        _safe_write_json(experiment_summary_path, experiment_summary)
        print(f"Experiment summary saved to: {experiment_summary_path}")
        return experiment_summary_path
    finally:
        await runner.close()
