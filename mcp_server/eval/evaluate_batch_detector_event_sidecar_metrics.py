from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from mcp_server.eval import (
    LEFT_EVAL_METRIC_NAME,
    LEFT_EVAL_MODE,
    PRIMARY_EVAL_METRIC_NAME,
    PRIMARY_EVAL_MODE,
    PRIMARY_TOLERANCE_POINTS,
    apply_observed_run_rule,
    compute_metrics,
    compute_primary_eval_bundles,
    new_confusion_summary,
    spans_to_binary,
)
from mcp_server.eval.evaluate_batch_point_tolerant_metrics import (
    ALLOWED_EXCLUDED_STATUSES,
    _accumulate_point_confusion,
    _assert_run_valid_for_formal_eval,
    _coerce_binary_window_vector,
    _coerce_strict_int,
    _load_run_payloads,
    _run_label,
    _sorted_windows_with_contiguous_indices,
)
from mcp_server.tool_semantics import PRIMARY_ROUTING_DETECTORS


SIDECAR_NAME = "raw_detector_events_no_second_judgment"
WINDOW_GT_MIN_CONTIGUOUS_POINTS = 3


def _event_span_to_closed(
    event: Dict[str, Any],
    *,
    run_payload: Dict[str, Any],
    window_idx: int,
    tool_name: str,
    event_idx: int,
    window_points: int,
) -> List[int] | None:
    span = event.get("span")
    if isinstance(span, dict):
        raw_start = span.get("start")
        raw_end = span.get("end")
    elif isinstance(span, (list, tuple)) and len(span) == 2:
        raw_start = span[0]
        raw_end = span[1]
    else:
        raise ValueError(
            f"{_run_label(run_payload)} window {window_idx}: {tool_name} event {event_idx} "
            "is missing a valid span"
        )

    field_prefix = f"window {window_idx} {tool_name} events[{event_idx}].span"
    start = _coerce_strict_int(
        raw_start,
        run_payload=run_payload,
        field_name=f"{field_prefix}.start",
        minimum=0,
    )
    end = _coerce_strict_int(
        raw_end,
        run_payload=run_payload,
        field_name=f"{field_prefix}.end",
        minimum=0,
    )
    if end <= start or start >= int(window_points):
        return None
    return [start, min(end - 1, int(window_points) - 1)]


def _extract_detector_event_spans_by_tool(
    window: Dict[str, Any],
    *,
    run_payload: Dict[str, Any],
    window_idx: int,
    window_points: int,
) -> Tuple[Dict[str, List[List[int]]], Dict[str, int], Dict[str, int]]:
    trace = window.get("agent_trace_log")
    if trace is None:
        trace = []
    if not isinstance(trace, list):
        raise ValueError(f"{_run_label(run_payload)} window {window_idx}: agent_trace_log must be a list")

    spans_by_tool: Dict[str, List[List[int]]] = {tool_name: [] for tool_name in PRIMARY_ROUTING_DETECTORS}
    call_counts: Dict[str, int] = {tool_name: 0 for tool_name in PRIMARY_ROUTING_DETECTORS}
    event_counts: Dict[str, int] = {tool_name: 0 for tool_name in PRIMARY_ROUTING_DETECTORS}

    for trace_idx, item in enumerate(trace):
        if not isinstance(item, dict):
            raise ValueError(f"{_run_label(run_payload)} window {window_idx}: trace entry {trace_idx} is not an object")
        if item.get("stage") != "agent_call":
            continue
        tool_name = str(item.get("tool_name") or "")
        if tool_name not in spans_by_tool:
            continue

        call_counts[tool_name] += 1
        tool_result = item.get("tool_result")
        if not isinstance(tool_result, dict):
            continue
        if "events" not in tool_result:
            raise ValueError(
                f"{_run_label(run_payload)} window {window_idx}: {tool_name} tool_result is missing events"
            )
        raw_events = tool_result.get("events")
        if not isinstance(raw_events, list):
            raise ValueError(
                f"{_run_label(run_payload)} window {window_idx}: {tool_name} tool_result.events must be a list"
            )

        event_counts[tool_name] += int(len(raw_events))
        for event_idx, event in enumerate(raw_events):
            if not isinstance(event, dict):
                raise ValueError(
                    f"{_run_label(run_payload)} window {window_idx}: {tool_name} event {event_idx} is not an object"
                )
            closed_span = _event_span_to_closed(
                event,
                run_payload=run_payload,
                window_idx=window_idx,
                tool_name=tool_name,
                event_idx=event_idx,
                window_points=window_points,
            )
            if closed_span is not None:
                spans_by_tool[tool_name].append(closed_span)

    return spans_by_tool, call_counts, event_counts


def _prediction_from_spans(
    spans: List[List[int]],
    *,
    window_points: int,
    observed_mask: np.ndarray,
) -> np.ndarray:
    pred_dense = spans_to_binary(spans, int(window_points))
    return apply_observed_run_rule(
        pred_dense,
        np.asarray(observed_mask, dtype=np.int32),
        min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS,
    )


def _concat_day_sidecar_arrays(
    run_payload: Dict[str, Any],
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Dict[str, np.ndarray],
    Dict[str, int],
    Dict[str, int],
    Dict[str, int],
    List[Dict[str, Any]],
]:
    window_points = _coerce_strict_int(
        run_payload.get("window_points"),
        run_payload=run_payload,
        field_name="window_points",
        minimum=1,
    )
    indexed_windows = _sorted_windows_with_contiguous_indices(run_payload)

    gt_parts: List[np.ndarray] = []
    union_pred_parts: List[np.ndarray] = []
    mask_parts: List[np.ndarray] = []
    detector_pred_parts: Dict[str, List[np.ndarray]] = {tool_name: [] for tool_name in PRIMARY_ROUTING_DETECTORS}
    status_counts: Dict[str, int] = {}
    detector_call_counts: Dict[str, int] = {tool_name: 0 for tool_name in PRIMARY_ROUTING_DETECTORS}
    detector_event_counts: Dict[str, int] = {tool_name: 0 for tool_name in PRIMARY_ROUTING_DETECTORS}
    sidecar_windows: List[Dict[str, Any]] = []

    for window_idx, window in indexed_windows:
        eval_status = str(window.get("eval_status", "")).strip()
        if not eval_status:
            raise ValueError(f"{_run_label(run_payload)} window {window_idx}: missing eval_status")
        status_counts[eval_status] = int(status_counts.get(eval_status, 0)) + 1

        if eval_status == "evaluated":
            ground_truth = window.get("ground_truth")
            if not isinstance(ground_truth, dict):
                raise ValueError(f"{_run_label(run_payload)} window {window_idx}: missing ground_truth object")

            gt = _coerce_binary_window_vector(
                ground_truth.get("gt_label_1d"),
                run_payload=run_payload,
                window_idx=window_idx,
                field_name="ground_truth.gt_label_1d",
                window_points=window_points,
            )
            mask = _coerce_binary_window_vector(
                ground_truth.get("eval_mask_1d"),
                run_payload=run_payload,
                window_idx=window_idx,
                field_name="ground_truth.eval_mask_1d",
                window_points=window_points,
            )

            spans_by_tool, call_counts, event_counts = _extract_detector_event_spans_by_tool(
                window,
                run_payload=run_payload,
                window_idx=window_idx,
                window_points=window_points,
            )
            union_spans: List[List[int]] = []
            for tool_name in PRIMARY_ROUTING_DETECTORS:
                detector_call_counts[tool_name] += int(call_counts.get(tool_name, 0))
                detector_event_counts[tool_name] += int(event_counts.get(tool_name, 0))
                tool_spans = list(spans_by_tool.get(tool_name, []))
                union_spans.extend(tool_spans)
                detector_pred_parts[tool_name].append(
                    _prediction_from_spans(tool_spans, window_points=window_points, observed_mask=mask)
                )
            union_pred = _prediction_from_spans(union_spans, window_points=window_points, observed_mask=mask)

            sidecar_windows.append(
                {
                    "target_window_idx": int(window_idx),
                    "eval_status": eval_status,
                    "detector_call_counts": {
                        tool_name: int(call_counts.get(tool_name, 0)) for tool_name in PRIMARY_ROUTING_DETECTORS
                    },
                    "detector_event_counts": {
                        tool_name: int(event_counts.get(tool_name, 0)) for tool_name in PRIMARY_ROUTING_DETECTORS
                    },
                    "raw_event_spans_by_detector": {
                        tool_name: list(spans)
                        for tool_name, spans in spans_by_tool.items()
                        if spans
                    },
                    "union_event_spans": union_spans,
                    "union_predicted_positive_indices": np.where(union_pred == 1)[0].astype(int).tolist(),
                }
            )
        elif eval_status in ALLOWED_EXCLUDED_STATUSES:
            gt = np.zeros((window_points,), dtype=np.int32)
            mask = np.zeros((window_points,), dtype=np.int32)
            union_pred = np.zeros((window_points,), dtype=np.int32)
            for tool_name in PRIMARY_ROUTING_DETECTORS:
                detector_pred_parts[tool_name].append(np.zeros((window_points,), dtype=np.int32))
            sidecar_windows.append(
                {
                    "target_window_idx": int(window_idx),
                    "eval_status": eval_status,
                    "detector_call_counts": {tool_name: 0 for tool_name in PRIMARY_ROUTING_DETECTORS},
                    "detector_event_counts": {tool_name: 0 for tool_name in PRIMARY_ROUTING_DETECTORS},
                    "raw_event_spans_by_detector": {},
                    "union_event_spans": [],
                    "union_predicted_positive_indices": [],
                }
            )
        else:
            raise ValueError(f"{_run_label(run_payload)} window {window_idx}: unsupported eval_status={eval_status!r}")

        gt_parts.append(np.asarray(gt, dtype=np.int32))
        union_pred_parts.append(np.asarray(union_pred, dtype=np.int32))
        mask_parts.append(np.asarray(mask, dtype=np.int32))

    detector_preds = {
        tool_name: np.concatenate(parts, axis=0)
        for tool_name, parts in detector_pred_parts.items()
    }
    return (
        np.concatenate(gt_parts, axis=0),
        np.concatenate(union_pred_parts, axis=0),
        np.concatenate(mask_parts, axis=0),
        detector_preds,
        status_counts,
        detector_call_counts,
        detector_event_counts,
        sidecar_windows,
    )


def _metric_summary_from_confusion(
    *,
    name: str,
    display_name: str | None,
    confusion: Dict[str, int],
    tolerance_key: str | None = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "name": name,
        "overall_confusion": confusion,
        "overall_metrics": compute_metrics(confusion),
    }
    if display_name is not None:
        out["display_name"] = display_name
    if tolerance_key is not None:
        out[tolerance_key] = int(PRIMARY_TOLERANCE_POINTS)
    return out


def _build_report(output: Dict[str, Any]) -> str:
    primary = output["primary_metric"]
    left = output["left_tolerance_metric"]
    point = output["point_metric"]

    lines: List[str] = []
    lines.append("# Raw Detector Event Sidecar Evaluation")
    lines.append("")
    lines.append("This report is sidecar-only: it reads detector `events` from existing logs and does not alter main-run logs,")
    lines.append("final LLM predictions, review decisions, or the formal batch primary metric.")
    lines.append("")
    lines.append(f"- Log dir: `{output['log_dir']}`")
    lines.append(f"- Sidecar: `{output['sidecar_name']}`")
    lines.append(f"- Evaluated runs: `{output['num_runs']}`")
    lines.append(f"- Source: `{output['source_prediction_field']}`")
    lines.append(f"- Window status counts: `{output['window_status_counts']}`")
    lines.append("")
    lines.append(f"## Detector Event Union: {PRIMARY_EVAL_METRIC_NAME}")
    lines.append("")
    lines.append(
        f"- Precision / Recall / F1: `{primary['overall_metrics']['precision']}` / "
        f"`{primary['overall_metrics']['recall']}` / `{primary['overall_metrics']['f1']}`"
    )
    lines.append(
        f"- Early-only {LEFT_EVAL_METRIC_NAME} F1: `{left['overall_metrics']['f1']}`"
    )
    lines.append(f"- Raw point F1: `{point['overall_metrics']['f1']}`")
    lines.append("")
    lines.append("## By Logged Detector")
    lines.append("")
    lines.append("| Detector | Calls | Events | Primary F1 | Early-only F1 | Point F1 |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for tool_name, item in output["by_detector"].items():
        lines.append(
            f"| {tool_name} | {item['call_count']} | {item['event_count']} | "
            f"{item['primary_metric']['overall_metrics']['f1']:.6f} | "
            f"{item['left_tolerance_metric']['overall_metrics']['f1']:.6f} | "
            f"{item['point_metric']['overall_metrics']['f1']:.6f} |"
        )
    lines.append("")
    lines.append("## Per-KPI Detector Event Union")
    lines.append("")
    lines.append(f"| KPI | Date | {PRIMARY_EVAL_METRIC_NAME} | {LEFT_EVAL_METRIC_NAME} | point |")
    lines.append("|---|---:|---:|---:|---:|")
    for item in output["per_run"]:
        lines.append(
            f"| {item['kpi_id']} | {item['date']} | "
            f"{item['primary_metric']['point_metrics']['f1']:.6f} | "
            f"{item['left_tolerance_metric']['point_metrics']['f1']:.6f} | "
            f"{item['point_metric']['point_metrics']['f1']:.6f} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sidecar evaluation from raw logged detector events before LLM final/review judgment."
    )
    parser.add_argument("--log-dir", required=True, help="Directory containing run_kpi_*.json logs.")
    parser.add_argument("--output-json", required=True, help="Path to write the sidecar JSON summary.")
    parser.add_argument("--output-md", required=True, help="Path to write the sidecar Markdown report.")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    payloads = _load_run_payloads(log_dir)

    overall_primary = new_confusion_summary()
    overall_left = new_confusion_summary()
    overall_point = new_confusion_summary()
    detector_confusions = {
        tool_name: {
            PRIMARY_EVAL_MODE: new_confusion_summary(),
            LEFT_EVAL_MODE: new_confusion_summary(),
            "point": new_confusion_summary(),
        }
        for tool_name in PRIMARY_ROUTING_DETECTORS
    }
    detector_call_counts = {tool_name: 0 for tool_name in PRIMARY_ROUTING_DETECTORS}
    detector_event_counts = {tool_name: 0 for tool_name in PRIMARY_ROUTING_DETECTORS}
    overall_window_status_counts: Dict[str, int] = {}
    per_run: List[Dict[str, Any]] = []

    for payload in payloads:
        _assert_run_valid_for_formal_eval(payload)
        (
            gt,
            union_pred,
            mask,
            detector_preds,
            status_counts,
            run_detector_call_counts,
            run_detector_event_counts,
            sidecar_windows,
        ) = _concat_day_sidecar_arrays(payload)

        for status, count in status_counts.items():
            overall_window_status_counts[status] = int(overall_window_status_counts.get(status, 0)) + int(count)
        for tool_name in PRIMARY_ROUTING_DETECTORS:
            detector_call_counts[tool_name] += int(run_detector_call_counts.get(tool_name, 0))
            detector_event_counts[tool_name] += int(run_detector_event_counts.get(tool_name, 0))

        eval_bundles = compute_primary_eval_bundles(
            pred_labels_dense=union_pred,
            gt_labels_dense=gt,
            eval_mask_dense=mask,
        )
        primary_bundle = eval_bundles["bundles"][PRIMARY_EVAL_MODE]
        left_bundle = eval_bundles["bundles"][LEFT_EVAL_MODE]
        point_bundle = eval_bundles["bundles"]["point"]
        _accumulate_point_confusion(overall_primary, primary_bundle["point_confusion_summary"])
        _accumulate_point_confusion(overall_left, left_bundle["point_confusion_summary"])
        _accumulate_point_confusion(overall_point, point_bundle["point_confusion_summary"])

        per_run_detector_metrics: Dict[str, Any] = {}
        for tool_name, detector_pred in detector_preds.items():
            detector_bundles = compute_primary_eval_bundles(
                pred_labels_dense=detector_pred,
                gt_labels_dense=gt,
                eval_mask_dense=mask,
            )
            detector_primary = detector_bundles["bundles"][PRIMARY_EVAL_MODE]
            detector_left = detector_bundles["bundles"][LEFT_EVAL_MODE]
            detector_point = detector_bundles["bundles"]["point"]
            _accumulate_point_confusion(
                detector_confusions[tool_name][PRIMARY_EVAL_MODE],
                detector_primary["point_confusion_summary"],
            )
            _accumulate_point_confusion(
                detector_confusions[tool_name][LEFT_EVAL_MODE],
                detector_left["point_confusion_summary"],
            )
            _accumulate_point_confusion(
                detector_confusions[tool_name]["point"],
                detector_point["point_confusion_summary"],
            )
            per_run_detector_metrics[tool_name] = {
                "call_count": int(run_detector_call_counts.get(tool_name, 0)),
                "event_count": int(run_detector_event_counts.get(tool_name, 0)),
                "primary_metric": detector_primary,
                "left_tolerance_metric": detector_left,
                "point_metric": detector_point,
            }

        per_run.append(
            {
                "kpi_id": str(payload.get("kpi_id")),
                "date": str(payload.get("date")),
                "window_status_counts": dict(status_counts),
                "detector_event_union_windows": sidecar_windows,
                "primary_metric": primary_bundle,
                "left_tolerance_metric": left_bundle,
                "point_metric": point_bundle,
                "by_detector": per_run_detector_metrics,
            }
        )

    by_detector: Dict[str, Any] = {}
    for tool_name in PRIMARY_ROUTING_DETECTORS:
        by_detector[tool_name] = {
            "call_count": int(detector_call_counts.get(tool_name, 0)),
            "event_count": int(detector_event_counts.get(tool_name, 0)),
            "primary_metric": _metric_summary_from_confusion(
                name=PRIMARY_EVAL_MODE,
                display_name=PRIMARY_EVAL_METRIC_NAME,
                confusion=detector_confusions[tool_name][PRIMARY_EVAL_MODE],
                tolerance_key="tolerance_points",
            ),
            "left_tolerance_metric": _metric_summary_from_confusion(
                name=LEFT_EVAL_MODE,
                display_name=LEFT_EVAL_METRIC_NAME,
                confusion=detector_confusions[tool_name][LEFT_EVAL_MODE],
                tolerance_key="left_tolerance_points",
            ),
            "point_metric": _metric_summary_from_confusion(
                name="point",
                display_name=None,
                confusion=detector_confusions[tool_name]["point"],
            ),
        }

    output = {
        "sidecar_name": SIDECAR_NAME,
        "sidecar_only": True,
        "main_branch_impact": "none; read-only evaluation from existing logs",
        "source_prediction_field": "windows_results[].agent_trace_log[].tool_result.events",
        "log_dir": str(log_dir),
        "num_runs": int(len(payloads)),
        "window_status_counts": overall_window_status_counts,
        "primary_eval_mode": PRIMARY_EVAL_MODE,
        "primary_metric_name": PRIMARY_EVAL_METRIC_NAME,
        "primary_metric": _metric_summary_from_confusion(
            name=PRIMARY_EVAL_MODE,
            display_name=PRIMARY_EVAL_METRIC_NAME,
            confusion=overall_primary,
            tolerance_key="tolerance_points",
        ),
        "left_tolerance_metric": _metric_summary_from_confusion(
            name=LEFT_EVAL_MODE,
            display_name=LEFT_EVAL_METRIC_NAME,
            confusion=overall_left,
            tolerance_key="left_tolerance_points",
        ),
        "point_metric": _metric_summary_from_confusion(
            name="point",
            display_name=None,
            confusion=overall_point,
        ),
        "by_detector": by_detector,
        "per_run": per_run,
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(_build_report(output), encoding="utf-8")

    print(f"Saved sidecar JSON summary to: {output_json}")
    print(f"Saved sidecar Markdown report to: {output_md}")
    print(f"Sidecar primary ({PRIMARY_EVAL_METRIC_NAME}) overall:", output["primary_metric"]["overall_metrics"])
    print(f"Sidecar early-only ({LEFT_EVAL_METRIC_NAME}) overall:", output["left_tolerance_metric"]["overall_metrics"])
    print("Sidecar point overall:", output["point_metric"]["overall_metrics"])


if __name__ == "__main__":
    main()
