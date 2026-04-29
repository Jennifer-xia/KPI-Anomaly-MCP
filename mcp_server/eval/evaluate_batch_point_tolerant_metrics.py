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
    compute_metrics,
    compute_primary_eval_bundles,
    new_confusion_summary,
)


BLOCKING_EXCLUDED_STATUSES = {
    "runtime_error_excluded",
    "tool_failure_excluded",
    "preprocess_unresolved_missing_excluded",
    "incomplete_verdict_excluded",
    "protocol_violation_excluded",
    "alignment_invalid_excluded",
}
ALLOWED_EXCLUDED_STATUSES = {"severe_gap_excluded"}


def _load_run_payloads(log_dir: Path) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    for path in sorted(log_dir.glob("run_kpi_*.json")):
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
    if not payloads:
        raise FileNotFoundError(f"No run_kpi_*.json files found under {log_dir}")
    return payloads


def _run_label(run_payload: Dict[str, Any]) -> str:
    return f"{run_payload.get('kpi_id', '<unknown_kpi>')} {run_payload.get('date', '<unknown_date>')}"


def _coerce_strict_int(
    value: Any,
    *,
    run_payload: Dict[str, Any],
    field_name: str,
    minimum: int | None = None,
) -> int:
    if value is None:
        raise ValueError(f"{_run_label(run_payload)} is missing required scalar field {field_name}")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"{_run_label(run_payload)} has invalid {field_name}: expected integer, got {value!r}"
        )
    out = int(value)
    if minimum is not None and out < int(minimum):
        raise ValueError(
            f"{_run_label(run_payload)} has invalid {field_name}: expected >= {minimum}, got {out}"
        )
    return out


def _coerce_strict_bool(value: Any, *, run_payload: Dict[str, Any], field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(
            f"{_run_label(run_payload)} has invalid {field_name}: expected boolean, got {value!r}"
        )
    return bool(value)


def _coerce_binary_window_vector(
    value: Any,
    *,
    run_payload: Dict[str, Any],
    window_idx: int,
    field_name: str,
    window_points: int,
) -> np.ndarray:
    if value is None:
        raise ValueError(f"{_run_label(run_payload)} window {window_idx}: missing required field {field_name}")
    try:
        raw_arr = np.asarray(value, dtype=object).reshape(-1)
    except Exception as exc:
        raise ValueError(
            f"{_run_label(run_payload)} window {window_idx}: field {field_name} is not a valid vector: {exc}"
        ) from exc
    if int(raw_arr.shape[0]) != int(window_points):
        raise ValueError(
            f"{_run_label(run_payload)} window {window_idx}: field {field_name} length {raw_arr.shape[0]} "
            f"does not match window_points={window_points}"
        )

    out = np.zeros((int(window_points),), dtype=np.int32)
    for idx, raw_value in enumerate(raw_arr.tolist()):
        if isinstance(raw_value, bool):
            out[idx] = int(raw_value)
            continue
        if isinstance(raw_value, (int, np.integer)) and int(raw_value) in (0, 1):
            out[idx] = int(raw_value)
            continue
        if isinstance(raw_value, (float, np.floating)) and np.isfinite(float(raw_value)) and float(raw_value) in (0.0, 1.0):
            out[idx] = int(raw_value)
            continue
        raise ValueError(
            f"{_run_label(run_payload)} window {window_idx}: field {field_name} must be binary 0/1 before casting; "
            f"got {raw_value!r} at position {idx}"
        )
    return out


def _expected_window_count(run_payload: Dict[str, Any]) -> int:
    missing_fields = [
        field_name
        for field_name in ["num_complete_windows", "total_windows_processed"]
        if field_name not in run_payload
    ]
    if missing_fields:
        raise ValueError(
            f"{_run_label(run_payload)} is missing required expected window count field(s): {missing_fields}"
        )

    expected_values: Dict[str, int] = {}
    for field_name in ["num_complete_windows", "total_windows_processed"]:
        expected = _coerce_strict_int(
            run_payload.get(field_name),
            run_payload=run_payload,
            field_name=field_name,
            minimum=1,
        )
        expected_values[field_name] = expected

    distinct_counts = set(expected_values.values())
    if len(distinct_counts) != 1:
        raise ValueError(f"{_run_label(run_payload)} has inconsistent expected window counts: {expected_values}")
    return next(iter(distinct_counts))


def _sorted_windows_with_contiguous_indices(run_payload: Dict[str, Any]) -> List[Tuple[int, Dict[str, Any]]]:
    raw_windows = list(run_payload.get("windows_results") or [])
    if not raw_windows:
        raise ValueError("run payload does not contain windows_results")

    indexed_windows: List[Tuple[int, Dict[str, Any]]] = []
    for position, window in enumerate(raw_windows):
        if not isinstance(window, dict):
            raise ValueError(f"{_run_label(run_payload)} window entry {position} is not an object")
        if "target_window_idx" not in window:
            raise ValueError(f"{_run_label(run_payload)} window entry {position} is missing target_window_idx")
        window_idx = _coerce_strict_int(
            window.get("target_window_idx"),
            run_payload=run_payload,
            field_name=f"windows_results[{position}].target_window_idx",
            minimum=0,
        )
        indexed_windows.append((window_idx, window))

    indexed_windows.sort(key=lambda item: item[0])
    expected_count = _expected_window_count(run_payload)
    if len(indexed_windows) != expected_count:
        raise ValueError(
            f"{_run_label(run_payload)} expected {expected_count} windows but found {len(indexed_windows)} windows_results"
        )

    expected_indices = list(range(expected_count))
    actual_indices = [idx for idx, _ in indexed_windows]
    if actual_indices != expected_indices:
        raise ValueError(
            f"{_run_label(run_payload)} target_window_idx sequence must be contiguous {expected_indices}; "
            f"got {actual_indices}"
        )
    return indexed_windows


def _assert_run_valid_for_formal_eval(run_payload: Dict[str, Any]) -> None:
    if "run_valid_for_formal_eval" not in run_payload:
        raise ValueError(f"{_run_label(run_payload)} is missing required scalar field run_valid_for_formal_eval")
    if not _coerce_strict_bool(
        run_payload.get("run_valid_for_formal_eval"),
        run_payload=run_payload,
        field_name="run_valid_for_formal_eval",
    ):
        raise ValueError(
            f"{_run_label(run_payload)} is marked run_valid_for_formal_eval=false; "
            "refusing to aggregate it into the formal primary metric."
        )

    status_counts = dict(run_payload.get("window_status_counts") or {})
    normalized_status_counts = {
        str(status): _coerce_strict_int(
            raw_count,
            run_payload=run_payload,
            field_name=f"window_status_counts.{status}",
            minimum=0,
        )
        for status, raw_count in status_counts.items()
    }
    blocking_counts = {
        status: int(normalized_status_counts.get(status, 0))
        for status in sorted(BLOCKING_EXCLUDED_STATUSES)
        if int(normalized_status_counts.get(status, 0)) > 0
    }
    if blocking_counts:
        raise ValueError(
            f"{_run_label(run_payload)} contains blocking excluded windows {blocking_counts}; "
            "refusing to aggregate it into the formal primary metric."
        )


def _concat_day_arrays(run_payload: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    window_points = _coerce_strict_int(
        run_payload.get("window_points"),
        run_payload=run_payload,
        field_name="window_points",
        minimum=1,
    )
    indexed_windows = _sorted_windows_with_contiguous_indices(run_payload)

    gt_parts: List[np.ndarray] = []
    pred_parts: List[np.ndarray] = []
    mask_parts: List[np.ndarray] = []
    status_counts: Dict[str, int] = {}

    for window_idx, window in indexed_windows:
        eval_status = str(window.get("eval_status", "")).strip()
        if not eval_status:
            raise ValueError(f"{_run_label(run_payload)} window {window_idx}: missing eval_status")
        status_counts[eval_status] = int(status_counts.get(eval_status, 0)) + 1
        if eval_status == "evaluated":
            ground_truth = window.get("ground_truth")
            prediction = window.get("llm_prediction")
            if not isinstance(ground_truth, dict):
                raise ValueError(f"{_run_label(run_payload)} window {window_idx}: missing ground_truth object")
            if not isinstance(prediction, dict):
                raise ValueError(f"{_run_label(run_payload)} window {window_idx}: missing llm_prediction object")
            gt = np.asarray(
                _coerce_binary_window_vector(
                    ground_truth.get("gt_label_1d"),
                    run_payload=run_payload,
                    window_idx=window_idx,
                    field_name="ground_truth.gt_label_1d",
                    window_points=window_points,
                ),
                dtype=np.int32,
            )
            pred = np.asarray(
                _coerce_binary_window_vector(
                    prediction.get("pred_label_1d_final"),
                    run_payload=run_payload,
                    window_idx=window_idx,
                    field_name="llm_prediction.pred_label_1d_final",
                    window_points=window_points,
                ),
                dtype=np.int32,
            )
            mask = np.asarray(
                _coerce_binary_window_vector(
                    ground_truth.get("eval_mask_1d"),
                    run_payload=run_payload,
                    window_idx=window_idx,
                    field_name="ground_truth.eval_mask_1d",
                    window_points=window_points,
                ),
                dtype=np.int32,
            )
        elif eval_status in ALLOWED_EXCLUDED_STATUSES:
            gt = np.zeros((window_points,), dtype=np.int32)
            pred = np.zeros((window_points,), dtype=np.int32)
            mask = np.zeros((window_points,), dtype=np.int32)
        else:
            raise ValueError(f"{_run_label(run_payload)} window {window_idx}: unsupported eval_status={eval_status!r}")

        gt_parts.append(gt)
        pred_parts.append(pred)
        mask_parts.append(mask)

    return (
        np.concatenate(gt_parts, axis=0),
        np.concatenate(pred_parts, axis=0),
        np.concatenate(mask_parts, axis=0),
        status_counts,
    )


def _accumulate_point_confusion(dst: Dict[str, int], src: Dict[str, int]) -> None:
    for key in ["tp", "fp", "fn", "tn", "ignored_unknown"]:
        dst[key] = int(dst.get(key, 0)) + int(src.get(key, 0))


def _build_report(output: Dict[str, Any]) -> str:
    primary = output["primary_metric"]
    left = output["left_tolerance_metric"]
    point = output["point_metric"]

    lines: List[str] = []
    lines.append("# Batch Point-Tolerant Evaluation")
    lines.append("")
    lines.append(f"- Log dir: `{output['log_dir']}`")
    lines.append(f"- Evaluated runs: `{output['num_runs']}`")
    lines.append(f"- Aggregation: `sum confusion over {output['num_runs']} daily run(s); no macro averaging`")
    lines.append(f"- Window status counts: `{output['window_status_counts']}`")
    lines.append("")
    lines.append(f"## Primary Metric: {PRIMARY_EVAL_METRIC_NAME}")
    lines.append("")
    lines.append(
        "A GT anomaly interval is credited if the binary prediction hits anywhere from 5 points before the interval "
        "to 5 points after the interval; once credited, the full GT interval is point-adjusted to positive."
    )
    lines.append("")
    lines.append(
        f"- Precision / Recall / F1: `{primary['overall_metrics']['precision']}` / "
        f"`{primary['overall_metrics']['recall']}` / `{primary['overall_metrics']['f1']}`"
    )
    lines.append("")
    lines.append(f"## Early-Only Metric: {LEFT_EVAL_METRIC_NAME}")
    lines.append("")
    lines.append(
        "A GT anomaly interval is credited if the binary prediction hits from 5 points before the interval "
        "through the interval end. Hits only after the interval end are not credited."
    )
    lines.append("")
    lines.append(
        f"- Precision / Recall / F1: `{left['overall_metrics']['precision']}` / "
        f"`{left['overall_metrics']['recall']}` / `{left['overall_metrics']['f1']}`"
    )
    lines.append("")
    lines.append("## Diagnostic Point Metric")
    lines.append("")
    lines.append(
        f"- Precision / Recall / F1: `{point['overall_metrics']['precision']}` / "
        f"`{point['overall_metrics']['recall']}` / `{point['overall_metrics']['f1']}`"
    )
    lines.append("")
    lines.append("## Per-KPI")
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
    parser = argparse.ArgumentParser(description="Evaluate batch run logs with point-tolerant F1 metrics.")
    parser.add_argument("--log-dir", required=True, help="Directory containing run_kpi_*.json logs.")
    parser.add_argument("--output-json", required=True, help="Path to write the aggregated JSON summary.")
    parser.add_argument("--output-md", required=True, help="Path to write the Markdown report.")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    payloads = _load_run_payloads(log_dir)

    overall_primary = new_confusion_summary()
    overall_left = new_confusion_summary()
    overall_point = new_confusion_summary()
    per_run: List[Dict[str, Any]] = []
    overall_window_status_counts: Dict[str, int] = {}

    for payload in payloads:
        _assert_run_valid_for_formal_eval(payload)
        gt, pred, mask, status_counts = _concat_day_arrays(payload)
        for status, count in status_counts.items():
            overall_window_status_counts[status] = int(overall_window_status_counts.get(status, 0)) + int(count)
        eval_bundles = compute_primary_eval_bundles(
            pred_labels_dense=pred,
            gt_labels_dense=gt,
            eval_mask_dense=mask,
        )
        primary_bundle = eval_bundles["bundles"][PRIMARY_EVAL_MODE]
        left_bundle = eval_bundles["bundles"][LEFT_EVAL_MODE]
        point_bundle = eval_bundles["bundles"]["point"]

        _accumulate_point_confusion(overall_primary, primary_bundle["point_confusion_summary"])
        _accumulate_point_confusion(overall_left, left_bundle["point_confusion_summary"])
        _accumulate_point_confusion(overall_point, point_bundle["point_confusion_summary"])

        per_run.append(
            {
                "kpi_id": str(payload.get("kpi_id")),
                "date": str(payload.get("date")),
                "run_valid_for_formal_eval": _coerce_strict_bool(
                    payload.get("run_valid_for_formal_eval"),
                    run_payload=payload,
                    field_name="run_valid_for_formal_eval",
                ),
                "window_status_counts": dict(status_counts),
                "primary_metric": primary_bundle,
                "left_tolerance_metric": left_bundle,
                "point_metric": point_bundle,
            }
        )

    output = {
        "log_dir": str(log_dir),
        "num_runs": int(len(payloads)),
        "window_status_counts": overall_window_status_counts,
        "primary_eval_mode": PRIMARY_EVAL_MODE,
        "primary_metric_name": PRIMARY_EVAL_METRIC_NAME,
        "primary_metric": {
            "name": PRIMARY_EVAL_MODE,
            "display_name": PRIMARY_EVAL_METRIC_NAME,
            "tolerance_points": int(PRIMARY_TOLERANCE_POINTS),
            "overall_confusion": overall_primary,
            "overall_metrics": compute_metrics(overall_primary),
        },
        "left_tolerance_metric": {
            "name": LEFT_EVAL_MODE,
            "display_name": LEFT_EVAL_METRIC_NAME,
            "left_tolerance_points": int(PRIMARY_TOLERANCE_POINTS),
            "overall_confusion": overall_left,
            "overall_metrics": compute_metrics(overall_left),
        },
        "point_metric": {
            "name": "point",
            "overall_confusion": overall_point,
            "overall_metrics": compute_metrics(overall_point),
        },
        "per_run": per_run,
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(_build_report(output), encoding="utf-8")

    print(f"Saved JSON summary to: {output_json}")
    print(f"Saved Markdown report to: {output_md}")
    print(f"Primary ({PRIMARY_EVAL_METRIC_NAME}) overall:", output["primary_metric"]["overall_metrics"])
    print(f"Early-only ({LEFT_EVAL_METRIC_NAME}) overall:", output["left_tolerance_metric"]["overall_metrics"])
    print("Point overall:", output["point_metric"]["overall_metrics"])


if __name__ == "__main__":
    main()
