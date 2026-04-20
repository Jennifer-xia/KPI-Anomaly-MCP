from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mcp_server.eval.kpi2018_metrics import (
    apply_observed_run_rule,
    compute_metrics,
    compute_standard_kpi2018_bundles,
    new_confusion_summary,
    spans_to_binary,
)
from mcp_server.tools.detection.matrix_profile import detect_matrix_profile
from mcp_server.tools.detection.mean_shift import detect_mean_shift
from mcp_server.tools.detection.prophet import detect_prophet
from mcp_server.tools.detection.ruptures import detect_ruptures
from mcp_server.tools.detection.zscore import detect_zscore
from mcp_server.tools.preprocess.interpolate import pre_resample


DEFAULT_KPI_ROOT = Path(r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s")
DEFAULT_KPI_INTERVAL_SEC = 60
DEFAULT_KPI_DAY_POINTS = 1440
DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC = float(os.getenv("KPI_PRE_RESAMPLE_MAX_GAP_SEC", "300"))
DEFAULT_KPI_SEVERE_GAP_MIN_POINTS = int(os.getenv("KPI_SEVERE_GAP_MIN_POINTS", "60"))
DEFAULT_KPI_PA_DELAY_POINTS = int(os.getenv("KPI_PA_DELAY_POINTS", "7"))
WINDOW_GT_MIN_CONTIGUOUS_POINTS = 3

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

DETECTOR_DEFAULT_CONFIGS: Dict[str, Dict[str, Any]] = {
    "detect_zscore": {
        "threshold": 99.7,
        "min_continuous_points": 3,
    },
    "detect_mean_shift": {
        "threshold": 3.0,
        "min_shift_delta": 0.05,
        "min_continuous_points": 3,
    },
    "detect_matrix_profile": {
        "window_size_points": 12,
        "max_discords": 2,
        "score_threshold": 2.0,
        "min_event_points": 4,
        "max_event_span_points": 16,
        "exclusion_zone_ratio": 0.5,
    },
    "detect_ruptures": {
        "score_threshold": 3.0,
        "min_segment_points": 4,
        "max_change_points": 2,
        "jump": 1,
        "penalty": 8.0,
    },
    "detect_prophet": {
        "residual_z_threshold": 3.0,
        "changepoint_prior_scale": 0.05,
        "interval_width": 0.80,
        "min_continuous_points": 3,
        "short_band_enabled": True,
        "short_band_support_z_threshold": 1.0,
        "short_band_dominant_support_z_threshold": 0.9,
    },
}

DETECTOR_CALLABLES: Dict[str, Any] = {
    "detect_zscore": detect_zscore,
    "detect_mean_shift": detect_mean_shift,
    "detect_matrix_profile": detect_matrix_profile,
    "detect_ruptures": detect_ruptures,
    "detect_prophet": detect_prophet,
}

EVAL_MODES: Tuple[str, ...] = ("point", "canonical_pa", "canonical_pa_delay")


def _new_eval_confusion_map() -> Dict[str, Dict[str, int]]:
    return {mode: new_confusion_summary() for mode in EVAL_MODES}


def _build_eval_summary(confusions_by_mode: Dict[str, Dict[str, int]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for mode in EVAL_MODES:
        confusion = dict(confusions_by_mode.get(mode, new_confusion_summary()))
        summary[mode] = {
            "point_confusion_summary": confusion,
            "point_metrics": compute_metrics(confusion),
        }
    return summary


def _load_single_kpi_day_csv(csv_path: Path) -> Dict[str, Any]:
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError(f"CSV file is empty: {csv_path}")

    rows.sort(key=lambda row: int(row["timestamp"]))
    return {
        "csv_path": str(csv_path),
        "date_str": csv_path.stem,
        "kpi_id": str(rows[0]["KPI ID"]).strip(),
        "timestamps_sec": np.asarray([int(row["timestamp"]) for row in rows], dtype=np.int64),
        "values": np.asarray([float(row["value"]) for row in rows], dtype=float).reshape(-1, 1),
        "labels": np.asarray([int(float(row["label"])) for row in rows], dtype=np.int32),
    }


def _densify_single_kpi_day(day_obj: Dict[str, Any]) -> Dict[str, Any]:
    date_str = str(day_obj["date_str"])
    day_start_sec = int(datetime.strptime(date_str, "%Y-%m-%d").timestamp())
    dense_timestamps_sec = np.arange(
        day_start_sec,
        day_start_sec + DEFAULT_KPI_DAY_POINTS * DEFAULT_KPI_INTERVAL_SEC,
        DEFAULT_KPI_INTERVAL_SEC,
        dtype=np.int64,
    )
    dense_values = np.full((DEFAULT_KPI_DAY_POINTS, 1), np.nan, dtype=float)
    dense_labels = np.zeros((DEFAULT_KPI_DAY_POINTS,), dtype=np.int32)
    observed_mask = np.zeros((DEFAULT_KPI_DAY_POINTS,), dtype=np.int32)
    lookup = {int(ts): idx for idx, ts in enumerate(dense_timestamps_sec.tolist())}
    for ts_sec, value, label in zip(
        day_obj["timestamps_sec"].tolist(),
        day_obj["values"][:, 0].tolist(),
        day_obj["labels"].tolist(),
    ):
        idx = lookup.get(int(ts_sec))
        if idx is None:
            continue
        dense_values[idx, 0] = float(value)
        dense_labels[idx] = int(label)
        observed_mask[idx] = 1

    unknown_mask = 1 - observed_mask
    timestamps_ms = (dense_timestamps_sec * 1000).astype(np.int64)
    return {
        **day_obj,
        "timestamps_ms_dense": timestamps_ms,
        "values_dense": dense_values,
        "labels_dense": dense_labels,
        "observed_mask_dense": observed_mask,
        "unknown_mask_dense": unknown_mask,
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
        "is_severe_gap": bool(
            longest_missing_run >= DEFAULT_KPI_SEVERE_GAP_MIN_POINTS
            or missing_points >= DEFAULT_KPI_SEVERE_GAP_MIN_POINTS
        ),
    }


def _run_client_side_pre_resample_projection(
    *,
    source_timestamps_ms: Sequence[int],
    source_values_payload: List[List[Optional[float]]],
    target_timestamps_ms: Sequence[int],
    expected_shape: Tuple[int, int],
) -> Tuple[Optional[np.ndarray], Dict[str, Any], Optional[str]]:
    try:
        result = pre_resample(
            timestamps_ms=[int(x) for x in source_timestamps_ms],
            values=source_values_payload,
            target_timestamps_ms=[int(x) for x in target_timestamps_ms],
            target_interval_sec=float(DEFAULT_KPI_INTERVAL_SEC),
            max_gap_sec=float(DEFAULT_KPI_PRE_RESAMPLE_MAX_GAP_SEC),
        )
    except Exception as exc:
        return None, {}, f"client-side pre_resample failed: {exc}"

    try:
        new_x = np.asarray(result.get("X"), dtype=float)
        if new_x.ndim == 1:
            new_x = new_x.reshape(-1, 1)
    except Exception as exc:
        return None, result, f"failed to parse pre_resample output: {exc}"

    if new_x.shape != expected_shape:
        return None, result, f"client-side pre_resample shape mismatch: {new_x.shape} vs {expected_shape}"
    return new_x, result, None


def _event_spans_to_closed(events: Sequence[Dict[str, Any]]) -> List[List[int]]:
    spans: List[List[int]] = []
    for event in events:
        span = (event or {}).get("span")
        if isinstance(span, dict):
            start = int(span.get("start", -1))
            end = int(span.get("end", -1))
        elif isinstance(span, (list, tuple)) and len(span) == 2:
            start = int(span[0])
            end = int(span[1])
        else:
            continue
        if start < 0 or end <= start:
            continue
        spans.append([start, end - 1])
    return spans


def evaluate_detector_ready_window(
    *,
    detector_name: str,
    detector_ready_matrix: np.ndarray,
    timestamps_ms_window: Sequence[int],
    observed_mask_window: np.ndarray,
    gt_label_window: np.ndarray,
    detector_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    detector_callable = DETECTOR_CALLABLES.get(detector_name)
    if detector_callable is None:
        raise ValueError(f"Unknown detector wrapper: {detector_name}")
    merged_config = dict(DETECTOR_DEFAULT_CONFIGS.get(detector_name, {}))
    if detector_config:
        merged_config.update(dict(detector_config))
    result = detector_callable(
        X=np.asarray(detector_ready_matrix, dtype=float).tolist(),
        timestamps_ms=[int(x) for x in timestamps_ms_window],
        config=merged_config,
    )
    events = list((result or {}).get("events") or [])
    closed_spans = _event_spans_to_closed(events)
    pred_dense = spans_to_binary(closed_spans, detector_ready_matrix.shape[0])
    pred_window = apply_observed_run_rule(
        pred_dense,
        np.asarray(observed_mask_window, dtype=np.int32),
        min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS,
    )
    evaluation = compute_standard_kpi2018_bundles(
        pred_labels_dense=pred_window,
        gt_labels_dense=np.asarray(gt_label_window, dtype=np.int32),
        eval_mask_dense=np.asarray(observed_mask_window, dtype=np.int32),
        delay_points=DEFAULT_KPI_PA_DELAY_POINTS,
    )
    return {
        "detector_output": result,
        "predicted_spans": closed_spans,
        "predicted_positive_indices": np.where(pred_window == 1)[0].astype(int).tolist(),
        "pred_label_1d_final": pred_window.astype(int).tolist(),
        "evaluation": evaluation,
    }


def evaluate_day_with_detector(
    *,
    csv_path: Path,
    detector_name: str,
    detector_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    day_obj = _densify_single_kpi_day(_load_single_kpi_day_csv(csv_path))
    kpi_id = str(day_obj["kpi_id"])
    date_str = str(day_obj["date_str"])
    values_dense = np.asarray(day_obj["values_dense"], dtype=float)
    observed_mask_dense = np.asarray(day_obj["observed_mask_dense"], dtype=np.int32)
    unknown_mask_dense = np.asarray(day_obj["unknown_mask_dense"], dtype=np.int32)
    labels_dense_raw = np.asarray(day_obj["labels_dense"], dtype=np.int32)
    timestamps_ms_dense = np.asarray(day_obj["timestamps_ms_dense"], dtype=np.int64)

    gt_labels_masked = apply_observed_run_rule(
        labels_dense_raw,
        observed_mask_dense,
        min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS,
    )

    windows_results: List[Dict[str, Any]] = []
    aggregate_confusion = new_confusion_summary()
    aggregate_confusion_by_mode = _new_eval_confusion_map()

    for window_idx in range(DEFAULT_KPI_DAY_POINTS // 120):
        start = window_idx * 120
        end = start + 120
        values_window = values_dense[start:end]
        observed_mask_window = observed_mask_dense[start:end]
        unknown_mask_window = unknown_mask_dense[start:end]
        gt_label_window = gt_labels_masked[start:end]
        timestamps_ms_window = timestamps_ms_dense[start:end]
        unknown_profile = _summarize_unknown_profile(unknown_mask_window)

        detector_matrix = np.asarray(values_window, dtype=float).copy()
        eval_status = "evaluated"
        preprocessing_meta: Dict[str, Any] = {}
        if unknown_profile["is_severe_gap"]:
            eval_status = "severe_gap_excluded"
        elif int(np.sum(unknown_mask_window)) > 0:
            projected_matrix, projected_result, projected_error = _run_client_side_pre_resample_projection(
                source_timestamps_ms=timestamps_ms_dense.tolist(),
                source_values_payload=values_dense.tolist(),
                target_timestamps_ms=timestamps_ms_window.tolist(),
                expected_shape=tuple(detector_matrix.shape),
            )
            preprocessing_meta = projected_result
            if projected_error is not None or projected_matrix is None:
                eval_status = "preprocess_unresolved_missing_excluded"
            else:
                detector_matrix = projected_matrix
                if int(np.sum(~np.isfinite(detector_matrix[:, 0]))) > 0:
                    eval_status = "preprocess_unresolved_missing_excluded"

        window_result: Dict[str, Any] = {
            "target_window_idx": int(window_idx),
            "eval_status": eval_status,
            "missing_profile": unknown_profile,
            "ground_truth_positive_indices": np.where(gt_label_window == 1)[0].astype(int).tolist(),
            "client_preprocessing_meta": preprocessing_meta,
        }

        if eval_status == "evaluated":
            detector_eval = evaluate_detector_ready_window(
                detector_name=detector_name,
                detector_ready_matrix=detector_matrix,
                timestamps_ms_window=timestamps_ms_window.tolist(),
                observed_mask_window=observed_mask_window,
                gt_label_window=gt_label_window,
                detector_config=detector_config,
            )
            primary_bundle = detector_eval["evaluation"]["bundles"]["canonical_pa"]
            confusion = primary_bundle["point_confusion_summary"]
            for key in ["tp", "fp", "fn", "tn", "ignored_unknown"]:
                aggregate_confusion[key] += int(confusion.get(key, 0))
            for mode in EVAL_MODES:
                mode_confusion = detector_eval["evaluation"]["bundles"][mode]["point_confusion_summary"]
                for key in ["tp", "fp", "fn", "tn", "ignored_unknown"]:
                    aggregate_confusion_by_mode[mode][key] += int(mode_confusion.get(key, 0))
            window_result.update(
                {
                    "detector_output": detector_eval["detector_output"],
                    "predicted_spans": detector_eval["predicted_spans"],
                    "predicted_positive_indices": detector_eval["predicted_positive_indices"],
                    "pred_label_1d_final": detector_eval["pred_label_1d_final"],
                    "evaluation": detector_eval["evaluation"],
                    "primary_metrics": primary_bundle["point_metrics"],
                }
            )
        else:
            window_result.update(
                {
                    "detector_output": None,
                    "predicted_spans": [],
                    "predicted_positive_indices": [],
                    "pred_label_1d_final": [0] * 120,
                    "evaluation": None,
                    "primary_metrics": None,
                }
            )
        windows_results.append(window_result)

    return {
        "detector_name": detector_name,
        "detector_config": dict(detector_config or {}),
        "kpi_id": kpi_id,
        "date": date_str,
        "csv_path": str(csv_path),
        "window_status_counts": {
            status: int(sum(1 for item in windows_results if item["eval_status"] == status))
            for status in sorted(set(item["eval_status"] for item in windows_results))
        },
        "primary_eval_mode": "canonical_pa",
        "evaluation_summary": _build_eval_summary(aggregate_confusion_by_mode),
        "primary_point_confusion_summary": aggregate_confusion,
        "primary_metrics": compute_metrics(aggregate_confusion),
        "windows_results": windows_results,
    }


def _resolve_cases(kpi_id: Optional[str], date: Optional[str]) -> List[Tuple[str, str]]:
    if kpi_id and date:
        return [(str(kpi_id).strip(), str(date).strip())]
    if kpi_id or date:
        raise ValueError("Specify both --kpi-id and --date together, or neither.")
    return [(key, value) for key, value in DEFAULT_KPI_CASES.items()]


def _run_cases(
    detector_name: str,
    cases: Sequence[Tuple[str, str]],
    kpi_root: Path,
    detector_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    per_case: List[Dict[str, Any]] = []
    aggregate_confusion = new_confusion_summary()
    aggregate_confusion_by_mode = _new_eval_confusion_map()

    for kpi_id, date_str in cases:
        csv_path = (kpi_root / kpi_id / f"{date_str}.csv").resolve()
        case_result = evaluate_day_with_detector(
            csv_path=csv_path,
            detector_name=detector_name,
            detector_config=detector_config,
        )
        per_case.append(case_result)
        confusion = case_result["primary_point_confusion_summary"]
        for key in ["tp", "fp", "fn", "tn", "ignored_unknown"]:
            aggregate_confusion[key] += int(confusion.get(key, 0))
        case_eval_summary = dict(case_result.get("evaluation_summary") or {})
        for mode in EVAL_MODES:
            mode_confusion = dict(((case_eval_summary.get(mode) or {}).get("point_confusion_summary")) or {})
            for key in ["tp", "fp", "fn", "tn", "ignored_unknown"]:
                aggregate_confusion_by_mode[mode][key] += int(mode_confusion.get(key, 0))

    return {
        "detector_name": detector_name,
        "detector_config": dict(detector_config or {}),
        "cases": [{"kpi_id": k, "date": d} for k, d in cases],
        "primary_eval_mode": "canonical_pa",
        "evaluation_summary": _build_eval_summary(aggregate_confusion_by_mode),
        "primary_point_confusion_summary": aggregate_confusion,
        "primary_metrics": compute_metrics(aggregate_confusion),
        "per_case": per_case,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run a single detector across KPI day cases without the LLM layer.")
    parser.add_argument("--detector", required=True, help="Detector wrapper name, e.g. detect_prophet")
    parser.add_argument("--kpi-id", default=None, help="Optional single KPI ID to evaluate.")
    parser.add_argument("--date", default=None, help="Optional single date for --kpi-id in YYYY-MM-DD.")
    parser.add_argument("--kpi-root", default=str(DEFAULT_KPI_ROOT), help="Root folder containing day-level KPI CSVs.")
    parser.add_argument("--config-json", default=None, help="Optional detector config overrides as a JSON object string.")
    parser.add_argument("--config-file", default=None, help="Optional path to a JSON file containing detector config overrides.")
    parser.add_argument("--output-json", default=None, help="Optional output JSON path.")
    args = parser.parse_args(argv)

    if str(args.detector) not in DETECTOR_CALLABLES:
        raise ValueError(f"Unknown detector wrapper: {args.detector}")

    detector_config: Dict[str, Any] = {}
    if args.config_file:
        config_path = Path(args.config_file).resolve()
        detector_config.update(json.loads(config_path.read_text(encoding="utf-8")))
    if args.config_json:
        detector_config.update(json.loads(str(args.config_json)))

    cases = _resolve_cases(args.kpi_id, args.date)
    results = _run_cases(
        str(args.detector),
        cases,
        Path(args.kpi_root).resolve(),
        detector_config=detector_config,
    )

    if args.output_json:
        output_path = Path(args.output_json).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved detector-only evaluation to: {output_path}")

    print(f"Detector: {results['detector_name']}")
    print(f"Cases: {len(results['per_case'])}")
    print(f"Primary metrics (canonical_pa): {results['primary_metrics']}")
    evaluation_summary = dict(results.get("evaluation_summary") or {})
    for mode in EVAL_MODES:
        mode_metrics = dict(((evaluation_summary.get(mode) or {}).get("point_metrics")) or {})
        print(f"{mode}: {mode_metrics}")
    for item in results["per_case"]:
        case_eval_summary = dict(item.get("evaluation_summary") or {})
        point_metrics = dict(((case_eval_summary.get("point") or {}).get("point_metrics")) or {})
        pa_metrics = dict(((case_eval_summary.get("canonical_pa") or {}).get("point_metrics")) or {})
        delay_metrics = dict(((case_eval_summary.get("canonical_pa_delay") or {}).get("point_metrics")) or {})
        print(
            f"- {item['kpi_id']} {item['date']} | "
            f"point={point_metrics} | pa={pa_metrics} | delay7={delay_metrics} | "
            f"window_status_counts={item['window_status_counts']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
