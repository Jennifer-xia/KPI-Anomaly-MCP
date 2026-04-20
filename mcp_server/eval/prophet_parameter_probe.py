from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from mcp_server.eval.evaluate_single_detector import (
    DEFAULT_KPI_ROOT,
    DETECTOR_DEFAULT_CONFIGS,
    _densify_single_kpi_day,
    _event_spans_to_closed,
    _load_single_kpi_day_csv,
    _run_client_side_pre_resample_projection,
)
from mcp_server.eval.kpi2018_metrics import apply_observed_run_rule, spans_to_binary
from mcp_server.tools.detection.prophet import detect_prophet


TARGET_WINDOWS: List[Tuple[str, str, int]] = [
    ("09513ae3e75778a3", "2017-07-06", 7),
    ("a40b1df87e3f1c87", "2017-05-11", 10),
    ("cff6d3c01e6a6bfa", "2017-05-23", 9),
    ("71595dd7171f4540", "2017-05-23", 9),
]

CONFIG_VARIANTS: Dict[str, Dict[str, Any]] = {
    "baseline_stiff": {},
    "strong_stiff": {
        "stiff_changepoint_prior_scale": 0.008,
        "stiff_n_changepoints": 4,
    },
    "ultra_stiff": {
        "stiff_changepoint_prior_scale": 0.005,
        "stiff_n_changepoints": 3,
    },
}


def _prepare_detector_ready_window(
    *,
    csv_path: Path,
    window_idx: int,
) -> Dict[str, Any]:
    day_obj = _densify_single_kpi_day(_load_single_kpi_day_csv(csv_path))
    start = int(window_idx) * 120
    end = start + 120

    values_window = np.asarray(day_obj["values_dense"][start:end], dtype=float)
    observed_mask_window = np.asarray(day_obj["observed_mask_dense"][start:end], dtype=np.int32)
    unknown_mask_window = np.asarray(day_obj["unknown_mask_dense"][start:end], dtype=np.int32)
    gt_label_window = np.asarray(day_obj["labels_dense"][start:end], dtype=np.int32)
    timestamps_ms_window = np.asarray(day_obj["timestamps_ms_dense"][start:end], dtype=np.int64)

    detector_matrix = np.asarray(values_window, dtype=float).copy()
    preprocessing_meta: Dict[str, Any] = {}
    if int(np.sum(unknown_mask_window)) > 0:
        projected_matrix, projected_result, projected_error = _run_client_side_pre_resample_projection(
            source_timestamps_ms=day_obj["timestamps_ms_dense"].tolist(),
            source_values_payload=day_obj["values_dense"].tolist(),
            target_timestamps_ms=timestamps_ms_window.tolist(),
            expected_shape=tuple(detector_matrix.shape),
        )
        preprocessing_meta = projected_result
        if projected_error is not None or projected_matrix is None:
            raise RuntimeError(f"preprocess_unresolved_missing_excluded: {projected_error}")
        detector_matrix = projected_matrix
        if int(np.sum(~np.isfinite(detector_matrix[:, 0]))) > 0:
            raise RuntimeError("preprocess_unresolved_missing_excluded: detector-ready matrix still has NaN")

    gt_positive_indices = np.where(gt_label_window == 1)[0].astype(int).tolist()
    return {
        "kpi_id": str(day_obj["kpi_id"]),
        "date": str(day_obj["date_str"]),
        "window_idx": int(window_idx),
        "detector_matrix": detector_matrix,
        "timestamps_ms_window": timestamps_ms_window.tolist(),
        "observed_mask_window": observed_mask_window,
        "gt_label_window": gt_label_window,
        "gt_positive_indices": gt_positive_indices,
        "preprocessing_meta": preprocessing_meta,
    }


def _run_probe_for_window(
    *,
    window_obj: Dict[str, Any],
    variant_name: str,
    config_overrides: Dict[str, Any],
) -> Dict[str, Any]:
    config = dict(DETECTOR_DEFAULT_CONFIGS["detect_prophet"])
    config.update(config_overrides)
    result = detect_prophet(
        X=np.asarray(window_obj["detector_matrix"], dtype=float).tolist(),
        timestamps_ms=window_obj["timestamps_ms_window"],
        config=config,
    )
    closed_spans = _event_spans_to_closed(list((result or {}).get("events") or []))
    pred_dense = spans_to_binary(closed_spans, len(window_obj["timestamps_ms_window"]))
    pred_window = apply_observed_run_rule(
        pred_dense,
        np.asarray(window_obj["observed_mask_window"], dtype=np.int32),
        min_run_points=3,
    )
    details = dict((result or {}).get("details") or {})
    return {
        "variant": variant_name,
        "config": config,
        "score": float((result or {}).get("score") or 0.0),
        "event_count": int(len((result or {}).get("events") or [])),
        "predicted_count": int(np.sum(pred_window == 1)),
        "predicted_spans": closed_spans,
        "selection_stage": details.get("selection_stage"),
        "stage1_triggered_stiff": details.get("stage1_triggered_stiff"),
        "stage1_core_idx": details.get("stage1_core_idx"),
        "stage1_core_strength": details.get("stage1_core_strength"),
        "stage1_local_same_sign_support_count": details.get("stage1_local_same_sign_support_count"),
        "stage1_local_opposite_strong_count": details.get("stage1_local_opposite_strong_count"),
        "stage1_local_signed_z": details.get("stage1_local_signed_z"),
        "stage2_core_idx": details.get("stage2_core_idx"),
        "stage2_core_strength": details.get("stage2_core_strength"),
        "stage2_local_same_sign_support_count": details.get("stage2_local_same_sign_support_count"),
        "stage2_local_opposite_strong_count": details.get("stage2_local_opposite_strong_count"),
        "stage2_local_signed_z": details.get("stage2_local_signed_z"),
        "stiff_improved_local_support": details.get("stiff_improved_local_support"),
        "stiff_changed_sign_pattern_near_core": details.get("stiff_changed_sign_pattern_near_core"),
        "stage1_best_event_span": details.get("stage1_best_event_span"),
        "stage2_best_event_span": details.get("stage2_best_event_span"),
    }


def run_probe(targets: Sequence[Tuple[str, str, int]]) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    for kpi_id, date_str, window_idx in targets:
        csv_path = Path(DEFAULT_KPI_ROOT) / kpi_id / f"{date_str}.csv"
        window_obj = _prepare_detector_ready_window(csv_path=csv_path, window_idx=window_idx)
        entry = {
            "kpi_id": kpi_id,
            "date": date_str,
            "window_idx": int(window_idx),
            "gt_positive_indices": window_obj["gt_positive_indices"],
            "variants": [],
        }
        for variant_name, overrides in CONFIG_VARIANTS.items():
            entry["variants"].append(
                _run_probe_for_window(
                    window_obj=window_obj,
                    variant_name=variant_name,
                    config_overrides=overrides,
                )
            )
        results.append(entry)
    return {"targets": results}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe stronger Adaptive Stiff Prophet settings on selected windows.")
    parser.add_argument("--output-json", default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    payload = run_probe(TARGET_WINDOWS)
    if args.output_json:
        output_path = Path(args.output_json).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved probe results to: {output_path}")

    for item in payload["targets"]:
        print(f"=== {item['kpi_id']} {item['date']} window {item['window_idx']} | gt={item['gt_positive_indices']} ===")
        for variant in item["variants"]:
            print(
                f"- {variant['variant']}: "
                f"stage={variant['selection_stage']} event_count={variant['event_count']} "
                f"predicted_count={variant['predicted_count']} "
                f"stage1_support={variant['stage1_local_same_sign_support_count']} "
                f"stage2_support={variant['stage2_local_same_sign_support_count']} "
                f"core1={variant['stage1_core_strength']} core2={variant['stage2_core_strength']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
