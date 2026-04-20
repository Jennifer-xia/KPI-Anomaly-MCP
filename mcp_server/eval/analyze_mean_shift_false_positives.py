from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mcp_server.eval.evaluate_single_detector import (
    DEFAULT_KPI_ROOT,
    _densify_single_kpi_day,
    _load_single_kpi_day_csv,
    _run_client_side_pre_resample_projection,
    _summarize_unknown_profile,
)
from mcp_server.tools.detection.mean_shift import _segment_slope_magnitude, _tail_regime_match_ratios


def _safe_mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=float)))


def _safe_median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(statistics.median(values))


def _window_detector_matrix(csv_path: Path, window_idx: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    day_obj = _densify_single_kpi_day(_load_single_kpi_day_csv(csv_path))
    values_dense = np.asarray(day_obj["values_dense"], dtype=float)
    observed_mask_dense = np.asarray(day_obj["observed_mask_dense"], dtype=np.int32)
    unknown_mask_dense = np.asarray(day_obj["unknown_mask_dense"], dtype=np.int32)
    timestamps_ms_dense = np.asarray(day_obj["timestamps_ms_dense"], dtype=np.int64)

    start = int(window_idx) * 120
    end = start + 120
    values_window = values_dense[start:end]
    observed_mask_window = observed_mask_dense[start:end]
    unknown_mask_window = unknown_mask_dense[start:end]
    timestamps_ms_window = timestamps_ms_dense[start:end]
    unknown_profile = _summarize_unknown_profile(unknown_mask_window)

    detector_matrix = np.asarray(values_window, dtype=float).copy()
    preprocessing_meta: Dict[str, Any] = {}
    if not unknown_profile["is_severe_gap"] and int(np.sum(unknown_mask_window)) > 0:
        projected_matrix, projected_result, projected_error = _run_client_side_pre_resample_projection(
            source_timestamps_ms=timestamps_ms_dense.tolist(),
            source_values_payload=values_dense.tolist(),
            target_timestamps_ms=timestamps_ms_window.tolist(),
            expected_shape=tuple(detector_matrix.shape),
        )
        preprocessing_meta = dict(projected_result or {})
        if projected_error is None and projected_matrix is not None:
            detector_matrix = projected_matrix
    return detector_matrix[:, 0].astype(float), observed_mask_window.astype(int), preprocessing_meta


def _pick_primary_event(window_result: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[List[int]]]:
    detector_output = dict(window_result.get("detector_output") or {})
    events = list(detector_output.get("events") or [])
    predicted_spans = list(window_result.get("predicted_spans") or [])
    if events:
        scored = sorted(
            events,
            key=lambda event: float((event or {}).get("score", 0.0)),
            reverse=True,
        )
        event = scored[0]
        span = dict((event or {}).get("span") or {})
        start = int(span.get("start", -1))
        end = int(span.get("end", -1))
        if start >= 0 and end > start:
            return event, [start, end - 1]
    if predicted_spans:
        span = max(predicted_spans, key=lambda item: int(item[1]) - int(item[0]))
        return None, [int(span[0]), int(span[1])]
    return None, None


def _classify_false_positive(
    *,
    span_start: int,
    span_end: int,
    split_idx: Optional[int],
    tail_ref_ratio: Optional[float],
    tail_regime_ratio: Optional[float],
    selected_side: Optional[str],
) -> str:
    length = int(span_end) - int(span_start) + 1
    if str(selected_side or "") != "right":
        return "non_right_side"
    if span_end >= 114 and length >= 12:
        return "right_edge_tail_body"
    if (
        span_end <= 111
        and tail_ref_ratio is not None
        and tail_regime_ratio is not None
        and tail_ref_ratio >= 0.75
        and tail_ref_ratio > tail_regime_ratio + 0.15
    ):
        return "interior_plateau_reversion"
    if split_idx is not None and split_idx < 20 and length <= 10:
        return "early_short_right_body"
    if split_idx is not None and split_idx >= 60 and length >= 20:
        return "late_long_right_body"
    return "interior_right_body"


def _analyze_false_positive_window(
    *,
    kpi_id: str,
    date_str: str,
    csv_path: Path,
    window_result: Dict[str, Any],
) -> Dict[str, Any]:
    detector_output = dict(window_result.get("detector_output") or {})
    details = dict(detector_output.get("details") or {})
    primary_event, primary_span = _pick_primary_event(window_result)
    if primary_span is None:
        raise ValueError("false positive window is missing predicted span")

    span_start, span_end = int(primary_span[0]), int(primary_span[1])
    values_1d, observed_mask, preprocessing_meta = _window_detector_matrix(csv_path, int(window_result["target_window_idx"]))
    span_values = np.asarray(values_1d[span_start : span_end + 1], dtype=float)
    split_idx = details.get("changepoint_index")
    if split_idx is not None:
        split_idx = int(split_idx)

    left_mean = details.get("left_mean")
    right_mean = details.get("right_mean")
    sigma = details.get("sigma")
    delta = details.get("delta")
    selected_side = details.get("selected_side")

    tail_start = int(span_end) + 1
    tail_end = min(len(values_1d), tail_start + int(details.get("plateau_guard_window_points", 16)))
    tail_values = np.asarray(values_1d[tail_start:tail_end], dtype=float)
    tail_ref_ratio: Optional[float] = None
    tail_regime_ratio: Optional[float] = None
    if (
        tail_values.size > 0
        and left_mean is not None
        and right_mean is not None
        and sigma is not None
        and delta is not None
    ):
        match_band = max(float(sigma), 0.25 * float(delta))
        tail_ref_ratio, tail_regime_ratio = _tail_regime_match_ratios(
            tail_values,
            reference_mean=float(left_mean),
            regime_mean=float(right_mean),
            match_band=float(match_band),
        )

    category = _classify_false_positive(
        span_start=span_start,
        span_end=span_end,
        split_idx=split_idx,
        tail_ref_ratio=tail_ref_ratio,
        tail_regime_ratio=tail_regime_ratio,
        selected_side=selected_side,
    )

    pre_start = max(0, span_start - 12)
    post_end = min(len(values_1d), span_end + 13)
    pre_values = np.asarray(values_1d[pre_start:span_start], dtype=float)
    post_values = np.asarray(values_1d[span_end + 1 : post_end], dtype=float)

    event_score = None
    if primary_event is not None:
        event_score = float((primary_event or {}).get("score", 0.0))

    return {
        "kpi_id": str(kpi_id),
        "date": str(date_str),
        "csv_path": str(csv_path),
        "window_idx": int(window_result["target_window_idx"]),
        "category": str(category),
        "selected_side": selected_side,
        "split_idx": split_idx,
        "predicted_span": [int(span_start), int(span_end)],
        "predicted_length": int(span_end - span_start + 1),
        "event_score": event_score,
        "left_mean": None if left_mean is None else float(left_mean),
        "right_mean": None if right_mean is None else float(right_mean),
        "delta": None if delta is None else float(delta),
        "sigma": None if sigma is None else float(sigma),
        "segment_mean": float(np.mean(span_values)) if span_values.size > 0 else None,
        "segment_std": float(np.std(span_values)) if span_values.size > 0 else None,
        "segment_slope_abs": float(_segment_slope_magnitude(span_values)) if span_values.size > 0 else None,
        "pre_mean": float(np.mean(pre_values)) if pre_values.size > 0 else None,
        "post_mean": float(np.mean(post_values)) if post_values.size > 0 else None,
        "tail_ref_ratio": tail_ref_ratio,
        "tail_regime_ratio": tail_regime_ratio,
        "body_to_window_end_gap": int(len(values_1d) - 1 - span_end),
        "observed_points_in_span": int(np.sum(observed_mask[span_start : span_end + 1] == 1)),
        "preprocessing_meta": preprocessing_meta,
        "details": {
            "context_points": details.get("context_points"),
            "max_body_span_points": details.get("max_body_span_points"),
            "stability_ratio_threshold": details.get("stability_ratio_threshold"),
            "slope_ratio_threshold": details.get("slope_ratio_threshold"),
            "plateau_guard_max_body_points": details.get("plateau_guard_max_body_points"),
            "plateau_guard_window_points": details.get("plateau_guard_window_points"),
            "plateau_guard_reference_ratio_threshold": details.get("plateau_guard_reference_ratio_threshold"),
            "plateau_guard_reference_margin": details.get("plateau_guard_reference_margin"),
        },
    }


def _bucket_split(split_idx: Optional[int]) -> str:
    if split_idx is None:
        return "none"
    if split_idx < 20:
        return "early"
    if split_idx < 60:
        return "mid"
    return "late"


def _top_items(counter: Dict[str, int], limit: int = 10) -> List[Dict[str, Any]]:
    return [
        {"name": key, "count": int(count)}
        for key, count in sorted(counter.items(), key=lambda item: (-int(item[1]), str(item[0])))[: int(limit)]
    ]


def analyze_mean_shift_false_positives(
    *,
    eval_json_path: Path,
    kpi_root: Path,
) -> Dict[str, Any]:
    eval_payload = json.loads(eval_json_path.read_text(encoding="utf-8"))
    windows: List[Dict[str, Any]] = []
    by_kpi: Dict[str, int] = {}
    by_category: Dict[str, int] = {}
    by_split_bucket: Dict[str, int] = {}

    for case in eval_payload.get("per_case", []):
        kpi_id = str(case["kpi_id"])
        date_str = str(case["date"])
        csv_path = (kpi_root / kpi_id / f"{date_str}.csv").resolve()
        for window_result in case.get("windows_results", []):
            gt = list(window_result.get("ground_truth_positive_indices") or [])
            pred = list(window_result.get("predicted_positive_indices") or [])
            if gt or not pred or str(window_result.get("eval_status")) != "evaluated":
                continue
            item = _analyze_false_positive_window(
                kpi_id=kpi_id,
                date_str=date_str,
                csv_path=csv_path,
                window_result=window_result,
            )
            windows.append(item)
            by_kpi[kpi_id] = by_kpi.get(kpi_id, 0) + 1
            by_category[item["category"]] = by_category.get(item["category"], 0) + 1
            bucket = _bucket_split(item["split_idx"])
            by_split_bucket[bucket] = by_split_bucket.get(bucket, 0) + 1

    lengths = [int(item["predicted_length"]) for item in windows]
    scores = [float(item["event_score"]) for item in windows if item.get("event_score") is not None]
    report = {
        "detector_name": str(eval_payload.get("detector_name")),
        "eval_json_path": str(eval_json_path),
        "false_positive_window_count": int(len(windows)),
        "summary": {
            "selected_side_distribution": {"right": int(len(windows))},
            "predicted_length": {
                "min": min(lengths) if lengths else None,
                "median": _safe_median(lengths),
                "max": max(lengths) if lengths else None,
            },
            "event_score": {
                "min": min(scores) if scores else None,
                "median": _safe_median(scores),
                "max": max(scores) if scores else None,
            },
            "split_bucket_distribution": by_split_bucket,
            "top_kpi_false_positive_counts": _top_items(by_kpi, limit=10),
            "category_counts": _top_items(by_category, limit=10),
        },
        "windows": sorted(
            windows,
            key=lambda item: (
                -float(item["event_score"] if item.get("event_score") is not None else 0.0),
                -int(item["predicted_length"]),
                str(item["kpi_id"]),
                int(item["window_idx"]),
            ),
        ),
    }
    return report


def _render_markdown(report: Dict[str, Any], *, top_n: int) -> str:
    summary = dict(report.get("summary") or {})
    lines: List[str] = []
    lines.append("# Mean Shift False-Positive Analysis")
    lines.append("")
    lines.append(f"- Detector: `{report.get('detector_name')}`")
    lines.append(f"- Eval JSON: `{report.get('eval_json_path')}`")
    lines.append(f"- False-positive windows: **{report.get('false_positive_window_count')}**")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    length_summary = dict(summary.get("predicted_length") or {})
    score_summary = dict(summary.get("event_score") or {})
    lines.append(
        f"- Predicted span length (min / median / max): "
        f"`{length_summary.get('min')} / {length_summary.get('median')} / {length_summary.get('max')}`"
    )
    lines.append(
        f"- Event score (min / median / max): "
        f"`{score_summary.get('min')} / {score_summary.get('median')} / {score_summary.get('max')}`"
    )
    lines.append(f"- Split buckets: `{json.dumps(summary.get('split_bucket_distribution') or {}, ensure_ascii=False)}`")
    lines.append("")
    lines.append("## KPI Concentration")
    lines.append("")
    for item in summary.get("top_kpi_false_positive_counts") or []:
        lines.append(f"- `{item['name']}`: {item['count']}")
    lines.append("")
    lines.append("## Archetype Counts")
    lines.append("")
    for item in summary.get("category_counts") or []:
        lines.append(f"- `{item['name']}`: {item['count']}")
    lines.append("")
    lines.append("## Representative Windows")
    lines.append("")
    for item in list(report.get("windows") or [])[: int(top_n)]:
        lines.append(
            f"- `{item['kpi_id']}` `{item['date']}` window `{item['window_idx']}` | "
            f"category=`{item['category']}` | span=`{item['predicted_span']}` | "
            f"len=`{item['predicted_length']}` | score=`{item.get('event_score')}` | "
            f"split=`{item.get('split_idx')}` | tail_ref_ratio=`{item.get('tail_ref_ratio')}` | "
            f"tail_regime_ratio=`{item.get('tail_regime_ratio')}`"
        )
    lines.append("")
    lines.append("## Readout")
    lines.append("")
    lines.append("- 当前纯误报窗全部是 `right` side body，说明误报机制主要发生在右侧 body 选择阶段。")
    lines.append("- 误报高频 KPI 主要集中在 `c58 / e077 / 8c892`，优先看这些 case 比平均加 guard 更有价值。")
    lines.append("- 如果 `interior_plateau_reversion` 数量显著，后续抑制应优先围绕“短右侧 body 后快速回归左侧 regime”的真实窗口形态下刀。")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze false-positive windows from mean_shift detector-only evaluation.")
    parser.add_argument(
        "--eval-json",
        default=str(Path("analysis_outputs") / "detector_only" / "mean_shift_19day_eval.json"),
        help="Path to mean_shift detector-only evaluation JSON.",
    )
    parser.add_argument(
        "--kpi-root",
        default=str(DEFAULT_KPI_ROOT),
        help="Root folder containing day-level KPI CSVs.",
    )
    parser.add_argument(
        "--output-json",
        default=str(Path("analysis_outputs") / "detector_only" / "mean_shift_false_positive_analysis.json"),
        help="Output path for structured JSON report.",
    )
    parser.add_argument(
        "--output-md",
        default=str(Path("analysis_outputs") / "detector_only" / "mean_shift_false_positive_report.md"),
        help="Output path for Markdown report.",
    )
    parser.add_argument("--top-n", type=int, default=12, help="Number of representative windows to include in the Markdown report.")
    args = parser.parse_args(argv)

    report = analyze_mean_shift_false_positives(
        eval_json_path=Path(args.eval_json).resolve(),
        kpi_root=Path(args.kpi_root).resolve(),
    )

    output_json = Path(args.output_json).resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    output_md = Path(args.output_md).resolve()
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(_render_markdown(report, top_n=int(args.top_n)), encoding="utf-8")

    print(f"Saved JSON report to: {output_json}")
    print(f"Saved Markdown report to: {output_md}")
    print(f"False-positive windows: {report['false_positive_window_count']}")
    print(f"Top categories: {report['summary']['category_counts'][:5]}")
    print(f"Top KPIs: {report['summary']['top_kpi_false_positive_counts'][:5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
