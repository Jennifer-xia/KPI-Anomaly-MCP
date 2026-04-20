from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from mcp_server.eval.analyze_mean_shift_false_positives import _window_detector_matrix
from mcp_server.eval.evaluate_single_detector import DEFAULT_KPI_ROOT
from mcp_server.tools.detection.matrix_profile import _segment_shape_stats


def _safe_mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=float)))


def _safe_median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(statistics.median(values))


def _segment_context_metrics(series: np.ndarray, start: int, end: int) -> Dict[str, Any]:
    seg = np.asarray(series[start:end], dtype=float)
    seg_len = int(seg.size)
    left = np.asarray(series[max(0, start - seg_len) : start], dtype=float)
    right = np.asarray(series[end : min(len(series), end + seg_len)], dtype=float)
    context = np.concatenate([left, right]) if left.size or right.size else np.asarray([], dtype=float)

    seg_roughness, seg_oscillation = _segment_shape_stats(seg)
    left_roughness, left_oscillation = _segment_shape_stats(left)
    right_roughness, right_oscillation = _segment_shape_stats(right)
    ctx_roughness, ctx_oscillation = _segment_shape_stats(context)

    seg_range = float(np.max(seg) - np.min(seg)) if seg.size else 0.0
    ctx_range = float(np.max(context) - np.min(context)) if context.size else 0.0
    seg_std = float(np.std(seg)) if seg.size else 0.0
    ctx_std = float(np.std(context)) if context.size else 0.0
    seg_mean = float(np.mean(seg)) if seg.size else 0.0
    ctx_mean = float(np.mean(context)) if context.size else 0.0
    seg_energy = float(np.mean(np.abs(seg - seg_mean))) if seg.size else 0.0
    ctx_energy = float(np.mean(np.abs(context - ctx_mean))) if context.size else 0.0

    return {
        "segment_length": seg_len,
        "segment_mean": seg_mean,
        "context_mean": ctx_mean,
        "segment_std": seg_std,
        "context_std": ctx_std,
        "segment_range": seg_range,
        "context_range": ctx_range,
        "segment_energy": seg_energy,
        "context_energy": ctx_energy,
        "segment_roughness": seg_roughness,
        "context_roughness": ctx_roughness,
        "left_roughness": left_roughness,
        "right_roughness": right_roughness,
        "segment_oscillation": seg_oscillation,
        "context_oscillation": ctx_oscillation,
        "left_oscillation": left_oscillation,
        "right_oscillation": right_oscillation,
        "roughness_isolation_ratio": float(seg_roughness / max(ctx_roughness, 1e-8)),
        "range_isolation_ratio": float(seg_range / max(ctx_range, 1e-8)),
        "energy_isolation_ratio": float(seg_energy / max(ctx_energy, 1e-8)),
        "mean_shift_sigma_ratio": float(abs(seg_mean - ctx_mean) / max(ctx_std, 1e-8)) if context.size else 0.0,
    }


def _pick_primary_event(window_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    detector_output = dict(window_result.get("detector_output") or {})
    events = list(detector_output.get("events") or [])
    if not events:
        return None
    return max(events, key=lambda event: float((event or {}).get("score", 0.0)))


def analyze_matrix_profile_false_positives(
    *,
    eval_json_path: Path,
    kpi_root: Path,
) -> Dict[str, Any]:
    eval_payload = json.loads(eval_json_path.read_text(encoding="utf-8"))
    windows: List[Dict[str, Any]] = []
    by_kpi: Dict[str, int] = {}

    for case in eval_payload.get("per_case", []):
        kpi_id = str(case["kpi_id"])
        date_str = str(case["date"])
        csv_path = (kpi_root / kpi_id / f"{date_str}.csv").resolve()
        for window_result in case.get("windows_results", []):
            gt = list(window_result.get("ground_truth_positive_indices") or [])
            pred = list(window_result.get("predicted_positive_indices") or [])
            if gt or not pred or str(window_result.get("eval_status")) != "evaluated":
                continue

            event = _pick_primary_event(window_result)
            if event is None:
                continue
            details = dict(event.get("details") or {})
            span = dict(event.get("span") or {})
            start = int(span.get("start", -1))
            end = int(span.get("end", -1))
            if start < 0 or end <= start:
                continue

            series, observed_mask, preprocessing_meta = _window_detector_matrix(csv_path, int(window_result["target_window_idx"]))
            metrics = _segment_context_metrics(series, start, end)
            item = {
                "kpi_id": kpi_id,
                "date": date_str,
                "window_idx": int(window_result["target_window_idx"]),
                "predicted_span": [start, end - 1],
                "predicted_positive_count": int(len(pred)),
                "event_score": float(event.get("score", 0.0)),
                "observed_points_in_span": int(np.sum(observed_mask[start:end] == 1)),
                "segment_peak_z": float(details.get("segment_peak_z", 0.0)),
                "segment_roughness": float(details.get("segment_roughness", 0.0)),
                "segment_oscillation": float(details.get("segment_oscillation", 0.0)),
                "cluster_cardinality": int(details.get("cluster_cardinality", 0)),
                "cluster_span_points": int(details.get("cluster_span_points", 0)),
                "preprocessing_meta": preprocessing_meta,
                "context_metrics": metrics,
            }
            windows.append(item)
            by_kpi[kpi_id] = by_kpi.get(kpi_id, 0) + 1

    rough_iso = [float(item["context_metrics"]["roughness_isolation_ratio"]) for item in windows]
    range_iso = [float(item["context_metrics"]["range_isolation_ratio"]) for item in windows]
    energy_iso = [float(item["context_metrics"]["energy_isolation_ratio"]) for item in windows]

    return {
        "false_positive_window_count": int(len(windows)),
        "summary": {
            "roughness_isolation_ratio_mean": _safe_mean(rough_iso),
            "roughness_isolation_ratio_median": _safe_median(rough_iso),
            "range_isolation_ratio_mean": _safe_mean(range_iso),
            "range_isolation_ratio_median": _safe_median(range_iso),
            "energy_isolation_ratio_mean": _safe_mean(energy_iso),
            "energy_isolation_ratio_median": _safe_median(energy_iso),
        },
        "top_fp_kpis": [
            {"kpi_id": key, "count": int(count)}
            for key, count in sorted(by_kpi.items(), key=lambda item: (-int(item[1]), str(item[0])))
        ],
        "windows": sorted(
            windows,
            key=lambda item: (
                -int(item["predicted_positive_count"]),
                -float(item["event_score"]),
                str(item["kpi_id"]),
                int(item["window_idx"]),
            ),
        ),
    }


def _render_markdown(report: Dict[str, Any], *, top_n: int) -> str:
    lines: List[str] = []
    lines.append("# Matrix Profile False-Positive Analysis")
    lines.append("")
    lines.append(f"- False-positive windows: **{report.get('false_positive_window_count')}**")
    summary = dict(report.get("summary") or {})
    lines.append(f"- Roughness isolation ratio median: `{summary.get('roughness_isolation_ratio_median')}`")
    lines.append(f"- Range isolation ratio median: `{summary.get('range_isolation_ratio_median')}`")
    lines.append(f"- Energy isolation ratio median: `{summary.get('energy_isolation_ratio_median')}`")
    lines.append("")
    lines.append("## Top FP KPIs")
    for item in report.get("top_fp_kpis", [])[:10]:
        lines.append(f"- `{item['kpi_id']}`: {item['count']}")
    lines.append("")
    lines.append("## Representative Windows")
    for item in list(report.get("windows") or [])[: int(top_n)]:
        ctx = dict(item.get("context_metrics") or {})
        lines.append(
            f"- `{item['kpi_id']}` `{item['date']}` window `{item['window_idx']}` | "
            f"span `{item['predicted_span']}` | score `{item['event_score']:.3f}` | "
            f"peak_z `{item['segment_peak_z']:.3f}` | rough `{item['segment_roughness']:.3f}` | "
            f"osc `{item['segment_oscillation']:.3f}` | clusterN `{item['cluster_cardinality']}` | "
            f"clusterSpan `{item['cluster_span_points']}` | rough_iso `{ctx.get('roughness_isolation_ratio')}` | "
            f"range_iso `{ctx.get('range_isolation_ratio')}` | energy_iso `{ctx.get('energy_isolation_ratio')}`"
        )
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze false-positive windows from matrix_profile detector-only evaluation.")
    parser.add_argument(
        "--eval-json",
        type=Path,
        default=Path("analysis_outputs/detector_only/matrix_profile_19day_eval.json"),
    )
    parser.add_argument(
        "--kpi-root",
        type=Path,
        default=DEFAULT_KPI_ROOT,
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("analysis_outputs/detector_only/matrix_profile_false_positive_analysis.json"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("analysis_outputs/detector_only/matrix_profile_false_positive_report.md"),
    )
    parser.add_argument("--top-n", type=int, default=12)
    args = parser.parse_args()

    report = analyze_matrix_profile_false_positives(
        eval_json_path=args.eval_json.resolve(),
        kpi_root=args.kpi_root.resolve(),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.output_md.write_text(_render_markdown(report, top_n=int(args.top_n)), encoding="utf-8")
    print(f"False-positive windows: {report['false_positive_window_count']}")
    print(f"Saved JSON report to: {args.output_json}")
    print(f"Saved Markdown report to: {args.output_md}")


if __name__ == "__main__":
    main()
