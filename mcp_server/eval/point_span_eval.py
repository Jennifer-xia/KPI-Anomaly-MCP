from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from mcp_server.config.runtime_defaults import (
    DEFAULT_MIN_PREDICTED_SPAN_POINTS,
    DEFAULT_SPAN_IOU_THRESHOLDS,
    DEFAULT_SPAN_MATCH_MODE,
    DEFAULT_WINDOW_POINTS,
)


def normalize_local_spans(
    raw_spans: Any,
    window_points: int = DEFAULT_WINDOW_POINTS,
    min_span_points: int = DEFAULT_MIN_PREDICTED_SPAN_POINTS,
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
            warnings.append(f"span[{idx}] has left > right: {span}")
            continue

        clipped_left = max(0, left)
        clipped_right = min(window_points - 1, right)
        if clipped_left != left or clipped_right != right:
            warnings.append(
                f"span[{idx}] clipped from [{left}, {right}] to [{clipped_left}, {clipped_right}]"
            )

        if clipped_left > clipped_right:
            continue

        if (clipped_right - clipped_left + 1) < min_span_points:
            warnings.append(
                f"span[{idx}] shorter than {min_span_points} points: [{clipped_left}, {clipped_right}]"
            )
            continue

        valid_spans.append([clipped_left, clipped_right])

    return valid_spans, warnings


def spans_to_point_mask(
    spans: List[List[int]],
    window_points: int = DEFAULT_WINDOW_POINTS,
) -> np.ndarray:
    mask = np.zeros((window_points,), dtype=np.int32)
    for left, right in spans:
        mask[int(left) : int(right) + 1] = 1
    return mask


def extract_spans_from_point_labels(
    labels_1d: np.ndarray,
    eval_mask_1d: np.ndarray | None = None,
) -> List[List[int]]:
    labels = np.asarray(labels_1d, dtype=np.int32).reshape(-1)
    if eval_mask_1d is None:
        eval_mask = np.ones_like(labels, dtype=np.int32)
    else:
        eval_mask = np.asarray(eval_mask_1d, dtype=np.int32).reshape(-1)
        if eval_mask.shape != labels.shape:
            raise ValueError("eval_mask_1d shape mismatch")

    spans: List[List[int]] = []
    start = -1
    in_span = False
    for idx, (label, keep) in enumerate(zip(labels.tolist(), eval_mask.tolist())):
        positive = int(keep) == 1 and int(label) == 1
        if positive and not in_span:
            start = idx
            in_span = True
        elif (not positive) and in_span:
            spans.append([start, idx - 1])
            in_span = False
    if in_span:
        spans.append([start, len(labels) - 1])
    return spans


def local_spans_to_global(spans: List[List[int]], start_slot: int) -> List[List[int]]:
    return [[int(start_slot) + int(left), int(start_slot) + int(right)] for left, right in spans]


def compute_point_level_metrics(
    pred_mask_1d: np.ndarray,
    gt_point_label_1d: np.ndarray,
    gt_eval_mask_1d: np.ndarray,
) -> Dict[str, float | int]:
    pred_mask = np.asarray(pred_mask_1d, dtype=np.int32).reshape(-1)
    gt_point_label = np.asarray(gt_point_label_1d, dtype=np.int32).reshape(-1)
    gt_eval_mask = np.asarray(gt_eval_mask_1d, dtype=np.int32).reshape(-1)

    if pred_mask.shape != gt_point_label.shape or pred_mask.shape != gt_eval_mask.shape:
        raise ValueError("pred/gt/eval masks must have identical shapes")

    tp = fp = fn = tn = ignored_points = 0
    for pred, gt, keep in zip(pred_mask.tolist(), gt_point_label.tolist(), gt_eval_mask.tolist()):
        if int(keep) != 1:
            ignored_points += 1
            continue
        if int(pred) == 1 and int(gt) == 1:
            tp += 1
        elif int(pred) == 1 and int(gt) == 0:
            fp += 1
        elif int(pred) == 0 and int(gt) == 1:
            fn += 1
        else:
            tn += 1

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "ignored_points": int(ignored_points),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _span_length(span: List[int]) -> int:
    return int(span[1]) - int(span[0]) + 1


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator > 0 else 0.0


def _compute_precision_recall_f1(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def _span_pair_statistics(
    pred_spans: List[List[int]],
    gt_spans: List[List[int]],
) -> Dict[str, np.ndarray]:
    pred_count = len(pred_spans)
    gt_count = len(gt_spans)
    intersections = np.zeros((pred_count, gt_count), dtype=np.int32)
    unions = np.zeros((pred_count, gt_count), dtype=np.int32)
    ious = np.zeros((pred_count, gt_count), dtype=float)
    pred_coverages = np.zeros((pred_count, gt_count), dtype=float)
    gt_coverages = np.zeros((pred_count, gt_count), dtype=float)

    for pred_idx, pred_span in enumerate(pred_spans):
        pred_left, pred_right = int(pred_span[0]), int(pred_span[1])
        pred_len = _span_length(pred_span)
        for gt_idx, gt_span in enumerate(gt_spans):
            gt_left, gt_right = int(gt_span[0]), int(gt_span[1])
            gt_len = _span_length(gt_span)
            inter_left = max(pred_left, gt_left)
            inter_right = min(pred_right, gt_right)
            inter_points = max(0, inter_right - inter_left + 1)
            union_points = pred_len + gt_len - inter_points

            intersections[pred_idx, gt_idx] = int(inter_points)
            unions[pred_idx, gt_idx] = int(union_points)
            ious[pred_idx, gt_idx] = _safe_ratio(inter_points, union_points)
            pred_coverages[pred_idx, gt_idx] = _safe_ratio(inter_points, pred_len)
            gt_coverages[pred_idx, gt_idx] = _safe_ratio(inter_points, gt_len)

    return {
        "intersections": intersections,
        "unions": unions,
        "ious": ious,
        "pred_coverages": pred_coverages,
        "gt_coverages": gt_coverages,
    }


def _maximum_cardinality_matching(
    adjacency: List[List[int]],
    pred_order: List[int],
    gt_count: int,
) -> List[Tuple[int, int]]:
    match_gt_to_pred = [-1 for _ in range(gt_count)]

    def _dfs(pred_idx: int, seen_gt: List[bool]) -> bool:
        for gt_idx in adjacency[pred_idx]:
            if seen_gt[gt_idx]:
                continue
            seen_gt[gt_idx] = True
            if match_gt_to_pred[gt_idx] == -1 or _dfs(match_gt_to_pred[gt_idx], seen_gt):
                match_gt_to_pred[gt_idx] = pred_idx
                return True
        return False

    for pred_idx in pred_order:
        _dfs(pred_idx, [False for _ in range(gt_count)])

    pairs = [(pred_idx, gt_idx) for gt_idx, pred_idx in enumerate(match_gt_to_pred) if pred_idx != -1]
    pairs.sort(key=lambda item: (item[0], item[1]))
    return pairs


def _match_spans_one_to_one(
    pred_spans: List[List[int]],
    gt_spans: List[List[int]],
    *,
    min_iou: float,
) -> Dict[str, Any]:
    pair_stats = _span_pair_statistics(pred_spans, gt_spans)
    intersections = pair_stats["intersections"]
    ious = pair_stats["ious"]
    pred_coverages = pair_stats["pred_coverages"]
    gt_coverages = pair_stats["gt_coverages"]

    pred_count = len(pred_spans)
    gt_count = len(gt_spans)
    adjacency: List[List[int]] = [[] for _ in range(pred_count)]
    best_iou_by_pred: List[float] = []
    for pred_idx in range(pred_count):
        eligible_gt = [
            gt_idx
            for gt_idx in range(gt_count)
            if intersections[pred_idx, gt_idx] > 0 and float(ious[pred_idx, gt_idx]) >= float(min_iou)
        ]
        eligible_gt.sort(
            key=lambda gt_idx: (
                float(ious[pred_idx, gt_idx]),
                int(intersections[pred_idx, gt_idx]),
                -abs(_span_length(pred_spans[pred_idx]) - _span_length(gt_spans[gt_idx])),
            ),
            reverse=True,
        )
        adjacency[pred_idx] = eligible_gt
        best_iou_by_pred.append(float(ious[pred_idx, eligible_gt[0]]) if eligible_gt else 0.0)

    pred_order = sorted(range(pred_count), key=lambda pred_idx: (best_iou_by_pred[pred_idx], -pred_idx), reverse=True)
    matched_pairs = _maximum_cardinality_matching(adjacency, pred_order, gt_count)

    matched_pred_indices = {pred_idx for pred_idx, _ in matched_pairs}
    matched_gt_indices = {gt_idx for _, gt_idx in matched_pairs}

    pair_details: List[Dict[str, Any]] = []
    for pred_idx, gt_idx in matched_pairs:
        pair_details.append(
            {
                "pred_idx": int(pred_idx),
                "gt_idx": int(gt_idx),
                "pred_span": [int(x) for x in pred_spans[pred_idx]],
                "gt_span": [int(x) for x in gt_spans[gt_idx]],
                "intersection_points": int(intersections[pred_idx, gt_idx]),
                "iou": round(float(ious[pred_idx, gt_idx]), 6),
                "pred_coverage": round(float(pred_coverages[pred_idx, gt_idx]), 6),
                "gt_coverage": round(float(gt_coverages[pred_idx, gt_idx]), 6),
            }
        )

    tp = len(matched_pairs)
    fp = pred_count - tp
    fn = gt_count - tp
    prf = _compute_precision_recall_f1(tp, fp, fn)

    return {
        "match_mode": DEFAULT_SPAN_MATCH_MODE,
        "min_iou": round(float(min_iou), 6),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": prf["precision"],
        "recall": prf["recall"],
        "f1": prf["f1"],
        "both_empty": bool(pred_count == 0 and gt_count == 0),
        "matched_pair_count": int(tp),
        "matched_pairs": pair_details,
        "unmatched_pred_indices": [int(idx) for idx in range(pred_count) if idx not in matched_pred_indices],
        "unmatched_gt_indices": [int(idx) for idx in range(gt_count) if idx not in matched_gt_indices],
        "mean_iou_matched": round(
            float(np.mean([item["iou"] for item in pair_details])) if pair_details else 0.0, 6
        ),
        "mean_pred_coverage_matched": round(
            float(np.mean([item["pred_coverage"] for item in pair_details])) if pair_details else 0.0, 6
        ),
        "mean_gt_coverage_matched": round(
            float(np.mean([item["gt_coverage"] for item in pair_details])) if pair_details else 0.0, 6
        ),
    }


def compute_span_overlap_bundle(
    pred_spans: List[List[int]],
    gt_spans: List[List[int]],
    iou_thresholds: Tuple[float, ...] = DEFAULT_SPAN_IOU_THRESHOLDS,
) -> Dict[str, Any]:
    pair_stats = _span_pair_statistics(pred_spans, gt_spans)
    intersections = pair_stats["intersections"]
    pred_count = len(pred_spans)
    gt_count = len(gt_spans)

    any_overlap_pred_count = int(np.sum(np.any(intersections > 0, axis=1))) if pred_count > 0 and gt_count > 0 else 0
    any_overlap_gt_count = int(np.sum(np.any(intersections > 0, axis=0))) if pred_count > 0 and gt_count > 0 else 0
    pred_total_points = int(sum(_span_length(span) for span in pred_spans))
    gt_total_points = int(sum(_span_length(span) for span in gt_spans))

    bundle: Dict[str, Any] = {
        "coverage_summary": {
            "pred_span_count": int(pred_count),
            "gt_span_count": int(gt_count),
            "pred_total_points": int(pred_total_points),
            "gt_total_points": int(gt_total_points),
            "any_overlap_pred_count": int(any_overlap_pred_count),
            "any_overlap_gt_count": int(any_overlap_gt_count),
            "any_overlap_pred_ratio": round(_safe_ratio(any_overlap_pred_count, pred_count), 6),
            "any_overlap_gt_ratio": round(_safe_ratio(any_overlap_gt_count, gt_count), 6),
        },
        "overlap_any": _match_spans_one_to_one(pred_spans, gt_spans, min_iou=0.0),
    }

    for threshold in iou_thresholds:
        key = f"iou_at_{str(threshold).replace('.', '_')}"
        bundle[key] = _match_spans_one_to_one(pred_spans, gt_spans, min_iou=float(threshold))

    return bundle


def aggregate_span_overlap_bundles(span_eval_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not span_eval_records:
        return {
            "coverage_summary": {
                "record_count": 0,
                "pred_span_count": 0,
                "gt_span_count": 0,
                "pred_total_points": 0,
                "gt_total_points": 0,
                "any_overlap_pred_count": 0,
                "any_overlap_gt_count": 0,
                "any_overlap_pred_ratio": 0.0,
                "any_overlap_gt_ratio": 0.0,
            }
        }

    metric_keys = [key for key in span_eval_records[0].keys() if key != "coverage_summary"]
    aggregated: Dict[str, Any] = {}

    coverage_pred_count = 0
    coverage_gt_count = 0
    coverage_pred_points = 0
    coverage_gt_points = 0
    coverage_any_pred = 0
    coverage_any_gt = 0

    for record in span_eval_records:
        coverage = record.get("coverage_summary", {}) or {}
        coverage_pred_count += int(coverage.get("pred_span_count", 0))
        coverage_gt_count += int(coverage.get("gt_span_count", 0))
        coverage_pred_points += int(coverage.get("pred_total_points", 0))
        coverage_gt_points += int(coverage.get("gt_total_points", 0))
        coverage_any_pred += int(coverage.get("any_overlap_pred_count", 0))
        coverage_any_gt += int(coverage.get("any_overlap_gt_count", 0))

    aggregated["coverage_summary"] = {
        "record_count": int(len(span_eval_records)),
        "pred_span_count": int(coverage_pred_count),
        "gt_span_count": int(coverage_gt_count),
        "pred_total_points": int(coverage_pred_points),
        "gt_total_points": int(coverage_gt_points),
        "any_overlap_pred_count": int(coverage_any_pred),
        "any_overlap_gt_count": int(coverage_any_gt),
        "any_overlap_pred_ratio": round(_safe_ratio(coverage_any_pred, coverage_pred_count), 6),
        "any_overlap_gt_ratio": round(_safe_ratio(coverage_any_gt, coverage_gt_count), 6),
    }

    for key in metric_keys:
        total_tp = total_fp = total_fn = 0
        macro_precision = macro_recall = macro_f1 = 0.0
        for record in span_eval_records:
            metric = record.get(key, {}) or {}
            total_tp += int(metric.get("tp", 0))
            total_fp += int(metric.get("fp", 0))
            total_fn += int(metric.get("fn", 0))
            macro_precision += float(metric.get("precision", 0.0))
            macro_recall += float(metric.get("recall", 0.0))
            macro_f1 += float(metric.get("f1", 0.0))

        micro_prf = _compute_precision_recall_f1(total_tp, total_fp, total_fn)
        aggregated[key] = {
            "match_mode": DEFAULT_SPAN_MATCH_MODE,
            "min_iou": float((span_eval_records[0].get(key, {}) or {}).get("min_iou", 0.0)),
            "micro_tp": int(total_tp),
            "micro_fp": int(total_fp),
            "micro_fn": int(total_fn),
            "micro_precision": micro_prf["precision"],
            "micro_recall": micro_prf["recall"],
            "micro_f1": micro_prf["f1"],
            "macro_precision": round(macro_precision / len(span_eval_records), 6),
            "macro_recall": round(macro_recall / len(span_eval_records), 6),
            "macro_f1": round(macro_f1 / len(span_eval_records), 6),
        }

    return aggregated
