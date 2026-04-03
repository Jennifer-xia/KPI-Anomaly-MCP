from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

NUM_DIMS = 38
WINDOW_POINTS = 120
MIN_CONTIGUOUS_POINTS_FOR_WINDOW_POSITIVE = 3

DEFAULT_INTERPRETATION_ROOT = Path(r"D:\AIOps\OmniAnomaly-master\ServerMachineDataset")
DEFAULT_TEST_LABEL_TXT_ROOT = Path(r"D:\AIOps\OmniAnomaly-master\ServerMachineDataset\test_label")
DEFAULT_TEST_LABEL_NPY_ROOT = Path(r"D:\AIOps\CSTCloudOps\datasets-main\MTS\SMD")
DEFAULT_OUTPUT_ROOT = Path(r"D:\AIOps\mcp")

DEFAULT_MACHINE_CONFIGS: Dict[str, Dict[str, List[int]]] = {
    "machine-2-2": {"selected_dims_1based": [12]},
    "machine-1-3": {"selected_dims_1based": [12, 15]},
    "machine-3-2": {"selected_dims_1based": [9, 14]},
    "machine-3-6": {"selected_dims_1based": [10]},
}


def _parse_int_csv(raw: str) -> List[int]:
    raw = (raw or "").strip()
    if not raw:
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _extract_spans_from_binary(labels_1d: np.ndarray) -> List[List[int]]:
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


def _longest_contiguous_run(labels_1d: np.ndarray) -> int:
    arr = np.asarray(labels_1d, dtype=np.int32).reshape(-1)
    best = 0
    cur = 0
    for v in arr.tolist():
        if int(v) == 1:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return int(best)


def _window_positive_scheme_b(labels_1d: np.ndarray, min_run_points: int = MIN_CONTIGUOUS_POINTS_FOR_WINDOW_POSITIVE) -> int:
    return int(_longest_contiguous_run(labels_1d) >= int(min_run_points))


def _parse_interpretation_events(interpretation_label_path: Path) -> List[Dict[str, object]]:
    if not interpretation_label_path.exists():
        alt = interpretation_label_path.parent / "interpretation_label" / interpretation_label_path.name
        if alt.exists():
            interpretation_label_path = alt
        else:
            raise FileNotFoundError(f"找不到 interpretation_label 文件: {interpretation_label_path}")

    events: List[Dict[str, object]] = []
    with interpretation_label_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                time_part, dims_part = line.split(":")
                start_str, end_str = time_part.split("-")
                dims_1based = [int(x.strip()) for x in dims_part.split(",") if x.strip()]
            except Exception as exc:
                raise ValueError(f"interpretation_label 解析失败，line={line_idx}, content={line!r}, error={exc}") from exc

            dims_0based = [d - 1 for d in dims_1based]
            events.append(
                {
                    "line_idx": int(line_idx),
                    "raw_line": line,
                    "start": int(start_str),
                    "end": int(end_str),
                    "dims_1based": dims_1based,
                    "dims_0based": dims_0based,
                }
            )
    return events


def _load_binary_labels_from_txt(txt_path: Path) -> Optional[np.ndarray]:
    if not txt_path.exists():
        return None
    raw = txt_path.read_text(encoding="utf-8").strip().splitlines()
    vals: List[int] = []
    for line in raw:
        s = line.strip()
        if not s:
            continue
        vals.append(int(float(s)))
    return np.asarray(vals, dtype=np.int32)


def _load_binary_labels_from_npy(npy_path: Path) -> Optional[np.ndarray]:
    if not npy_path.exists():
        return None
    return np.asarray(np.load(npy_path), dtype=np.int32).reshape(-1)


def _load_and_validate_overall_labels(
    test_label_txt_path: Path,
    test_label_npy_path: Path,
) -> Tuple[np.ndarray, Dict[str, object]]:
    overall_from_txt = _load_binary_labels_from_txt(test_label_txt_path)
    overall_from_npy = _load_binary_labels_from_npy(test_label_npy_path)

    txt_exists = overall_from_txt is not None
    npy_exists = overall_from_npy is not None

    if not txt_exists and not npy_exists:
        raise FileNotFoundError(
            f"overall test_label 缺失：txt={test_label_txt_path}, npy={test_label_npy_path}"
        )

    if txt_exists and npy_exists:
        if overall_from_txt.shape != overall_from_npy.shape:
            raise ValueError(
                f"overall txt/npy 长度不一致: txt={overall_from_txt.shape}, npy={overall_from_npy.shape}"
            )
        mismatch = np.where(overall_from_txt != overall_from_npy)[0]
        if mismatch.size > 0:
            preview = mismatch[:20].tolist()
            raise ValueError(
                "overall txt/npy 标签值不一致，无法可靠继续。"
                f"前 20 个 mismatch 索引: {preview}"
            )
        overall = overall_from_npy
        source_mode = "txt_and_npy_consistent"
    elif npy_exists:
        overall = overall_from_npy
        source_mode = "npy_only"
    else:
        overall = overall_from_txt  # type: ignore[assignment]
        source_mode = "txt_only"

    validation = {
        "source_mode": source_mode,
        "txt_path": str(test_label_txt_path),
        "npy_path": str(test_label_npy_path),
        "total_points": int(overall.shape[0]),
        "overall_positive_points": int(np.sum(overall)),
        "overall_positive_spans": _extract_spans_from_binary(overall),
        "txt_exists": bool(txt_exists),
        "npy_exists": bool(npy_exists),
    }
    return overall, validation


def _build_selected_label_38d(
    total_points: int,
    interpretation_events: List[Dict[str, object]],
    selected_dims_1based: List[int],
) -> Tuple[np.ndarray, Dict[str, object]]:
    label_38d = np.zeros((total_points, NUM_DIMS), dtype=np.int32)
    selected_dims_0based = {d - 1 for d in selected_dims_1based}

    stats = {
        "events_total": int(len(interpretation_events)),
        "events_touching_selected_dims": 0,
        "events_skipped_no_selected_dims": 0,
        "events_clipped_to_dataset_boundary": 0,
        "boundary_clip_records": [],
    }

    for event in interpretation_events:
        raw_start = int(event["start"])
        raw_end = int(event["end"])
        dims_0based = [int(d) for d in event["dims_0based"] if int(d) in selected_dims_0based]

        if not dims_0based:
            stats["events_skipped_no_selected_dims"] += 1
            continue

        stats["events_touching_selected_dims"] += 1
        start = max(0, raw_start)
        end = min(total_points - 1, raw_end)
        if end < 0 or start >= total_points or end < start:
            continue

        if start != raw_start or end != raw_end:
            stats["events_clipped_to_dataset_boundary"] += 1
            if len(stats["boundary_clip_records"]) < 20:
                stats["boundary_clip_records"].append(
                    {
                        "line_idx": int(event["line_idx"]),
                        "raw_span": [raw_start, raw_end],
                        "clipped_span": [start, end],
                    }
                )

        label_38d[start : end + 1, dims_0based] = 1

    return label_38d, stats


def _enforce_overall_temporal_authority(
    label_38d: np.ndarray,
    overall_labels_1d: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, object]]:
    aligned = np.asarray(label_38d, dtype=np.int32).copy()
    overall = np.asarray(overall_labels_1d, dtype=np.int32).reshape(-1)
    if aligned.shape[0] != overall.shape[0]:
        raise ValueError(
            f"label_38d 与 overall_labels_1d 长度不一致: {aligned.shape[0]} vs {overall.shape[0]}"
        )

    outside_global_indices = np.where(np.any(aligned == 1, axis=1) & (overall == 0))[0]
    correction = {
        "overall_is_temporal_authority": True,
        "outside_positive_points_before_correction": int(outside_global_indices.size),
        "outside_positive_indices_preview": outside_global_indices[:20].tolist(),
        "correction_applied": bool(outside_global_indices.size > 0),
    }
    if outside_global_indices.size > 0:
        aligned[overall == 0, :] = 0

    selected_point_after = np.any(aligned == 1, axis=1).astype(np.int32)
    residual_invalid = np.where((selected_point_after == 1) & (overall == 0))[0]
    correction["outside_positive_points_after_correction"] = int(residual_invalid.size)
    correction["post_correction_subset_valid"] = bool(residual_invalid.size == 0)
    return aligned, correction


def _aggregate_point_labels_to_window_labels_scheme_b(
    labels_1d: np.ndarray,
    window_points: int,
    min_run_points: int = MIN_CONTIGUOUS_POINTS_FOR_WINDOW_POSITIVE,
) -> Tuple[np.ndarray, Dict[str, int]]:
    arr = np.asarray(labels_1d, dtype=np.int32).reshape(-1)
    if window_points <= 0:
        raise ValueError("window_points 必须 > 0")

    num_complete_windows = int(arr.shape[0] // window_points)
    usable_points = num_complete_windows * window_points
    if num_complete_windows <= 0:
        raise ValueError(
            f"点数不足以构成一个完整窗口: total_points={arr.shape[0]}, window_points={window_points}"
        )

    out = np.zeros((num_complete_windows, 1), dtype=np.int32)
    usable_arr = arr[:usable_points]
    for w in range(num_complete_windows):
        start = w * window_points
        end = start + window_points
        out[w, 0] = _window_positive_scheme_b(usable_arr[start:end], min_run_points=min_run_points)

    meta = {
        "num_complete_windows": int(num_complete_windows),
        "usable_points": int(usable_points),
        "dropped_tail_points": int(arr.shape[0] - usable_points),
        "min_contiguous_points_for_window_positive": int(min_run_points),
    }
    return out, meta


def _aggregate_label_38d_to_per_dim_window_labels_scheme_b(
    label_38d: np.ndarray,
    window_points: int,
    min_run_points: int = MIN_CONTIGUOUS_POINTS_FOR_WINDOW_POSITIVE,
) -> Tuple[np.ndarray, Dict[str, int]]:
    arr = np.asarray(label_38d, dtype=np.int32)
    num_complete_windows = int(arr.shape[0] // window_points)
    usable_points = num_complete_windows * window_points
    out = np.zeros((num_complete_windows, NUM_DIMS), dtype=np.int32)
    usable = arr[:usable_points]
    for d in range(NUM_DIMS):
        for w in range(num_complete_windows):
            start = w * window_points
            end = start + window_points
            out[w, d] = _window_positive_scheme_b(usable[start:end, d], min_run_points=min_run_points)
    meta = {
        "num_complete_windows": int(num_complete_windows),
        "usable_points": int(usable_points),
        "dropped_tail_points": int(arr.shape[0] - usable_points),
        "min_contiguous_points_for_window_positive": int(min_run_points),
    }
    return out, meta


def _aggregate_selected_label_38d_to_window_labels(
    label_38d: np.ndarray,
    selected_dims_0based: List[int],
    window_points: int,
    min_run_points: int = MIN_CONTIGUOUS_POINTS_FOR_WINDOW_POSITIVE,
) -> Tuple[np.ndarray, Dict[str, int]]:
    per_dim_window_labels, meta = _aggregate_label_38d_to_per_dim_window_labels_scheme_b(
        label_38d=label_38d,
        window_points=window_points,
        min_run_points=min_run_points,
    )
    out = np.zeros((per_dim_window_labels.shape[0], 1), dtype=np.int32)
    for w in range(per_dim_window_labels.shape[0]):
        out[w, 0] = int(np.any(per_dim_window_labels[w, selected_dims_0based] == 1))
    return out, meta


def build_selected_smd_case_labels(
    machine_name: str,
    interpretation_root: Path,
    test_label_txt_root: Path,
    test_label_npy_root: Path,
    output_root: Path,
    selected_dims_1based: List[int],
    window_points: int = WINDOW_POINTS,
    min_run_points_for_window_positive: int = MIN_CONTIGUOUS_POINTS_FOR_WINDOW_POSITIVE,
) -> None:
    if not selected_dims_1based:
        raise ValueError("selected_dims_1based 不能为空")
    for dim in selected_dims_1based:
        if dim < 1 or dim > NUM_DIMS:
            raise ValueError(f"selected_dims_1based 中存在非法维度: {dim}")

    interpretation_label_path = interpretation_root / f"{machine_name}.txt"
    overall_txt_path = test_label_txt_root / f"{machine_name}.txt"
    overall_npy_path = test_label_npy_root / machine_name / "test_label.npy"

    overall_labels_1d, overall_validation = _load_and_validate_overall_labels(
        test_label_txt_path=overall_txt_path,
        test_label_npy_path=overall_npy_path,
    )
    total_points = int(overall_labels_1d.shape[0])

    interpretation_events = _parse_interpretation_events(interpretation_label_path)
    selected_label_38d_raw, raw_build_stats = _build_selected_label_38d(
        total_points=total_points,
        interpretation_events=interpretation_events,
        selected_dims_1based=selected_dims_1based,
    )
    selected_label_38d, correction_stats = _enforce_overall_temporal_authority(
        label_38d=selected_label_38d_raw,
        overall_labels_1d=overall_labels_1d,
    )

    selected_dims_0based = [d - 1 for d in selected_dims_1based]
    selected_point_label_1d = np.any(selected_label_38d[:, selected_dims_0based] == 1, axis=1).astype(np.int32)

    selected_dim_window_label_38d, per_dim_window_meta = _aggregate_label_38d_to_per_dim_window_labels_scheme_b(
        selected_label_38d,
        window_points=window_points,
        min_run_points=min_run_points_for_window_positive,
    )
    selected_window_label_120x1, selected_window_meta = _aggregate_selected_label_38d_to_window_labels(
        label_38d=selected_label_38d,
        selected_dims_0based=selected_dims_0based,
        window_points=window_points,
        min_run_points=min_run_points_for_window_positive,
    )
    overall_window_label_120x1, overall_window_meta = _aggregate_point_labels_to_window_labels_scheme_b(
        overall_labels_1d,
        window_points=window_points,
        min_run_points=min_run_points_for_window_positive,
    )

    machine_output_dir = output_root / machine_name
    machine_output_dir.mkdir(parents=True, exist_ok=True)

    selected_label_38d_path = machine_output_dir / "selected_label_38d.npy"
    selected_point_label_path = machine_output_dir / "selected_point_label_1d.npy"
    selected_dim_window_label_path = machine_output_dir / "selected_dim_window_label_38d.npy"
    selected_window_label_path = machine_output_dir / "selected_window_label_120x1.npy"
    overall_point_label_path = machine_output_dir / "overall_test_label_1d.npy"
    overall_window_label_path = machine_output_dir / "overall_window_label_120x1.npy"
    manifest_path = machine_output_dir / "selected_experiment_manifest.json"

    np.save(selected_label_38d_path, selected_label_38d)
    np.save(selected_point_label_path, selected_point_label_1d)
    np.save(selected_dim_window_label_path, selected_dim_window_label_38d)
    np.save(selected_window_label_path, selected_window_label_120x1)
    np.save(overall_point_label_path, overall_labels_1d)
    np.save(overall_window_label_path, overall_window_label_120x1)

    per_dim_positive_window_counts = {
        f"dim_{d}": int(np.sum(selected_dim_window_label_38d[:, d - 1])) for d in selected_dims_1based
    }

    manifest = {
        "machine_name": machine_name,
        "selected_dims_1based": [int(x) for x in selected_dims_1based],
        "selected_dims_0based": [int(x - 1) for x in selected_dims_1based],
        "window_points": int(window_points),
        "num_dims": int(NUM_DIMS),
        "num_time_steps": int(total_points),
        "num_complete_windows": int(selected_window_meta["num_complete_windows"]),
        "dropped_tail_points": int(selected_window_meta["dropped_tail_points"]),
        "min_contiguous_points_for_window_positive": int(min_run_points_for_window_positive),
        "paths": {
            "interpretation_label": str(interpretation_label_path),
            "overall_test_label_txt": str(overall_txt_path),
            "overall_test_label_npy": str(overall_npy_path),
            "output_root": str(machine_output_dir),
        },
        "validation": {
            "overall_source_validation": overall_validation,
            "raw_build_stats": raw_build_stats,
            "temporal_authority_correction": correction_stats,
            "selected_point_positive_points": int(np.sum(selected_point_label_1d)),
            "selected_point_positive_spans": _extract_spans_from_binary(selected_point_label_1d),
            "selected_window_positive_windows": int(np.sum(selected_window_label_120x1)),
            "selected_dim_positive_window_counts": per_dim_positive_window_counts,
            "overall_window_positive_windows": int(np.sum(overall_window_label_120x1)),
        },
        "outputs": {
            "selected_label_38d": str(selected_label_38d_path),
            "selected_point_label_1d": str(selected_point_label_path),
            "selected_dim_window_label_38d": str(selected_dim_window_label_path),
            "selected_window_label_120x1": str(selected_window_label_path),
            "overall_test_label_1d": str(overall_point_label_path),
            "overall_window_label_120x1": str(overall_window_label_path),
        },
        "label_definition": {
            "selected_label_38d": "interpretation_label 提供维度归因，overall test_label 提供时间真值；若 interpretation 超出 overall，则按 overall 裁剪。",
            "selected_point_label_1d": "选中维度逐点 OR 聚合，仅用于追踪点级覆盖，不作为论文窗口级 GT。",
            "selected_dim_window_label_38d": "严格方案B：对每个维度分别聚合为窗口级标签。窗口内该维度存在连续异常段长度 >= 3，则该维度在该窗口记为 1。",
            "selected_window_label_120x1": "严格方案B：窗口内只要存在任一 selected dimension 的连续异常段长度 >= 3，则该窗口记为 1。",
            "overall_window_label_120x1": "对 overall test_label 同样按严格方案B聚合，用于 machine-level 对照。",
        },
    }

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"✅ machine={machine_name}")
    print(f"   - selected_label_38d.npy 已保存: {selected_label_38d_path}")
    print(f"   - selected_point_label_1d.npy 已保存: {selected_point_label_path}")
    print(f"   - selected_dim_window_label_38d.npy 已保存: {selected_dim_window_label_path}")
    print(f"   - selected_window_label_120x1.npy 已保存: {selected_window_label_path}")
    print(f"   - overall_test_label_1d.npy 已保存: {overall_point_label_path}")
    print(f"   - overall_window_label_120x1.npy 已保存: {overall_window_label_path}")
    if correction_stats["correction_applied"]:
        print(
            "   - 已自动裁剪 interpretation 与 overall 的边界差异，修正点数: "
            f"{correction_stats['outside_positive_points_before_correction']}"
        )
    print(f"   - selected_experiment_manifest.json 已保存: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build selected-dimension SMD labels for the paper-ready strict scheme B experiment.")
    parser.add_argument("--machine", type=str, default=None, help="只生成单台机器，例如 machine-2-2")
    parser.add_argument("--selected-dims", type=str, default="", help="覆盖默认 selected dims，例如 12,15")
    parser.add_argument("--interpretation-root", type=str, default=str(DEFAULT_INTERPRETATION_ROOT))
    parser.add_argument("--test-label-txt-root", type=str, default=str(DEFAULT_TEST_LABEL_TXT_ROOT))
    parser.add_argument("--test-label-npy-root", type=str, default=str(DEFAULT_TEST_LABEL_NPY_ROOT))
    parser.add_argument("--output-root", type=str, default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--window-points", type=int, default=WINDOW_POINTS)
    parser.add_argument("--min-run-points", type=int, default=MIN_CONTIGUOUS_POINTS_FOR_WINDOW_POSITIVE)
    args = parser.parse_args()

    interpretation_root = Path(args.interpretation_root)
    test_label_txt_root = Path(args.test_label_txt_root)
    test_label_npy_root = Path(args.test_label_npy_root)
    output_root = Path(args.output_root)

    selected_dims_override = _parse_int_csv(args.selected_dims)
    if args.machine:
        cfg = DEFAULT_MACHINE_CONFIGS.get(args.machine, {})
        selected_dims_1based = selected_dims_override or cfg.get("selected_dims_1based", [])
        if not selected_dims_1based:
            raise ValueError(
                f"machine={args.machine} 未提供默认 selected dims，请通过 --selected-dims 显式指定。"
            )
        build_selected_smd_case_labels(
            machine_name=args.machine,
            interpretation_root=interpretation_root,
            test_label_txt_root=test_label_txt_root,
            test_label_npy_root=test_label_npy_root,
            output_root=output_root,
            selected_dims_1based=selected_dims_1based,
            window_points=int(args.window_points),
            min_run_points_for_window_positive=int(args.min_run_points),
        )
    else:
        for machine_name, cfg in DEFAULT_MACHINE_CONFIGS.items():
            build_selected_smd_case_labels(
                machine_name=machine_name,
                interpretation_root=interpretation_root,
                test_label_txt_root=test_label_txt_root,
                test_label_npy_root=test_label_npy_root,
                output_root=output_root,
                selected_dims_1based=list(cfg["selected_dims_1based"]),
                window_points=int(args.window_points),
                min_run_points_for_window_positive=int(args.min_run_points),
            )


if __name__ == "__main__":
    main()
