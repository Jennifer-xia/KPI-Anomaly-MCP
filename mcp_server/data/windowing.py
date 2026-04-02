from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

from mcp_server.config.runtime_defaults import DEFAULT_STEP_POINTS, DEFAULT_WINDOW_POINTS
from mcp_server.data.kpi_day_aligner import AlignedKpiDayRecord


@dataclass(frozen=True)
class AlignedKpiWindow:
    series_id: str
    date: str
    source_csv_path: str
    window_idx: int
    start_slot: int
    end_slot_exclusive: int
    timestamps_ms: np.ndarray
    values_raw: np.ndarray
    point_labels: np.ndarray
    gt_eval_mask: np.ndarray
    observed_mask: np.ndarray
    imputed_mask: np.ndarray


def iter_aligned_day_windows(
    aligned_record: AlignedKpiDayRecord,
    window_points: int = DEFAULT_WINDOW_POINTS,
    step_points: int = DEFAULT_STEP_POINTS,
) -> Iterator[AlignedKpiWindow]:
    if window_points <= 0 or step_points <= 0:
        raise ValueError("window_points and step_points must both be > 0")

    total_points = int(aligned_record.expected_day_slot_count)
    for window_idx, start in enumerate(range(0, total_points - window_points + 1, step_points)):
        end = start + window_points
        yield AlignedKpiWindow(
            series_id=aligned_record.series_id,
            date=aligned_record.date,
            source_csv_path=aligned_record.source_csv_path,
            window_idx=window_idx,
            start_slot=start,
            end_slot_exclusive=end,
            timestamps_ms=aligned_record.timestamps_ms_aligned[start:end].copy(),
            values_raw=aligned_record.values_aligned_raw[start:end].copy(),
            point_labels=aligned_record.point_labels_aligned[start:end].copy(),
            gt_eval_mask=aligned_record.gt_eval_mask[start:end].copy(),
            observed_mask=aligned_record.observed_mask[start:end].copy(),
            imputed_mask=aligned_record.imputed_mask[start:end].copy(),
        )
