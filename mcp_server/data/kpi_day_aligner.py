from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import numpy as np

from mcp_server.config.runtime_defaults import (
    DEFAULT_DAY_SLOT_COUNT,
    DEFAULT_LOCAL_TIMEZONE_NAME,
    DEFAULT_SAMPLING_INTERVAL_SEC,
)
from mcp_server.data.kpi_day_reader import RawKpiDayRecord


@dataclass(frozen=True)
class AlignedKpiDayRecord:
    series_id: str
    date: str
    source_csv_path: str
    sampling_interval_sec: int
    expected_day_slot_count: int
    timestamps_ms_aligned: np.ndarray
    values_aligned_raw: np.ndarray
    point_labels_aligned: np.ndarray
    gt_eval_mask: np.ndarray
    observed_mask: np.ndarray
    imputed_mask: np.ndarray


def _day_start_epoch_sec(date_str: str) -> int:
    day = date.fromisoformat(date_str)
    dt = datetime.combine(day, time.min, tzinfo=ZoneInfo(DEFAULT_LOCAL_TIMEZONE_NAME))
    return int(dt.timestamp())


def build_day_expected_timestamps_ms(
    date_str: str,
    sampling_interval_sec: int = int(DEFAULT_SAMPLING_INTERVAL_SEC),
    day_slot_count: int = DEFAULT_DAY_SLOT_COUNT,
) -> np.ndarray:
    start_sec = _day_start_epoch_sec(date_str)
    timestamps_sec = np.arange(day_slot_count, dtype=np.int64) * int(sampling_interval_sec) + start_sec
    return timestamps_sec * 1000


def align_kpi_day_record(
    raw_record: RawKpiDayRecord,
    sampling_interval_sec: int = int(DEFAULT_SAMPLING_INTERVAL_SEC),
    day_slot_count: int = DEFAULT_DAY_SLOT_COUNT,
) -> AlignedKpiDayRecord:
    start_sec = _day_start_epoch_sec(raw_record.date)
    timestamps_ms_aligned = build_day_expected_timestamps_ms(
        raw_record.date,
        sampling_interval_sec=sampling_interval_sec,
        day_slot_count=day_slot_count,
    )

    values_aligned_raw = np.full((day_slot_count,), np.nan, dtype=float)
    point_labels_aligned = np.zeros((day_slot_count,), dtype=np.int32)
    gt_eval_mask = np.zeros((day_slot_count,), dtype=np.int32)
    observed_mask = np.zeros((day_slot_count,), dtype=np.int32)

    for ts_sec, value, label in zip(
        raw_record.timestamps_sec.tolist(),
        raw_record.values.tolist(),
        raw_record.point_labels.tolist(),
    ):
        offset = int(ts_sec) - start_sec
        if offset < 0:
            raise ValueError(
                f"Timestamp {ts_sec} is earlier than day start {start_sec} for {raw_record.source_csv_path}"
            )
        if offset % int(sampling_interval_sec) != 0:
            raise ValueError(
                f"Timestamp {ts_sec} is off the expected {sampling_interval_sec}s grid for {raw_record.source_csv_path}"
            )

        slot_idx = offset // int(sampling_interval_sec)
        if slot_idx < 0 or slot_idx >= day_slot_count:
            raise ValueError(
                f"Timestamp {ts_sec} maps to slot {slot_idx}, outside [0, {day_slot_count - 1}] "
                f"for {raw_record.source_csv_path}"
            )

        if np.isnan(float(value)):
            continue

        values_aligned_raw[slot_idx] = float(value)
        point_labels_aligned[slot_idx] = int(label)
        gt_eval_mask[slot_idx] = 1
        observed_mask[slot_idx] = 1

    imputed_mask = 1 - observed_mask

    return AlignedKpiDayRecord(
        series_id=raw_record.series_id,
        date=raw_record.date,
        source_csv_path=raw_record.source_csv_path,
        sampling_interval_sec=int(sampling_interval_sec),
        expected_day_slot_count=int(day_slot_count),
        timestamps_ms_aligned=timestamps_ms_aligned,
        values_aligned_raw=values_aligned_raw,
        point_labels_aligned=point_labels_aligned,
        gt_eval_mask=gt_eval_mask,
        observed_mask=observed_mask,
        imputed_mask=imputed_mask,
    )
