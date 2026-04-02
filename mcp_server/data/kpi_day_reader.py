from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np


REQUIRED_COLUMNS = ("timestamp", "value", "label", "KPI ID")


@dataclass(frozen=True)
class RawKpiDayRecord:
    series_id: str
    date: str
    source_csv_path: str
    timestamps_sec: np.ndarray
    values: np.ndarray
    point_labels: np.ndarray


def read_kpi_day_csv(csv_path: Path) -> RawKpiDayRecord:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing KPI day csv: {csv_path}")

    timestamps: List[int] = []
    values: List[float] = []
    point_labels: List[int] = []
    series_ids: List[str] = []

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")

        missing_columns = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing_columns:
            raise ValueError(f"CSV missing columns {missing_columns}: {csv_path}")

        for row in reader:
            timestamps.append(int(row["timestamp"]))
            raw_value = str(row["value"]).strip()
            if raw_value == "":
                value = float("nan")
            else:
                try:
                    value = float(raw_value)
                except Exception:
                    value = float("nan")
            values.append(value)
            point_labels.append(int(row["label"]))
            series_ids.append(str(row["KPI ID"]).strip())

    if not timestamps:
        raise ValueError(f"CSV is empty: {csv_path}")

    unique_series_ids = sorted(set(series_ids))
    if len(unique_series_ids) != 1:
        raise ValueError(f"CSV must contain exactly one KPI ID, got {unique_series_ids}: {csv_path}")

    order = np.argsort(np.asarray(timestamps, dtype=np.int64))
    timestamps_arr = np.asarray(timestamps, dtype=np.int64)[order]
    values_arr = np.asarray(values, dtype=float)[order]
    labels_arr = np.asarray(point_labels, dtype=np.int32)[order]

    return RawKpiDayRecord(
        series_id=unique_series_ids[0],
        date=csv_path.stem,
        source_csv_path=str(csv_path),
        timestamps_sec=timestamps_arr,
        values=values_arr,
        point_labels=labels_arr,
    )
