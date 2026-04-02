from __future__ import annotations

from pathlib import Path
from typing import List, Tuple
from typing_extensions import TypedDict


DEFAULT_KPI_DAY_ROOT = Path(
    r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s"
)


class SelectedSeriesDay(TypedDict):
    series_id: str
    date: str
    input_csv_path: str


SELECTED_SERIES_DAY_PAIRS: List[Tuple[str, str]] = [
    ("02e99bd4f6cfb33f", "2017-05-11"),
    ("09513ae3e75778a3", "2017-05-25"),
    ("18fbb1d5a5dc099d", "2017-06-28"),
    ("1c35dbf57f55f5e4", "2017-07-26"),
    ("40e25005ff8992bd", "2017-06-07"),
    ("71595dd7171f4540", "2017-06-01"),
    ("7c189dd36f048a6c", "2017-04-14"),
    ("88cf3a776ba00e7c", "2017-05-04"),
    ("8bef9af9a922e0b3", "2017-04-14"),
    ("8c892e5525f3e491", "2017-06-06"),
    ("9bd90500bfd11edb", "2017-05-04"),
    ("9ee5879409dccef9", "2017-05-19"),
    ("a40b1df87e3f1c87", "2017-04-14"),
    ("a5bf5d65261d859a", "2017-07-20"),
    ("affb01ca2b4f0b45", "2017-04-14"),
    ("c58bfcbacb2822d1", "2017-07-14"),
    ("cff6d3c01e6a6bfa", "2017-06-01"),
    ("da403e4e3f87c9e0", "2017-06-28"),
    ("e0770391decc44ce", "2017-06-06"),
]


def build_selected_series_days(dataset_root: Path = DEFAULT_KPI_DAY_ROOT) -> List[SelectedSeriesDay]:
    out: List[SelectedSeriesDay] = []
    for series_id, date in SELECTED_SERIES_DAY_PAIRS:
        csv_path = dataset_root / series_id / f"{date}.csv"
        out.append(
            {
                "series_id": series_id,
                "date": date,
                "input_csv_path": str(csv_path),
            }
        )
    return out
