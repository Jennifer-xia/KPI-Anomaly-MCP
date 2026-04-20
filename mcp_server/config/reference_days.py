from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional


REFERENCE_CSV_BY_KPI: Dict[str, str] = {
    "02e99bd4f6cfb33f": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\02e99bd4f6cfb33f\2017-05-10.csv",
    "09513ae3e75778a3": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\09513ae3e75778a3\2017-07-09.csv",
    "18fbb1d5a5dc099d": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\18fbb1d5a5dc099d\2017-05-07.csv",
    "1c35dbf57f55f5e4": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\1c35dbf57f55f5e4\2017-06-24.csv",
    "40e25005ff8992bd": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\40e25005ff8992bd\2017-07-24.csv",
    "71595dd7171f4540": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\71595dd7171f4540\2017-05-21.csv",
    "7c189dd36f048a6c": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\7c189dd36f048a6c\2017-04-12.csv",
    "88cf3a776ba00e7c": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\88cf3a776ba00e7c\2017-04-29.csv",
    "8bef9af9a922e0b3": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\8bef9af9a922e0b3\2017-05-21.csv",
    "8c892e5525f3e491": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\8c892e5525f3e491\2017-04-04.csv",
    "9bd90500bfd11edb": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\9bd90500bfd11edb\2017-05-02.csv",
    "9ee5879409dccef9": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\9ee5879409dccef9\2017-05-22.csv",
    "a40b1df87e3f1c87": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\a40b1df87e3f1c87\2017-05-06.csv",
    "a5bf5d65261d859a": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\a5bf5d65261d859a\2017-05-08.csv",
    "affb01ca2b4f0b45": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\affb01ca2b4f0b45\2017-05-21.csv",
    "c58bfcbacb2822d1": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\c58bfcbacb2822d1\2017-06-01.csv",
    "cff6d3c01e6a6bfa": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\cff6d3c01e6a6bfa\2017-05-21.csv",
    "da403e4e3f87c9e0": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\da403e4e3f87c9e0\2017-07-07.csv",
    "e0770391decc44ce": r"D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\e0770391decc44ce\2017-04-04.csv",
}

DEFAULT_REFERENCE_OBSERVED_RATIO_THRESHOLD: float = 0.95


def get_reference_csv_for_kpi(kpi_id: str) -> Optional[Path]:
    raw = REFERENCE_CSV_BY_KPI.get(str(kpi_id).strip())
    if not raw:
        return None
    return Path(raw).resolve()

