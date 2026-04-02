from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

from dataset.kpi_selected_days import DEFAULT_KPI_DAY_ROOT, build_selected_series_days


DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "experiment_manifest.json"


def build_experiment_manifest(
    dataset_root: Path = DEFAULT_KPI_DAY_ROOT,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    selected_series_days = build_selected_series_days(dataset_root)
    missing_paths: List[str] = []
    for item in selected_series_days:
        if not Path(item["input_csv_path"]).exists():
            missing_paths.append(item["input_csv_path"])

    if missing_paths:
        raise FileNotFoundError("Missing KPI day csv files:\n" + "\n".join(missing_paths))

    payload: Dict[str, object] = {
        "experiment_id": "kpi19_daylevel_v1",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_name": "KPI-Anomaly-Detection",
        "dataset_root": str(dataset_root),
        "local_timezone_name": "Asia/Shanghai",
        "sampling_interval_sec": 60,
        "expected_day_slot_count": 1440,
        "window_points": 120,
        "step_points": 120,
        "prediction_output": "anomalous_spans",
        "prediction_span_index_mode": "window_local_closed_interval",
        "prediction_min_span_points": 5,
        "primary_eval_level": "point",
        "secondary_eval_level": "span",
        "span_match_mode": "one_to_one_max_cardinality",
        "span_iou_thresholds": [0.1, 0.3, 0.5],
        "label_visible_to_llm": False,
        "selected_series_days": selected_series_days,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the KPI experiment manifest.")
    parser.add_argument("--dataset-root", type=str, default=str(DEFAULT_KPI_DAY_ROOT))
    parser.add_argument("--output-path", type=str, default=str(DEFAULT_OUTPUT_PATH))
    args = parser.parse_args()

    output_path = build_experiment_manifest(
        dataset_root=Path(args.dataset_root),
        output_path=Path(args.output_path),
    )
    print(output_path)


if __name__ == "__main__":
    main()
