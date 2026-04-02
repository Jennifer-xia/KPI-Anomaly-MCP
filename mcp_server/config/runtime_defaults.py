from __future__ import annotations

DEFAULT_SAMPLING_INTERVAL_SEC: float = 60.0
DEFAULT_LOCAL_TIMEZONE_NAME: str = "Asia/Shanghai"
DEFAULT_DAY_SLOT_COUNT: int = 1440
DEFAULT_WINDOW_POINTS: int = 120
DEFAULT_STEP_POINTS: int = 120
DEFAULT_MIN_PREDICTED_SPAN_POINTS: int = 5
DEFAULT_SPAN_MATCH_MODE: str = "one_to_one_max_cardinality"
DEFAULT_SPAN_IOU_THRESHOLDS: tuple[float, ...] = (0.1, 0.3, 0.5)


def points_to_seconds(points: int, sampling_interval_sec: float = DEFAULT_SAMPLING_INTERVAL_SEC) -> float:
    return float(points) * float(sampling_interval_sec)
