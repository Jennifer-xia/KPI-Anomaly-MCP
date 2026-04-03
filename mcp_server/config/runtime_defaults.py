from __future__ import annotations

DEFAULT_SAMPLING_INTERVAL_SEC: float = 5.0
DEFAULT_WINDOW_POINTS: int = 120
DEFAULT_STEP_POINTS: int = 60


def points_to_seconds(points: int, sampling_interval_sec: float = DEFAULT_SAMPLING_INTERVAL_SEC) -> float:
    return float(points) * float(sampling_interval_sec)