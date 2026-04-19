from __future__ import annotations

import math

import numpy as np
import pytest

from mcp_server import server


def _timestamps(length: int) -> list[int]:
    return [idx * 60_000 for idx in range(length)]


def _has_overlap(events: list[dict], left: int, right: int) -> bool:
    for event in events:
        span = ((event or {}).get("span") or {})
        start = int(span.get("start", -1))
        end = int(span.get("end", -1))
        if start < 0 or end <= start:
            continue
        if max(start, left) < min(end, right + 1):
            return True
    return False


def test_detect_zscore_finds_clear_spike_fragment() -> None:
    series = np.zeros((120, 1), dtype=float)
    series[50:53, 0] = 12.0

    result = server.detect_zscore(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"]
    assert result["events"][0]["event_type"] == "point_extreme"
    assert _has_overlap(result["events"], 50, 52)


def test_detect_zscore_rejects_nan_input() -> None:
    series = np.zeros((120, 1), dtype=float)
    series[10, 0] = np.nan

    with pytest.raises(ValueError, match="does not accept NaN"):
        server.detect_zscore(X=series.tolist(), timestamps_ms=_timestamps(120))


def test_detect_zscore_stays_quiet_on_smooth_trend() -> None:
    series = np.linspace(0.0, 5.0, 120).reshape(-1, 1)

    result = server.detect_zscore(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"] == []


def test_detect_mean_shift_finds_sustained_shift_fragment() -> None:
    series = np.zeros((120, 1), dtype=float)
    series[60:, 0] = 6.0

    result = server.detect_mean_shift(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"]
    assert result["events"][0]["event_type"] == "sustained_segment"
    assert _has_overlap(result["events"], 60, 100)


def test_detect_mean_shift_rejects_nan_input() -> None:
    series = np.zeros((120, 1), dtype=float)
    series[10, 0] = np.nan

    with pytest.raises(ValueError, match="does not accept NaN"):
        server.detect_mean_shift(X=series.tolist(), timestamps_ms=_timestamps(120))


def test_detect_mean_shift_stays_quiet_on_smooth_trend() -> None:
    series = np.linspace(0.0, 5.0, 120).reshape(-1, 1)

    result = server.detect_mean_shift(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"] == []


def test_detect_matrix_profile_finds_compact_pattern_break() -> None:
    base = np.zeros((120, 1), dtype=float)
    base[48:60, 0] = np.array([0.0, 10.0, 0.0, -10.0] * 3, dtype=float)

    result = server.detect_matrix_profile(X=base.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"]
    assert result["events"][0]["event_type"] == "pattern_break"
    assert _has_overlap(result["events"], 48, 59)


def test_detect_matrix_profile_stays_quiet_on_regular_sine_window() -> None:
    series = np.sin(np.linspace(0.0, 6.0 * np.pi, 120)).reshape(-1, 1)

    result = server.detect_matrix_profile(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"] == []


def test_detect_ruptures_finds_change_anchor_near_step() -> None:
    series = np.zeros((120, 1), dtype=float)
    series[60:, 0] = 5.0

    result = server.detect_ruptures(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"]
    assert result["events"][0]["event_type"] == "change_anchor"
    assert _has_overlap(result["events"], 58, 70)


def test_detect_ruptures_stays_quiet_on_monotonic_trend() -> None:
    series = np.linspace(0.0, 5.0, 120).reshape(-1, 1)

    result = server.detect_ruptures(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"] == []


def test_detect_ruptures_stays_quiet_on_regular_sine_window() -> None:
    series = np.sin(np.linspace(0.0, 6.0 * np.pi, 120)).reshape(-1, 1)

    result = server.detect_ruptures(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"] == []


@pytest.mark.skipif(pytest.importorskip("prophet", reason="prophet package is unavailable") is None, reason="prophet package is unavailable")
def test_detect_prophet_finds_contextual_residual_segment() -> None:
    trend = np.linspace(0.0, 8.0, 120)
    series = trend.reshape(-1, 1)
    series[50:65, 0] += 8.0

    result = server.detect_prophet(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"]
    assert result["events"][0]["event_type"] == "forecast_residual_segment"
    assert _has_overlap(result["events"], 50, 64)
