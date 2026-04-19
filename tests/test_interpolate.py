from __future__ import annotations

import math

from mcp_server.tools.preprocess.interpolate import pre_resample


def test_pre_resample_interpolates_interior_and_edge_fills_short_boundary_gaps() -> None:
    result = pre_resample(
        timestamps_ms=[120_000, 240_000],
        values=[[10.0], [30.0]],
        target_interval_sec=60.0,
        target_timestamps_ms=[0, 60_000, 120_000, 180_000, 240_000, 300_000],
        max_gap_sec=300.0,
        edge_fill_max_missing_points=5,
    )

    values = [row[0] for row in result["X"]]
    assert values == [10.0, 10.0, 10.0, 20.0, 30.0, 30.0]
    assert result["meta"]["used_explicit_target_timestamps"] is True
    assert result["meta"]["remaining_nan_points"] == 0


def test_pre_resample_keeps_large_interior_gap_as_nan() -> None:
    result = pre_resample(
        timestamps_ms=[0, 360_000],
        values=[[0.0], [6.0]],
        target_interval_sec=60.0,
        target_timestamps_ms=[0, 60_000, 120_000, 180_000, 240_000, 300_000, 360_000],
        max_gap_sec=300.0,
        edge_fill_max_missing_points=5,
    )

    values = [row[0] for row in result["X"]]
    assert values[0] == 0.0
    assert values[-1] == 6.0
    assert all(math.isnan(v) for v in values[1:-1])
    assert result["meta"]["remaining_nan_points"] == 5


def test_pre_resample_keeps_long_boundary_gap_as_nan() -> None:
    result = pre_resample(
        timestamps_ms=[360_000, 420_000],
        values=[[10.0], [11.0]],
        target_interval_sec=60.0,
        target_timestamps_ms=[0, 60_000, 120_000, 180_000, 240_000, 300_000, 360_000, 420_000],
        max_gap_sec=300.0,
        edge_fill_max_missing_points=5,
    )

    values = [row[0] for row in result["X"]]
    assert all(math.isnan(v) for v in values[:6])
    assert values[6:] == [10.0, 11.0]
