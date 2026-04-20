from __future__ import annotations

import math

import numpy as np
import pytest

from mcp_server import server
from mcp_server.tools.detection.matrix_profile import (
    _is_low_complexity_micro_platform,
    _is_low_complexity_weak_shape,
    _is_non_isolated_rough_segment,
    _is_non_isolated_true_shape,
)
from mcp_server.tools.detection import prophet as prophet_module
from mcp_server.tools.detection.prophet import (
    _apply_strong_core_local_fill,
    _build_local_signed_z_snapshot,
    _recompute_local_signed_z_excluding_top_supports,
    _score_short_band_segment,
    _scan_local_core_segment,
    _should_trigger_core_excluded_scale,
    _should_trigger_stiff,
)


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


@pytest.mark.xfail(
    reason="mean_shift is still biased toward right-side body extraction and misses left-side sustained bodies",
    strict=False,
)
def test_detect_mean_shift_should_eventually_find_left_sustained_body_fragment() -> None:
    series = np.zeros((120, 1), dtype=float)
    series[:60, 0] = 6.0

    result = server.detect_mean_shift(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"]
    assert _has_overlap(result["events"], 0, 59)


def test_detect_mean_shift_rejects_nan_input() -> None:
    series = np.zeros((120, 1), dtype=float)
    series[10, 0] = np.nan

    with pytest.raises(ValueError, match="does not accept NaN"):
        server.detect_mean_shift(X=series.tolist(), timestamps_ms=_timestamps(120))


def test_detect_mean_shift_stays_quiet_on_smooth_trend() -> None:
    series = np.linspace(0.0, 5.0, 120).reshape(-1, 1)

    result = server.detect_mean_shift(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"] == []


def test_detect_mean_shift_stays_quiet_on_isolated_spike() -> None:
    series = np.zeros((120, 1), dtype=float)
    series[50:53, 0] = 12.0

    result = server.detect_mean_shift(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"] == []


@pytest.mark.xfail(
    reason="mean_shift still overfires on plateau-like normal windows with a clean return to baseline",
    strict=False,
)
def test_detect_mean_shift_should_eventually_stay_quiet_on_normal_plateau_shape() -> None:
    series = np.zeros((120, 1), dtype=float)
    series[20:40, 0] = 2.0
    series[40:60, 0] = 4.0
    series[60:80, 0] = 2.0

    result = server.detect_mean_shift(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"] == []


def test_detect_matrix_profile_finds_compact_pattern_break() -> None:
    base = np.zeros((120, 1), dtype=float)
    base[48:60, 0] = np.array([0.0, 10.0, 0.0, -10.0] * 3, dtype=float)

    result = server.detect_matrix_profile(X=base.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"]
    assert result["events"][0]["event_type"] == "pattern_break"
    assert _has_overlap(result["events"], 48, 59)


def test_detect_matrix_profile_finds_moderate_compact_pattern_break() -> None:
    base = np.zeros((120, 1), dtype=float)
    base[48:60, 0] = np.array([0.0, 6.0, 0.0, -6.0] * 3, dtype=float)

    result = server.detect_matrix_profile(X=base.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"]
    assert _has_overlap(result["events"], 48, 59)


def test_detect_matrix_profile_stays_quiet_on_regular_sine_window() -> None:
    series = np.sin(np.linspace(0.0, 6.0 * np.pi, 120)).reshape(-1, 1)

    result = server.detect_matrix_profile(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"] == []


def test_matrix_profile_rejects_low_complexity_weak_shape_cluster() -> None:
    assert _is_low_complexity_weak_shape(
        local_score=2.7,
        segment_peak_z=3.1,
        segment_roughness=0.11,
        cluster_cardinality=2,
        cluster_span_points=1,
    )


def test_matrix_profile_keeps_strong_low_roughness_shape_when_intensity_is_high() -> None:
    assert not _is_low_complexity_weak_shape(
        local_score=3.8,
        segment_peak_z=16.7,
        segment_roughness=0.02,
        cluster_cardinality=3,
        cluster_span_points=6,
    )


def test_matrix_profile_rejects_non_isolated_true_shape() -> None:
    assert _is_non_isolated_true_shape(
        local_score=2.15,
        segment_peak_z=3.4,
        cluster_cardinality=1,
        range_isolation_ratio=0.75,
        energy_isolation_ratio=0.70,
    )


def test_matrix_profile_keeps_more_isolated_true_shape() -> None:
    assert not _is_non_isolated_true_shape(
        local_score=2.20,
        segment_peak_z=3.45,
        cluster_cardinality=1,
        range_isolation_ratio=1.40,
        energy_isolation_ratio=1.20,
    )


def test_matrix_profile_rejects_sparse_low_complexity_micro_platform() -> None:
    assert _is_low_complexity_micro_platform(
        local_score=2.83,
        segment_peak_z=3.03,
        segment_roughness=0.133,
        segment_oscillation=0.357,
        cluster_cardinality=4,
        cluster_span_points=5,
        range_isolation_ratio=0.67,
        energy_isolation_ratio=0.99,
    )


def test_matrix_profile_rejects_weak_micro_step_platform() -> None:
    assert _is_low_complexity_micro_platform(
        local_score=2.58,
        segment_peak_z=5.87,
        segment_roughness=0.083,
        segment_oscillation=0.231,
        cluster_cardinality=2,
        cluster_span_points=3,
        range_isolation_ratio=1.50,
        energy_isolation_ratio=1.54,
    )


def test_matrix_profile_keeps_strong_low_roughness_true_positive_shape() -> None:
    assert not _is_low_complexity_micro_platform(
        local_score=3.75,
        segment_peak_z=16.76,
        segment_roughness=0.02,
        segment_oscillation=0.429,
        cluster_cardinality=3,
        cluster_span_points=6,
        range_isolation_ratio=5.26,
        energy_isolation_ratio=1.98,
    )


def test_matrix_profile_rejects_non_isolated_rough_segment() -> None:
    assert _is_non_isolated_rough_segment(
        local_score=2.46,
        segment_peak_z=4.66,
        segment_roughness=64.73,
        cluster_cardinality=1,
        roughness_isolation_ratio=0.92,
        range_isolation_ratio=0.62,
        energy_isolation_ratio=0.59,
    )


def test_matrix_profile_keeps_more_isolated_rough_true_positive_shape() -> None:
    assert not _is_non_isolated_rough_segment(
        local_score=2.06,
        segment_peak_z=4.68,
        segment_roughness=193.64,
        cluster_cardinality=1,
        roughness_isolation_ratio=1.32,
        range_isolation_ratio=1.32,
        energy_isolation_ratio=1.39,
    )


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


@pytest.mark.skipif(pytest.importorskip("prophet", reason="prophet package is unavailable") is None, reason="prophet package is unavailable")
def test_detect_prophet_bridges_single_point_gap_into_formal_fragment() -> None:
    trend = np.linspace(0.0, 8.0, 120)
    series = trend.reshape(-1, 1)
    series[50:52, 0] += 10.0
    series[53:55, 0] += 10.0

    result = server.detect_prophet(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"]
    assert _has_overlap(result["events"], 50, 54)


@pytest.mark.skipif(pytest.importorskip("prophet", reason="prophet package is unavailable") is None, reason="prophet package is unavailable")
def test_detect_prophet_does_not_merge_alternating_sign_spikes() -> None:
    trend = np.linspace(0.0, 8.0, 120)
    series = trend.reshape(-1, 1)
    series[50, 0] += 10.0
    series[51, 0] -= 10.0
    series[52, 0] += 10.0
    series[53, 0] -= 10.0
    series[54, 0] += 10.0

    result = server.detect_prophet(X=series.tolist(), timestamps_ms=_timestamps(120))

    assert result["events"] == []


def test_prophet_strong_core_local_fill_turns_short_seed_into_local_fragment() -> None:
    seed_mask = np.zeros(120, dtype=bool)
    seed_mask[50] = True
    signed_z = np.zeros(120, dtype=float)
    signed_z[49] = 2.6
    signed_z[50] = 6.0
    signed_z[51] = 2.7

    filled = _apply_strong_core_local_fill(
        seed_mask,
        signed_z,
        positive_side=True,
        min_continuous_points=3,
        strong_core_z_threshold=5.0,
        support_z_threshold=2.0,
        local_radius=3,
        edge_distance=2,
        edge_local_radius=4,
        min_density_ratio=0.6,
        max_filled_segment_length=6,
        opposite_seed_mask=np.zeros(120, dtype=bool),
    )

    assert filled[49:52].tolist() == [True, True, True]


def test_prophet_strong_core_local_fill_requires_strong_core() -> None:
    seed_mask = np.zeros(120, dtype=bool)
    seed_mask[50] = True
    signed_z = np.zeros(120, dtype=float)
    signed_z[49] = 2.6
    signed_z[50] = 4.2
    signed_z[51] = 2.7

    filled = _apply_strong_core_local_fill(
        seed_mask,
        signed_z,
        positive_side=True,
        min_continuous_points=3,
        strong_core_z_threshold=5.0,
        support_z_threshold=2.0,
        local_radius=3,
        edge_distance=2,
        edge_local_radius=4,
        min_density_ratio=0.6,
        max_filled_segment_length=6,
        opposite_seed_mask=np.zeros(120, dtype=bool),
    )

    assert filled[50]
    assert not filled[49]
    assert not filled[51]


def test_prophet_strong_core_local_fill_rejects_sparse_support() -> None:
    seed_mask = np.zeros(120, dtype=bool)
    seed_mask[50] = True
    signed_z = np.zeros(120, dtype=float)
    signed_z[50] = 6.0
    signed_z[52] = 2.8

    filled = _apply_strong_core_local_fill(
        seed_mask,
        signed_z,
        positive_side=True,
        min_continuous_points=3,
        strong_core_z_threshold=5.0,
        support_z_threshold=2.0,
        local_radius=3,
        edge_distance=2,
        edge_local_radius=4,
        min_density_ratio=0.6,
        max_filled_segment_length=6,
        opposite_seed_mask=np.zeros(120, dtype=bool),
    )

    assert filled[50]
    assert not filled[52]


def test_prophet_strong_core_local_fill_rejects_envelope_crossing_opposite_seed() -> None:
    seed_mask = np.zeros(120, dtype=bool)
    seed_mask[50] = True
    signed_z = np.zeros(120, dtype=float)
    signed_z[49] = 2.6
    signed_z[50] = 6.0
    signed_z[51] = 2.7
    opposite_seed_mask = np.zeros(120, dtype=bool)
    opposite_seed_mask[51] = True

    filled = _apply_strong_core_local_fill(
        seed_mask,
        signed_z,
        positive_side=True,
        min_continuous_points=3,
        strong_core_z_threshold=5.0,
        support_z_threshold=2.0,
        local_radius=3,
        edge_distance=2,
        edge_local_radius=4,
        min_density_ratio=0.6,
        max_filled_segment_length=6,
        opposite_seed_mask=opposite_seed_mask,
    )

    assert filled[50]
    assert not filled[49]
    assert not filled[51]


def test_prophet_strong_core_local_fill_expands_truncated_boundary_neighborhood() -> None:
    seed_mask = np.zeros(120, dtype=bool)
    seed_mask[1] = True
    signed_z = np.zeros(120, dtype=float)
    signed_z[0] = 2.1
    signed_z[1] = 6.2
    signed_z[2] = 2.3

    filled = _apply_strong_core_local_fill(
        seed_mask,
        signed_z,
        positive_side=True,
        min_continuous_points=3,
        strong_core_z_threshold=5.0,
        support_z_threshold=2.0,
        local_radius=1,
        edge_distance=2,
        edge_local_radius=2,
        min_density_ratio=0.6,
        max_filled_segment_length=6,
        opposite_seed_mask=np.zeros(120, dtype=bool),
    )

    assert filled[0:3].tolist() == [True, True, True]


def test_prophet_core_segment_scan_relaxes_support_for_dominant_core() -> None:
    signed_z = np.zeros(120, dtype=float)
    signed_z[49] = 1.85
    signed_z[50] = 8.5
    signed_z[51] = 1.9

    seg = _scan_local_core_segment(
        signed_z,
        positive_side=True,
        strong_core_z_threshold=5.0,
        dominant_core_z_threshold=8.0,
        support_z_threshold=2.0,
        dominant_support_z_threshold=1.8,
        edge_support_z_threshold=1.8,
        scan_radius=3,
        edge_distance=2,
        edge_scan_radius=4,
        min_continuous_points=3,
        min_density_ratio=0.6,
        max_segment_length=6,
        opposite_seed_mask=np.zeros(120, dtype=bool),
    )

    assert seg is not None
    assert seg["start"] == 49
    assert seg["end"] == 52
    assert seg["formation_mode"] == "strongest_core_scan"


def test_prophet_core_segment_scan_stays_anchored_on_strongest_core_cluster() -> None:
    signed_z = np.zeros(120, dtype=float)
    signed_z[28] = 2.2
    signed_z[29] = 9.0
    signed_z[30] = 2.3
    signed_z[50] = 3.1
    signed_z[73] = 3.4

    seg = _scan_local_core_segment(
        signed_z,
        positive_side=True,
        strong_core_z_threshold=5.0,
        dominant_core_z_threshold=8.0,
        support_z_threshold=2.0,
        dominant_support_z_threshold=1.8,
        edge_support_z_threshold=1.8,
        scan_radius=3,
        edge_distance=2,
        edge_scan_radius=4,
        min_continuous_points=3,
        min_density_ratio=0.6,
        max_segment_length=6,
        opposite_seed_mask=np.zeros(120, dtype=bool),
    )

    assert seg is not None
    assert seg["start"] == 28
    assert seg["end"] == 31
    assert not seg["edge_aware_used"]


def test_prophet_core_segment_scan_uses_edge_aware_single_sided_scan() -> None:
    signed_z = np.zeros(120, dtype=float)
    signed_z[0] = 1.9
    signed_z[1] = 8.3
    signed_z[2] = 1.95

    seg = _scan_local_core_segment(
        signed_z,
        positive_side=True,
        strong_core_z_threshold=5.0,
        dominant_core_z_threshold=8.0,
        support_z_threshold=2.0,
        dominant_support_z_threshold=1.8,
        edge_support_z_threshold=1.8,
        scan_radius=3,
        edge_distance=2,
        edge_scan_radius=4,
        min_continuous_points=3,
        min_density_ratio=0.6,
        max_segment_length=6,
        opposite_seed_mask=np.zeros(120, dtype=bool),
    )

    assert seg is not None
    assert seg["start"] == 0
    assert seg["end"] == 3
    assert seg["edge_aware_used"]


def test_prophet_short_band_segment_scores_local_band_around_core() -> None:
    signed_z = np.zeros(120, dtype=float)
    signed_z[33] = 5.9
    signed_z[34] = 1.2
    signed_z[36] = 1.7
    signed_z[35] = -1.0

    seg = _score_short_band_segment(
        signed_z,
        positive_side=True,
        strong_core_z_threshold=5.0,
        dominant_core_z_threshold=8.0,
        support_z_threshold=1.0,
        dominant_support_z_threshold=0.9,
        scan_radius=3,
        edge_distance=2,
        edge_scan_radius=4,
        min_segment_length=3,
        max_segment_length=6,
        min_support_count=3,
        min_density_ratio=0.6,
        min_core_dominance_ratio=2.0,
        opposite_seed_mask=np.zeros(120, dtype=bool),
    )

    assert seg is not None
    assert seg["formation_mode"] == "short_band_residual_score"
    assert seg["start"] <= 33 < seg["end"]
    assert seg["support_count"] >= 3


def test_prophet_short_band_segment_rejects_band_crossing_opposite_seed() -> None:
    signed_z = np.zeros(120, dtype=float)
    signed_z[33] = 5.9
    signed_z[34] = 1.2
    signed_z[36] = 1.7
    opposite_seed_mask = np.zeros(120, dtype=bool)
    opposite_seed_mask[35] = True

    seg = _score_short_band_segment(
        signed_z,
        positive_side=True,
        strong_core_z_threshold=5.0,
        dominant_core_z_threshold=8.0,
        support_z_threshold=1.0,
        dominant_support_z_threshold=0.9,
        scan_radius=3,
        edge_distance=2,
        edge_scan_radius=4,
        min_segment_length=3,
        max_segment_length=6,
        min_support_count=3,
        min_density_ratio=0.6,
        min_core_dominance_ratio=2.0,
        opposite_seed_mask=opposite_seed_mask,
    )

    assert seg is None


def test_prophet_short_band_segment_requires_core_to_dominate_distant_peaks() -> None:
    signed_z = np.zeros(120, dtype=float)
    signed_z[33] = 5.9
    signed_z[34] = 1.2
    signed_z[36] = 1.7
    signed_z[80] = 4.0

    seg = _score_short_band_segment(
        signed_z,
        positive_side=True,
        strong_core_z_threshold=5.0,
        dominant_core_z_threshold=8.0,
        support_z_threshold=1.0,
        dominant_support_z_threshold=0.9,
        scan_radius=3,
        edge_distance=2,
        edge_scan_radius=4,
        min_segment_length=3,
        max_segment_length=6,
        min_support_count=3,
        min_density_ratio=0.6,
        min_core_dominance_ratio=2.0,
        opposite_seed_mask=np.zeros(120, dtype=bool),
    )

    assert seg is None


def test_prophet_core_excluded_scale_trigger_detects_two_point_sharp_kernel() -> None:
    signed_z = np.zeros(120, dtype=float)
    signed_z[28] = 0.85
    signed_z[29] = -22.8
    signed_z[30] = -19.1
    signed_z[31] = -0.32
    signed_z[32] = 1.05

    trigger = _should_trigger_core_excluded_scale(
        signed_z,
        segment_records=[],
        strong_core_z_threshold=8.0,
        local_radius=3,
        existing_support_threshold=1.0,
        secondary_core_z_threshold=5.0,
        weak_support_threshold=0.2,
        opposite_seed_threshold=3.0,
    )

    assert trigger is not None
    assert trigger["core_idx"] == 29
    assert trigger["existing_support_indices"] == [29, 30]
    assert 31 in trigger["weak_support_indices"]


def test_prophet_core_excluded_scale_recomputes_local_z_from_top_two_exclusion() -> None:
    signed_z = np.zeros(120, dtype=float)
    signed_z[26] = 0.21453632679062912
    signed_z[27] = 0.4139861266742066
    signed_z[28] = 0.8517161285242917
    signed_z[29] = -22.786389214056594
    signed_z[30] = -19.135140899841993
    signed_z[31] = -0.3217471026008487
    signed_z[32] = 1.0470276980398716

    recomputed = _recompute_local_signed_z_excluding_top_supports(
        signed_z,
        core_idx=29,
        positive_side=False,
        local_radius=3,
        exclude_top_k=2,
    )

    assert recomputed is not None
    assert recomputed["excluded_indices"] == [29, 30]
    assert recomputed["local_signed_z"][31] < -1.0


def test_detect_prophet_uses_core_excluded_scale_stage3_for_two_point_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage1_signed_z = np.zeros(120, dtype=float)
    stage1_signed_z[26] = 0.21453632679062912
    stage1_signed_z[27] = 0.4139861266742066
    stage1_signed_z[28] = 0.8517161285242917
    stage1_signed_z[29] = -22.786389214056594
    stage1_signed_z[30] = -19.135140899841993
    stage1_signed_z[31] = -0.3217471026008487
    stage1_signed_z[32] = 1.0470276980398716

    def fake_fit(*args, **kwargs):
        return {
            "yhat": np.zeros(120, dtype=float),
            "residual": stage1_signed_z.copy(),
            "abs_residual": np.abs(stage1_signed_z),
            "center": 0.0,
            "robust_sigma": 1.0,
            "signed_z_scores": stage1_signed_z,
            "z_scores": np.abs(stage1_signed_z),
            "masked_points": 0,
        }

    monkeypatch.setattr(prophet_module, "Prophet", object())
    monkeypatch.setattr(prophet_module, "_fit_prophet_and_compute_signed_z", fake_fit)

    series = np.linspace(0.0, 1.0, 120).reshape(-1, 1)
    result = prophet_module.detect_prophet(
        X=series.tolist(),
        timestamps_ms=_timestamps(120),
        config={
            "stiff_enabled": False,
            "core_excluded_scale_enabled": True,
            "core_excluded_scale_existing_support_threshold": 1.0,
            "core_excluded_scale_secondary_core_z_threshold": 5.0,
            "core_excluded_scale_weak_support_threshold": 0.2,
            "short_band_min_core_dominance_ratio": 100.0,
        },
    )

    assert result["details"]["stage3_triggered_core_excluded_scale"] is True
    assert result["details"]["stage3_improved_local_support"] is True
    assert result["details"]["stage3_selected"] is True
    assert result["details"]["selection_stage"] == "stage3_core_excluded_scale"
    assert result["details"]["stage3_excluded_indices"] == [29, 30]
    assert result["events"]


def test_prophet_should_trigger_stiff_for_strong_core_without_formal_event() -> None:
    signed_z = np.zeros(120, dtype=float)
    signed_z[49] = 1.85
    signed_z[50] = 6.2

    trigger = _should_trigger_stiff(
        signed_z,
        segment_records=[],
        strong_core_z_threshold=5.0,
        neighbor_support_threshold=1.5,
        neighbor_support_radius=2,
        opposite_seed_threshold=3.0,
    )

    assert trigger is not None
    assert trigger["core_idx"] == 50
    assert trigger["core_sign"] == "positive"


def test_prophet_should_not_trigger_stiff_when_event_already_exists() -> None:
    signed_z = np.zeros(120, dtype=float)
    signed_z[49] = 1.85
    signed_z[50] = 6.2

    trigger = _should_trigger_stiff(
        signed_z,
        segment_records=[{"start": 49, "end": 52, "formation_mode": "standard_seed_segment"}],
        strong_core_z_threshold=5.0,
        neighbor_support_threshold=1.5,
        neighbor_support_radius=2,
        opposite_seed_threshold=3.0,
    )

    assert trigger is None


def test_prophet_local_signed_z_snapshot_captures_core_neighborhood() -> None:
    signed_z = np.zeros(120, dtype=float)
    signed_z[48] = -0.5
    signed_z[49] = 1.2
    signed_z[50] = 6.2
    signed_z[51] = 1.6
    signed_z[52] = -0.3

    snapshot = _build_local_signed_z_snapshot(signed_z, core_idx=50, radius=2)

    assert snapshot == {
        48: -0.5,
        49: 1.2,
        50: 6.2,
        51: 1.6,
        52: -0.3,
    }


def test_detect_prophet_records_stiff_process_when_stage2_forms_event(monkeypatch: pytest.MonkeyPatch) -> None:
    stage1_signed_z = np.zeros(120, dtype=float)
    stage1_signed_z[49] = 1.6
    stage1_signed_z[50] = 6.2
    stage1_signed_z[51] = 1.1

    stage2_signed_z = np.zeros(120, dtype=float)
    stage2_signed_z[49] = 2.05
    stage2_signed_z[50] = 6.2
    stage2_signed_z[51] = 2.1

    call_state = {"count": 0}

    def fake_fit(*args, **kwargs):
        call_state["count"] += 1
        signed_z = stage1_signed_z if call_state["count"] == 1 else stage2_signed_z
        return {
            "yhat": np.zeros(120, dtype=float),
            "residual": signed_z.copy(),
            "abs_residual": np.abs(signed_z),
            "center": 0.0,
            "robust_sigma": 1.0,
            "signed_z_scores": signed_z,
            "z_scores": np.abs(signed_z),
            "masked_points": 0,
        }

    monkeypatch.setattr(prophet_module, "Prophet", object())
    monkeypatch.setattr(prophet_module, "_fit_prophet_and_compute_signed_z", fake_fit)

    series = np.linspace(0.0, 1.0, 120).reshape(-1, 1)
    result = prophet_module.detect_prophet(
        X=series.tolist(),
        timestamps_ms=_timestamps(120),
        config={"short_band_enabled": False},
    )

    assert call_state["count"] == 2
    assert result["details"]["stage1_triggered_stiff"] is True
    assert result["details"]["stage2_selected"] is True
    assert result["details"]["selection_stage"] == "stage2_adaptive_stiff"
    assert result["details"]["stage2_mode"] == "adaptive_stiff"
    assert result["details"]["stiff_improved_local_support"] is True
    assert result["events"]


def test_detect_prophet_uses_short_band_fallback_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    stage1_signed_z = np.zeros(120, dtype=float)
    stage1_signed_z[33] = 5.98
    stage1_signed_z[34] = 1.16
    stage1_signed_z[35] = -1.04
    stage1_signed_z[36] = 1.69

    def fake_fit(*args, **kwargs):
        return {
            "yhat": np.zeros(120, dtype=float),
            "residual": stage1_signed_z.copy(),
            "abs_residual": np.abs(stage1_signed_z),
            "center": 0.0,
            "robust_sigma": 1.0,
            "signed_z_scores": stage1_signed_z,
            "z_scores": np.abs(stage1_signed_z),
            "masked_points": 0,
        }

    monkeypatch.setattr(prophet_module, "Prophet", object())
    monkeypatch.setattr(prophet_module, "_fit_prophet_and_compute_signed_z", fake_fit)

    series = np.linspace(0.0, 1.0, 120).reshape(-1, 1)
    result = prophet_module.detect_prophet(
        X=series.tolist(),
        timestamps_ms=_timestamps(120),
        config={
            "short_band_enabled": True,
            "short_band_support_z_threshold": 1.0,
            "short_band_dominant_support_z_threshold": 0.9,
            "stiff_enabled": False,
        },
    )

    assert result["events"]
    assert result["events"][0]["details"]["formation_mode"] == "short_band_residual_score"
