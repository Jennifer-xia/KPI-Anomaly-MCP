from __future__ import annotations

import inspect
from importlib import import_module
from typing import Any, Callable, Dict, List, Optional

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from mcp_server.schemas.review import SeasonalReferenceReviewResult

mcp = FastMCP("mcp-anomaly-server")
MatrixInput = List[List[Optional[float]]]

# ============================================================
# EXPERT FIX: Strong Typing Schema Definitions for Univariate Tools
# ============================================================

class BasicFeaturesConfig(BaseModel):
    target_dimensions: Optional[List[int]] = Field(
        default=None,
        description="Specific dimension indices to drill down into. If not provided, returns a global macro summary."
    )

class ZScoreConfig(BaseModel):
    threshold: float = Field(
        default=99.7,
        ge=99.7,
        le=99.7,
        description="Fixed empirical quantile percentage used by the local spike detector."
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="Fixed minimum consecutive points required for a returned detector fragment."
    )

class MeanShiftConfig(BaseModel):
    threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Fixed drift Z-score threshold used by the sustained-offset detector."
    )
    min_shift_delta: float = Field(
        default=0.05,
        ge=0.0,
        description="Minimum absolute difference between head and tail means to be considered a shift."
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="Fixed minimum consecutive points required for a returned detector fragment."
    )

class MatrixProfileConfig(BaseModel):
    window_size_points: int = Field(
        default=12,
        ge=4,
        le=24,
        description="Subsequence window size used by the matrix-profile detector."
    )
    max_discords: int = Field(
        default=1,
        ge=1,
        le=1,
        description="Fixed maximum number of compact discord subsequences returned from the current window."
    )
    score_threshold: float = Field(
        default=2.5,
        ge=2.5,
        le=2.5,
        description="Fixed robust discord-score threshold for the subsequence anomaly detector."
    )
    min_event_points: int = Field(
        default=4,
        ge=4,
        le=8,
        description="Minimum subsequence length required for a detector-backed anomaly span."
    )
    max_event_span_points: int = Field(
        default=12,
        ge=12,
        le=12,
        description="Fixed maximum compact event span length returned by this detector."
    )
    exclusion_zone_ratio: float = Field(
        default=0.5,
        ge=0.25,
        le=1.0,
        description="Trivial-match exclusion-zone ratio relative to the subsequence window size."
    )

class ProphetConfig(BaseModel):
    residual_z_threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Fixed residual Z-score threshold after Prophet trend fitting."
    )
    changepoint_prior_scale: float = Field(
        default=0.05,
        ge=0.05,
        le=0.05,
        description="Fixed Prophet changepoint prior scale."
    )
    interval_width: float = Field(
        default=0.80,
        ge=0.80,
        le=0.80,
        description="Fixed Prophet prediction interval width."
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="Fixed minimum consecutive residual outlier points required for a returned fragment."
    )


class RupturesConfig(BaseModel):
    score_threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Fixed robust local change-score threshold."
    )
    min_segment_points: int = Field(
        default=4,
        ge=4,
        le=12,
        description="Minimum points required on each side of a returned change anchor or short sustained segment."
    )
    max_change_points: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Maximum number of change anchors to keep from the current window."
    )
    jump: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Subsampling jump used by the segmentation backend when available."
    )
    penalty: float = Field(
        default=8.0,
        ge=2.0,
        le=20.0,
        description="Penalty used by the ruptures backend when available."
    )


class SeasonalReviewConfig(BaseModel):
    observed_ratio_threshold: float = Field(
        default=0.95,
        ge=0.0,
        le=1.0,
        description="Minimum observed ratio required for the reference window to be treated as trustworthy review context.",
    )
    severe_gap_min_points: int = Field(
        default=60,
        ge=1,
        description="If the longest missing run inside the reference window reaches this value, mark the reference window as weak context.",
    )


# ============================================================
# Dynamic resolver helpers
# ============================================================
def _resolve_callable(module_path: str, candidate_names: List[str]) -> Callable[..., Any]:
    mod = import_module(module_path)
    for name in candidate_names:
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    raise ImportError(
        f"Cannot resolve callable from {module_path}. "
        f"Tried candidates: {candidate_names}"
    )


def _call_adaptively(
    fn: Callable[..., Any],
    *,
    base_kwargs: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Any:
    base_kwargs = dict(base_kwargs or {})
    config = dict(config or {})

    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    if "config" in params:
        call_kwargs = dict(base_kwargs)
        call_kwargs["config"] = config
        return fn(**call_kwargs)

    call_kwargs = dict(base_kwargs)
    for k, v in config.items():
        if accepts_var_kw or k in params:
            call_kwargs[k] = v

    return fn(**call_kwargs)


def _to_dict_result(x: Any) -> Dict[str, Any]:
    if isinstance(x, dict):
        return x
    return {"ok": True, "result": x}


# ============================================================
# Resolve underlying functions
# ============================================================
_PRE_RESAMPLE = _resolve_callable(
    "mcp_server.tools.preprocess.interpolate",
    ["pre_resample", "interpolate_resample", "resample_interpolate", "resample_by_interpolation"],
)
_EXTRACT_FEATURES_BASIC = _resolve_callable(
    "mcp_server.tools.features.basic",
    ["extract_basic_features", "extract_features_basic"],
)

_DETECT_ZSCORE = _resolve_callable(
    "mcp_server.tools.detection.zscore",
    ["zscore_window", "detect_zscore"],
)
_DETECT_MEAN_SHIFT = _resolve_callable(
    "mcp_server.tools.detection.mean_shift",
    ["mean_shift_window", "detect_mean_shift"],
)
_DETECT_MATRIX_PROFILE = _resolve_callable(
    "mcp_server.tools.detection.matrix_profile",
    ["detect_matrix_profile"],
)
_DETECT_RUPTURES = _resolve_callable(
    "mcp_server.tools.detection.ruptures",
    ["detect_ruptures"],
)
_DETECT_PROPHET = _resolve_callable(
    "mcp_server.tools.detection.prophet",
    ["detect_prophet"],
)

_REVIEW_SEASONAL_REFERENCE = _resolve_callable(
    "mcp_server.tools.review.seasonal_reference",
    ["review_seasonal_reference"],
)


# ============================================================
# Tool wrappers (Strictly documented following industrial standards)
# ============================================================
@mcp.tool(name="pre_resample")
def pre_resample(
    timestamps_ms: List[int],
    values: MatrixInput,
    target_interval_sec: float = 60.0,
    max_gap_sec: float = 300.0,
    target_timestamps_ms: Optional[List[int]] = None,
    edge_fill_max_missing_points: int = 5,
) -> Dict[str, Any]:
    """
    [CLIENT-OWNED PREPROCESS HELPER] Fills missing points and, when needed, rebuilds a regular time grid.
    This helper is intended for deterministic client-side preprocessing before the LLM run.
    Args:
        timestamps_ms: List of original timestamps.
        values: 2D list of original data matrix. `null` placeholders are allowed and will be treated as NaN.
        target_interval_sec: Target sampling interval in seconds. Defaults to 60 for KPI daily windows.
        max_gap_sec: Maximum gap to interpolate across. Larger gaps remain NaN.
        target_timestamps_ms: Optional explicit target timestamps. When provided, interpolation projects onto this
            fixed target window instead of rebuilding a fresh range from the source min/max.
        edge_fill_max_missing_points: If the leading or trailing outside-gap length is within this many points,
            fill it with the nearest observed value; otherwise keep NaN.
    Returns:
        JSON object containing regularized 'timestamps_ms' and interpolated 'X'.
    """
    out = _call_adaptively(
        _PRE_RESAMPLE,
        base_kwargs={
            "timestamps_ms": timestamps_ms,
            "values": values,
            "target_interval_sec": target_interval_sec,
            "max_gap_sec": max_gap_sec,
            "target_timestamps_ms": target_timestamps_ms,
            "edge_fill_max_missing_points": edge_fill_max_missing_points,
        },
    )
    return _to_dict_result(out)


@mcp.tool(name="extract_features_basic")
def extract_features_basic(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[BasicFeaturesConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 1: MACRO PROFILING] Extracts MACRO statistical summaries from the detector-ready time-series window.
    MUST be the first tool called. Provides essential routing features like 'diff_std' and 'lag-1 autocorrelation'.
    Args:
        X: 2D list of detector-ready data matrix prepared by the client preprocessing pipeline.
        timestamps_ms: Optional timestamps.
        config: Optional configuration object.
    Returns:
        JSON object containing 'features', 'feature_names', and 'meta'.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _EXTRACT_FEATURES_BASIC,
        base_kwargs={
            "X": X,
            "timestamps_ms": timestamps_ms,
        },
        config=cfg_dict,
    )

    if isinstance(out, tuple) and len(out) == 3:
        features, feature_names, meta = out
        return {
            "features": features,
            "feature_names": feature_names,
            "meta": meta,
        }

    return _to_dict_result(out)


@mcp.tool(name="detect_zscore")
def detect_zscore(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[ZScoreConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 3: DETECTION] Local robust z-score detector for spikes and ultra-short bursts.

    Best fit:
        Use when the abnormality is compact, locally prominent, and short in duration.
    Inputs:
        X: 2D univariate matrix. `null` placeholders are allowed, but detector-ready inputs should be finite.
        timestamps_ms: Optional timestamps aligned with X.
        config: Detector configuration for fixed robust z-score thresholds.
    Returns:
        DetectionResultBase-compatible JSON. `events` contains detector-backed anomaly fragments in half-open
        index form `[start, end)`, `top_point` is the most salient point, and `details` contains detector diagnostics.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_ZSCORE,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg_dict,
    )
    return _to_dict_result(out)


@mcp.tool(name="detect_mean_shift")
def detect_mean_shift(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[MeanShiftConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 3: DETECTION] Mean-shift detector for diffuse sustained offsets and soft plateaus.

    Best fit:
        Use when the abnormality looks like a sustained offset, soft level change, or plateau-style body.
    Inputs:
        X: 2D univariate matrix. `null` placeholders are allowed, but detector-ready inputs should be finite.
        timestamps_ms: Optional timestamps aligned with X.
        config: Detector configuration for sustained drift sensitivity.
    Returns:
        DetectionResultBase-compatible JSON. `events` contains detector-backed anomaly fragments in half-open
        index form `[start, end)`, `top_point` is the most salient point, and `details` contains detector diagnostics.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_MEAN_SHIFT,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg_dict,
    )
    return _to_dict_result(out)


@mcp.tool(name="detect_matrix_profile")
def detect_matrix_profile(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[MatrixProfileConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 3: DETECTION] Matrix-profile detector for compact local shape breaks.

    Best fit:
        Use when the abnormality is a short discord-like subsequence or a compact local pattern break.
    Inputs:
        X: 2D univariate matrix. `null` placeholders are allowed, but detector-ready inputs should be finite.
        timestamps_ms: Optional timestamps aligned with X.
        config: Detector configuration for subsequence window size and discord controls.
    Returns:
        DetectionResultBase-compatible JSON. `events` contains detector-backed anomaly fragments in half-open
        index form `[start, end)`, `top_point` is the most salient point, and `details` contains detector diagnostics.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_MATRIX_PROFILE,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg_dict,
    )
    return _to_dict_result(out)


@mcp.tool(name="detect_ruptures")
def detect_ruptures(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[RupturesConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 3: DETECTION] Change-point detector for structured steps, plateaus, and abrupt segment changes.

    Best fit:
        Use when the window contains a clear level shift, step, or plateau boundary that should be anchored by a
        detector-backed change segment.
    Inputs:
        X: 2D univariate matrix. `null` placeholders are allowed, but detector-ready inputs should be finite.
        timestamps_ms: Optional timestamps aligned with X.
        config: Detector configuration for robust change-score thresholds and segmentation controls.
    Returns:
        DetectionResultBase-compatible JSON. `events` contains detector-backed anomaly fragments in half-open
        index form `[start, end)`, `top_point` is the most salient point, and `details` contains detector diagnostics.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_RUPTURES,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg_dict,
    )
    return _to_dict_result(out)


@mcp.tool(name="detect_prophet")
def detect_prophet(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[ProphetConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 3: DETECTION] Prophet forecast-residual detector for contextual mismatch.

    Best fit:
        Use when the abnormality is better expressed as a trend break, expectation breakage, or sustained residual
        mismatch relative to a fitted forecast.
    Inputs:
        X: 2D univariate matrix. `null` placeholders are allowed, but detector-ready inputs should be finite.
        timestamps_ms: Optional timestamps aligned with X.
        config: Detector configuration for Prophet residual thresholds and changepoint sensitivity.
    Returns:
        DetectionResultBase-compatible JSON. `events` contains detector-backed anomaly fragments in half-open
        index form `[start, end)`, `top_point` is the most salient point, and `details` contains detector diagnostics.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_PROPHET,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg_dict,
    )
    return _to_dict_result(out)


@mcp.tool(name="review_seasonal_reference")
def review_seasonal_reference(
    final_spans: Optional[List[List[int]]] = None,
    raw_verdict_spans: Optional[List[List[int]]] = None,
    suppressed_evidence_spans: Optional[List[List[int]]] = None,
    span_decisions: Optional[List[Dict[str, Any]]] = None,
    kpi_id: Optional[str] = None,
    current_csv_path: Optional[str] = None,
    window_idx: Optional[int] = None,
    current_values: Optional[MatrixInput] = None,
    observed_mask: Optional[List[int]] = None,
    config: Optional[SeasonalReviewConfig] = None,
) -> SeasonalReferenceReviewResult:
    """
    [PHASE 4: SEASONAL REFERENCE REVIEW] Compare the current window against the fixed same-KPI reference day.
    Use this tool after two detector calls and before the final verdict.
    Args:
        final_spans: Current final spans (closed dense intervals [l, r]).
        raw_verdict_spans: Detector-backed spans before the final review decision.
        suppressed_evidence_spans: Tool-supported spans that are currently not selected.
        span_decisions: Current per-span decision records.
        kpi_id: KPI identifier. Client-owned and injected automatically.
        current_csv_path: Current KPI CSV path. Client-owned and injected automatically.
        window_idx: Dense daily window index. Client-owned and injected automatically.
        current_values: Current [120, 1] detector-ready window values. Client-owned and injected automatically.
        observed_mask: Current observed-mask vector. Client-owned and injected automatically.
        config: Seasonal review configuration.
    Returns:
        SeasonalReferenceReviewResult object containing the preprocessed reference window, reference quality, and
        simple span-vs-reference comparison notes. This tool provides review context and does not make the final verdict.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    result = _REVIEW_SEASONAL_REFERENCE(
        kpi_id=kpi_id,
        current_csv_path=current_csv_path,
        window_idx=window_idx,
        current_values=current_values,
        observed_mask=observed_mask,
        final_spans=final_spans,
        raw_verdict_spans=raw_verdict_spans,
        suppressed_evidence_spans=suppressed_evidence_spans,
        span_decisions=span_decisions,
        **cfg_dict,
    )
    if not isinstance(result, dict):
        raise TypeError("review_seasonal_reference must return a dict-like result.")
    return result  # type: ignore[return-value]


if __name__ == "__main__":
    mcp.run()
