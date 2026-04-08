from __future__ import annotations

import inspect
from importlib import import_module
from typing import Any, Callable, Dict, List, Optional

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from mcp_server.schemas.classification import AnomalyClassificationResult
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
        description="Empirical Quantile Percentage. Strictly locked to 99.7 to prevent P-Hacking hallucination."
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="HARD RULE: Minimum consecutive points required is strictly locked to 3 to prevent noise reporting. Do not attempt to change this."
    )

class MeanShiftConfig(BaseModel):
    threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Threshold for the drift Z-score. Strictly locked to 3.0."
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
        description="HARD RULE: Strictly locked to 3."
    )

class SRConfig(BaseModel):
    threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Z-score threshold for Spectral Residual saliency map. Strictly locked to 3.0."
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="HARD RULE: Strictly locked to 3."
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
        description="Maximum number of compact discord subsequences to keep from the current window. Strictly locked to 1."
    )
    score_threshold: float = Field(
        default=3.8,
        ge=3.8,
        le=3.8,
        description="Robust discord-score threshold. Strictly locked to 3.8."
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
        description="Maximum compact event span length returned to the main reasoning chain. Strictly locked to 12."
    )
    exclusion_zone_ratio: float = Field(
        default=0.5,
        ge=0.25,
        le=1.0,
        description="Trivial-match exclusion-zone ratio relative to the subsequence window size."
    )

class ARConfig(BaseModel):
    p: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Lag order for the AutoRegression model. Default is 3."
    )
    threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Z-score threshold for AR prediction residuals. Strictly locked to 3.0."
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="HARD RULE: Strictly locked to 3."
    )

class ProphetConfig(BaseModel):
    residual_z_threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Residual Z-score threshold after Prophet trend fitting. Strictly locked to 3.0."
    )
    changepoint_prior_scale: float = Field(
        default=0.05,
        ge=0.05,
        le=0.05,
        description="Prophet changepoint prior scale. Strictly locked to 0.05 to avoid P-hacking hallucination."
    )
    interval_width: float = Field(
        default=0.80,
        ge=0.80,
        le=0.80,
        description="Prophet prediction interval width. Strictly locked to 0.80."
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="HARD RULE: Minimum consecutive residual outlier points is strictly locked to 3."
    )


class RupturesConfig(BaseModel):
    score_threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Robust local change-score threshold. Strictly locked to 3.0."
    )
    min_segment_points: int = Field(
        default=4,
        ge=4,
        le=12,
        description="Minimum points required on each side of a candidate change or restored segment."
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
        description="Minimum observed ratio required for the reference window to be allowed to override the first-stage result.",
    )
    severe_gap_min_points: int = Field(
        default=60,
        ge=1,
        description="If the longest missing run inside the reference window reaches this value, the reference window is not allowed to override the first-stage result.",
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
_PRE_SMOOTH = _resolve_callable(
    "mcp_server.tools.preprocess.smooth",
    ["pre_smooth", "smooth_series", "smooth_values", "smooth_window"],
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
_DETECT_SR = _resolve_callable(
    "mcp_server.tools.detection.sr",
    ["detect_sr"],
)
_DETECT_MATRIX_PROFILE = _resolve_callable(
    "mcp_server.tools.detection.matrix_profile",
    ["detect_matrix_profile"],
)
_DETECT_AR = _resolve_callable(
    "mcp_server.tools.detection.ar",
    ["detect_ar"],
)
_DETECT_RUPTURES = _resolve_callable(
    "mcp_server.tools.detection.ruptures",
    ["detect_ruptures"],
)
_DETECT_PROPHET = _resolve_callable(
    "mcp_server.tools.detection.prophet",
    ["detect_prophet"],
)

_CLASSIFY_ANOMALY_EVENT = _resolve_callable(
    "mcp_server.tools.classification.anomaly_type",
    ["classify_anomaly_event"],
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
        },
    )
    return _to_dict_result(out)


@mcp.tool(name="pre_smooth")
def pre_smooth(
    values: MatrixInput,
    method: str = "moving_average",
    window: int = 5,
    alpha: float = 0.3,
    return_residual: bool = False,
) -> Dict[str, Any]:
    """
    [CLIENT-OWNED PREPROCESS HELPER] Applies smoothing as a deterministic preprocessing step before the LLM run.
    If you want downstream detectors to operate on the residual-transformed signal, set return_residual=True.
    Args:
        values: 2D list of original data matrix. `null` placeholders are allowed and will be treated as NaN.
        method: Smoothing method ('moving_average', etc.).
        window: Window size for moving average.
        alpha: Smoothing factor for EMA.
        return_residual: Whether to return the noise residual.
    Returns:
        JSON object containing smoothed 'values'.
    """
    out = _call_adaptively(
        _PRE_SMOOTH,
        base_kwargs={
            "values": values,
            "method": method,
            "window": window,
            "alpha": alpha,
            "return_residual": return_residual,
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
    [PHASE 3: DETECTION] Local robust z-score burst detector.
    Highly effective for direct local abnormal clusters or short spike bursts that should produce formal >=3-point event evidence under the paper's strict scheme B.
    Args:
        X: 2D list of univariate data. `null` placeholders are allowed, but meaningful detection still expects
            preprocessing to have resolved missing points first.
        timestamps_ms: Optional timestamps.
        config: Configuration containing empirical quantile threshold.
    Returns:
        JSON object complying with DetectionResultBase protocol, including 'events' array.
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
    [PHASE 3: DETECTION] Localized mean-shift / plateau detector.
    Highly effective for abrupt baseline changes, plateaus, and regime shifts. Returns localized event spans rather than treating the whole suffix as abnormal by default.
    Args:
        X: 2D list of univariate data. `null` placeholders are allowed, but meaningful detection still expects
            preprocessing to have resolved missing points first.
        timestamps_ms: Optional timestamps.
        config: Configuration containing drift threshold.
    Returns:
        JSON object complying with DetectionResultBase protocol, including 'events' array.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_MEAN_SHIFT,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg_dict,
    )
    return _to_dict_result(out)


@mcp.tool(name="detect_sr")
def detect_sr(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[SRConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 3: DETECTION] Spectral Residual (SOTA) Pattern Detector.
    Highly effective for identifying structural pattern destruction or periodicity anomalies using Fourier Transforms.
    Args:
        X: 2D list of univariate data. `null` placeholders are allowed, but meaningful detection still expects
            preprocessing to have resolved missing points first.
        timestamps_ms: Optional timestamps.
        config: Configuration containing saliency map threshold.
    Returns:
        JSON object complying with DetectionResultBase protocol, including 'events' array.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_SR,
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
    [PHASE 3: DETECTION] Matrix Profile compact subsequence-anomaly detector.
    Prefer this when the window shows a short abnormal subsequence, local shape destruction, or a discord-like
    compact anomaly that should produce a tight detector-backed event span.
    Treat the returned event spans as compact local evidence anchors. They are suitable for exact
    `direct_evidence` reuse when the final reported span keeps the same boundaries, but they should not be expanded
    into long regime-wide alarms by default. In sparse, zero-dominated, or purely high-volatility windows, this
    detector should be treated as auxiliary local evidence rather than a default final alarm source. If the detector
    produces multiple discord subsequences in one window, treat that as ambiguous local evidence, not as permission
    to report multiple final alarms by default.
    Args:
        X: 2D list of univariate data. `null` placeholders are allowed, but meaningful detection still expects
            preprocessing to have resolved missing points first.
        timestamps_ms: Optional timestamps.
        config: Configuration containing subsequence window size and discord controls.
    Returns:
        JSON object complying with DetectionResultBase protocol, including 'events' array.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_MATRIX_PROFILE,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg_dict,
    )
    return _to_dict_result(out)


@mcp.tool(name="detect_ar")
def detect_ar(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[ARConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 3: DETECTION] AutoRegression (AR) temporal-break detector.
    Prefer this when lag-1 autocorrelation is truly strong and the signal behaves like a smooth trend whose dynamics might break.
    Args:
        X: 2D list of univariate data. `null` placeholders are allowed, but meaningful detection still expects
            preprocessing to have resolved missing points first.
        timestamps_ms: Optional timestamps.
        config: Configuration containing lag order (p) and residual threshold.
    Returns:
        JSON object complying with DetectionResultBase protocol, including 'events' array.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_AR,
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
    [PHASE 3: DETECTION] Change-point / segment detector for sustained anomalies.
    Prefer this when the window shows level shifts, plateaus, or a longer regime break where the LLM needs a
    detector-backed post-change or event-segment anchor instead of only a short spike.
    Treat the returned event spans as detector-backed compact segment anchors, not as permission to report the entire
    longer regime by default. Reuse an exact returned event span as `direct_evidence` only when the final reported span
    keeps those same boundaries. If you report only part of a longer ruptures regime, it should be framed as
    `regime_fragment_restoration` anchored by the returned detector event span.
    Args:
        X: 2D list of univariate data. `null` placeholders are allowed, but meaningful detection still expects
            preprocessing to have resolved missing points first.
        timestamps_ms: Optional timestamps.
        config: Configuration containing robust change-score threshold and segmentation controls.
    Returns:
        JSON object complying with DetectionResultBase protocol, including 'events' array.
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
    [PHASE 3: DETECTION] Prophet forecast-residual detector.
    Prefer this when the window resembles a piecewise trend or expected-trend breakage better judged through forecast residuals rather than raw level alone.
    Args:
        X: 2D list of univariate data. `null` placeholders are allowed, but meaningful detection still expects
            preprocessing to have resolved missing points first.
        timestamps_ms: Optional timestamps.
        config: Configuration containing Prophet residual threshold and changepoint sensitivity.
    Returns:
        JSON object complying with DetectionResultBase protocol, including 'events' array.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_PROPHET,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg_dict,
    )
    return _to_dict_result(out)


@mcp.tool(name="classify_anomaly_event")
def classify_anomaly_event(
    event: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> AnomalyClassificationResult:
    """
    Classifies a detected anomaly event into a specific taxonomic category.
    Args:
        event: A single DetectionEvent dict from a detection tool.
        config: Classification configuration.
    Returns:
        AnomalyClassificationResult object.
    """
    result = _CLASSIFY_ANOMALY_EVENT(
        event=event,
        config=config,
        **kwargs,
    )
    if not isinstance(result, dict):
        raise TypeError("classify_anomaly_event must return a dict-like result.")
    return result  # type: ignore[return-value]


@mcp.tool(name="review_seasonal_reference")
def review_seasonal_reference(
    candidate_records: Optional[List[Dict[str, Any]]] = None,
    pool_summary: Optional[Dict[str, Any]] = None,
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
    [PHASE 5: SEASONAL REFERENCE REVIEW] Reviews the current window against a fixed same-KPI reference day.
    Use this tool after first-stage detector/classifier evidence has been gathered and before the final verdict.
    Args:
        candidate_records: Structured first-stage candidate pool records. Client-owned and injected automatically.
        pool_summary: Lightweight candidate-pool summary. Client-owned and injected automatically.
        final_spans: First-stage current final candidate spans (closed dense intervals [l, r]).
        raw_verdict_spans: Raw candidate spans before deterministic postprocessing.
        suppressed_evidence_spans: Tool-supported spans that were suppressed during first-stage reasoning.
        span_decisions: First-stage per-span decision records.
        kpi_id: KPI identifier. Client-owned and injected automatically.
        current_csv_path: Current KPI CSV path. Client-owned and injected automatically.
        window_idx: Dense daily window index. Client-owned and injected automatically.
        current_values: Current [120, 1] detector-ready window values. Client-owned and injected automatically.
        observed_mask: Current observed-mask vector. Client-owned and injected automatically.
        config: Seasonal review configuration.
    Returns:
        SeasonalReferenceReviewResult object containing reference-window quality, candidate reviews, and a recommendation.
    """
    cfg_dict = config.model_dump(exclude_unset=True) if config else {}
    result = _REVIEW_SEASONAL_REFERENCE(
        kpi_id=kpi_id,
        current_csv_path=current_csv_path,
        window_idx=window_idx,
        current_values=current_values,
        observed_mask=observed_mask,
        candidate_records=candidate_records,
        pool_summary=pool_summary,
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
