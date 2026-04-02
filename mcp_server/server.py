from __future__ import annotations

import inspect
from importlib import import_module
from typing import Any, Callable, Dict, List, Optional

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from mcp_server.schemas.classification import AnomalyClassificationResult

mcp = FastMCP("mcp-anomaly-server")
MatrixInput = List[List[Optional[float]]]
OptionalSeries = List[Optional[float]]


class BasicFeaturesConfig(BaseModel):
    target_dimensions: Optional[List[int]] = Field(
        default=None,
        description="Specific dimension indices to inspect. For the KPI pipeline, keep this empty unless a wrapper needs a focused drill-down.",
    )


class InterpolationConfig(BaseModel):
    expected_interval_sec: float = Field(
        default=60.0,
        ge=60.0,
        le=60.0,
        description="Strictly locked to 60 seconds for the selected KPI day-level experiment.",
    )
    max_interpolation_gap_points: int = Field(
        default=5,
        ge=5,
        le=5,
        description="Strictly locked to 5. Gaps longer than 5 points must remain missing.",
    )
    max_edge_gap_points: int = Field(
        default=2,
        ge=2,
        le=2,
        description="Strictly locked to 2. Boundary gaps longer than 2 points must remain missing.",
    )


class SmoothConfig(BaseModel):
    method: str = Field(
        default="moving_average",
        description="Smoothing method. Use 'moving_average' for local denoising or 'ema' for asymmetric smoothing.",
    )
    window: int = Field(
        default=5,
        ge=3,
        le=15,
        description="Window size for moving-average smoothing.",
    )
    alpha: float = Field(
        default=0.3,
        gt=0.0,
        le=1.0,
        description="Smoothing factor for EMA.",
    )
    return_residual: bool = Field(
        default=False,
        description="Whether downstream detectors should use the residual (raw minus smoothed signal).",
    )


class ZScoreConfig(BaseModel):
    threshold: float = Field(
        default=99.7,
        ge=99.7,
        le=99.7,
        description="Empirical quantile percentage. Strictly locked to 99.7 to avoid threshold drifting.",
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="Strictly locked to 3 contiguous points to reduce false positives.",
    )


class MeanShiftConfig(BaseModel):
    threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Threshold for the drift Z-score. Strictly locked to 3.0.",
    )
    min_shift_delta: float = Field(
        default=0.05,
        ge=0.0,
        description="Minimum absolute left/right mean gap for a regime-shift interpretation.",
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="Strictly locked to 3 contiguous points.",
    )


class SRConfig(BaseModel):
    threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Z-score threshold for the spectral-residual saliency map. Strictly locked to 3.0.",
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="Strictly locked to 3 contiguous points.",
    )


class ARConfig(BaseModel):
    p: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Lag order for the AutoRegression model.",
    )
    threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Residual Z-score threshold. Strictly locked to 3.0.",
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="Strictly locked to 3 contiguous points.",
    )


class ProphetConfig(BaseModel):
    residual_z_threshold: float = Field(
        default=3.0,
        ge=3.0,
        le=3.0,
        description="Residual Z-score threshold after Prophet fitting. Strictly locked to 3.0.",
    )
    changepoint_prior_scale: float = Field(
        default=0.05,
        ge=0.05,
        le=0.05,
        description="Prophet changepoint prior scale. Strictly locked to 0.05.",
    )
    interval_width: float = Field(
        default=0.80,
        ge=0.80,
        le=0.80,
        description="Prophet prediction interval width. Strictly locked to 0.80.",
    )
    min_continuous_points: int = Field(
        default=3,
        ge=3,
        le=3,
        description="Strictly locked to 3 contiguous residual outlier points.",
    )


class HistoryCompareConfig(BaseModel):
    lookback_days: int = Field(
        default=3,
        ge=1,
        le=7,
        description="How many previous days with the same KPI and same slot range should be loaded.",
    )
    summary_top_k: int = Field(
        default=10,
        ge=5,
        le=20,
        description="How many largest same-slot deviations should be summarized.",
    )


def _resolve_callable(module_path: str, candidate_names: List[str]) -> Callable[..., Any]:
    module = import_module(module_path)
    for name in candidate_names:
        fn = getattr(module, name, None)
        if callable(fn):
            return fn
    raise ImportError(
        f"Cannot resolve callable from {module_path}. Tried candidates: {candidate_names}"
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
    for key, value in config.items():
        if accepts_var_kw or key in params:
            call_kwargs[key] = value
    return fn(**call_kwargs)


def _to_dict_result(payload: Any) -> Dict[str, Any]:
    if isinstance(payload, dict):
        return payload
    return {"ok": True, "result": payload}


_PRE_INTERPOLATE = _resolve_callable(
    "mcp_server.tools.preprocess.interpolate",
    [
        "pre_interpolate",
        "pre_interpolate_missing",
        "pre_resample",
        "interpolate_resample",
        "resample_interpolate",
        "resample_by_interpolation",
    ],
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
_DETECT_AR = _resolve_callable(
    "mcp_server.tools.detection.ar",
    ["detect_ar"],
)
_DETECT_PROPHET = _resolve_callable(
    "mcp_server.tools.detection.prophet",
    ["detect_prophet"],
)
_CLASSIFY_ANOMALY_EVENT = _resolve_callable(
    "mcp_server.tools.classification.anomaly_type",
    ["classify_anomaly_event"],
)
_FETCH_SAME_SLOT_HISTORY = _resolve_callable(
    "mcp_server.tools.recheck.history_compare",
    ["fetch_same_slot_history"],
)


@mcp.tool(name="pre_interpolate")
def pre_interpolate(
    timestamps_ms: List[int],
    values: MatrixInput,
    config: Optional[InterpolationConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 2: PREPROCESSING] Interpolate short missing segments on a strict 60-second grid.
    Use this when the KPI window contains real missing slots and downstream dense-signal detectors
    need a cautiously filled signal. The protocol is fixed:
    - interior gaps with length <= 5: nearest-time weighted interpolation
    - boundary gaps with length <= 2: single-side nearest-neighbor fill
    - longer gaps: keep missing
    """
    cfg = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _PRE_INTERPOLATE,
        base_kwargs={
            "timestamps_ms": timestamps_ms,
            "values": values,
        },
        config=cfg,
    )
    return _to_dict_result(out)


@mcp.tool(name="pre_smooth")
def pre_smooth(
    values: MatrixInput,
    config: Optional[SmoothConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 2: PREPROCESSING] Apply smoothing or residual extraction.
    Use this only for noise suppression; smoothing is not a substitute for missing-value handling.
    """
    cfg = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _PRE_SMOOTH,
        base_kwargs={"values": values},
        config=cfg,
    )
    return _to_dict_result(out)


@mcp.tool(name="extract_features_basic")
def extract_features_basic(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[BasicFeaturesConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 1: MACRO PROFILING] Extract macro statistical summaries from the KPI window.
    This must be the first tool in the state machine and is designed to tolerate missing values.
    """
    cfg = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _EXTRACT_FEATURES_BASIC,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg,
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
    [PHASE 3: DETECTION] Local robust z-score detector for spikes, bursts, and short abrupt deviations.
    """
    cfg = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_ZSCORE,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg,
    )
    return _to_dict_result(out)


@mcp.tool(name="detect_mean_shift")
def detect_mean_shift(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[MeanShiftConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 3: DETECTION] Localized mean-shift detector for level shifts, plateaus, and regime changes.
    """
    cfg = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_MEAN_SHIFT,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg,
    )
    return _to_dict_result(out)


@mcp.tool(name="detect_sr")
def detect_sr(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[SRConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 3: DETECTION] Spectral Residual detector for structural or periodic pattern destruction.
    Requires a dense signal without NaN values.
    """
    cfg = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_SR,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg,
    )
    return _to_dict_result(out)


@mcp.tool(name="detect_ar")
def detect_ar(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[ARConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 3: DETECTION] AutoRegression detector for temporal-dynamics breakage.
    Requires a dense signal without NaN values.
    """
    cfg = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_AR,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg,
    )
    return _to_dict_result(out)


@mcp.tool(name="detect_prophet")
def detect_prophet(
    X: MatrixInput,
    timestamps_ms: Optional[List[int]] = None,
    config: Optional[ProphetConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 3: DETECTION] Prophet residual detector for expected-trend breakage.
    Requires the prophet package and a dense signal without NaN values.
    """
    cfg = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _DETECT_PROPHET,
        base_kwargs={"X": X, "timestamps_ms": timestamps_ms},
        config=cfg,
    )
    return _to_dict_result(out)


@mcp.tool(name="fetch_same_slot_history")
def fetch_same_slot_history(
    series_id: str,
    date: str,
    start_slot: int,
    end_slot_exclusive: int,
    current_values: Optional[OptionalSeries] = None,
    current_observed_mask: Optional[List[int]] = None,
    current_imputed_mask: Optional[List[int]] = None,
    config: Optional[HistoryCompareConfig] = None,
) -> Dict[str, Any]:
    """
    [PHASE 4: RECHECK] Load the same KPI and the same intra-day slot range from previous days.
    This is the fixed historical recheck step before the final verdict. Compare the current window
    against previous days at the same KPI and the same slot range, even when the detector result
    already looks clear.
    """
    cfg = config.model_dump(exclude_unset=True) if config else {}
    out = _call_adaptively(
        _FETCH_SAME_SLOT_HISTORY,
        base_kwargs={
            "series_id": series_id,
            "date": date,
            "start_slot": start_slot,
            "end_slot_exclusive": end_slot_exclusive,
            "current_values": current_values,
            "current_observed_mask": current_observed_mask,
            "current_imputed_mask": current_imputed_mask,
        },
        config=cfg,
    )
    return _to_dict_result(out)


@mcp.tool(name="classify_anomaly_event")
def classify_anomaly_event(
    event: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> AnomalyClassificationResult:
    """
    Auxiliary anomaly taxonomy tool. Use it only after a detector has already produced event evidence.
    """
    result = _CLASSIFY_ANOMALY_EVENT(event=event, config=config, **kwargs)
    if not isinstance(result, dict):
        raise TypeError("classify_anomaly_event must return a dict-like result.")
    return result  # type: ignore[return-value]


if __name__ == "__main__":
    mcp.run()
