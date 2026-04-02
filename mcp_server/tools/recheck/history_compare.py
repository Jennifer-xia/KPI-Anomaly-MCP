from __future__ import annotations

from datetime import date as Date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from dataset.kpi_selected_days import DEFAULT_KPI_DAY_ROOT
from mcp_server.data.kpi_day_aligner import align_kpi_day_record
from mcp_server.data.kpi_day_reader import read_kpi_day_csv


def _to_1d_optional_float(values: Optional[List[Optional[float]]]) -> Optional[np.ndarray]:
    if values is None:
        return None
    arr = np.asarray(values, dtype=float).reshape(-1)
    return arr


def _to_mask(values: Optional[List[int]], expected_len: int) -> Optional[np.ndarray]:
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.int32).reshape(-1)
    if arr.shape[0] != expected_len:
        raise ValueError(
            f"mask length {arr.shape[0]} does not match expected length {expected_len}"
        )
    return arr


def _json_safe_float_list(arr: np.ndarray) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    for value in np.asarray(arr, dtype=float).reshape(-1).tolist():
        if np.isfinite(value):
            out.append(float(value))
        else:
            out.append(None)
    return out


def _top_indices_by_score(scores: np.ndarray, top_k: int) -> List[int]:
    finite_mask = np.isfinite(scores)
    if not np.any(finite_mask):
        return []
    finite_indices = np.flatnonzero(finite_mask)
    order = np.argsort(scores[finite_indices])[::-1]
    chosen = finite_indices[order[: max(0, int(top_k))]]
    return chosen.astype(int).tolist()


def fetch_same_slot_history(
    series_id: str,
    date: str,
    start_slot: int,
    end_slot_exclusive: int,
    lookback_days: int = 3,
    current_values: Optional[List[Optional[float]]] = None,
    current_observed_mask: Optional[List[int]] = None,
    current_imputed_mask: Optional[List[int]] = None,
    dataset_root: Optional[str] = None,
    summary_top_k: int = 10,
) -> Dict[str, Any]:
    if end_slot_exclusive <= start_slot:
        raise ValueError("end_slot_exclusive must be greater than start_slot")

    slot_count = int(end_slot_exclusive - start_slot)
    current_arr = _to_1d_optional_float(current_values)
    if current_arr is not None and current_arr.shape[0] != slot_count:
        raise ValueError(
            f"current_values length {current_arr.shape[0]} does not match slot_count {slot_count}"
        )
    current_observed = _to_mask(current_observed_mask, slot_count) if current_values is not None else None
    current_imputed = _to_mask(current_imputed_mask, slot_count) if current_values is not None else None

    root = Path(dataset_root) if dataset_root else DEFAULT_KPI_DAY_ROOT
    anchor_day = Date.fromisoformat(date)

    history_days: List[Dict[str, Any]] = []
    history_series: List[np.ndarray] = []

    for offset in range(1, int(lookback_days) + 1):
        ref_day = (anchor_day - timedelta(days=offset)).isoformat()
        csv_path = root / series_id / f"{ref_day}.csv"
        if not csv_path.exists():
            history_days.append(
                {
                    "date": ref_day,
                    "available": False,
                    "source_csv_path": str(csv_path),
                }
            )
            continue

        aligned = align_kpi_day_record(read_kpi_day_csv(csv_path))
        values_slice = aligned.values_aligned_raw[start_slot:end_slot_exclusive]
        observed_slice = aligned.observed_mask[start_slot:end_slot_exclusive]
        imputed_slice = aligned.imputed_mask[start_slot:end_slot_exclusive]
        history_series.append(values_slice.copy())
        history_days.append(
            {
                "date": ref_day,
                "available": True,
                "source_csv_path": str(csv_path),
                "values": _json_safe_float_list(values_slice),
                "observed_mask": observed_slice.astype(np.int32).tolist(),
                "imputed_mask": imputed_slice.astype(np.int32).tolist(),
                "observed_points": int(np.sum(observed_slice)),
                "missing_points": int(np.sum(imputed_slice)),
                "window_mean": float(np.nanmean(values_slice)) if np.any(np.isfinite(values_slice)) else None,
                "window_std": float(np.nanstd(values_slice)) if np.any(np.isfinite(values_slice)) else None,
            }
        )

    history_median = np.full((slot_count,), np.nan, dtype=float)
    history_mad = np.full((slot_count,), np.nan, dtype=float)
    history_std = np.full((slot_count,), np.nan, dtype=float)
    if history_series:
        history_matrix = np.vstack(history_series)
        history_median = np.nanmedian(history_matrix, axis=0)
        history_mad = np.nanmedian(np.abs(history_matrix - history_median), axis=0)
        history_std = np.nanstd(history_matrix, axis=0)

    current_minus_history_median = np.full((slot_count,), np.nan, dtype=float)
    current_minus_prev_day = np.full((slot_count,), np.nan, dtype=float)
    robust_z_vs_history = np.full((slot_count,), np.nan, dtype=float)
    if current_arr is not None:
        current_minus_history_median = current_arr - history_median
        scale = 1.4826 * history_mad
        low_scale_mask = ~np.isfinite(scale) | (scale < 1e-3)
        scale[low_scale_mask] = np.maximum(history_std[low_scale_mask], 1e-3)
        robust_z_vs_history = np.abs(current_minus_history_median) / scale
        if history_series:
            current_minus_prev_day = current_arr - history_series[0]
        if current_observed is not None:
            current_minus_history_median[current_observed != 1] = np.nan
            robust_z_vs_history[current_observed != 1] = np.nan
        if current_imputed is not None:
            current_minus_prev_day[current_imputed == 1] = np.nan

    top_indices = _top_indices_by_score(robust_z_vs_history, top_k=summary_top_k)
    top_deviation_points = []
    for idx in top_indices:
        top_deviation_points.append(
            {
                "local_slot": int(idx),
                "day_global_slot": int(start_slot + idx),
                "current_value": None if current_arr is None or not np.isfinite(current_arr[idx]) else float(current_arr[idx]),
                "history_median": None if not np.isfinite(history_median[idx]) else float(history_median[idx]),
                "history_mad": None if not np.isfinite(history_mad[idx]) else float(history_mad[idx]),
                "history_std": None if not np.isfinite(history_std[idx]) else float(history_std[idx]),
                "delta_vs_history_median": None
                if not np.isfinite(current_minus_history_median[idx])
                else float(current_minus_history_median[idx]),
                "robust_z_vs_history": None
                if not np.isfinite(robust_z_vs_history[idx])
                else float(robust_z_vs_history[idx]),
            }
        )

    return {
        "series_id": series_id,
        "anchor_date": date,
        "start_slot": int(start_slot),
        "end_slot_exclusive": int(end_slot_exclusive),
        "slot_indices_local": list(range(slot_count)),
        "slot_indices_day_global": [int(start_slot + idx) for idx in range(slot_count)],
        "history_days": history_days,
        "history_profile_median": _json_safe_float_list(history_median),
        "history_profile_mad": _json_safe_float_list(history_mad),
        "history_profile_std": _json_safe_float_list(history_std),
        "current_minus_history_median": _json_safe_float_list(current_minus_history_median),
        "current_minus_prev_day": _json_safe_float_list(current_minus_prev_day),
        "robust_z_vs_history": _json_safe_float_list(robust_z_vs_history),
        "top_deviation_points": top_deviation_points,
        "summary": {
            "requested_lookback_days": int(lookback_days),
            "available_history_days": int(sum(1 for item in history_days if item.get("available"))),
            "current_observed_points": None
            if current_observed is None
            else int(np.sum(current_observed)),
            "current_missing_points": None
            if current_imputed is None
            else int(np.sum(current_imputed)),
            "max_abs_delta_vs_history_median": None
            if not np.any(np.isfinite(current_minus_history_median))
            else float(np.nanmax(np.abs(current_minus_history_median))),
            "max_robust_z_vs_history": None
            if not np.any(np.isfinite(robust_z_vs_history))
            else float(np.nanmax(robust_z_vs_history)),
        },
    }
