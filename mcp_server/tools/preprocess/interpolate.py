from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


def _to_2d(values: Any) -> np.ndarray:
    """
    把输入 values 统一转成 (T, N) 的二维数组。
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"values must be 1D or 2D, got shape={arr.shape}")
    return arr


def _dedup_keep_last(t_ms: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    对相同时间戳去重：保留“最后一次出现”的值。
    t_ms 已排序前/后都可以，本函数会自行排序处理。
    """
    order = np.argsort(t_ms)
    t_sorted = t_ms[order]
    x_sorted = x[order]

    # 反转后 unique 取 first，相当于原序列取 last
    t_rev = t_sorted[::-1]
    x_rev = x_sorted[::-1]

    _, idx = np.unique(t_rev, return_index=True)
    t_d = t_rev[idx]
    x_d = x_rev[idx]

    # 恢复为升序
    asc = np.argsort(t_d)
    return t_d[asc], x_d[asc]


def pre_resample(
    timestamps_ms: List[int],
    values: Any,
    target_interval_sec: float = 5.0,
    method: str = "linear",
    max_gap_sec: float = 300.0,
) -> Dict[str, Any]:
    """
    不等间隔 -> 定频重采样（默认 5 秒一采样）

    当前正式版返回 dict：
    {
      "timestamps_ms": [...],
      "X": [[...], ...],
      "meta": {...}
    }

    说明：
    - 这里只做时间对齐 / 插值 / 重采样
    - 不承担异常判断
    - 是预处理工具，不是固定必走步骤
    """
    if method != "linear":
        raise ValueError("Only method='linear' is implemented in current version")

    if len(timestamps_ms) == 0:
        raise ValueError("timestamps_ms is empty")

    x = _to_2d(values)
    t = np.asarray(timestamps_ms, dtype=np.int64)

    if len(t) != x.shape[0]:
        raise ValueError(f"len(timestamps_ms)={len(t)} must match T={x.shape[0]}")

    step_ms = int(round(float(target_interval_sec) * 1000.0))
    if step_ms <= 0:
        raise ValueError("target_interval_sec must be > 0")

    max_gap_ms = int(round(float(max_gap_sec) * 1000.0))
    if max_gap_ms < 0:
        raise ValueError("max_gap_sec must be >= 0")

    # 排序 + 去重（保留最后一次）
    t_d, x_d = _dedup_keep_last(t, x)

    start = int(t_d[0])
    end = int(t_d[-1])
    target_t = np.arange(start, end + 1, step_ms, dtype=np.int64)

    Tn, N = target_t.shape[0], x_d.shape[1]
    y = np.full((Tn, N), np.nan, dtype=float)

    # 线性插值（列维度独立）
    # 注意：np.interp 不能直接处理 NaN，所以只在有效点上插
    for j in range(N):
        col = x_d[:, j]
        valid = np.isfinite(col)
        if np.sum(valid) < 2:
            continue

        t_valid = t_d[valid].astype(float)
        v_valid = col[valid].astype(float)

        interp_vals = np.interp(
            target_t.astype(float),
            t_valid,
            v_valid,
            left=np.nan,
            right=np.nan,
        )

        # np.interp 对 left/right 不接受 nan 作为真正 “outside mask”
        # 所以这里手动把超出原始有效区间的点置回 NaN
        outside = (target_t < t_valid[0]) | (target_t > t_valid[-1])
        interp_vals = interp_vals.astype(float)
        interp_vals[outside] = np.nan

        y[:, j] = interp_vals

    # 大缺口区间不插值：置 NaN
    gaps = (t_d[1:] - t_d[:-1]).astype(np.int64)
    big_gap_idx = np.where(gaps > max_gap_ms)[0]
    for i in big_gap_idx:
        left_t = t_d[i]
        right_t = t_d[i + 1]
        mask = (target_t > left_t) & (target_t < right_t)
        y[mask, :] = np.nan

    meta = {
        "method": "linear",
        "input_points": int(len(timestamps_ms)),
        "dedup_points": int(len(t_d)),
        "output_points": int(Tn),
        "dims": int(N),
        "target_interval_sec": float(target_interval_sec),
        "max_gap_sec": float(max_gap_sec),
        "nan_ratio": float(np.isnan(y).mean()),
    }

    return {
        "timestamps_ms": target_t.tolist(),
        "X": y.tolist(),
        "meta": meta,
    }


# 兼容 server resolver 的候选名字
interpolate_resample = pre_resample
resample_interpolate = pre_resample
resample_by_interpolation = pre_resample