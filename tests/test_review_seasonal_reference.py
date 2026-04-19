from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from mcp_server.tools.review import seasonal_reference as review_mod


def _write_reference_csv(path: Path, *, kpi_id: str) -> None:
    day_start = datetime(2017, 5, 12, 0, 0, 0)
    lines = ["timestamp,value,KPI ID"]
    for idx in range(1440):
        ts_sec = int((day_start + timedelta(minutes=idx)).timestamp())
        value = 1.0
        lines.append(f"{ts_sec},{value},{kpi_id}")
    path.write_text("\n".join(lines), encoding="utf-8")


def test_review_seasonal_reference_returns_baseline_context(monkeypatch, tmp_path: Path) -> None:
    kpi_id = "test-kpi"
    reference_csv = tmp_path / "2017-05-12.csv"
    _write_reference_csv(reference_csv, kpi_id=kpi_id)
    monkeypatch.setattr(review_mod, "get_reference_csv_for_kpi", lambda _: reference_csv)

    current_values = np.ones((120, 1), dtype=float)
    current_values[10:13, 0] = 8.0

    result = review_mod.review_seasonal_reference(
        kpi_id=kpi_id,
        current_csv_path=str(tmp_path / "current.csv"),
        window_idx=0,
        current_values=current_values.tolist(),
        observed_mask=[1] * 120,
        final_spans=[[10, 12]],
        raw_verdict_spans=[[10, 12]],
        suppressed_evidence_spans=[],
        span_decisions=[
            {
                "reported_span": [10, 12],
                "basis_type": "direct_evidence",
                "supporting_tools": ["detect_zscore"],
                "reason": "obvious local spike fragment",
            }
        ],
    )

    assert result["review_type"] == "seasonal_reference_review"
    assert result["reference_window_quality"]["usable_for_reference"] is True
    assert len(result["reference_values"]) == 120
    assert result["reference_observed_mask"] == [1] * 120
    assert len(result["span_reference_comparisons"]) == 2
    assert "Reference window loaded" in result["review_summary"]
