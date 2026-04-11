from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure_output_dir(input_path: Path, output_dir: Optional[Path]) -> Path:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    if input_path.is_dir():
        target = input_path / "agent_process_reports"
    else:
        target = input_path.parent / "agent_process_reports"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _iter_run_logs(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(input_path.glob("run_kpi_*.json"))


def _fmt_float(value: Any, digits: int = 6) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def _fmt_span_list(spans: Any) -> str:
    if not isinstance(spans, list) or not spans:
        return "[]"
    return json.dumps(spans, ensure_ascii=False)


def _fmt_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def _truncate(text: Any, limit: int = 600) -> str:
    if text is None:
        return ""
    value = str(text)
    if len(value) <= limit:
        return value
    return value[:limit] + "...(truncated)"


def _safe_list(data: Any) -> List[Any]:
    return data if isinstance(data, list) else []


def _safe_dict(data: Any) -> Dict[str, Any]:
    return data if isinstance(data, dict) else {}


def _render_header(title: str, level: int = 1) -> str:
    return f"{'#' * level} {title}\n"


def _summarize_x_block(x_block: Any) -> Dict[str, Any]:
    block = _safe_dict(x_block)
    if not block:
        return {}
    return {
        "shape": block.get("shape"),
        "finite_points_dim0": block.get("finite_points_dim0"),
        "missing_points_dim0": block.get("missing_points_dim0"),
        "head_dim0": block.get("head_dim0"),
        "tail_dim0": block.get("tail_dim0"),
    }


def _summarize_timestamps_block(ts_block: Any) -> Dict[str, Any]:
    block = _safe_dict(ts_block)
    if not block:
        return {}
    return {
        "length": block.get("length"),
        "start": block.get("start"),
        "end": block.get("end"),
    }


def _summarize_tool_arguments(args: Any) -> Dict[str, Any]:
    payload = _safe_dict(args)
    if not payload:
        return {}
    summary: Dict[str, Any] = {}
    if "config" in payload:
        summary["config"] = payload.get("config")
    if "X" in payload:
        summary["X_summary"] = _summarize_x_block(payload.get("X"))
    if "timestamps_ms" in payload:
        summary["timestamps_summary"] = _summarize_timestamps_block(payload.get("timestamps_ms"))
    for key in [
        "final_spans",
        "raw_verdict_spans",
        "suppressed_evidence_spans",
        "span_decisions",
        "pool_summary",
        "kpi_id",
        "current_csv_path",
        "window_idx",
        "observed_mask",
        "candidate_records",
    ]:
        if key in payload:
            summary[key] = payload.get(key)
    for key in payload.keys():
        if key not in summary and key not in {"X", "timestamps_ms"}:
            summary[key] = payload.get(key)
    return summary


def _summarize_tool_result(tool_name: str, result: Any) -> Dict[str, Any]:
    payload = _safe_dict(result)
    if not payload:
        return {}

    if tool_name == "extract_features_basic":
        meta = _safe_dict(payload.get("meta"))
        return {
            "meta": meta,
        }

    if tool_name.startswith("detect_"):
        return {
            "detector": payload.get("detector"),
            "score": payload.get("score"),
            "threshold": payload.get("threshold"),
            "events": payload.get("events"),
            "top_indices": payload.get("top_indices"),
            "top_scores": payload.get("top_scores"),
            "top_point": payload.get("top_point"),
            "details": payload.get("details"),
        }

    if tool_name == "review_seasonal_reference":
        return {
            "reference_window_quality": payload.get("reference_window_quality"),
            "reference_window_stats": payload.get("reference_window_stats"),
            "candidate_pool_summary": payload.get("candidate_pool_summary"),
            "review_recommendation": payload.get("review_recommendation"),
            "recommended_candidate_id": payload.get("recommended_candidate_id"),
            "recommended_candidate_type": payload.get("recommended_candidate_type"),
            "recommended_span": payload.get("recommended_span"),
            "review_summary": payload.get("review_summary"),
            "candidate_reviews": payload.get("candidate_reviews"),
            "span_actions": payload.get("span_actions"),
        }

    if tool_name.startswith("submit_final_verdict"):
        return payload

    return payload


def _render_trace_block(trace: Dict[str, Any]) -> str:
    stage = trace.get("stage")
    turn = trace.get("turn")
    tool_name = trace.get("tool_name")
    latency_ms = trace.get("latency_ms")
    rationale = _truncate(trace.get("llm_content_rationale", ""), 1200)
    tool_args = _summarize_tool_arguments(trace.get("tool_arguments"))
    tool_result = _summarize_tool_result(str(tool_name or ""), trace.get("tool_result"))

    lines = []
    lines.append(_render_header(f"轮次 {turn}: {tool_name}", 4).rstrip())
    lines.append(f"- 阶段: `{stage}`")
    lines.append(f"- 工具: `{tool_name}`")
    lines.append(f"- 本轮 LLM 判断/原因: {_truncate(rationale, 1500) or 'N/A'}")
    lines.append(f"- 耗时(ms): `{latency_ms}`")
    lines.append("- 工具参数摘要:")
    lines.append("```json")
    lines.append(_fmt_json(tool_args))
    lines.append("```")
    lines.append("- 工具输出摘要:")
    lines.append("```json")
    lines.append(_fmt_json(tool_result))
    lines.append("```")
    return "\n".join(lines) + "\n"


def _render_candidate_reviews(candidate_reviews: Iterable[Any], limit: int = 8) -> str:
    reviews = _safe_list(list(candidate_reviews))
    if not reviews:
        return "无候选 review 记录。"
    lines: List[str] = []
    for idx, item in enumerate(reviews[:limit], start=1):
        review = _safe_dict(item)
        lines.append(f"{idx}. `candidate_id={review.get('candidate_id')}`")
        lines.append(f"   - 类型: `{review.get('candidate_type')}`")
        lines.append(f"   - span: `{review.get('candidate_span')}`")
        lines.append(f"   - 来源工具: `{review.get('anchor_source_tool')}`")
        lines.append(f"   - basis: `{review.get('basis_type')}`")
        lines.append(f"   - vote: `{review.get('review_vote')}`")
        lines.append(f"   - reason_codes: `{review.get('reason_codes')}`")
        lines.append(f"   - 说明: {_truncate(review.get('reason'), 500) or 'N/A'}")
    if len(reviews) > limit:
        lines.append(f"- 其余 {len(reviews) - limit} 条未展开。")
    return "\n".join(lines)


def _render_window(window: Dict[str, Any]) -> str:
    llm_prediction = _safe_dict(window.get("llm_prediction"))
    ground_truth = _safe_dict(window.get("ground_truth"))
    trace = _safe_list(window.get("agent_trace_log"))
    review_trace = _safe_dict(llm_prediction.get("secondary_review_trace"))
    review_output = _safe_dict(llm_prediction.get("secondary_review_tool_output"))

    lines: List[str] = []
    lines.append(_render_header(f"窗口 {window.get('target_window_idx')}", 2).rstrip())
    lines.append("")
    lines.append(_render_header("一、窗口输入概况", 3).rstrip())
    lines.append(f"- KPI: `{window.get('kpi_id')}`")
    lines.append(f"- 日期: `{window.get('date')}`")
    lines.append(f"- 窗口范围: `{window.get('window_range')}`")
    lines.append(f"- 时间范围(ms): `{window.get('window_timestamp_range_ms')}`")
    lines.append(f"- 观测点数: `{window.get('observed_points')}`")
    lines.append(f"- 缺失点数: `{window.get('missing_points')}`")
    lines.append(f"- 缺失概况: `{window.get('missing_profile')}`")
    lines.append("")

    lines.append(_render_header("二、Agent 逐轮行为", 3).rstrip())
    for item in trace:
        lines.append(_render_trace_block(_safe_dict(item)).rstrip())
    if not trace:
        lines.append("无 Agent trace。")
    lines.append("")

    lines.append(_render_header("三、第一阶段结论", 3).rstrip())
    lines.append(f"- 调用工具顺序: `{window.get('tools_called')}`")
    lines.append(f"- LLM 综合分析: {_truncate(llm_prediction.get('analysis_rationale'), 2000) or 'N/A'}")
    lines.append(f"- 推断异常类型: `{llm_prediction.get('inferred_anomaly_types')}`")
    lines.append(f"- tool 使用摘要: `{llm_prediction.get('used_tools_summary')}`")
    lines.append(f"- evidence_spans: `{_fmt_span_list(llm_prediction.get('evidence_spans'))}`")
    lines.append(f"- raw verdict spans: `{_fmt_span_list(llm_prediction.get('anomalous_spans_raw_verdict'))}`")
    lines.append(f"- first-stage final spans: `{_fmt_span_list(llm_prediction.get('anomalous_spans_first_stage_final'))}`")
    lines.append(f"- suppressed evidence spans: `{_fmt_span_list(llm_prediction.get('suppressed_evidence_spans'))}`")
    lines.append("")

    lines.append(_render_header("四、Review 阶段", 3).rstrip())
    lines.append(f"- Review recommendation: `{llm_prediction.get('secondary_review_recommendation')}`")
    lines.append(f"- Recommended candidate id: `{llm_prediction.get('secondary_review_recommended_candidate_id')}`")
    lines.append(f"- Recommended candidate type: `{llm_prediction.get('secondary_review_recommended_candidate_type')}`")
    lines.append(f"- Recommended span: `{llm_prediction.get('secondary_review_recommended_span')}`")
    lines.append(f"- Review summary: {_truncate(llm_prediction.get('secondary_review_summary'), 1200) or 'N/A'}")
    lines.append("- Review tool 输入摘要:")
    lines.append("```json")
    lines.append(_fmt_json(_summarize_tool_arguments(review_trace.get("tool_arguments"))))
    lines.append("```")
    lines.append("- Review tool 输出摘要:")
    lines.append("```json")
    lines.append(_fmt_json(_summarize_tool_result("review_seasonal_reference", review_output)))
    lines.append("```")
    lines.append("- Candidate review 详情:")
    lines.append(_render_candidate_reviews(review_output.get("candidate_reviews", [])))
    lines.append("")

    lines.append(_render_header("五、最终输出", 3).rstrip())
    lines.append(f"- review-adjusted spans: `{_fmt_span_list(llm_prediction.get('anomalous_spans_review_adjusted'))}`")
    lines.append(f"- final anomalous spans: `{_fmt_span_list(llm_prediction.get('anomalous_spans'))}`")
    lines.append(f"- predicted positive indices: `{llm_prediction.get('predicted_positive_indices')}`")
    lines.append(f"- ground-truth positive indices: `{ground_truth.get('positive_indices')}`")
    lines.append(f"- eval status: `{window.get('eval_status')}`")
    lines.append(f"- point confusion: `{window.get('point_confusion_summary')}`")
    lines.append(f"- point metrics: `{window.get('point_metrics')}`")
    lines.append(f"- latency(ms): `{window.get('latency_ms')}`")
    lines.append(f"- token usage: `{window.get('token_usage')}`")
    lines.append("")
    return "\n".join(lines)


def _render_run_report(run_log: Dict[str, Any], source_path: Path) -> str:
    lines: List[str] = []
    lines.append(_render_header("Agent 全过程离线还原报告").rstrip())
    lines.append("")
    lines.append(_render_header("一、运行概览", 2).rstrip())
    lines.append(f"- 源日志: `{source_path}`")
    lines.append(f"- KPI: `{run_log.get('kpi_id')}`")
    lines.append(f"- 日期: `{run_log.get('date')}`")
    lines.append(f"- CSV: `{run_log.get('csv_path')}`")
    lines.append(f"- formal valid: `{run_log.get('run_valid_for_formal_eval')}`")
    lines.append(f"- evaluated windows: `{run_log.get('evaluated_windows')}`")
    lines.append(f"- excluded windows: `{run_log.get('excluded_windows')}`")
    lines.append(f"- total latency(ms): `{run_log.get('total_latency_ms')}`")
    lines.append(f"- total token usage: `{run_log.get('total_token_usage')}`")
    lines.append(f"- point confusion: `{run_log.get('point_confusion_summary')}`")
    lines.append(f"- point metrics: `{run_log.get('point_metrics')}`")
    lines.append(f"- window status counts: `{run_log.get('window_status_counts')}`")
    lines.append(f"- excluded reason counts: `{run_log.get('excluded_reason_counts')}`")
    lines.append("")

    for window in _safe_list(run_log.get("windows_results")):
        lines.append(_render_window(_safe_dict(window)))

    return "\n".join(lines).strip() + "\n"


def _build_index_row(run_log: Dict[str, Any], source_path: Path, report_path: Path) -> Dict[str, Any]:
    confusion = _safe_dict(run_log.get("point_confusion_summary"))
    metrics = _safe_dict(run_log.get("point_metrics"))
    return {
        "kpi_id": run_log.get("kpi_id"),
        "date": run_log.get("date"),
        "valid": run_log.get("run_valid_for_formal_eval"),
        "tp": confusion.get("tp", 0),
        "fp": confusion.get("fp", 0),
        "fn": confusion.get("fn", 0),
        "precision": metrics.get("precision", 0),
        "recall": metrics.get("recall", 0),
        "f1": metrics.get("f1", 0),
        "tokens": _safe_dict(run_log.get("total_token_usage")).get("total_tokens", 0),
        "latency_ms": run_log.get("total_latency_ms", 0),
        "source_path": str(source_path),
        "report_path": report_path.name,
    }


def _render_index(rows: List[Dict[str, Any]]) -> str:
    valid_runs = sum(1 for row in rows if bool(row.get("valid")))
    tp = sum(int(row.get("tp", 0)) for row in rows)
    fp = sum(int(row.get("fp", 0)) for row in rows)
    fn = sum(int(row.get("fn", 0)) for row in rows)
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    lines: List[str] = []
    lines.append(_render_header("Agent 过程汇总目录").rstrip())
    lines.append("")
    lines.append(_render_header("一、整体概览", 2).rstrip())
    lines.append(f"- 运行总数: `{len(rows)}`")
    lines.append(f"- Valid 运行数: `{valid_runs}`")
    lines.append(f"- Invalid 运行数: `{len(rows) - valid_runs}`")
    lines.append(f"- TP: `{tp}`")
    lines.append(f"- FP: `{fp}`")
    lines.append(f"- FN: `{fn}`")
    lines.append(f"- Precision: `{_fmt_float(precision)}`")
    lines.append(f"- Recall: `{_fmt_float(recall)}`")
    lines.append(f"- F1: `{_fmt_float(f1)}`")
    lines.append("")
    lines.append(_render_header("二、单日明细", 2).rstrip())
    lines.append("")
    lines.append("| KPI | 日期 | Valid | TP | FP | FN | Precision | Recall | F1 | Tokens | Latency(s) | 详情报告 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in sorted(rows, key=lambda item: (str(item.get("date")), str(item.get("kpi_id")))):
        latency_sec = float(row.get("latency_ms", 0.0)) / 1000.0
        lines.append(
            "| {kpi} | {date} | {valid} | {tp} | {fp} | {fn} | {precision} | {recall} | {f1} | {tokens} | {latency:.2f} | [{report}]({report}) |".format(
                kpi=row.get("kpi_id"),
                date=row.get("date"),
                valid=row.get("valid"),
                tp=row.get("tp"),
                fp=row.get("fp"),
                fn=row.get("fn"),
                precision=row.get("precision"),
                recall=row.get("recall"),
                f1=row.get("f1"),
                tokens=row.get("tokens"),
                latency=latency_sec,
                report=row.get("report_path"),
            )
        )
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline agent-process summarizer for existing run logs."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to a single run_kpi_*.json file or a directory containing run logs.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Directory for generated markdown reports. Defaults to <input>/agent_process_reports.",
    )
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_dir = _ensure_output_dir(input_path, Path(args.output_dir).resolve() if args.output_dir else None)
    run_logs = _iter_run_logs(input_path)
    if not run_logs:
        raise FileNotFoundError(f"No run log files found under: {input_path}")

    index_rows: List[Dict[str, Any]] = []
    for source_path in run_logs:
        run_log = _read_json(source_path)
        report_name = source_path.stem + "_agent_process.md"
        report_path = output_dir / report_name
        report_text = _render_run_report(run_log, source_path)
        report_path.write_text(report_text, encoding="utf-8-sig")
        index_rows.append(_build_index_row(run_log, source_path, report_path))

    index_path = output_dir / "index.md"
    index_path.write_text(_render_index(index_rows), encoding="utf-8-sig")

    print(f"Generated {len(run_logs)} report(s) in: {output_dir}")
    print(f"Index report: {index_path}")


if __name__ == "__main__":
    main()
