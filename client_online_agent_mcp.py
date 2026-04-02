from __future__ import annotations

import argparse
import asyncio
import copy
import importlib.util
import json
import os
import re
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from mcp_server.config.runtime_defaults import (
    DEFAULT_MIN_PREDICTED_SPAN_POINTS,
    DEFAULT_STEP_POINTS,
    DEFAULT_WINDOW_POINTS,
)
from mcp_server.kpi_day_execution import (
    DEFAULT_LOG_ROOT as KPI_DEFAULT_LOG_ROOT,
    DEFAULT_MANIFEST_PATH as KPI_DEFAULT_MANIFEST_PATH,
    run_kpi_day_experiment,
)

REPO_ROOT = Path(__file__).resolve().parent
PROMPT_PATH = REPO_ROOT / "mcp_server" / "prompts" / "agent_mcp_anomaly_detection.md"

BASE_URL = "https://api.chatanywhere.tech/v1"
MODEL = "gpt-5-mini"


def _load_system_prompt() -> str:
    fallback = (
        "You are an anomaly localization agent for a univariate KPI window. "
        "Call tools one by one and finish by calling submit_final_verdict."
    )
    try:
        if PROMPT_PATH.exists():
            content = PROMPT_PATH.read_text(encoding="utf-8").strip()
            if content:
                return content
    except Exception as exc:
        print(f"Failed to load prompt file {PROMPT_PATH}: {exc}")
    return fallback


FINAL_VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis_rationale": {
            "type": "string",
            "description": "Sequential reasoning summary for the final anomaly localization decision.",
        },
        "inferred_anomaly_types": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Optional anomaly taxonomy hints inferred from detector evidence.",
        },
        "used_tools_summary": {
            "type": "array",
            "items": {"type": "string"},
            "description": "The ordered tools that materially contributed to the final verdict.",
        },
        "anomalous_spans": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "integer"},
            },
            "description": (
                "A 2D array of anomalous point-index closed intervals inside the current 120-point window, "
                "for example [[10, 15], [99, 103]]. Indices must be inside [0, 119]. "
                "Only spans with length >= 5 should be reported."
            ),
        },
    },
    "required": [
        "analysis_rationale",
        "inferred_anomaly_types",
        "used_tools_summary",
        "anomalous_spans",
    ],
}


def _json_safe_scalar(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(float(value)) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def _json_safe_series(values_1d: np.ndarray) -> List[Optional[float]]:
    arr = np.asarray(values_1d, dtype=float).reshape(-1)
    out: List[Optional[float]] = []
    for value in arr.tolist():
        out.append(None if not np.isfinite(value) else float(value))
    return out


def _json_safe_matrix(values_2d: np.ndarray) -> List[List[Optional[float]]]:
    arr = np.asarray(values_2d, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return [_json_safe_series(row) for row in arr]


def _build_spans_from_mask(mask_1d: np.ndarray) -> List[List[int]]:
    arr = np.asarray(mask_1d, dtype=np.int32).reshape(-1)
    spans: List[List[int]] = []
    start = -1
    in_span = False
    for idx, flag in enumerate(arr.tolist()):
        if flag == 1 and not in_span:
            start = idx
            in_span = True
        elif flag == 0 and in_span:
            spans.append([start, idx - 1])
            in_span = False
    if in_span:
        spans.append([start, len(arr) - 1])
    return spans


def _compress_payload(payload: Any, parent_key: Optional[str] = None) -> Any:
    preserve_numeric_lists = {
        "history_profile_median",
        "history_profile_mad",
        "history_profile_std",
        "current_minus_history_median",
        "current_minus_prev_day",
        "robust_z_vs_history",
        "slot_indices_local",
        "slot_indices_day_global",
        "values",
    }
    keys_to_drop = {
        "X",
        "residual",
        "baseline_mu",
        "baseline_sigma",
        "baseline_inv_cov",
        "coef",
    }

    if isinstance(payload, dict):
        out: Dict[str, Any] = {}
        for key, value in payload.items():
            if key in keys_to_drop:
                continue
            out[key] = _compress_payload(value, parent_key=key)
        return out

    if isinstance(payload, list):
        if (
            parent_key not in preserve_numeric_lists
            and len(payload) > 20
            and all(isinstance(item, (int, float, np.integer, np.floating)) or item is None for item in payload[:10])
        ):
            head = [_compress_payload(item, parent_key=parent_key) for item in payload[:12]]
            tail = [_compress_payload(item, parent_key=parent_key) for item in payload[-3:]]
            return head + [f"... (truncated {len(payload) - 15} items) ..."] + tail
        return [_compress_payload(item, parent_key=parent_key) for item in payload]

    return _json_safe_scalar(payload)


def _normalize_predicted_spans(
    raw_spans: Any,
    window_points: int = DEFAULT_WINDOW_POINTS,
    min_span_points: int = DEFAULT_MIN_PREDICTED_SPAN_POINTS,
) -> Tuple[List[List[int]], List[str]]:
    valid_spans: List[List[int]] = []
    warnings: List[str] = []

    if not isinstance(raw_spans, list):
        return [], ["anomalous_spans is not a list"]

    for idx, span in enumerate(raw_spans):
        if not isinstance(span, list) or len(span) < 2:
            warnings.append(f"span[{idx}] is malformed: {span}")
            continue

        try:
            left = int(span[0])
            right = int(span[1])
        except Exception:
            warnings.append(f"span[{idx}] contains non-integer values: {span}")
            continue

        if left > right:
            warnings.append(f"span[{idx}] has left > right and is discarded: {span}")
            continue

        clipped_left = max(0, left)
        clipped_right = min(window_points - 1, right)
        if clipped_left != left or clipped_right != right:
            warnings.append(
                f"span[{idx}] was clipped from [{left}, {right}] to [{clipped_left}, {clipped_right}]"
            )

        if (clipped_right - clipped_left + 1) < int(min_span_points):
            warnings.append(
                f"span[{idx}] is shorter than {int(min_span_points)} points and is discarded: [{clipped_left}, {clipped_right}]"
            )
            continue

        valid_spans.append([clipped_left, clipped_right])

    return valid_spans, warnings


def _try_extract_preprocessed_window(
    parsed_result: Any,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[int]], Optional[str]]:
    if not isinstance(parsed_result, dict):
        return None, None, None, "preprocessing result is not a dict"

    x_candidate = parsed_result.get("X")
    residual_candidate = parsed_result.get("residual")
    if x_candidate is None and residual_candidate is None:
        return None, None, None, "preprocessing result has neither X nor residual"

    x_arr: Optional[np.ndarray] = None
    residual_arr: Optional[np.ndarray] = None

    if x_candidate is not None:
        try:
            x_arr = np.asarray(x_candidate, dtype=float)
            if x_arr.ndim == 1:
                x_arr = x_arr.reshape(-1, 1)
        except Exception as exc:
            return None, None, None, f"failed to cast preprocessing X to ndarray: {exc}"

    if residual_candidate is not None:
        try:
            residual_arr = np.asarray(residual_candidate, dtype=float)
            if residual_arr.ndim == 1:
                residual_arr = residual_arr.reshape(-1, 1)
        except Exception as exc:
            return None, None, None, f"failed to cast preprocessing residual to ndarray: {exc}"

    ref_rows = x_arr.shape[0] if x_arr is not None else (residual_arr.shape[0] if residual_arr is not None else None)
    ts_candidate = parsed_result.get("timestamps_ms")
    ts_list: Optional[List[int]] = None
    if ts_candidate is not None:
        try:
            ts_list = [int(x) for x in ts_candidate]
        except Exception as exc:
            return None, None, None, f"failed to parse preprocessing timestamps_ms: {exc}"
        if ref_rows is not None and len(ts_list) != ref_rows:
            return None, None, None, "timestamps length does not match preprocessing rows"

    return x_arr, residual_arr, ts_list, None


def _extract_json_candidate_blocks(content: str) -> List[str]:
    if not content:
        return []

    out: List[str] = []
    stack = 0
    start_idx: Optional[int] = None
    for idx, ch in enumerate(content):
        if ch == "{":
            if stack == 0:
                start_idx = idx
            stack += 1
        elif ch == "}":
            if stack > 0:
                stack -= 1
                if stack == 0 and start_idx is not None:
                    out.append(content[start_idx : idx + 1])
                    start_idx = None
    fenced = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", content)
    out.extend(fenced)
    return list(dict.fromkeys(out))


def _try_parse_final_verdict_from_content(content: Any) -> Optional[Dict[str, Any]]:
    if content is None:
        return None

    if isinstance(content, list):
        text = "\n".join(str(item.get("text", "")) if isinstance(item, dict) else str(item) for item in content)
    else:
        text = str(content)

    required = {
        "analysis_rationale",
        "inferred_anomaly_types",
        "used_tools_summary",
        "anomalous_spans",
    }
    for candidate in _extract_json_candidate_blocks(text):
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if isinstance(parsed, dict) and required.issubset(set(parsed.keys())):
            return parsed
    return None


class QwenMCPAgentRunner:
    def __init__(self) -> None:
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()

        load_dotenv()
        api_key = os.getenv("CHATANYWHERE_API_KEY")
        if not api_key:
            raise RuntimeError("Missing CHATANYWHERE_API_KEY in .env configuration.")

        self.llm = AsyncOpenAI(api_key=api_key, base_url=BASE_URL, timeout=180.0)

    async def connect_mcp(self) -> None:
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server.server"],
            env=None,
        )
        read, write = await self.exit_stack.enter_async_context(stdio_client(server_params))
        self.session = await self.exit_stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()

    async def get_openai_tools(self) -> List[Dict[str, Any]]:
        assert self.session is not None, "MCP session is not connected."
        tools_response = await self.session.list_tools()

        hidden_input_keys = {
            "X",
            "values",
            "timestamps_ms",
            "baseline",
            "series_id",
            "date",
            "start_slot",
            "end_slot_exclusive",
            "current_values",
            "current_observed_mask",
            "current_imputed_mask",
        }

        openai_tools = []
        for tool in tools_response.tools:
            if tool.name == "detect_prophet" and importlib.util.find_spec("prophet") is None:
                continue
            schema = copy.deepcopy(tool.inputSchema)
            properties = schema.get("properties", {}) or {}
            required = schema.get("required", []) or []
            for key in hidden_input_keys:
                properties.pop(key, None)
            required = [item for item in required if item not in hidden_input_keys]

            properties["thought_process"] = {
                "type": "string",
                "description": "(MANDATORY) Explain the evidence and why this tool is the next best action.",
            }
            if "thought_process" not in required:
                required.insert(0, "thought_process")

            schema["properties"] = properties
            schema["required"] = required
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": schema,
                    },
                }
            )

        final_schema = copy.deepcopy(FINAL_VERDICT_SCHEMA)
        final_schema["properties"]["thought_process"] = {
            "type": "string",
            "description": "(MANDATORY) Summarize the final diagnosis before submitting the verdict.",
        }
        final_schema["required"].insert(0, "thought_process")
        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": "submit_final_verdict",
                    "description": "Submit the final KPI-window anomaly localization verdict and stop execution immediately.",
                    "parameters": final_schema,
                },
            }
        )
        return openai_tools

    async def run_sequential_state_machine(
        self,
        data_matrix: np.ndarray,
        timestamps_ms: List[int],
        config: Dict[str, Any],
    ) -> Dict[str, Any]:
        data_matrix = np.asarray(data_matrix, dtype=float)
        if data_matrix.ndim == 1:
            data_matrix = data_matrix.reshape(-1, 1)

        total_points, dims = data_matrix.shape
        window_points = int(config.get("window_points", DEFAULT_WINDOW_POINTS))
        step_points = int(config.get("step_points", DEFAULT_STEP_POINTS))
        max_turns = int(config.get("max_turns", 6))

        target_series_id = str(config.get("target_series_id", "Unknown"))
        target_date = str(config.get("target_date", "Unknown"))
        source_csv_path = str(config.get("source_csv_path", "Unknown"))
        window_idx_offset = int(config.get("window_idx_offset", 0))
        window_start_slot = int(config.get("window_start_slot", 0))
        window_end_slot_exclusive = int(config.get("window_end_slot_exclusive", window_points))

        observed_mask_cfg = config.get("observed_mask")
        imputed_mask_cfg = config.get("imputed_mask")

        mcp_tools_schema = await self.get_openai_tools()
        system_prompt = _load_system_prompt()
        run_start_time = time.perf_counter()
        cycles = []

        if total_points < window_points:
            return {
                "cycles": [],
                "full_run_runtime_ms": round((time.perf_counter() - run_start_time) * 1000.0, 3),
            }

        for start in range(0, total_points - window_points + 1, step_points):
            end = start + window_points
            current_window_idx = window_idx_offset + (start // step_points)

            raw_window = data_matrix[start:end].copy()
            ts_window = timestamps_ms[start:end] if timestamps_ms else []
            current_detection_window = raw_window.copy()
            current_timestamps_ms = [int(x) for x in ts_window]

            observed_mask = np.asarray(
                observed_mask_cfg if observed_mask_cfg is not None else np.isfinite(raw_window[:, 0]).astype(np.int32),
                dtype=np.int32,
            ).reshape(-1)
            imputed_mask = np.asarray(
                imputed_mask_cfg if imputed_mask_cfg is not None else (~np.isfinite(raw_window[:, 0])).astype(np.int32),
                dtype=np.int32,
            ).reshape(-1)
            if observed_mask.shape[0] != raw_window.shape[0]:
                observed_mask = np.isfinite(raw_window[:, 0]).astype(np.int32)
            if imputed_mask.shape[0] != raw_window.shape[0]:
                imputed_mask = (~np.isfinite(raw_window[:, 0])).astype(np.int32)

            missing_spans = _build_spans_from_mask(imputed_mask)
            finite_values = raw_window[:, 0][np.isfinite(raw_window[:, 0])]
            diff_std = float(np.nanstd(np.diff(finite_values))) if finite_values.size >= 2 else 0.0
            payload = {
                "values_raw_with_nulls": _json_safe_series(raw_window[:, 0]),
                "observed_mask": observed_mask.astype(int).tolist(),
                "imputed_mask": imputed_mask.astype(int).tolist(),
                "missing_local_indices": np.flatnonzero(imputed_mask == 1).astype(int).tolist(),
                "missing_local_spans": missing_spans,
            }
            summary = (
                "### KPI Window Profile\n"
                f"- Series ID: {target_series_id}\n"
                f"- Date: {target_date}\n"
                f"- Source CSV: {source_csv_path}\n"
                f"- Window index: {current_window_idx}\n"
                f"- Day slot range: [{window_start_slot}, {window_end_slot_exclusive})\n"
                f"- Data shape: [{end - start} points x {dims} dim]\n"
                f"- Observed points: {int(np.sum(observed_mask))}/{end - start}\n"
                f"- Missing points: {int(np.sum(imputed_mask))}/{end - start}\n"
                f"- Missing spans: {missing_spans}\n"
                f"- Std over observed values: {float(np.nanstd(raw_window[:, 0])):.6f}\n"
                f"- Diff-std over observed values: {diff_std:.6f}\n\n"
                "### Raw Aligned Window Payload\n"
                "The values below are the raw aligned KPI observations for this window. "
                "Missing slots are kept as null and must not be assumed to be already interpolated.\n"
                f"```json\n{json.dumps(payload, ensure_ascii=False, allow_nan=False)}\n```\n"
            )

            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Analyze the following KPI window:\n{summary}"},
            ]

            window_start_time = time.perf_counter()
            run_log_trace = []
            token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            final_verdict: Dict[str, Any] = {
                "analysis_rationale": "Max turns reached without an explicit final verdict.",
                "inferred_anomaly_types": [],
                "used_tools_summary": ["runtime_error_max_turns"],
                "anomalous_spans": [],
                "runtime_error": "max_turns_reached_without_verdict",
            }
            data_state = {
                "active_signal_source": "raw",
                "original_missing_points": int(np.sum(imputed_mask)),
                "remaining_missing_points": int(np.sum(imputed_mask)),
                "interpolation_applied": False,
                "smoothing_applied": False,
                "interpolated_points": 0,
            }

            for turn in range(max_turns):
                if turn == 0:
                    allowed_names = {"extract_features_basic"}
                    current_tools = [tool for tool in mcp_tools_schema if tool["function"]["name"] in allowed_names]
                elif turn == 1:
                    allowed_names = {"pre_smooth", "pre_interpolate"}
                    current_tools = [tool for tool in mcp_tools_schema if tool["function"]["name"] in allowed_names]
                    current_tools.append(
                        {
                            "type": "function",
                            "function": {
                                "name": "skip_preprocessing",
                                "description": "Explicitly declare that preprocessing is unnecessary for this window.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "thought_process": {
                                            "type": "string",
                                            "description": "(MANDATORY) Explain why preprocessing is skipped.",
                                        }
                                    },
                                    "required": ["thought_process"],
                                },
                            },
                        }
                    )
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "System Directive: Turn 2 is the preprocessing gate. "
                                "You must call pre_interpolate, pre_smooth, or skip_preprocessing."
                            ),
                        }
                    )
                elif turn == max_turns - 2:
                    allowed_names = {"fetch_same_slot_history"}
                    current_tools = [tool for tool in mcp_tools_schema if tool["function"]["name"] in allowed_names]
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "System Directive: Before the final verdict, you must call fetch_same_slot_history exactly once "
                                "to perform the fixed historical recheck for this KPI window."
                            ),
                        }
                    )
                elif turn == max_turns - 1:
                    allowed_names = {"submit_final_verdict"}
                    current_tools = [tool for tool in mcp_tools_schema if tool["function"]["name"] in allowed_names]
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "System Warning: this is the final turn. You must call submit_final_verdict now. "
                                "If you reuse detector spans, convert half-open [start, end) to closed [start, end-1]."
                            ),
                        }
                    )
                else:
                    allowed_names = {
                        "detect_zscore",
                        "detect_mean_shift",
                        "detect_sr",
                        "detect_ar",
                        "detect_prophet",
                        "classify_anomaly_event",
                    }
                    current_tools = [tool for tool in mcp_tools_schema if tool["function"]["name"] in allowed_names]

                print(f"[Agent Turn {turn + 1}/{max_turns}] reasoning...")
                resp = None
                llm_fatal_error: Optional[str] = None
                t_llm_start = time.perf_counter()
                for attempt in range(3):
                    try:
                        resp = await self.llm.chat.completions.create(
                            model=MODEL,
                            messages=messages,
                            tools=current_tools,
                            tool_choice="auto",
                            temperature=0.0,
                            parallel_tool_calls=False,
                        )
                        break
                    except Exception as exc:
                        if attempt == 2:
                            llm_fatal_error = str(exc)
                            break
                        await asyncio.sleep(5.0 * (2 ** attempt))

                if resp is None:
                    final_verdict = {
                        "analysis_rationale": f"LLM API failure: {llm_fatal_error}",
                        "inferred_anomaly_types": [],
                        "used_tools_summary": ["runtime_error_llm_api"],
                        "anomalous_spans": [],
                        "runtime_error": llm_fatal_error or "unknown_llm_api_error",
                    }
                    run_log_trace.append(
                        {
                            "stage": "runtime_error",
                            "turn": turn + 1,
                            "llm_content_rationale": "",
                            "tool_name": None,
                            "tool_arguments": None,
                            "tool_result": None,
                            "error": llm_fatal_error or "unknown_llm_api_error",
                            "latency_ms": round((time.perf_counter() - t_llm_start) * 1000.0, 3),
                        }
                    )
                    break

                if getattr(resp, "usage", None):
                    token_usage["prompt_tokens"] += int(resp.usage.prompt_tokens or 0)
                    token_usage["completion_tokens"] += int(resp.usage.completion_tokens or 0)
                    token_usage["total_tokens"] += int(resp.usage.total_tokens or 0)

                msg = resp.choices[0].message
                messages.append(msg.model_dump(exclude_none=True))

                turn_trace = {
                    "stage": "agent_call",
                    "turn": turn + 1,
                    "llm_content_rationale": "",
                    "tool_name": None,
                    "tool_arguments": None,
                    "tool_result": None,
                    "error": None,
                    "latency_ms": 0.0,
                }

                tool_calls = getattr(msg, "tool_calls", None)
                if not tool_calls:
                    recovered = _try_parse_final_verdict_from_content(msg.content)
                    if recovered is not None:
                        turn_trace["tool_name"] = "submit_final_verdict_recovered_from_content"
                        turn_trace["tool_arguments"] = copy.deepcopy(recovered)
                        turn_trace["llm_content_rationale"] = msg.content or ""
                        run_log_trace.append(turn_trace)
                        final_verdict = recovered
                        break
                    turn_trace["llm_content_rationale"] = msg.content or ""
                    turn_trace["error"] = "llm_stopped_without_tool_call"
                    run_log_trace.append(turn_trace)
                    break

                if len(tool_calls) > 1:
                    tool_calls = [tool_calls[0]]
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "System Override: parallel tool calls are not allowed here. "
                                "Only the first requested tool was executed."
                            ),
                        }
                    )

                tool_call = tool_calls[0]
                func_name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    args = {}

                extracted_thought = args.pop("thought_process", "")
                turn_trace["tool_name"] = func_name
                turn_trace["tool_arguments"] = copy.deepcopy(args)
                turn_trace["llm_content_rationale"] = extracted_thought if extracted_thought else (msg.content or "")

                if func_name == "submit_final_verdict":
                    run_log_trace.append(turn_trace)
                    final_verdict = args
                    break

                t_tool_start = time.perf_counter()
                if func_name == "skip_preprocessing":
                    parsed_result = {"result": "Preprocessing explicitly skipped by agent."}
                    ok = True
                    error = None
                else:
                    if func_name.startswith("pre_"):
                        args["values"] = _json_safe_matrix(current_detection_window)
                    else:
                        args["X"] = _json_safe_matrix(current_detection_window)

                    if func_name in {
                        "extract_features_basic",
                        "detect_zscore",
                        "detect_mean_shift",
                        "detect_sr",
                        "detect_ar",
                        "detect_prophet",
                        "pre_interpolate",
                    }:
                        args["timestamps_ms"] = current_timestamps_ms

                    if func_name == "fetch_same_slot_history":
                        args["series_id"] = target_series_id
                        args["date"] = target_date
                        args["start_slot"] = int(window_start_slot)
                        args["end_slot_exclusive"] = int(window_end_slot_exclusive)
                        args["current_values"] = _json_safe_series(raw_window[:, 0])
                        args["current_observed_mask"] = observed_mask.astype(int).tolist()
                        args["current_imputed_mask"] = imputed_mask.astype(int).tolist()

                    try:
                        assert self.session is not None, "MCP session is not connected."
                        raw_tool_result = await self.session.call_tool(func_name, args)
                        parsed_result = {}
                        for content in raw_tool_result.content:
                            if isinstance(content, types.TextContent):
                                try:
                                    parsed_result = json.loads(content.text)
                                except Exception:
                                    parsed_result = {"result_text": content.text}
                                break
                        ok = True
                        error = None
                    except Exception as exc:
                        parsed_result = {"error": str(exc)}
                        ok = False
                        error = str(exc)

                turn_trace["latency_ms"] = round((time.perf_counter() - t_tool_start) * 1000.0, 3)
                compressed_result = _compress_payload(parsed_result)
                turn_trace["tool_result"] = compressed_result
                turn_trace["error"] = error
                run_log_trace.append(turn_trace)

                if ok and func_name == "pre_smooth":
                    new_x, residual_x, new_ts, preprocess_error = _try_extract_preprocessed_window(parsed_result)
                    use_residual = bool((args.get("config") or {}).get("return_residual", False))
                    candidate_x = residual_x if use_residual and residual_x is not None else new_x
                    candidate_name = "residual" if use_residual and residual_x is not None else "smoothed_signal"
                    if preprocess_error is None and candidate_x is not None and candidate_x.shape == current_detection_window.shape:
                        current_detection_window = candidate_x
                        if new_ts is not None:
                            current_timestamps_ms = new_ts
                        data_state["active_signal_source"] = candidate_name
                        data_state["smoothing_applied"] = True
                        data_state["remaining_missing_points"] = int(np.sum(np.isnan(current_detection_window[:, 0])))
                        messages.append(
                            {
                                "role": "system",
                                "content": (
                                    f"Smoothing was applied successfully. Downstream detectors must now reason on the {candidate_name}."
                                ),
                            }
                        )
                    else:
                        messages.append(
                            {
                                "role": "system",
                                "content": f"Smoothing result was not applied because it was invalid: {preprocess_error}",
                            }
                        )

                if ok and func_name == "pre_interpolate":
                    new_x, _residual_unused, new_ts, preprocess_error = _try_extract_preprocessed_window(parsed_result)
                    if preprocess_error is None and new_x is not None and new_x.shape == current_detection_window.shape:
                        current_detection_window = new_x
                        if new_ts is not None:
                            current_timestamps_ms = new_ts
                        data_state["active_signal_source"] = "interpolated_signal"
                        data_state["interpolation_applied"] = True
                        data_state["interpolated_points"] = int(
                            np.sum(np.asarray(parsed_result.get("is_imputed", []), dtype=np.int32))
                        )
                        data_state["remaining_missing_points"] = int(
                            np.sum(np.asarray(parsed_result.get("remaining_missing_mask", []), dtype=np.int32))
                        )
                        messages.append(
                            {
                                "role": "system",
                                "content": (
                                    "Short-gap interpolation was applied successfully. "
                                    f"Remaining missing points after interpolation: {data_state['remaining_missing_points']}."
                                ),
                            }
                        )
                    else:
                        messages.append(
                            {
                                "role": "system",
                                "content": f"Interpolation result was not applied because it was invalid: {preprocess_error}",
                            }
                        )

                result_str = json.dumps(compressed_result, ensure_ascii=False, allow_nan=False)
                max_payload_chars = 16000 if func_name == "fetch_same_slot_history" else 4000
                if len(result_str) > max_payload_chars:
                    result_str = result_str[: max_payload_chars - 500] + "... [payload truncated by client]"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": func_name,
                        "content": result_str,
                    }
                )

            cycles.append(
                {
                    "cycle_idx": current_window_idx,
                    "span": {"start": start, "end": end},
                    "agent_result": {
                        "final_verdict": final_verdict,
                        "run_log_trace": run_log_trace,
                        "token_usage": token_usage,
                        "latency_ms": round((time.perf_counter() - window_start_time) * 1000.0, 3),
                        "data_state": data_state,
                    },
                }
            )

        return {
            "cycles": cycles,
            "full_run_runtime_ms": round((time.perf_counter() - run_start_time) * 1000.0, 3),
        }

    async def close(self) -> None:
        await self.exit_stack.aclose()


async def main_kpi() -> None:
    parser = argparse.ArgumentParser(description="Run the KPI day-level LLM-MCP anomaly localization experiment.")
    parser.add_argument("--manifest-path", type=str, default=str(KPI_DEFAULT_MANIFEST_PATH))
    parser.add_argument("--log-root", type=str, default=str(KPI_DEFAULT_LOG_ROOT))
    parser.add_argument("--rebuild-manifest", action="store_true")
    parser.add_argument("--series-id", type=str, default="")
    parser.add_argument("--date", type=str, default="")
    args = parser.parse_args()

    await run_kpi_day_experiment(
        runner_factory=QwenMCPAgentRunner,
        manifest_path=Path(args.manifest_path),
        log_root=Path(args.log_root),
        rebuild_manifest=bool(args.rebuild_manifest),
        series_id_filter=args.series_id,
        date_filter=args.date,
    )


if __name__ == "__main__":
    asyncio.run(main_kpi())
