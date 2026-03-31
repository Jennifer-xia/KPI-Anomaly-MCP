from __future__ import annotations

import asyncio
import copy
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

from mcp_server.config.runtime_defaults import DEFAULT_WINDOW_POINTS

PROMPT_PATH = Path(__file__).resolve().parent / "mcp_server" / "prompts" / "agent_mcp_anomaly_detection.md"

BASE_URL = "https://api.chatanywhere.tech/v1"
MODEL = "gpt-5-mini"
DEFAULT_FLATLINE_STD_THRESHOLD = float(os.getenv("SMD_FLATLINE_STD_THRESHOLD", "1e-4"))
DEFAULT_SMD_ROOT = Path(r"D:\AIOps\CSTCloudOps\datasets-main\MTS\SMD")
DEFAULT_PREPARED_LABEL_ROOT = Path(r"D:\AIOps\mcp")
DEFAULT_LOG_ROOT = DEFAULT_PREPARED_LABEL_ROOT / "logs"

DEFAULT_SELECTED_DIMS: Dict[str, List[int]] = {
    "machine-2-2": [12],
    "machine-1-3": [12, 15],
    "machine-3-2": [9, 14],
    "machine-3-6": [10],
}

WINDOW_GT_MIN_CONTIGUOUS_POINTS = 3


# ============================================================
# Prompt loader
# ============================================================
def _load_system_prompt() -> str:
    fallback = (
        "You are an AI Ops Agent. Call the appropriate tools ONE BY ONE to analyze the data, "
        "and strictly call 'submit_final_verdict' to end the reasoning process."
    )
    try:
        if PROMPT_PATH.exists():
            content = PROMPT_PATH.read_text(encoding="utf-8").strip()
            if content:
                return content
    except Exception as exc:
        print(f"⚠️ Failed to load prompt file {PROMPT_PATH}: {exc}")
    return fallback


# ============================================================
# Final verdict schema
# ============================================================
FINAL_VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "analysis_rationale": {
            "type": "string",
            "description": "Comprehensive sequential reasoning process performed by the LLM.",
        },
        "inferred_anomaly_types": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Inferred anomaly types (e.g., ['outlier_anomaly']).",
        },
        "used_tools_summary": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Tools actually called during this sequential analysis.",
        },
        "window_has_anomaly": {
            "type": "boolean",
            "description": "Whether there is any anomaly in the entire current window.",
        },
        "anomalous_spans": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "integer"},
            },
            "description": "A 2D array of anomalous point index intervals, e.g., [[10, 15], [99, 103]]. Indices must strictly be in [0, 119]. Empty array [] if no anomaly.",
        },
    },
    "required": [
        "analysis_rationale",
        "inferred_anomaly_types",
        "used_tools_summary",
        "window_has_anomaly",
        "anomalous_spans",
    ],
}


# ============================================================
# Utilities
# ============================================================
def _compress_payload(payload: Any) -> Any:
    if isinstance(payload, dict):
        keys_to_drop = {
            "details",
            "top_point",
            "X",
            "X_resampled",
            "residual",
            "features",
            "feature_names",
            "zmax_per_dim",
            "baseline_mu",
            "baseline_sigma",
            "baseline_inv_cov",
            "coef",
            "residual_sigma",
            "tail_mean",
            "z_per_dim",
        }
        return {k: _compress_payload(v) for k, v in payload.items() if k not in keys_to_drop}
    if isinstance(payload, list):
        if len(payload) > 10 and all(isinstance(x, (int, float)) for x in payload[:5]):
            return [_compress_payload(x) for x in payload[:5]] + [
                f"... (truncated {len(payload) - 5} numbers to save tokens) ..."
            ]
        return [_compress_payload(item) for item in payload]
    return payload


def _extract_spans(labels_1d: np.ndarray) -> List[List[int]]:
    arr = np.asarray(labels_1d, dtype=np.int32).reshape(-1)
    spans: List[List[int]] = []
    in_span = False
    start = -1
    for i, val in enumerate(arr.tolist()):
        if val == 1 and not in_span:
            in_span = True
            start = i
        elif val == 0 and in_span:
            in_span = False
            spans.append([start, i - 1])
    if in_span:
        spans.append([start, len(arr) - 1])
    return spans


def _filter_spans_by_min_len(spans: List[List[int]], min_run_points: int = WINDOW_GT_MIN_CONTIGUOUS_POINTS) -> List[List[int]]:
    out: List[List[int]] = []
    for span in spans:
        if not isinstance(span, list) or len(span) < 2:
            continue
        left = int(span[0])
        right = int(span[1])
        if (right - left + 1) >= min_run_points:
            out.append([left, right])
    return out


def _window_has_contiguous_positive_run(labels_1d: np.ndarray, min_run_points: int = WINDOW_GT_MIN_CONTIGUOUS_POINTS) -> bool:
    arr = np.asarray(labels_1d, dtype=np.int32).reshape(-1)
    run = 0
    for val in arr.tolist():
        if int(val) == 1:
            run += 1
            if run >= min_run_points:
                return True
        else:
            run = 0
    return False


def _window_has_valid_selected_dim_positive(label_window_2d: np.ndarray, min_run_points: int = WINDOW_GT_MIN_CONTIGUOUS_POINTS) -> bool:
    arr = np.asarray(label_window_2d, dtype=np.int32)
    if arr.ndim == 1:
        return _window_has_contiguous_positive_run(arr, min_run_points=min_run_points)
    for dim_idx in range(arr.shape[1]):
        if _window_has_contiguous_positive_run(arr[:, dim_idx], min_run_points=min_run_points):
            return True
    return False


def _normalize_predicted_spans(
    raw_spans: Any,
    window_points: int = DEFAULT_WINDOW_POINTS,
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
                f"span[{idx}] was clipped from [{left}, {right}] to [{clipped_left}, {clipped_right}] to respect [0, {window_points - 1}]"
            )

        if clipped_left > clipped_right:
            warnings.append(f"span[{idx}] is outside the valid window range and is discarded: {span}")
            continue

        if (clipped_right - clipped_left + 1) < 3:
            warnings.append(
                f"span[{idx}] is shorter than 3 points and is discarded: [{clipped_left}, {clipped_right}]"
            )
            continue

        valid_spans.append([clipped_left, clipped_right])

    return valid_spans, warnings


def _try_extract_preprocessed_window(
    parsed_result: Any,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[int]], Optional[str]]:
    if not isinstance(parsed_result, dict):
        return None, None, None, "preprocessing result is not a dict"

    X_candidate = parsed_result.get("X")
    residual_candidate = parsed_result.get("residual")

    if X_candidate is None and residual_candidate is None:
        return None, None, None, "preprocessing result does not contain key 'X' or 'residual'"

    X_arr: Optional[np.ndarray] = None
    if X_candidate is not None:
        try:
            X_arr = np.asarray(X_candidate, dtype=float)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(-1, 1)
            if X_arr.ndim != 2:
                return None, None, None, f"preprocessing X has invalid shape: {X_arr.shape}"
        except Exception as exc:
            return None, None, None, f"failed to cast preprocessing X to ndarray: {exc}"

    residual_arr: Optional[np.ndarray] = None
    if residual_candidate is not None:
        try:
            residual_arr = np.asarray(residual_candidate, dtype=float)
            if residual_arr.ndim == 1:
                residual_arr = residual_arr.reshape(-1, 1)
            if residual_arr.ndim != 2:
                return None, None, None, f"preprocessing residual has invalid shape: {residual_arr.shape}"
        except Exception as exc:
            return None, None, None, f"failed to cast preprocessing residual to ndarray: {exc}"

    ref_rows = None
    if X_arr is not None:
        ref_rows = X_arr.shape[0]
    elif residual_arr is not None:
        ref_rows = residual_arr.shape[0]

    ts_candidate = parsed_result.get("timestamps_ms")
    ts_list: Optional[List[int]] = None
    if ts_candidate is not None:
        try:
            ts_list = [int(x) for x in ts_candidate]
        except Exception as exc:
            return None, None, None, f"failed to parse preprocessing timestamps_ms: {exc}"
        if ref_rows is not None and len(ts_list) != ref_rows:
            return None, None, None, (
                f"preprocessing timestamps length {len(ts_list)} does not match rows {ref_rows}"
            )

    return X_arr, residual_arr, ts_list, None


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
        text = ""
        for item in content:
            if isinstance(item, dict):
                text += str(item.get("text", "")) + "\n"
            else:
                text += str(item) + "\n"
    else:
        text = str(content)

    for candidate in _extract_json_candidate_blocks(text):
        try:
            parsed = json.loads(candidate)
        except Exception:
            continue
        if not isinstance(parsed, dict):
            continue
        required = {
            "analysis_rationale",
            "inferred_anomaly_types",
            "used_tools_summary",
            "window_has_anomaly",
            "anomalous_spans",
        }
        if required.issubset(set(parsed.keys())):
            return parsed
    return None


def _parse_int_csv(raw: str) -> List[int]:
    raw = (raw or "").strip()
    if not raw:
        return []
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _new_confusion_summary() -> Dict[str, int]:
    return {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "ignored_unknown": 0}


def _accumulate_token_usage(dst: Dict[str, int], src: Dict[str, int]) -> None:
    dst["prompt_tokens"] += int(src.get("prompt_tokens", 0))
    dst["completion_tokens"] += int(src.get("completion_tokens", 0))
    dst["total_tokens"] += int(src.get("total_tokens", 0))


def _update_confusion_summary(summary: Dict[str, int], pred: bool, gt: bool) -> None:
    if pred and gt:
        summary["tp"] += 1
    elif pred and (not gt):
        summary["fp"] += 1
    elif (not pred) and gt:
        summary["fn"] += 1
    else:
        summary["tn"] += 1


def save_run_log(payload: Dict[str, Any], log_dir: str, prefix: str) -> str:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    path = Path(log_dir) / f"{prefix}_{ts}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _resolve_selected_dims_1based(
    machine_name: str,
    hard_labels_38d: np.ndarray,
    manifest_path: Path,
) -> List[int]:
    override_dims = _parse_int_csv(os.getenv("SMD_SELECTED_DIMS", ""))
    if override_dims:
        return override_dims

    manifest = _load_json_if_exists(manifest_path)
    manifest_dims = manifest.get("selected_dims_1based")
    if isinstance(manifest_dims, list) and manifest_dims:
        try:
            return [int(x) for x in manifest_dims]
        except Exception:
            pass

    if machine_name in DEFAULT_SELECTED_DIMS:
        return list(DEFAULT_SELECTED_DIMS[machine_name])

    inferred_dims = [idx + 1 for idx in range(hard_labels_38d.shape[1]) if np.any(hard_labels_38d[:, idx] == 1)]
    if inferred_dims:
        return inferred_dims

    raise ValueError(
        "无法确定 selected dimensions。请通过 SMD_SELECTED_DIMS 环境变量或 manifest 提供。"
    )


def _load_window_label_file(window_label_path: Path, expected_windows: int) -> np.ndarray:
    if not window_label_path.exists():
        raise FileNotFoundError(f"找不到窗口级 120x1 标签文件: {window_label_path}")

    arr = np.load(window_label_path).astype(np.int32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[1] != 1:
        raise ValueError(
            f"窗口级 120x1 标签形状非法: path={window_label_path}, shape={arr.shape}"
        )
    if arr.shape[0] != expected_windows:
        raise ValueError(
            f"窗口级 120x1 标签窗口数不一致: expected={expected_windows}, actual={arr.shape[0]}, path={window_label_path}"
        )
    return arr


# ============================================================
# Main agent runner
# ============================================================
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

        openai_tools = []
        for t in tools_response.tools:
            schema = copy.deepcopy(t.inputSchema)

            keys_to_remove = ["X", "values", "timestamps_ms", "baseline"]
            if "properties" in schema:
                for k in keys_to_remove:
                    schema["properties"].pop(k, None)

            if "required" in schema:
                schema["required"] = [r for r in schema["required"] if r not in keys_to_remove]

            if "properties" not in schema:
                schema["properties"] = {}
            if "required" not in schema:
                schema["required"] = []

            schema["properties"]["thought_process"] = {
                "type": "string",
                "description": "(MANDATORY) Detail your diagnostic hypothesis, evidence analysis, and reason for this tool call before proceeding.",
            }
            if "thought_process" not in schema["required"]:
                schema["required"].insert(0, "thought_process")

            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description or "",
                        "parameters": schema,
                    },
                }
            )

        final_schema = copy.deepcopy(FINAL_VERDICT_SCHEMA)
        if "properties" not in final_schema:
            final_schema["properties"] = {}
        if "required" not in final_schema:
            final_schema["required"] = []

        final_schema["properties"]["thought_process"] = {
            "type": "string",
            "description": "(MANDATORY) Detail your final diagnostic conclusion before submitting the verdict.",
        }
        if "thought_process" not in final_schema["required"]:
            final_schema["required"].insert(0, "thought_process")

        openai_tools.append(
            {
                "type": "function",
                "function": {
                    "name": "submit_final_verdict",
                    "description": "Submit your final conclusion after sufficient sequential analysis and immediately stop execution.",
                    "parameters": final_schema,
                },
            }
        )
        return openai_tools

    async def run_sequential_state_machine(
        self,
        data_matrix: np.ndarray,
        timestamps_ms: List[int],
        config: dict,
    ) -> dict:
        T_total, N = data_matrix.shape
        window_points = int(config.get("window_points", DEFAULT_WINDOW_POINTS))
        step_points = int(config.get("step_points", DEFAULT_WINDOW_POINTS))
        max_turns = int(config.get("max_turns", 5))
        target_dim = config.get("target_dim", "Unknown")
        target_dim_display = config.get("target_dim_display", target_dim)
        target_machine = config.get("target_machine", "Unknown")
        window_idx_offset = int(config.get("window_idx_offset", 0))

        mcp_tools_schema = await self.get_openai_tools()
        system_prompt = _load_system_prompt()

        cycles = []
        run_start_time = time.perf_counter()

        if T_total < window_points:
            return {
                "cycles": [],
                "full_run_runtime_ms": round((time.perf_counter() - run_start_time) * 1000.0, 3),
            }

        for start in range(0, T_total - window_points + 1, step_points):
            end = start + window_points
            current_window_idx = window_idx_offset + (start // step_points)

            X_window = data_matrix[start:end]
            ts_window = timestamps_ms[start:end] if timestamps_ms else None
            current_X_window = np.asarray(X_window, dtype=float).copy()
            current_ts_window = list(ts_window) if ts_window is not None else None

            current_std = float(np.std(X_window[:, 0]))
            if current_std <= DEFAULT_FLATLINE_STD_THRESHOLD:
                print(
                    f"   [System] 🛡️ Zero-Variance Short-Circuit Triggered: Flatline or micro-noise detected "
                    f"(std={current_std:.2e}, threshold={DEFAULT_FLATLINE_STD_THRESHOLD:.2e}). "
                    "Bypassing LLM to prevent hallucination."
                )

                final_verdict = {
                    "thought_process": (
                        "System bypassed LLM: The univariate data window exhibits a standard deviation "
                        f"below the configured flatline threshold ({DEFAULT_FLATLINE_STD_THRESHOLD:.2e}), "
                        "indicating a near-flatline or micro-noise state. In server metrics, this is treated "
                        "as a normal dormant or inactive regime unless stronger external evidence exists."
                    ),
                    "analysis_rationale": "System Auto-Verdict: Near-zero variance flatline detected. No temporal dynamics available for anomaly detection.",
                    "inferred_anomaly_types": [],
                    "used_tools_summary": ["system_variance_short_circuit"],
                    "window_has_anomaly": False,
                    "anomalous_spans": [],
                }

                cycles.append(
                    {
                        "cycle_idx": current_window_idx,
                        "span": {"start": start, "end": end},
                        "agent_result": {
                            "final_verdict": final_verdict,
                            "run_log_trace": [{"stage": "system_bypass", "note": "Micro-noise flatline intercepted"}],
                            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                            "latency_ms": 0.0,
                        },
                    }
                )
                continue

            valid_dims = [d for d in range(N) if np.std(X_window[:, d]) > 1e-8]
            diff_stds = [np.std(np.diff(X_window[:, d])) for d in range(N)]
            diff_std_mean = float(np.mean(diff_stds)) if diff_stds else 0.0

            summary = (
                f"### Window Data Profile (Machine: {target_machine}, Window Index: {current_window_idx}, "
                f"Single Dimension: {target_dim_display})\n"
            )
            summary += f"- Data shape: [{end - start} points x 1 dims]\n"
            summary += f"- Valid dimensions (std > 1e-8): {len(valid_dims)}\n"
            summary += f"- Mean of diff-std (volatility): {diff_std_mean:.4f}\n\n"
            summary += "### Raw Data Matrix (Univariate)\n"
            summary += "Below is the exact time-series data for this univariate window. Please analyze correlations and temporal continuity.\n"
            summary += "```json\n"
            summary += str(np.round(X_window, 3).tolist())
            summary += "\n```\n"

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Analyze the following univariate time-series window:\n{summary}"},
            ]

            window_start_time = time.perf_counter()
            run_log_trace = []
            token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            final_verdict = {"error": "Max turns reached without verdict"}

            for turn in range(max_turns):
                current_tools: List[Dict[str, Any]] = []
                if turn == 0:
                    allowed_names = {"extract_features_basic"}
                    current_tools = [t for t in mcp_tools_schema if t["function"]["name"] in allowed_names]
                elif turn == 1:
                    allowed_names = {"pre_smooth", "pre_resample"}
                    current_tools = [t for t in mcp_tools_schema if t["function"]["name"] in allowed_names]
                    current_tools.append(
                        {
                            "type": "function",
                            "function": {
                                "name": "skip_preprocessing",
                                "description": "Call this tool to explicitly declare that the data is clean and preprocessing is not needed.",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "thought_process": {
                                            "type": "string",
                                            "description": "(MANDATORY) Explain exactly why the data is considered clean and why preprocessing is skipped.",
                                        }
                                    },
                                    "required": ["thought_process"],
                                },
                            },
                        }
                    )
                    print("   [Agent] ⚠️ Phase 2 Gate: Masking detection tools. Forcing preprocessing evaluation.")
                    messages.append(
                        {
                            "role": "system",
                            "content": "System Directive: You are now at Turn 2 (Phase 2). You MUST evaluate preprocessing. Call 'pre_smooth', 'pre_resample', or 'skip_preprocessing'. Detection tools are currently hidden.",
                        }
                    )
                elif turn == max_turns - 1:
                    allowed_names = {"submit_final_verdict"}
                    current_tools = [t for t in mcp_tools_schema if t["function"]["name"] in allowed_names]
                    print("   [Agent] ⚠️ Injecting final turn mandatory submission warning. All other tools masked.")
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "System Warning: This is your FINAL turn. You have exhausted your investigation quota. "
                                "You MUST call 'submit_final_verdict' now based on the gathered evidence. All other tools are physically disabled. "
                                "IMPORTANT SPAN RULE: detector tool event spans use half-open format [start, end), but your final anomalous_spans must use closed intervals [l, r]. "
                                "If you reuse a detector event span, convert [start, end) into [start, end-1]."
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
                        "submit_final_verdict",
                    }
                    current_tools = [t for t in mcp_tools_schema if t["function"]["name"] in allowed_names]

                print(f"   [Agent Turn {turn + 1}/{max_turns}] 🧠 Reasoning and deciding...")
                max_retries = 3
                retry_delay = 5.0
                resp = None

                t_llm_start = time.perf_counter()
                llm_call_fatal_error: Optional[str] = None
                for attempt in range(max_retries):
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
                    except Exception as e:
                        if attempt == max_retries - 1:
                            llm_call_fatal_error = str(e)
                            print(f"   [Agent] ❌ LLM API call fatally failed: {e}")
                            break
                        wait_time = retry_delay * (2 ** attempt)
                        print(f"   [Agent] ⚠️ API Timeout or Error. Retrying in {wait_time}s...")
                        await asyncio.sleep(wait_time)

                if resp is None:
                    final_verdict = {
                        "analysis_rationale": f"Window-level runtime failure: LLM API connection or completion error: {llm_call_fatal_error}",
                        "inferred_anomaly_types": [],
                        "used_tools_summary": ["runtime_error_llm_api"],
                        "window_has_anomaly": False,
                        "anomalous_spans": [],
                        "runtime_error": llm_call_fatal_error or "unknown_llm_api_error",
                    }
                    run_log_trace.append(
                        {
                            "stage": "runtime_error",
                            "turn": turn + 1,
                            "llm_content_rationale": "",
                            "tool_name": None,
                            "tool_arguments": None,
                            "tool_result": None,
                            "error": llm_call_fatal_error or "unknown_llm_api_error",
                            "latency_ms": round((time.perf_counter() - t_llm_start) * 1000.0, 3),
                        }
                    )
                    break

                print(f"   [Agent] ⏱️ LLM Reasoning finished in {time.perf_counter() - t_llm_start:.2f} seconds.")

                if hasattr(resp, "usage") and resp.usage:
                    token_usage["prompt_tokens"] += resp.usage.prompt_tokens
                    token_usage["completion_tokens"] += resp.usage.completion_tokens
                    token_usage["total_tokens"] += resp.usage.total_tokens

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
                    parsed_verdict = _try_parse_final_verdict_from_content(msg.content)
                    if parsed_verdict is not None:
                        print("   [Agent] ✅ Recovered final verdict from plain content without explicit tool_call.")
                        turn_trace["llm_content_rationale"] = msg.content or ""
                        turn_trace["tool_name"] = "submit_final_verdict_recovered_from_content"
                        turn_trace["tool_arguments"] = copy.deepcopy(parsed_verdict)
                        run_log_trace.append(turn_trace)
                        final_verdict = parsed_verdict
                        break

                    print("   [Agent] ⚠️ LLM stopped issuing tool calls without submitting verdict.")
                    turn_trace["llm_content_rationale"] = msg.content or ""
                    run_log_trace.append(turn_trace)
                    break

                if len(tool_calls) > 1:
                    print(
                        f"   [Agent] 🛑 SHOTGUN INTERCEPTED: LLM attempted to call {len(tool_calls)} tools. Forcing single execution."
                    )
                    tool_calls = [tool_calls[0]]
                    messages.append(
                        {
                            "role": "system",
                            "content": (
                                "System Override: You attempted to call multiple tools concurrently. Parallel tool calling is strictly FORBIDDEN in this environment. "
                                "Only the FIRST tool you requested was executed. You must analyze its result before deciding your next single action."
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
                turn_trace["llm_content_rationale"] = extracted_thought if extracted_thought else (msg.content or "")
                turn_trace["tool_name"] = func_name
                turn_trace["tool_arguments"] = copy.deepcopy(args)

                if func_name == "submit_final_verdict":
                    print(f"   [Agent Turn {turn + 1}] ✅ Evidence gathered, submitting final verdict!")
                    final_verdict = args
                    run_log_trace.append(turn_trace)
                    break

                t0 = time.perf_counter()

                if func_name == "skip_preprocessing":
                    print("   [Agent] 🛡️ Client-side interception: LLM opted to skip preprocessing.")
                    parsed_result = {"result": "Preprocessing explicitly skipped by agent. Proceeding to Phase 3."}
                    ok = True
                    error = None
                else:
                    if func_name.startswith("pre_"):
                        args["values"] = current_X_window.tolist()
                    else:
                        args["X"] = current_X_window.tolist()

                    if current_ts_window is not None:
                        args["timestamps_ms"] = current_ts_window

                    try:
                        assert self.session is not None, "MCP session is not connected."
                        raw_tool_result = await self.session.call_tool(func_name, args)
                        ok = True
                        error = None
                        parsed_result = {}
                        for content in raw_tool_result.content:
                            if isinstance(content, types.TextContent):
                                try:
                                    parsed_result = json.loads(content.text)
                                except Exception:
                                    parsed_result = {"result_text": content.text}
                                break
                    except Exception as e:
                        parsed_result = {"error": str(e)}
                        ok = False
                        error = str(e)

                t_cost = round((time.perf_counter() - t0) * 1000.0, 3)
                turn_trace["latency_ms"] = t_cost
                compressed_result = _compress_payload(parsed_result)
                turn_trace["tool_result"] = compressed_result
                turn_trace["error"] = error
                run_log_trace.append(turn_trace)

                if ok and func_name == "pre_smooth":
                    new_X, residual_X, new_ts, preprocess_error = _try_extract_preprocessed_window(parsed_result)
                    use_residual = bool(args.get("return_residual", False))
                    candidate_X = residual_X if use_residual and residual_X is not None else new_X
                    candidate_name = "residual" if use_residual and residual_X is not None else "smoothed_X"

                    if preprocess_error is None and candidate_X is not None and candidate_X.shape == current_X_window.shape:
                        current_X_window = candidate_X
                        if new_ts is not None:
                            current_ts_window = new_ts
                        apply_note = (
                            f"Preprocessing applied successfully. Downstream detectors will use {candidate_name} "
                            f"with shape={tuple(current_X_window.shape)}."
                        )
                        print(f"   [Agent] ✅ {apply_note}")
                        messages.append({"role": "system", "content": apply_note})
                    else:
                        warn_msg = (
                            "Preprocessing note: smoothing result was NOT applied to downstream detection context "
                            f"because it was invalid or shape-mismatched. reason={preprocess_error}, "
                            f"candidate={candidate_name}, returned_shape={None if candidate_X is None else tuple(candidate_X.shape)}, "
                            f"expected_shape={tuple(current_X_window.shape)}"
                        )
                        print(f"   [Agent] ⚠️ {warn_msg}")
                        messages.append({"role": "system", "content": warn_msg})

                if ok and func_name == "pre_resample":
                    new_X, _residual_unused, new_ts, preprocess_error = _try_extract_preprocessed_window(parsed_result)
                    if preprocess_error is None and new_X is not None and new_X.shape == current_X_window.shape:
                        current_X_window = new_X
                        current_ts_window = new_ts if new_ts is not None else current_ts_window
                        print(
                            "   [Agent] ✅ Applied resampling result to downstream detection context without index drift: "
                            f"shape={tuple(current_X_window.shape)}"
                        )
                    else:
                        warn_msg = (
                            "Preprocessing note: resampling evidence was recorded but NOT applied to downstream detection context "
                            "because the current experiment requires final indices to remain in the original 120-point window domain. "
                            f"reason={preprocess_error}, returned_shape={None if new_X is None else tuple(new_X.shape)}, "
                            f"expected_shape={tuple(current_X_window.shape)}"
                        )
                        print(f"   [Agent] ⚠️ {warn_msg}")
                        messages.append({"role": "system", "content": warn_msg})

                result_str = json.dumps(compressed_result, ensure_ascii=False)
                if len(result_str) > 800:
                    result_str = result_str[:600] + "... [Payload Too Long, Truncated by System]"

                print(f"   [Agent] 🛠️ Tool '{func_name}' completed. Safe payload size: {len(result_str)} chars.")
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
                    },
                }
            )

        return {
            "cycles": cycles,
            "full_run_runtime_ms": round((time.perf_counter() - run_start_time) * 1000.0, 3),
        }

    async def close(self) -> None:
        await self.exit_stack.aclose()



# ============================================================
# Checkpoint / progress helpers
# ============================================================
def _compute_metrics(summary: Dict[str, int]) -> Dict[str, float]:
    tp = int(summary.get("tp", 0))
    fp = int(summary.get("fp", 0))
    fn = int(summary.get("fn", 0))
    tn = int(summary.get("tn", 0))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = float((tp + tn) / max(1, tp + fp + fn + tn))
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "accuracy": round(accuracy, 6),
    }


def _safe_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def _append_jsonl_record(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")



def _load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                records.append(obj)
    return records



def _dims_tag(selected_dims_1based: List[int]) -> str:
    return "-".join(str(int(x)) for x in selected_dims_1based)



def _make_dim_key(dim_1based: int) -> str:
    return f"dim_{int(dim_1based)}"



def _make_pair_key(dim_1based: int, window_idx: int) -> str:
    return f"{int(dim_1based)}::{int(window_idx)}"



def _new_dimension_summary(machine_name: str, dim_1based: int, dim_0based: int) -> Dict[str, Any]:
    return {
        "machine_name": machine_name,
        "target_dim_1based": int(dim_1based),
        "target_dim_0based": int(dim_0based),
        "total_windows_processed": 0,
        "total_windows_evaluated": 0,
        "total_windows_ignored_unknown": 0,
        "total_latency_ms": 0.0,
        "total_token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "confusion_summary": _new_confusion_summary(),
        "metrics": {},
    }



def _format_seconds(total_seconds: float) -> str:
    if total_seconds < 0:
        total_seconds = 0.0
    total_seconds = int(total_seconds)
    h = total_seconds // 3600
    m = (total_seconds % 3600) // 60
    s = total_seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"



def _render_progress_bar(done: int, total: int, width: int = 28) -> str:
    total = max(1, int(total))
    done = min(max(0, int(done)), total)
    filled = int(round(width * done / total))
    filled = min(width, max(0, filled))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"



def _build_progress_line(
    *,
    processed_pairs: int,
    total_pairs: int,
    dim_done: int,
    dim_total: int,
    machine_name: str,
    dim_1based: int,
    session_start_time: float,
) -> str:
    elapsed = max(0.0, time.perf_counter() - session_start_time)
    rate = (processed_pairs / elapsed) if elapsed > 1e-9 else 0.0
    eta = ((total_pairs - processed_pairs) / rate) if rate > 1e-9 else -1.0
    overall_pct = 100.0 * float(processed_pairs) / float(max(1, total_pairs))
    dim_pct = 100.0 * float(dim_done) / float(max(1, dim_total))
    eta_str = _format_seconds(eta) if eta >= 0 else "--:--:--"
    return (
        f"🌐 Overall {_render_progress_bar(processed_pairs, total_pairs)} {overall_pct:6.2f}% "
        f"({processed_pairs}/{total_pairs}) | "
        f"🧩 Dim {dim_1based} {_render_progress_bar(dim_done, dim_total, width=18)} {dim_pct:6.2f}% "
        f"({dim_done}/{dim_total}) | "
        f"⏱ Elapsed={_format_seconds(elapsed)} | ETA={eta_str} | Machine={machine_name}"
    )



def _recompute_batch_summary_from_window_results(
    batch_summary: Dict[str, Any],
    *,
    machine_name: str,
    selected_dims_1based: List[int],
    selected_dims_0based: List[int],
    selected_window_labels: np.ndarray,
    num_complete_windows: int,
) -> Tuple[set[str], np.ndarray, Dict[int, List[int]]]:
    batch_summary["total_windows_processed"] = 0
    batch_summary["total_windows_evaluated"] = 0
    batch_summary["total_windows_ignored_unknown"] = 0
    batch_summary["total_latency_ms"] = 0.0
    batch_summary["total_token_usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    batch_summary["per_dimension_confusion_summary"] = _new_confusion_summary()
    batch_summary["machine_window_confusion_summary"] = _new_confusion_summary()
    batch_summary["machine_window_results"] = []

    dim_lookup = {int(d1): int(d0) for d1, d0 in zip(selected_dims_1based, selected_dims_0based)}
    dimension_summaries: Dict[str, Any] = {}
    for dim_1based, dim_0based in zip(selected_dims_1based, selected_dims_0based):
        dimension_summaries[_make_dim_key(dim_1based)] = _new_dimension_summary(machine_name, dim_1based, dim_0based)
    batch_summary["dimension_summaries"] = dimension_summaries

    processed_pair_keys: set[str] = set()
    machine_window_predictions = np.zeros((num_complete_windows,), dtype=np.int32)
    machine_window_trigger_dims: Dict[int, List[int]] = {idx: [] for idx in range(num_complete_windows)}

    for window_result in batch_summary.get("windows_results", []):
        if not isinstance(window_result, dict):
            continue
        dim_1based = int(window_result.get("target_dim_1based", -1))
        dim_0based = int(window_result.get("target_dim_0based", dim_lookup.get(dim_1based, -1)))
        window_idx = int(window_result.get("target_window_idx", -1))
        if dim_1based not in dim_lookup or window_idx < 0 or window_idx >= num_complete_windows:
            continue

        dim_key = _make_dim_key(dim_1based)
        if dim_key not in dimension_summaries:
            dimension_summaries[dim_key] = _new_dimension_summary(machine_name, dim_1based, dim_0based)
        dim_summary = dimension_summaries[dim_key]

        processed_pair_keys.add(_make_pair_key(dim_1based, window_idx))
        batch_summary["total_windows_processed"] += 1
        dim_summary["total_windows_processed"] += 1

        latency_ms = float(window_result.get("latency_ms", 0.0))
        batch_summary["total_latency_ms"] += latency_ms
        dim_summary["total_latency_ms"] += latency_ms

        token_usage = window_result.get("token_usage", {}) or {}
        _accumulate_token_usage(batch_summary["total_token_usage"], token_usage)
        _accumulate_token_usage(dim_summary["total_token_usage"], token_usage)

        eval_status = str(window_result.get("eval_status", "evaluated"))
        pred = bool(((window_result.get("llm_prediction", {}) or {}).get("has_anomaly", False)))
        gt = bool(((window_result.get("ground_truth", {}) or {}).get("has_anomaly", False)))

        if eval_status == "ignored_unknown":
            batch_summary["total_windows_ignored_unknown"] += 1
            batch_summary["per_dimension_confusion_summary"]["ignored_unknown"] += 1
            dim_summary["total_windows_ignored_unknown"] += 1
            dim_summary["confusion_summary"]["ignored_unknown"] += 1
        elif eval_status == "evaluated":
            batch_summary["total_windows_evaluated"] += 1
            dim_summary["total_windows_evaluated"] += 1
            _update_confusion_summary(batch_summary["per_dimension_confusion_summary"], pred, gt)
            _update_confusion_summary(dim_summary["confusion_summary"], pred, gt)

        if pred:
            machine_window_predictions[window_idx] = 1
            if dim_1based not in machine_window_trigger_dims[window_idx]:
                machine_window_trigger_dims[window_idx].append(dim_1based)

    for dim_1based in selected_dims_1based:
        dim_key = _make_dim_key(dim_1based)
        dimension_summaries[dim_key]["metrics"] = _compute_metrics(dimension_summaries[dim_key]["confusion_summary"])

    for window_idx in range(num_complete_windows):
        pred_has_anomaly = bool(machine_window_predictions[window_idx])
        gt_has_anomaly = bool(int(selected_window_labels[window_idx, 0]) == 1)
        _update_confusion_summary(batch_summary["machine_window_confusion_summary"], pred_has_anomaly, gt_has_anomaly)
        batch_summary["machine_window_results"].append(
            {
                "machine_name": machine_name,
                "window_idx": int(window_idx),
                "window_range": [
                    int(window_idx * DEFAULT_WINDOW_POINTS),
                    int((window_idx + 1) * DEFAULT_WINDOW_POINTS),
                ],
                "pred_any_selected_dim": pred_has_anomaly,
                "gt_selected_window_label": gt_has_anomaly,
                "triggered_dims_1based": sorted(machine_window_trigger_dims[window_idx]),
            }
        )

    batch_summary["machine_window_metrics"] = _compute_metrics(batch_summary["machine_window_confusion_summary"])
    return processed_pair_keys, machine_window_predictions, machine_window_trigger_dims



def _build_checkpoint_payload(
    *,
    batch_summary: Dict[str, Any],
    checkpoint_jsonl_path: Path,
    processed_pair_count: int,
    total_pair_count: int,
    current_machine: str,
    selected_dims_1based: List[int],
    last_completed_pair: Optional[Dict[str, int]],
    completed: bool,
) -> Dict[str, Any]:
    return {
        "machine_name": current_machine,
        "selected_dims_1based": list(selected_dims_1based),
        "window_points": int(batch_summary.get("window_points", DEFAULT_WINDOW_POINTS)),
        "step_points": int(batch_summary.get("step_points", DEFAULT_WINDOW_POINTS)),
        "num_complete_windows": int(batch_summary.get("num_complete_windows", 0)),
        "processed_pair_count": int(processed_pair_count),
        "total_pair_count": int(total_pair_count),
        "completed": bool(completed),
        "checkpoint_jsonl_path": str(checkpoint_jsonl_path),
        "last_completed_pair": last_completed_pair,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "total_windows_processed": int(batch_summary.get("total_windows_processed", 0)),
            "total_windows_evaluated": int(batch_summary.get("total_windows_evaluated", 0)),
            "total_windows_ignored_unknown": int(batch_summary.get("total_windows_ignored_unknown", 0)),
            "total_latency_ms": float(batch_summary.get("total_latency_ms", 0.0)),
            "total_token_usage": dict(batch_summary.get("total_token_usage", {})),
            "per_dimension_confusion_summary": dict(batch_summary.get("per_dimension_confusion_summary", {})),
            "machine_window_confusion_summary": dict(batch_summary.get("machine_window_confusion_summary", {})),
            "machine_window_metrics": dict(batch_summary.get("machine_window_metrics", {})),
            "dimension_metrics": {
                dim_key: dict((dim_summary or {}).get("metrics", {}))
                for dim_key, dim_summary in (batch_summary.get("dimension_summaries", {}) or {}).items()
            },
        },
    }


# ============================================================
# Execution entry point
# ============================================================
async def main() -> None:
    runner = QwenMCPAgentRunner()

    try:
        await runner.connect_mcp()
        print("✅ Connected: LLM Agent + MCP Toolbox")

        machine_name = os.getenv("SMD_MACHINE_NAME", "machine-2-2").strip()
        smd_root = Path(os.getenv("SMD_SMD_ROOT", str(DEFAULT_SMD_ROOT)))
        prepared_label_root = Path(os.getenv("SMD_PREPARED_LABEL_ROOT", str(DEFAULT_PREPARED_LABEL_ROOT)))
        log_dir = Path(os.getenv("SMD_RUN_LOG_DIR", str(DEFAULT_LOG_ROOT)))
        log_dir.mkdir(parents=True, exist_ok=True)

        resume_enabled = os.getenv("SMD_ENABLE_RESUME", "1").strip().lower() not in {"0", "false", "no"}
        force_rerun = os.getenv("SMD_FORCE_RERUN", "0").strip().lower() in {"1", "true", "yes"}

        machine_data_dir = smd_root / machine_name
        machine_label_dir = prepared_label_root / machine_name

        npy_path = Path(os.getenv("SMD_NPY_PATH", str(machine_data_dir / "test.npy")))
        hard_label_path = Path(os.getenv("SMD_HARD_LABEL_38D_PATH", str(machine_label_dir / "selected_label_38d.npy")))
        unknown_mask_path = Path(os.getenv("SMD_UNKNOWN_MASK_38D_PATH", str(machine_label_dir / "unknown_mask_38d.npy")))
        selected_window_label_path = Path(os.getenv("SMD_WINDOW_LABEL_120X1_PATH", str(machine_label_dir / "selected_window_label_120x1.npy")))
        manifest_path = Path(os.getenv("SMD_SELECTED_MANIFEST_PATH", str(machine_label_dir / "selected_experiment_manifest.json")))

        if not npy_path.exists():
            raise FileNotFoundError(f"找不到 test.npy 数据文件: {npy_path}")
        if not hard_label_path.exists():
            raise FileNotFoundError(
                f"找不到 selected_label_38d.npy 标签文件: {hard_label_path}。请先运行 build_selected_smd_case_labels.py"
            )

        print(f"📂 Loading SMD Dataset: {npy_path}")
        raw_data = np.load(npy_path)
        print(f"📂 Loading Selected 38D Labels: {hard_label_path}")
        hard_labels_38d = np.load(hard_label_path).astype(np.int32)

        if raw_data.shape[0] != hard_labels_38d.shape[0]:
            raise ValueError(f"数据长度与标签长度不一致: data={raw_data.shape}, label={hard_labels_38d.shape}")

        if unknown_mask_path.exists():
            print(f"📂 Loading Unknown 38D Mask: {unknown_mask_path}")
            unknown_mask_38d = np.load(unknown_mask_path).astype(np.int32)
            label_source_mode = "selected_38d_plus_unknown"
        else:
            print("⚪ Unknown mask not provided. Using all-zero mask for this no-unknown round.")
            unknown_mask_38d = np.zeros_like(hard_labels_38d, dtype=np.int32)
            label_source_mode = "selected_38d_no_unknown"

        if unknown_mask_38d.shape != hard_labels_38d.shape:
            raise ValueError(
                f"unknown_mask_38d 形状与 hard_labels_38d 不一致: unknown={unknown_mask_38d.shape}, label={hard_labels_38d.shape}"
            )

        num_complete_windows = raw_data.shape[0] // DEFAULT_WINDOW_POINTS
        usable_points = num_complete_windows * DEFAULT_WINDOW_POINTS
        if num_complete_windows <= 0:
            raise ValueError(f"数据长度不足以形成一个完整 120 点窗口: total_points={raw_data.shape[0]}")
        if usable_points != raw_data.shape[0]:
            print(
                f"⚠️ 检测到尾部不足 {DEFAULT_WINDOW_POINTS} 点的残余段，将严格丢弃: "
                f"total_points={raw_data.shape[0]}, usable_points={usable_points}, dropped_tail={raw_data.shape[0] - usable_points}"
            )
            raw_data = raw_data[:usable_points]
            hard_labels_38d = hard_labels_38d[:usable_points]
            unknown_mask_38d = unknown_mask_38d[:usable_points]

        selected_dims_1based = _resolve_selected_dims_1based(machine_name, hard_labels_38d, manifest_path)
        selected_dims_0based = [d - 1 for d in selected_dims_1based]
        for dim_0based in selected_dims_0based:
            if dim_0based < 0 or dim_0based >= raw_data.shape[1]:
                raise ValueError(f"selected dim 越界: 0-based={dim_0based}, valid range=[0, {raw_data.shape[1] - 1}]")

        selected_window_labels = None
        machine_window_gt_source = None
        selected_dim_window_label_path = machine_label_dir / "selected_dim_window_label_38d.npy"
        selected_dim_window_labels = None
        if selected_window_label_path.exists():
            selected_window_labels = _load_window_label_file(selected_window_label_path, num_complete_windows)
            machine_window_gt_source = str(selected_window_label_path)
            print(f"📂 Loading Selected 120x1 Window Labels: {selected_window_label_path}")
        else:
            selected_window_labels = np.zeros((num_complete_windows, 1), dtype=np.int32)
            for window_idx in range(num_complete_windows):
                start = window_idx * DEFAULT_WINDOW_POINTS
                end = start + DEFAULT_WINDOW_POINTS
                selected_window_labels[window_idx, 0] = int(
                    _window_has_valid_selected_dim_positive(
                        hard_labels_38d[start:end, selected_dims_0based],
                        min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS,
                    )
                )
            machine_window_gt_source = "computed_from_selected_label_38d_scheme_b"
            print("⚠️ selected_window_label_120x1.npy 不存在，已从 selected_label_38d 动态计算 machine-level 120x1 标签。")

        if selected_dim_window_label_path.exists():
            selected_dim_window_labels = np.asarray(np.load(selected_dim_window_label_path), dtype=np.int32)
            if selected_dim_window_labels.ndim != 2 or selected_dim_window_labels.shape[0] != num_complete_windows:
                raise ValueError(
                    f"selected_dim_window_label_38d 形状非法: {selected_dim_window_labels.shape}, expected_rows={num_complete_windows}"
                )
            print(f"📂 Loading Selected Per-Dim Window Labels: {selected_dim_window_label_path}")
        else:
            selected_dim_window_labels = np.zeros((num_complete_windows, hard_labels_38d.shape[1]), dtype=np.int32)
            for d in range(hard_labels_38d.shape[1]):
                for window_idx in range(num_complete_windows):
                    start = window_idx * DEFAULT_WINDOW_POINTS
                    end = start + DEFAULT_WINDOW_POINTS
                    selected_dim_window_labels[window_idx, d] = int(
                        _window_has_contiguous_positive_run(
                            hard_labels_38d[start:end, d],
                            min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS,
                        )
                    )
            print("⚠️ selected_dim_window_label_38d.npy 不存在，已从 selected_label_38d 动态计算逐维窗口标签。")

        dims_tag = _dims_tag(selected_dims_1based)
        checkpoint_base = f"{machine_name}_dims_{dims_tag}_fullscan"
        checkpoint_path = Path(os.getenv("SMD_CHECKPOINT_PATH", str(log_dir / f"{checkpoint_base}.resume.json")))
        checkpoint_jsonl_path = Path(os.getenv("SMD_CHECKPOINT_JSONL_PATH", str(log_dir / f"{checkpoint_base}.windows.jsonl")))

        if force_rerun:
            print("⚠️ Force rerun enabled: existing checkpoint/jsonl will be cleared for this run.")
            for stale_path in [checkpoint_path, checkpoint_jsonl_path]:
                try:
                    if stale_path.exists():
                        stale_path.unlink()
                except Exception as exc:
                    print(f"⚠️ Failed to remove stale resume file {stale_path}: {exc}")

        batch_summary: Dict[str, Any] = {
            "machine_name": machine_name,
            "data_path": str(npy_path),
            "selected_label_38d_path": str(hard_label_path),
            "selected_window_label_120x1_path": str(selected_window_label_path),
            "selected_dim_window_label_38d_path": str(selected_dim_window_label_path),
            "selected_window_label_source": machine_window_gt_source,
            "window_gt_min_contiguous_points": int(WINDOW_GT_MIN_CONTIGUOUS_POINTS),
            "label_source_mode": label_source_mode,
            "selected_dims_1based": list(selected_dims_1based),
            "selected_dims_0based": list(selected_dims_0based),
            "window_points": int(DEFAULT_WINDOW_POINTS),
            "step_points": int(DEFAULT_WINDOW_POINTS),
            "num_complete_windows": int(num_complete_windows),
            "total_windows_processed": 0,
            "total_windows_evaluated": 0,
            "total_windows_ignored_unknown": 0,
            "total_latency_ms": 0.0,
            "total_token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "per_dimension_confusion_summary": _new_confusion_summary(),
            "dimension_summaries": {},
            "windows_results": [],
            "machine_window_confusion_summary": _new_confusion_summary(),
            "machine_window_results": [],
            "machine_window_metrics": {},
        }

        if resume_enabled and (not force_rerun):
            existing_window_results = _load_jsonl_records(checkpoint_jsonl_path)
            if existing_window_results:
                batch_summary["windows_results"] = existing_window_results
                print(
                    f"♻️ Resume detected: loaded {len(existing_window_results)} persisted window results from {checkpoint_jsonl_path}"
                )
        elif force_rerun:
            batch_summary["windows_results"] = []

        processed_pair_keys, machine_window_predictions, machine_window_trigger_dims = _recompute_batch_summary_from_window_results(
            batch_summary,
            machine_name=machine_name,
            selected_dims_1based=selected_dims_1based,
            selected_dims_0based=selected_dims_0based,
            selected_window_labels=selected_window_labels,
            num_complete_windows=num_complete_windows,
        )

        total_pair_count = int(len(selected_dims_1based) * num_complete_windows)
        processed_pair_count = int(len(processed_pair_keys))

        if resume_enabled and (not force_rerun) and checkpoint_path.exists():
            checkpoint_obj = _load_json_if_exists(checkpoint_path)
            if checkpoint_obj.get("completed") and processed_pair_count >= total_pair_count:
                print(f"✅ Existing checkpoint already marked completed: {checkpoint_path}")
                print(f"📌 Completed pairs: {processed_pair_count}/{total_pair_count}")
                return

        print("\n" + "#" * 100)
        print("🔬 Full-Sequence Single-Metric Experiment Mode")
        print(f"🖥️  Machine            : {machine_name}")
        print(f"📐 Window / Step      : {DEFAULT_WINDOW_POINTS} / {DEFAULT_WINDOW_POINTS} (non-overlap)")
        print(f"🧩 Selected dims(1b)  : {selected_dims_1based}")
        print(f"🪟 Total windows      : {num_complete_windows}")
        print(f"🧪 Window GT rule     : contiguous positive run >= {WINDOW_GT_MIN_CONTIGUOUS_POINTS}")
        print(f"🛡️ Flatline threshold : {DEFAULT_FLATLINE_STD_THRESHOLD:.2e}")
        print(f"💾 Checkpoint JSON    : {checkpoint_path}")
        print(f"🧾 Window JSONL       : {checkpoint_jsonl_path}")
        print("#" * 100)

        session_start_time = time.perf_counter()
        base_ts = 1700000000000

        for dim_order, (dim_1based, dim_0based) in enumerate(zip(selected_dims_1based, selected_dims_0based), start=1):
            dim_key = _make_dim_key(dim_1based)
            if dim_key not in batch_summary["dimension_summaries"]:
                batch_summary["dimension_summaries"][dim_key] = _new_dimension_summary(machine_name, dim_1based, dim_0based)
            dim_summary = batch_summary["dimension_summaries"][dim_key]
            dim_positive_windows = int(np.sum(selected_dim_window_labels[:, dim_0based]))

            print("\n" + "=" * 100)
            print(
                f"🚀 START DIMENSION {dim_order}/{len(selected_dims_1based)} | "
                f"machine={machine_name} | dim_1based={dim_1based} | dim_0based={dim_0based} | "
                f"positive_windows={dim_positive_windows}/{num_complete_windows}"
            )
            print("=" * 100)

            for window_idx in range(num_complete_windows):
                pair_key = _make_pair_key(dim_1based, window_idx)
                if pair_key in processed_pair_keys:
                    continue

                start_pt = window_idx * DEFAULT_WINDOW_POINTS
                end_pt = start_pt + DEFAULT_WINDOW_POINTS
                dim_done = sum(1 for idx in range(num_complete_windows) if _make_pair_key(dim_1based, idx) in processed_pair_keys)
                print("\n" + _build_progress_line(
                    processed_pairs=len(processed_pair_keys),
                    total_pairs=total_pair_count,
                    dim_done=dim_done,
                    dim_total=num_complete_windows,
                    machine_name=machine_name,
                    dim_1based=dim_1based,
                    session_start_time=session_start_time,
                ))
                print(
                    f"🪟 [Dim {dim_1based}] Window {window_idx + 1}/{num_complete_windows} "
                    f"-> point_range=[{start_pt}, {end_pt})"
                )

                data_matrix_1d = raw_data[start_pt:end_pt, dim_0based : dim_0based + 1]
                hard_label_matrix_1d = hard_labels_38d[start_pt:end_pt, dim_0based].astype(np.int32)
                unknown_mask_1d = unknown_mask_38d[start_pt:end_pt, dim_0based].astype(np.int32)
                timestamps_ms = [base_ts + (start_pt + i) * 60000 for i in range(DEFAULT_WINDOW_POINTS)]

                try:
                    result = await runner.run_sequential_state_machine(
                        data_matrix_1d,
                        timestamps_ms,
                        {
                            "window_points": DEFAULT_WINDOW_POINTS,
                            "step_points": DEFAULT_WINDOW_POINTS,
                            "max_turns": 5,
                            "target_machine": machine_name,
                            "target_dim": dim_0based,
                            "target_dim_display": f"dim-{dim_1based}",
                            "window_idx_offset": window_idx,
                        },
                    )
                except Exception as exc:
                    result = {
                        "cycles": [
                            {
                                "cycle_idx": window_idx,
                                "span": {"start": 0, "end": DEFAULT_WINDOW_POINTS},
                                "agent_result": {
                                    "final_verdict": {
                                        "analysis_rationale": f"Window-level runtime failure in client: {exc}",
                                        "inferred_anomaly_types": [],
                                        "used_tools_summary": ["runtime_error_client"],
                                        "window_has_anomaly": False,
                                        "anomalous_spans": [],
                                        "runtime_error": str(exc),
                                    },
                                    "run_log_trace": [
                                        {
                                            "stage": "runtime_error",
                                            "turn": 0,
                                            "llm_content_rationale": "",
                                            "tool_name": None,
                                            "tool_arguments": None,
                                            "tool_result": None,
                                            "error": str(exc),
                                            "latency_ms": 0.0,
                                        }
                                    ],
                                    "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                                    "latency_ms": 0.0,
                                },
                            }
                        ],
                        "full_run_runtime_ms": 0.0,
                    }

                cycles = result.get("cycles", [])
                cycle = cycles[0] if cycles else {
                    "cycle_idx": window_idx,
                    "span": {"start": 0, "end": DEFAULT_WINDOW_POINTS},
                    "agent_result": {
                        "final_verdict": {
                            "analysis_rationale": "No cycle returned from runner.",
                            "inferred_anomaly_types": [],
                            "used_tools_summary": ["runtime_error_no_cycle"],
                            "window_has_anomaly": False,
                            "anomalous_spans": [],
                            "runtime_error": "no_cycle_returned",
                        },
                        "run_log_trace": [],
                        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        "latency_ms": 0.0,
                    },
                }

                agent_result = cycle.get("agent_result", {}) or {}
                verdict = agent_result.get("final_verdict", {}) or {}
                runtime_error = bool(isinstance(verdict, dict) and verdict.get("runtime_error"))
                gt_spans = _filter_spans_by_min_len(_extract_spans(hard_label_matrix_1d), min_run_points=WINDOW_GT_MIN_CONTIGUOUS_POINTS)
                has_gt_anomaly = bool(int(selected_dim_window_labels[window_idx, dim_0based]) == 1)
                unknown_spans = _extract_spans(unknown_mask_1d)
                unknown_points = int(np.sum(unknown_mask_1d))
                eval_status = "ignored_unknown" if unknown_points > 0 else ("runtime_error_excluded" if runtime_error else "evaluated")

                raw_spans = verdict.get("anomalous_spans", [])
                valid_spans, span_warnings = _normalize_predicted_spans(raw_spans, window_points=DEFAULT_WINDOW_POINTS)
                final_window_anomaly = len(valid_spans) > 0
                reported_window_has_anomaly = bool(verdict.get("window_has_anomaly", False))
                verdict_consistency_warning = None
                if reported_window_has_anomaly != final_window_anomaly:
                    verdict_consistency_warning = (
                        f"window_has_anomaly={reported_window_has_anomaly} but normalized anomalous_spans imply {final_window_anomaly}"
                    )

                if final_window_anomaly:
                    machine_window_predictions[window_idx] = 1
                    if dim_1based not in machine_window_trigger_dims[window_idx]:
                        machine_window_trigger_dims[window_idx].append(dim_1based)

                token_usage = agent_result.get("token_usage", {}) or {}
                trace = agent_result.get("run_log_trace", []) or []
                tools_called = [t.get("tool_name") for t in trace if isinstance(t, dict) and t.get("stage") == "agent_call"]

                window_result = {
                    "machine_name": machine_name,
                    "target_window_idx": int(window_idx),
                    "target_dim_1based": int(dim_1based),
                    "target_dim_0based": int(dim_0based),
                    "window_range": [int(start_pt), int(end_pt)],
                    "latency_ms": float(agent_result.get("latency_ms", 0.0)),
                    "token_usage": token_usage,
                    "tools_called": tools_called,
                    "eval_status": eval_status,
                    "llm_prediction": {
                        "has_anomaly": final_window_anomaly,
                        "reported_window_has_anomaly": reported_window_has_anomaly,
                        "spans": valid_spans,
                        "span_warnings": span_warnings,
                        "verdict_consistency_warning": verdict_consistency_warning,
                        "analysis_rationale": verdict.get("analysis_rationale", "N/A"),
                        "inferred_anomaly_types": verdict.get("inferred_anomaly_types", []),
                        "used_tools_summary": verdict.get("used_tools_summary", []),
                        "runtime_error": verdict.get("runtime_error"),
                    },
                    "ground_truth": {
                        "has_anomaly": has_gt_anomaly,
                        "spans": gt_spans,
                        "unknown_points": unknown_points,
                        "unknown_spans": unknown_spans,
                    },
                    "agent_trace_log": trace,
                }

                batch_summary["windows_results"].append(window_result)
                processed_pair_keys.add(pair_key)
                _append_jsonl_record(checkpoint_jsonl_path, window_result)
                processed_pair_keys, machine_window_predictions, machine_window_trigger_dims = _recompute_batch_summary_from_window_results(
                    batch_summary,
                    machine_name=machine_name,
                    selected_dims_1based=selected_dims_1based,
                    selected_dims_0based=selected_dims_0based,
                    selected_window_labels=selected_window_labels,
                    num_complete_windows=num_complete_windows,
                )

                checkpoint_payload = _build_checkpoint_payload(
                    batch_summary=batch_summary,
                    checkpoint_jsonl_path=checkpoint_jsonl_path,
                    processed_pair_count=len(processed_pair_keys),
                    total_pair_count=total_pair_count,
                    current_machine=machine_name,
                    selected_dims_1based=selected_dims_1based,
                    last_completed_pair={"dim_1based": int(dim_1based), "window_idx": int(window_idx)},
                    completed=False,
                )
                _safe_write_json(checkpoint_path, checkpoint_payload)

                print("----------------------------------------")
                print(
                    f"📊 Machine: {machine_name} | Dim: {dim_1based} | Window {window_idx} | "
                    f"Eval: {eval_status} | pred={final_window_anomaly} | gt={has_gt_anomaly}"
                )
                print(f"🔹 [LLM] Spans: {valid_spans}")
                if span_warnings:
                    print(f"⚠️ [LLM] Span Warnings: {span_warnings}")
                if verdict_consistency_warning is not None:
                    print(f"⚠️ [LLM] Verdict Consistency Warning: {verdict_consistency_warning}")
                if runtime_error:
                    print(f"⚠️ [Runtime] Window marked runtime_error_excluded: {verdict.get('runtime_error')}")
                print(f"🔸 [ GT ] Hard Anomaly: {has_gt_anomaly} | Hard Spans: {gt_spans}")
                print(f"🧠 Rationale Excerpt: {verdict.get('analysis_rationale', 'N/A')[:120]}...")

        processed_pair_keys, machine_window_predictions, machine_window_trigger_dims = _recompute_batch_summary_from_window_results(
            batch_summary,
            machine_name=machine_name,
            selected_dims_1based=selected_dims_1based,
            selected_dims_0based=selected_dims_0based,
            selected_window_labels=selected_window_labels,
            num_complete_windows=num_complete_windows,
        )

        print("\n📌 Global Per-Dimension Confusion Summary:", batch_summary["per_dimension_confusion_summary"])
        print("📌 Machine-Level Selected-Dim 120x1 Confusion Summary:", batch_summary["machine_window_confusion_summary"])
        print(
            f"📌 Total processed window-dim pairs={batch_summary['total_windows_processed']} | "
            f"evaluated={batch_summary['total_windows_evaluated']} | "
            f"ignored_unknown={batch_summary['total_windows_ignored_unknown']}"
        )

        final_log_path = save_run_log(
            batch_summary,
            log_dir=str(log_dir),
            prefix=f"run_{checkpoint_base}",
        )
        completed_checkpoint = _build_checkpoint_payload(
            batch_summary=batch_summary,
            checkpoint_jsonl_path=checkpoint_jsonl_path,
            processed_pair_count=len(processed_pair_keys),
            total_pair_count=total_pair_count,
            current_machine=machine_name,
            selected_dims_1based=selected_dims_1based,
            last_completed_pair=None,
            completed=True,
        )
        completed_checkpoint["final_log_path"] = final_log_path
        _safe_write_json(checkpoint_path, completed_checkpoint)
        print(f"\n✅ Full-series selected-dimension experiment completed. Log saved to: {final_log_path}")

    except Exception as e:
        print(f"❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        await runner.close()


if __name__ == "__main__":
    asyncio.run(main())
