from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np

from client_online_agent_mcp import QwenMCPAgentRunner
from mcp import types


class _FakeToolCall:
    def __init__(self, tool_id: str, name: str, arguments: dict) -> None:
        self.id = tool_id
        self.function = SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False))


class _FakeMessage:
    def __init__(self, *, content=None, tool_calls=None) -> None:
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none: bool = True) -> dict:
        payload = {"role": "assistant", "content": self.content}
        if self.tool_calls is not None:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in self.tool_calls
            ]
        if exclude_none:
            payload = {k: v for k, v in payload.items() if v is not None}
        return payload


class _FakeResponse:
    def __init__(self, message: _FakeMessage) -> None:
        self.choices = [SimpleNamespace(message=message)]
        self.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)


class _FakeChatCompletions:
    def __init__(self, scripted_messages: list[_FakeMessage]) -> None:
        self._scripted_messages = list(scripted_messages)
        self.tool_name_history: list[list[str]] = []

    async def create(self, *, tools, **_kwargs):  # type: ignore[no-untyped-def]
        self.tool_name_history.append([tool["function"]["name"] for tool in tools])
        next_message = self._scripted_messages.pop(0)
        return _FakeResponse(next_message)


class _FakeLLM:
    def __init__(self, scripted_messages: list[_FakeMessage]) -> None:
        self.chat = SimpleNamespace(completions=_FakeChatCompletions(scripted_messages))


class _FakeToolResult:
    def __init__(self, payload: dict) -> None:
        self.content = [types.TextContent(json.dumps(payload, ensure_ascii=False))]


class _FakeSession:
    def __init__(self, tool_results: dict[str, dict]) -> None:
        self.tool_results = dict(tool_results)
        self.call_history: list[tuple[str, dict]] = []

    async def list_tools(self) -> SimpleNamespace:
        tool_names = [
            "extract_features_basic",
            "detect_prophet",
            "detect_zscore",
            "detect_matrix_profile",
            "detect_mean_shift",
            "detect_ruptures",
            "review_seasonal_reference",
        ]
        tools = []
        for name in tool_names:
            tools.append(
                SimpleNamespace(
                    name=name,
                    description=f"description for {name}",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "X": {"type": "array"},
                            "timestamps_ms": {"type": "array"},
                            "final_spans": {"type": "array"},
                            "raw_verdict_spans": {"type": "array"},
                            "suppressed_evidence_spans": {"type": "array"},
                            "span_decisions": {"type": "array"},
                            "kpi_id": {"type": "string"},
                            "current_csv_path": {"type": "string"},
                            "window_idx": {"type": "integer"},
                            "current_values": {"type": "array"},
                            "observed_mask": {"type": "array"},
                            "config": {"type": "object"},
                        },
                        "required": [],
                    },
                )
            )
        return SimpleNamespace(tools=tools)

    async def call_tool(self, name: str, args: dict) -> _FakeToolResult:
        self.call_history.append((name, dict(args)))
        return _FakeToolResult(self.tool_results[name])


def test_run_sequential_state_machine_honors_five_turn_protocol() -> None:
    scripted_messages = [
        _FakeMessage(
            tool_calls=[
                _FakeToolCall(
                    "tool-1",
                    "extract_features_basic",
                    {"thought_process": "profile first", "config": {}},
                )
            ]
        ),
        _FakeMessage(
            tool_calls=[
                _FakeToolCall(
                    "tool-2",
                    "detect_prophet",
                    {"thought_process": "start with prophet", "config": {}},
                )
            ]
        ),
        _FakeMessage(
            tool_calls=[
                _FakeToolCall(
                    "tool-3",
                    "detect_ruptures",
                    {"thought_process": "collect a complementary change view", "config": {}},
                )
            ]
        ),
        _FakeMessage(
            tool_calls=[
                _FakeToolCall(
                    "tool-4",
                    "review_seasonal_reference",
                    {
                        "thought_process": "compare spans to the baseline window",
                        "final_spans": [[40, 52]],
                        "raw_verdict_spans": [[40, 52]],
                        "suppressed_evidence_spans": [],
                        "span_decisions": [
                            {
                                "reported_span": [40, 52],
                                "basis_type": "detector_consensus",
                                "supporting_tools": ["detect_prophet", "detect_ruptures"],
                                "reason": "two detector views align",
                            }
                        ],
                    },
                )
            ]
        ),
        _FakeMessage(
            tool_calls=[
                _FakeToolCall(
                    "tool-5",
                    "submit_final_verdict",
                    {
                        "thought_process": "submit final result after review",
                        "analysis_rationale": "Two detector views agreed and reference stayed stable.",
                        "inferred_anomaly_types": ["level_shift_anomaly"],
                        "used_tools_summary": [
                            "extract_features_basic",
                            "detect_prophet",
                            "detect_ruptures",
                            "review_seasonal_reference",
                        ],
                        "evidence_spans": [[40, 52]],
                        "suppressed_evidence_spans": [],
                        "anomalous_spans": [[40, 52]],
                        "span_decisions": [
                            {
                                "reported_span": [40, 52],
                                "basis_type": "detector_consensus",
                                "supporting_tools": ["detect_prophet", "detect_ruptures"],
                                "reason": "two detector views align",
                            }
                        ],
                    },
                )
            ]
        ),
    ]

    tool_results = {
        "extract_features_basic": {
            "features": [[0.1] * 7],
            "feature_names": ["a", "b", "c", "d", "e", "f", "g"],
            "meta": {},
        },
        "detect_prophet": {
            "detector": "detect_prophet",
            "score": 9.0,
            "threshold": 3.0,
            "events": [{"span": {"start": 40, "end": 53}, "event_type": "forecast_residual_segment"}],
            "details": {},
        },
        "detect_ruptures": {
            "detector": "detect_ruptures",
            "score": 8.0,
            "threshold": 3.0,
            "events": [{"span": {"start": 40, "end": 54}, "event_type": "change_anchor"}],
            "details": {},
        },
        "review_seasonal_reference": {
            "review_type": "seasonal_reference_review",
            "reference_window_quality": {"usable_for_reference": True},
            "reference_window_stats": {"mean": 0.0, "median": 0.0, "std": 1.0, "iqr": 0.0, "min": 0.0, "max": 0.0},
            "reference_values": [[0.0] for _ in range(120)],
            "reference_observed_mask": [1] * 120,
            "span_reference_comparisons": [{"span": [40, 52], "span_source": "final_spans", "notes": "stable baseline"}],
            "review_summary": "reference looks stable",
            "details": {},
        },
    }

    runner = object.__new__(QwenMCPAgentRunner)
    fake_session = _FakeSession(tool_results)
    fake_llm = _FakeLLM(scripted_messages)
    runner.session = fake_session
    runner.llm = fake_llm

    data_matrix = np.linspace(0.0, 1.0, 120).reshape(-1, 1)
    timestamps_ms = [idx * 60_000 for idx in range(120)]
    config = {
        "window_points": 120,
        "step_points": 120,
        "max_turns": 5,
        "target_dim": "value",
        "target_dim_display": "value",
        "target_machine": "test-kpi",
        "window_idx_offset": 0,
        "enable_secondary_review": True,
        "secondary_review_config": {"observed_ratio_threshold": 0.95, "severe_gap_min_points": 60},
        "current_csv_path": "D:/fake/current.csv",
        "feature_data_matrix": data_matrix,
        "detector_data_matrix": data_matrix,
        "client_preprocess_note": "already detector-ready",
        "client_preprocessing_applied": False,
        "client_preprocessing_meta": {},
        "client_preprocessing_error": None,
        "client_preprocessing_latency_ms": 0.0,
    }

    result = asyncio.run(
        QwenMCPAgentRunner.run_sequential_state_machine(
            runner,
            data_matrix=data_matrix,
            timestamps_ms=timestamps_ms,
            config=config,
        )
    )

    assert len(result["cycles"]) == 1
    cycle = result["cycles"][0]
    agent_result = cycle["agent_result"]
    trace_tool_names = [item["tool_name"] for item in agent_result["run_log_trace"] if item.get("tool_name")]

    assert trace_tool_names == [
        "extract_features_basic",
        "detect_prophet",
        "detect_ruptures",
        "review_seasonal_reference",
        "submit_final_verdict",
    ]
    assert agent_result["verdict_submitted"] is True
    assert agent_result["verdict_source"] == "submit_final_verdict"
    assert agent_result["final_verdict"]["anomalous_spans"] == [[40, 52]]

    tool_name_history = fake_llm.chat.completions.tool_name_history
    assert tool_name_history[0] == ["extract_features_basic"]
    assert "detect_prophet" in tool_name_history[1]
    assert "review_seasonal_reference" not in tool_name_history[1]
    assert "submit_final_verdict" not in tool_name_history[1]
    assert "detect_prophet" in tool_name_history[2]
    assert set(tool_name_history[2]) >= {
        "detect_prophet",
        "detect_zscore",
        "detect_matrix_profile",
        "detect_mean_shift",
        "detect_ruptures",
    }
    assert tool_name_history[3] == ["review_seasonal_reference"]
    assert tool_name_history[4] == ["submit_final_verdict"]

    review_call_name, review_call_args = fake_session.call_history[3]
    assert review_call_name == "review_seasonal_reference"
    assert review_call_args["kpi_id"] == "test-kpi"
    assert review_call_args["window_idx"] == 0
    assert len(review_call_args["current_values"]) == 120


def test_detector_plain_text_retry_does_not_consume_protocol_slot() -> None:
    scripted_messages = [
        _FakeMessage(
            tool_calls=[
                _FakeToolCall(
                    "tool-1",
                    "extract_features_basic",
                    {"thought_process": "profile first", "config": {}},
                )
            ]
        ),
        _FakeMessage(content="I will explain the morphology before choosing a detector."),
        _FakeMessage(
            tool_calls=[
                _FakeToolCall(
                    "tool-2",
                    "detect_zscore",
                    {"thought_process": "the compact spike view is appropriate", "config": {}},
                )
            ]
        ),
        _FakeMessage(
            tool_calls=[
                _FakeToolCall(
                    "tool-3",
                    "detect_ruptures",
                    {"thought_process": "collect a complementary change view", "config": {}},
                )
            ]
        ),
        _FakeMessage(
            tool_calls=[
                _FakeToolCall(
                    "tool-4",
                    "review_seasonal_reference",
                    {
                        "thought_process": "compare spans to the baseline window",
                        "final_spans": [[40, 52]],
                        "raw_verdict_spans": [[40, 52]],
                        "suppressed_evidence_spans": [],
                        "span_decisions": [
                            {
                                "reported_span": [40, 52],
                                "basis_type": "detector_consensus",
                                "supporting_tools": ["detect_zscore", "detect_ruptures"],
                                "reason": "two detector views align",
                            }
                        ],
                    },
                )
            ]
        ),
        _FakeMessage(
            tool_calls=[
                _FakeToolCall(
                    "tool-5",
                    "submit_final_verdict",
                    {
                        "thought_process": "submit final result after review",
                        "analysis_rationale": "Two detector views agreed and reference stayed stable.",
                        "inferred_anomaly_types": ["spike_with_change_anchor"],
                        "used_tools_summary": [
                            "extract_features_basic",
                            "detect_zscore",
                            "detect_ruptures",
                            "review_seasonal_reference",
                        ],
                        "evidence_spans": [[40, 52]],
                        "suppressed_evidence_spans": [],
                        "anomalous_spans": [[40, 52]],
                        "span_decisions": [
                            {
                                "reported_span": [40, 52],
                                "basis_type": "detector_consensus",
                                "supporting_tools": ["detect_zscore", "detect_ruptures"],
                                "reason": "two detector views align",
                            }
                        ],
                    },
                )
            ]
        ),
    ]

    tool_results = {
        "extract_features_basic": {
            "features": [[0.1] * 7],
            "feature_names": ["a", "b", "c", "d", "e", "f", "g"],
            "meta": {},
        },
        "detect_zscore": {
            "detector": "detect_zscore",
            "score": 9.0,
            "threshold": 3.0,
            "events": [{"span": {"start": 40, "end": 53}, "event_type": "point_spike"}],
            "details": {},
        },
        "detect_ruptures": {
            "detector": "detect_ruptures",
            "score": 8.0,
            "threshold": 3.0,
            "events": [{"span": {"start": 40, "end": 54}, "event_type": "change_anchor"}],
            "details": {},
        },
        "review_seasonal_reference": {
            "review_type": "seasonal_reference_review",
            "reference_window_quality": {"usable_for_reference": True},
            "reference_values": [[0.0] for _ in range(120)],
            "reference_observed_mask": [1] * 120,
        },
    }

    runner = object.__new__(QwenMCPAgentRunner)
    fake_session = _FakeSession(tool_results)
    fake_llm = _FakeLLM(scripted_messages)
    runner.session = fake_session
    runner.llm = fake_llm

    data_matrix = np.linspace(0.0, 1.0, 120).reshape(-1, 1)
    timestamps_ms = [idx * 60_000 for idx in range(120)]
    config = {
        "window_points": 120,
        "step_points": 120,
        "max_turns": 5,
        "target_dim": "value",
        "target_dim_display": "value",
        "target_machine": "test-kpi",
        "window_idx_offset": 0,
        "enable_secondary_review": True,
        "secondary_review_config": {"observed_ratio_threshold": 0.95, "severe_gap_min_points": 60},
        "current_csv_path": "D:/fake/current.csv",
        "feature_data_matrix": data_matrix,
        "detector_data_matrix": data_matrix,
        "client_preprocess_note": "already detector-ready",
        "client_preprocessing_applied": False,
        "client_preprocessing_meta": {},
        "client_preprocessing_error": None,
        "client_preprocessing_latency_ms": 0.0,
    }

    result = asyncio.run(
        QwenMCPAgentRunner.run_sequential_state_machine(
            runner,
            data_matrix=data_matrix,
            timestamps_ms=timestamps_ms,
            config=config,
        )
    )

    agent_result = result["cycles"][0]["agent_result"]
    trace = agent_result["run_log_trace"]
    trace_tool_names = [item["tool_name"] for item in trace if item.get("tool_name")]
    retry_traces = [item for item in trace if item.get("error") == "detector_slot_plain_text_no_tool_call_retried"]

    assert trace_tool_names == [
        "extract_features_basic",
        "detect_zscore",
        "detect_ruptures",
        "review_seasonal_reference",
        "submit_final_verdict",
    ]
    assert retry_traces
    assert agent_result["final_data_state"]["detector_slot_text_retry_total"] == 1
    assert agent_result["final_data_state"]["detector_slot_plain_text_prevented"] is True
    assert agent_result["verdict_submitted"] is True
    assert agent_result["final_verdict"]["anomalous_spans"] == [[40, 52]]

    tool_name_history = fake_llm.chat.completions.tool_name_history
    assert len(tool_name_history) == 6
    assert "detect_zscore" in tool_name_history[1]
    assert "detect_zscore" in tool_name_history[2]
    assert fake_session.call_history[1][0] == "detect_zscore"
