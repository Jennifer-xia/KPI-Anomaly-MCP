from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np

from client_online_agent_mcp import QwenMCPAgentRunner
from mcp_server import server


class _FakeSession:
    async def list_tools(self) -> SimpleNamespace:
        fake_tool = SimpleNamespace(
            name="fake_tool",
            description="fake description",
            inputSchema={
                "type": "object",
                "properties": {
                    "X": {"type": "array"},
                    "kpi_id": {"type": "string"},
                    "config": {"type": "object"},
                },
                "required": ["X", "kpi_id"],
            },
        )
        return SimpleNamespace(tools=[fake_tool])


def test_get_openai_tools_strips_client_owned_fields_and_adds_thought_process() -> None:
    runner = object.__new__(QwenMCPAgentRunner)
    runner.session = _FakeSession()

    tools = asyncio.run(QwenMCPAgentRunner.get_openai_tools(runner))

    fake_tool = next(tool for tool in tools if tool["function"]["name"] == "fake_tool")
    params = fake_tool["function"]["parameters"]

    assert "X" not in params["properties"]
    assert "kpi_id" not in params["properties"]
    assert "config" in params["properties"]
    assert "thought_process" in params["properties"]
    assert "thought_process" in params["required"]


def test_server_tool_wrappers_return_basic_contracts() -> None:
    ts = list(range(120))

    spike_series = np.zeros((120, 1), dtype=float)
    spike_series[50:53, 0] = 10.0
    shift_series = np.zeros((120, 1), dtype=float)
    shift_series[60:, 0] = 5.0
    discord_series = np.sin(np.linspace(0, 8 * np.pi, 120)).reshape(-1, 1)
    discord_series[48:60, 0] += np.linspace(0, 6, 12)

    feature_result = server.extract_features_basic(X=spike_series.tolist(), timestamps_ms=ts)
    zscore_result = server.detect_zscore(X=spike_series.tolist(), timestamps_ms=ts)
    mean_shift_result = server.detect_mean_shift(X=shift_series.tolist(), timestamps_ms=ts)
    matrix_profile_result = server.detect_matrix_profile(X=discord_series.tolist(), timestamps_ms=ts)
    ruptures_result = server.detect_ruptures(X=shift_series.tolist(), timestamps_ms=ts)

    assert {"features", "feature_names", "meta"} <= set(feature_result.keys())
    for result in [zscore_result, mean_shift_result, matrix_profile_result, ruptures_result]:
        assert {"score", "threshold", "details", "events"} <= set(result.keys())
        assert isinstance(result["events"], list)
