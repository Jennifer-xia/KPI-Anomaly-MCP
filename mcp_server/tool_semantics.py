from __future__ import annotations

"""Client-side detector routing order.

The MCP tool descriptions that the LLM reads live in `mcp_server.server`.
This file only keeps the detector order that the client uses during the two
detector turns:
- `detect_prophet` is the preferred first-choice detector
- the remaining detectors are peer options
"""

from typing import Dict, List


ROUTING_PRIORITY_BY_TOOL: Dict[str, int] = {
    "detect_prophet": 10,
    "detect_zscore": 20,
    "detect_matrix_profile": 20,
    "detect_mean_shift": 20,
    "detect_ruptures": 20,
}


PRIMARY_ROUTING_DETECTORS: List[str] = sorted(
    ROUTING_PRIORITY_BY_TOOL.keys(),
    key=lambda name: (int(ROUTING_PRIORITY_BY_TOOL[name]), name),
)


__all__ = [
    "ROUTING_PRIORITY_BY_TOOL",
    "PRIMARY_ROUTING_DETECTORS",
]
