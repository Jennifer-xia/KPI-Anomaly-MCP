# KPI MCP-LLM Anomaly Detection

This repository contains a focused experimental framework for daily KPI anomaly
detection on the KPI-2018 dataset.

## Current Scope
- Single KPI
- Single day CSV input
- Dense daily series with 1440 one-minute points
- Fixed 120-point window analysis
- Client-side preprocessing
- Two detector calls plus one seasonal reference review
- Final LLM verdict
- Primary evaluation with `symmetric_tolerance_pa_5min`, plus
  `left_tolerance_pa_5min` and raw `point` metrics as diagnostic point-level
  metrics

## Main Runtime Files
- [client_online_agent_mcp.py](/D:/AIOps/mcp/mcp-servers/client_online_agent_mcp.py)
  Main experiment runner. Handles CSV loading, densification, client-side
  preprocessing, the 5-turn LLM state machine, verdict validation, logging, and
  evaluation.
- [mcp_server/server.py](/D:/AIOps/mcp/mcp-servers/mcp_server/server.py)
  MCP tool exposure layer. Registers preprocess, feature, detector, and review
  tools with the descriptions the LLM reads.
- [mcp_server/prompts/agent_mcp_anomaly_detection.md](/D:/AIOps/mcp/mcp-servers/mcp_server/prompts/agent_mcp_anomaly_detection.md)
  System prompt for the 5-turn anomaly-detection protocol.
- [mcp_server/tool_semantics.py](/D:/AIOps/mcp/mcp-servers/mcp_server/tool_semantics.py)
  Client-side detector routing order. Prophet is preferred first; the other
  detectors are peer options.

## Supporting Modules
- [mcp_server/tools/preprocess/interpolate.py](/D:/AIOps/mcp/mcp-servers/mcp_server/tools/preprocess/interpolate.py)
  Time-axis projection plus linear interpolation. Edge gaps of at most 5 points
  are filled with the nearest observed value.
- [mcp_server/tools/features/basic.py](/D:/AIOps/mcp/mcp-servers/mcp_server/tools/features/basic.py)
  Macro feature extraction for routing and window profiling.
- [mcp_server/tools/detection/zscore.py](/D:/AIOps/mcp/mcp-servers/mcp_server/tools/detection/zscore.py)
- [mcp_server/tools/detection/matrix_profile.py](/D:/AIOps/mcp/mcp-servers/mcp_server/tools/detection/matrix_profile.py)
- [mcp_server/tools/detection/mean_shift.py](/D:/AIOps/mcp/mcp-servers/mcp_server/tools/detection/mean_shift.py)
- [mcp_server/tools/detection/ruptures.py](/D:/AIOps/mcp/mcp-servers/mcp_server/tools/detection/ruptures.py)
- [mcp_server/tools/detection/prophet.py](/D:/AIOps/mcp/mcp-servers/mcp_server/tools/detection/prophet.py)
  Detector implementations. They act as evidence providers rather than final
  decision makers.
- [mcp_server/tools/review/seasonal_reference.py](/D:/AIOps/mcp/mcp-servers/mcp_server/tools/review/seasonal_reference.py)
  Seasonal reference review. Supplies baseline-window context and simple
  span-vs-reference comparisons.
- [mcp_server/eval/primary_eval_policy.py](/D:/AIOps/mcp/mcp-servers/mcp_server/eval/primary_eval_policy.py)
  Formal evaluation policy. The primary metric is fixed to symmetric
  +/-5-minute point-adjusted F1, with early-only +/-5-left and raw point
  metrics kept for diagnostics.

## Current 5-Turn Protocol
1. `extract_features_basic`
2. First detector
3. Complementary detector
4. `review_seasonal_reference`
5. `submit_final_verdict`

## Current Preprocessing Policy
- Project same-day observed points onto the current window timeline
- Linearly interpolate interior gaps
- Fill boundary gaps with the nearest observed value if the boundary gap length
  is at most 5 points
- Keep larger boundary gaps as `NaN`
- Leave large interior gaps larger than `max_gap_sec` unresolved

## Current Verdict Fields
- `evidence_spans`
- `suppressed_evidence_spans`
- `anomalous_spans`
- `span_decisions`

The client only performs basic structure and consistency checks on the final
verdict. It does not restore candidates, auto-adjust boundaries, or auto-apply
review recommendations.
