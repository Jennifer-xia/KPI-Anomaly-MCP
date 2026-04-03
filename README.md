# MCP + LLM 指标异常检测框架（主线版）

## 1. 项目目标
本项目面向多指标监控场景，构建一个“**大模型决策 + MCP工具执行**”的异常检测框架。

核心思想：
- **MCP** 负责封装一组可复用的预处理、基线拟合、异常检测、异常分类工具
- **大模型（LLM）** 负责根据窗口内指标特征，自动决策：
  - 是否预处理
  - 选哪个主检测器
  - 是否加复核检测器
  - 是否做异常类型分类
- **执行器（executor）** 按 LLM 输出的 `AgentPlan` 调用 MCP 工具
- **在线 runner** 按滑动窗口循环执行，并输出运维可读的异常事件汇总

这样即使没有丰富运维经验，也可以通过统一框架完成多类型指标异常检测。

---

## 2. 主线架构（当前版本）
主线调用链如下：

`online_runner_async`
→ 生成窗口特征摘要（feature_summary）
→ `llm_pipeline_agent`（LLM 输出 AgentPlan）
→ `executor_mcp`（按计划调用 MCP 工具）
→ `event_summary`（跨窗口事件合并与运维化输出）

### 2.1 LLM 的职责（决策）
LLM 不直接检测，只输出结构化计划（`AgentPlan`）：
- `preprocess_steps`
- `primary_detector`
- `recheck_detectors`
- `need_classification`
- `*_params`
- `rationale`
- `confidence`

### 2.2 MCP 的职责（执行）
MCP 提供统一工具接口，执行实际计算：
- 预处理：插值/重采样、平滑
- 基线：zscore / mahal / var
- 检测：iforest / zscore / mahal / var / mean_shift
- 分类：点异常 / 段异常

---

## 3. 运行窗口约定（重要）
当前主线默认配置（可改）：

- `window_points = 120`
- `step_points = 60`
- `sampling_interval_sec = 5`

对应：
- 单窗口时长 = `120 × 5s = 10分钟`
- 滑窗步长 = `60 × 5s = 5分钟`

> 注意：窗口时长不是写死的，应始终由 `window_points * sampling_interval_sec` 计算。

---

## 4. 当前已实现工具（MCP）
### 4.1 预处理
- `pre_resample`：插值/重采样（时间对齐）
- `pre_smooth`：平滑（降噪）

### 4.2 基线拟合
- `fit_zscore_baseline`
- `fit_mahal_baseline`
- `fit_var_baseline`

### 4.3 异常检测
- `detect_iforest`
- `detect_zscore`
- `detect_mahal`
- `detect_var`
- `detect_mean_shift`
- `detect_conv_ae`（预留，未完成）

### 4.4 异常分类
- `classify_anomaly_event`（点异常 / 段异常）

---

## 5. 项目目录（主线）
```text
mcp-servers/
├─ mcp_server/
│  ├─ server.py                      # MCP 工具注册入口（FastMCP）
│  ├─ schemas/                       # 输入输出 schema（含 AgentPlan）
│  ├─ tools/                         # 预处理 / 基线 / 检测 / 分类工具
│  ├─ data/rs_anomic_adapter.py      # rs-anomic 数据适配器
│  ├─ orchestration/
│  │  ├─ tool_catalog.py             # 给 LLM 的工具目录
│  │  ├─ llm_pipeline_agent.py       # Prompt -> LLM -> AgentPlan
│  │  ├─ executor_mcp.py             # 按 AgentPlan 执行 MCP 工具
│  │  ├─ online_runner_async.py      # 主线在线滑窗执行器
│  │  └─ event_summary.py            # 跨窗口合并 + 运维化汇总
│  └─ skills/
│     └─ agent_mcp_anomaly_detection.md   # 统一规划 Prompt
├─ tests/                            # 主线 + 工具层测试
├─ client_online_agent_mcp.py        # 主线演示客户端（真实 LLM + 真实 MCP）
├─ client.py                         # MCP 客户端封装
└─ README.md