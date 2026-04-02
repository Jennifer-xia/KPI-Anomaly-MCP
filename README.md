# MCP + LLM 单指标异常检测框架

## 1. 当前目标
当前主线版本面向单变量 KPI 日级实验，目标是验证：

- MCP 是否能把不同预处理、检测、复核工具统一封装为稳定接口
- LLM 是否能在窗口级别自主选择工具路径
- 在 KPI 数据存在缺失、周期性和异常形态差异时，LLM 主导的路由是否具备实验价值

当前实验对象是 `KPI-Anomaly-Detection-master` 中已经筛选好的 19 个 `series_id/date` 样本，采样间隔固定为 `60s`。

## 2. 当前主链路
核心执行入口：

- [client_online_agent_mcp.py](/D:/AIOps/mcp/mcp-servers/client_online_agent_mcp.py)
- [mcp_server/kpi_day_execution.py](/D:/AIOps/mcp/mcp-servers/mcp_server/kpi_day_execution.py)

当前窗口级执行顺序是固定状态机：

1. `extract_features_basic`
2. `pre_interpolate` / `pre_smooth` / `skip_preprocessing`
3. 选择 1 个或多个检测/分类工具
4. `fetch_same_slot_history`
5. `submit_final_verdict`

说明：

- 原始窗口数据会以 `raw + null` 形式交给 LLM
- 不再在 LLM 之前默认填补缺失
- 历史同槽复核是固定步骤，不再是可选步骤

## 3. 当前启用工具
### 预处理
- `pre_interpolate`
  - 严格 60s 网格
  - 中间缺口 `g <= 5`：前后最近有效点按时间加权插值
  - 边界缺口 `<= 2`：单侧最近邻补值
  - 更长缺口：保留 `NaN`
  - 返回 `is_imputed` 和 `remaining_missing_mask`
- `pre_smooth`

### 检测
- `detect_zscore`
- `detect_mean_shift`
- `detect_sr`
- `detect_ar`
- `detect_prophet`
  - 仅在安装了可选依赖 `prophet` 时暴露给 LLM

### 复核与分类
- `fetch_same_slot_history`
- `classify_anomaly_event`

## 4. 目录说明
```text
mcp-servers/
├─ dataset/
│  ├─ kpi_selected_days.py
│  └─ build_experiment_manifest.py
├─ mcp_server/
│  ├─ config/
│  ├─ data/
│  ├─ eval/
│  ├─ prompts/
│  ├─ schemas/
│  ├─ tools/
│  │  ├─ preprocess/
│  │  ├─ detection/
│  │  ├─ recheck/
│  │  └─ classification/
│  ├─ kpi_day_execution.py
│  └─ server.py
├─ client_online_agent_mcp.py
└─ pyproject.toml
```

## 5. 运行前提
### 环境
- Python `>=3.11`
- 使用 `uv`
- `.env` 中提供 `CHATANYWHERE_API_KEY`

### 安装依赖
基础实验：

```powershell
uv sync
```

如果后续需要 Prophet：

```powershell
uv sync --extra prophet
```

## 6. 单天实验运行
示例：

```powershell
uv run python client_online_agent_mcp.py --series-id 02e99bd4f6cfb33f --date 2017-05-11 --log-root logs/kpi_one_day_test
```

输出目录：

```text
logs/kpi_one_day_test/<series_id>/<date>/
├─ resume.json
├─ windows_infer.jsonl
├─ windows_eval.jsonl
└─ summary.json
```

重点关注：

- `windows_infer.jsonl`：每窗 LLM 调用了哪些工具
- `windows_eval.jsonl`：每窗点级评估结果
- `summary.json`：当天汇总指标

## 7. 当前默认实验配置
- `sampling_interval_sec = 60`
- `expected_day_slot_count = 1440`
- `window_points = 120`
- `step_points = 120`
- `prediction_min_span_points = 5`

即：

- 每天 1440 个点
- 每窗 120 点
- 每天共 12 个非重叠窗口

## 8. 当前已知但仍需夏同学确认的事项
- 当前代码已经输出一套完整 span overlap 指标：
  - `overlap_any`：一对一最大匹配，只要求有正向重叠
  - `iou_at_0_1` / `iou_at_0_3` / `iou_at_0_5`：一对一最大匹配并要求 IoU 达到阈值
- 如果后续论文只保留一个主 span 指标，需要再从这组指标里选定主口径。
