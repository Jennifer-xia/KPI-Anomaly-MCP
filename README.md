# KPI MCP-LLM Anomaly Detection

## 项目定位
本项目当前主线是一个面向 **单指标 KPI 日级序列** 的异常检测实验框架。

核心思想：
- `MCP` 负责提供统一的结构化工具能力
- `LLM` 负责阅读原始窗口数据、选择工具、整合证据并给出最终判断
- `client_online_agent_mcp.py` 负责单日实验主控、状态机执行、日志与评测

当前主实验已经不再包含 SMD 多维实验分支，默认场景为：
- 单个 KPI
- 单天序列
- 自然日补齐为 `1440` 点
- 按 `120/120` 划分为 `12` 个窗口

## 当前主流程
单窗口处理链路如下：

1. 读取单日 CSV：`timestamp,value,label,KPI ID`
2. 按自然日补齐时间轴
3. 生成：
   - `values_dense`
   - `labels_dense`
   - `observed_mask`
   - `unknown_mask`
4. 对普通缺失窗口做 client-side 缺失补值
5. LLM 按状态机调用 MCP tools
6. 第一阶段形成候选结果：
   - `tool evidence`
   - `raw verdict`
   - `final evaluated result`
7. 调用固定 review tool：`review_seasonal_reference`
8. 产出二次辅助判断后的最终结果
9. 用二次辅助判断后的结果做点级评测

## 当前 MCP Tools
### Preprocess
- `pre_resample`
- `pre_smooth`

### Feature
- `extract_features_basic`

### Detection
- `detect_zscore`
- `detect_mean_shift`
- `detect_sr`
- `detect_ar`
- `detect_prophet`

### Classification
- `classify_anomaly_event`

### Review
- `review_seasonal_reference`

## 二次辅助判断
当前框架已接入固定 review tool，用于在第一阶段检测完成后，结合 **同 KPI 固定参考日** 的同一 `2` 小时窗口做周期性复核。

设计原则：
- 每个窗口都执行一次
- 优先压误报，其次补漏报
- 可以推翻第一阶段结果，但必须基于结构化证据
- 不允许从零创造全新 span

review 输入层使用的是第一阶段候选池，包括：
- `final_reported_span`
- `raw_verdict_span`
- `suppressed_formal_span`
- `top_point_fragment_candidate`

最终评测使用的是 **二次辅助判断后的最终结果**。

## 关键语义分层
当前日志和结果请按下面三层理解：

1. `tool evidence`
- detector / classifier 直接支持的核心证据

2. `raw verdict`
- LLM 第一阶段基于工具和原始波形给出的原始判断

3. `final evaluated / secondary reviewed result`
- 经过 deterministic postprocess 与二次辅助判断之后，真正进入正式评测的结果

## 当前主要文件
```text
mcp-servers/
├── client_online_agent_mcp.py
│   ├─ 单日 KPI 实验主入口
│   ├─ LLM-MCP 状态机执行
│   ├─ 候选池构建、review 接入、日志与评测
│
├── mcp_server/
│   ├── server.py
│   │   └─ MCP tool 注册入口
│   │
│   ├── config/
│   │   ├─ runtime_defaults.py
│   │   └─ reference_days.py
│   │
│   ├── prompts/
│   │   └─ agent_mcp_anomaly_detection.md
│   │
│   ├── schemas/
│   │   ├─ detection.py
│   │   ├─ classification.py
│   │   ├─ preprocess.py
│   │   ├─ features.py
│   │   └─ review.py
│   │
│   └── tools/
│       ├── preprocess/
│       ├── features/
│       ├── detection/
│       ├── classification/
│       └── review/
```

## 数据约定
当前实验数据根路径默认是：

`D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s`

每个 CSV 必须至少包含：
- `timestamp`
- `value`
- `label`
- `KPI ID`

参考日由：
- `mcp_server/config/reference_days.py`
统一维护。

## 输出与评测
当前正式评测是 **点级 masked 评测**：
- `unknown` 点不参与评测
- `pred_label_1d_final` 与 `gt_label_1d` 对比
- review 后结果为正式输出

当前日志重点字段包括：
- `windows_results`
- `llm_prediction`
- `secondary_review_*`
- `point_confusion_summary`
- `point_metrics`
- `total_token_usage`

## 运行方式
示例：

```powershell
$env:KPI_ID = "a40b1df87e3f1c87"
.\.venv\Scripts\python.exe client_online_agent_mcp.py
```

也可以直接指定单日 CSV：

```powershell
$env:KPI_CSV_PATH = "D:\AIOps\KPI-Anomaly-Detection-master\Preliminary_dataset\train_by_day\60s\a40b1df87e3f1c87\2017-05-11.csv"
.\.venv\Scripts\python.exe client_online_agent_mcp.py
```

## 当前状态
当前主线目标不是继续扩功能，而是：
- 在 19 个指定异常日上验证整体泛化表现
- 保持主流程、评测口径和日志结构稳定
- 后续如需扩展，再在现有 KPI 主框架之上增加新模块
