# Mean Shift False-Positive Analysis

- Detector: `detect_mean_shift`
- Eval JSON: `D:\AIOps\mcp\mcp-servers\analysis_outputs\detector_only\mean_shift_19day_eval.json`
- False-positive windows: **6**

## Overview

- Predicted span length (min / median / max): `6 / 29.0 / 46`
- Event score (min / median / max): `2.5514673073413285 / 4.922163211868851 / 5.917061177608584`
- Split buckets: `{"late": 4, "mid": 2}`

## KPI Concentration

- `c58bfcbacb2822d1`: 3
- `8c892e5525f3e491`: 1
- `a40b1df87e3f1c87`: 1
- `da403e4e3f87c9e0`: 1

## Archetype Counts

- `interior_right_body`: 4
- `interior_plateau_reversion`: 1
- `right_edge_tail_body`: 1

## Representative Windows

- `c58bfcbacb2822d1` `2017-07-17` window `10` | category=`right_edge_tail_body` | span=`[73, 118]` | len=`46` | score=`5.917061177608584` | split=`69` | tail_ref_ratio=`0.0` | tail_regime_ratio=`0.0`
- `a40b1df87e3f1c87` `2017-05-11` window `7` | category=`interior_right_body` | span=`[38, 77]` | len=`40` | score=`5.1598543099959535` | split=`38` | tail_ref_ratio=`0.0` | tail_regime_ratio=`0.375`
- `c58bfcbacb2822d1` `2017-07-17` window `3` | category=`interior_right_body` | span=`[50, 75]` | len=`26` | score=`4.993371501379817` | split=`50` | tail_ref_ratio=`0.5` | tail_regime_ratio=`0.0`
- `c58bfcbacb2822d1` `2017-07-17` window `7` | category=`interior_plateau_reversion` | span=`[70, 101]` | len=`32` | score=`4.850954922357885` | split=`70` | tail_ref_ratio=`0.75` | tail_regime_ratio=`0.0`
- `da403e4e3f87c9e0` `2017-07-08` window `7` | category=`interior_right_body` | span=`[69, 80]` | len=`12` | score=`4.69333595702793` | split=`69` | tail_ref_ratio=`0.0` | tail_regime_ratio=`0.4375`
- `8c892e5525f3e491` `2017-04-05` window `11` | category=`interior_right_body` | span=`[85, 90]` | len=`6` | score=`2.5514673073413285` | split=`85` | tail_ref_ratio=`0.125` | tail_regime_ratio=`0.5625`

## Readout

- 当前纯误报窗全部是 `right` side body，说明误报机制主要发生在右侧 body 选择阶段。
- 误报高频 KPI 主要集中在 `c58 / e077 / 8c892`，优先看这些 case 比平均加 guard 更有价值。
- 如果 `interior_plateau_reversion` 数量显著，后续抑制应优先围绕“短右侧 body 后快速回归左侧 regime”的真实窗口形态下刀。
