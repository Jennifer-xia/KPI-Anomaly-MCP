# Batch Event-Metric Evaluation

- Log dir: `D:\AIOps\mcp\logs\batch_19days_20260421`
- Evaluated runs: `19`
- Event time granularity: `1 point = 1 minute`

## Metric 1: Symmetric +/-5 minute event hit

Inspired by event/range-based time-series anomaly evaluation and anomaly-window matching; a GT event is counted as detected if an unmatched predicted event intersects the GT event expanded by +/-5 points.

- TP/FP/FN events: `25` / `141` / `8`
- Precision / Recall / F1: `0.150602` / `0.757576` / `0.251256`

## Metric 2: Causal delay<=5 minute event hit

Inspired by delay-aware event detection: a GT event is counted as detected only if an unmatched predicted event starts within the first 5 points after GT onset. Early detections before onset are not credited.

- TP/FP/FN events: `17` / `149` / `16`
- Precision / Recall / F1: `0.10241` / `0.515152` / `0.170854`

## Per-KPI

| KPI | Date | Symmetric F1 | Causal Delay F1 |
|---|---:|---:|---:|
| 02e99bd4f6cfb33f | 2017-05-12 | 0.250000 | 0.000000 |
| 09513ae3e75778a3 | 2017-07-06 | 1.000000 | 1.000000 |
| 18fbb1d5a5dc099d | 2017-05-09 | 0.200000 | 0.200000 |
| 1c35dbf57f55f5e4 | 2017-06-28 | 0.666667 | 0.333333 |
| 40e25005ff8992bd | 2017-07-26 | 0.400000 | 0.400000 |
| 71595dd7171f4540 | 2017-05-23 | 0.666667 | 0.666667 |
| 7c189dd36f048a6c | 2017-04-14 | 0.666667 | 0.666667 |
| 88cf3a776ba00e7c | 2017-04-26 | 0.500000 | 0.000000 |
| 8bef9af9a922e0b3 | 2017-05-23 | 0.333333 | 0.333333 |
| 8c892e5525f3e491 | 2017-04-05 | 0.064516 | 0.000000 |
| 9bd90500bfd11edb | 2017-05-04 | 0.200000 | 0.000000 |
| 9ee5879409dccef9 | 2017-05-19 | 0.285714 | 0.285714 |
| a40b1df87e3f1c87 | 2017-05-11 | 0.400000 | 0.400000 |
| a5bf5d65261d859a | 2017-05-10 | 0.250000 | 0.250000 |
| affb01ca2b4f0b45 | 2017-05-23 | 0.500000 | 0.500000 |
| c58bfcbacb2822d1 | 2017-07-17 | 0.000000 | 0.000000 |
| cff6d3c01e6a6bfa | 2017-05-23 | 0.666667 | 0.333333 |
| da403e4e3f87c9e0 | 2017-07-08 | 0.242424 | 0.242424 |
| e0770391decc44ce | 2017-04-05 | 0.060606 | 0.000000 |

