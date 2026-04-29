# Batch Point-Tolerant Evaluation

- Log dir: `D:\AIOps\mcp\logs\batch_19days_20260421`
- Evaluated runs: `19`
- Aggregation: `sum confusion over all 19 daily runs; no macro averaging`

## Metric 1: Symmetric +/-5 point tolerant point-adjusted F1

A GT anomaly interval is credited if the binary prediction hits anywhere from 5 points before the interval to 5 points after the interval; once credited, the full GT interval is point-adjusted to positive.

- Precision / Recall / F1: `0.734552` / `0.96789` / `0.83523`

## Metric 2: Left-only -5 point tolerant point-adjusted F1

A GT anomaly interval is credited if the binary prediction hits anywhere from 5 points before the interval start to the interval end; late detections after the interval do not help.

- Precision / Recall / F1: `0.733392` / `0.962156` / `0.832341`

## Metric 3: Right-only +5 point tolerant point-adjusted F1

A GT anomaly interval is credited if the binary prediction hits anywhere from the interval start to 5 points after the interval end; early detections before the interval do not help.

- Precision / Recall / F1: `0.729009` / `0.94094` / `0.821527`

## Metric 4: B-F-5 (paper-aligned point-adjusted F1)

Following the paper's description, a GT anomaly interval is credited only if the first effective hit falls within the first 5 points of the anomalous interval, after which the full GT interval is point-adjusted.

- Precision / Recall / F1: `0.633634` / `0.604931` / `0.61895`

## Per-KPI

| KPI | Date | Symmetric +/-5 | Left -5 | Right +5 | B-F-5 |
|---|---:|---:|---:|---:|---:|
| 02e99bd4f6cfb33f | 2017-05-12 | 0.976378 | 0.976378 | 0.976378 | 0.333333 |
| 09513ae3e75778a3 | 2017-07-06 | 0.888889 | 0.888889 | 0.888889 | 0.888889 |
| 18fbb1d5a5dc099d | 2017-05-09 | 0.951613 | 0.951613 | 0.951613 | 0.951613 |
| 1c35dbf57f55f5e4 | 2017-06-28 | 0.989437 | 0.989437 | 0.989437 | 0.130293 |
| 40e25005ff8992bd | 2017-07-26 | 0.125000 | 0.125000 | 0.125000 | 0.125000 |
| 71595dd7171f4540 | 2017-05-23 | 0.942308 | 0.942308 | 0.942308 | 0.942308 |
| 7c189dd36f048a6c | 2017-04-14 | 0.969388 | 0.969388 | 0.969388 | 0.969388 |
| 88cf3a776ba00e7c | 2017-04-26 | 0.837500 | 0.837500 | 0.837500 | 0.339286 |
| 8bef9af9a922e0b3 | 2017-05-23 | 0.915493 | 0.833333 | 0.915493 | 0.833333 |
| 8c892e5525f3e491 | 2017-04-05 | 0.518219 | 0.518219 | 0.518219 | 0.032258 |
| 9bd90500bfd11edb | 2017-05-04 | 0.888179 | 0.888179 | 0.888179 | 0.888179 |
| 9ee5879409dccef9 | 2017-05-19 | 0.980803 | 0.980803 | 0.980803 | 0.980803 |
| a40b1df87e3f1c87 | 2017-05-11 | 0.320000 | 0.320000 | 0.320000 | 0.320000 |
| a5bf5d65261d859a | 2017-05-10 | 0.107143 | 0.107143 | 0.107143 | 0.107143 |
| affb01ca2b4f0b45 | 2017-05-23 | 0.978102 | 0.978102 | 0.444444 | 0.444444 |
| c58bfcbacb2822d1 | 2017-07-17 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| cff6d3c01e6a6bfa | 2017-05-23 | 0.953704 | 0.953704 | 0.953704 | 0.953704 |
| da403e4e3f87c9e0 | 2017-07-08 | 0.475248 | 0.475248 | 0.475248 | 0.475248 |
| e0770391decc44ce | 2017-04-05 | 0.469697 | 0.469697 | 0.469697 | 0.029268 |

