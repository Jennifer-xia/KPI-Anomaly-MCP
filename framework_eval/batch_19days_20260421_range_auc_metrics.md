# Batch Range-PR / VUS-PR Evaluation

- Log dir: `D:\AIOps\mcp\logs\batch_19days_20260421`
- Evaluated runs: `19`
- Aggregation: `concatenate all runs after dropping mask==0 points, insert one zero separator between runs`
- Score source: `final binary pred_label_1d_final used as a 0/1 anomaly score`

## Overall

- Range-PR AUC: `0.251461`
- Range-PR AUC buffer size: `16`
- Range-PR VUS: `0.34125`
- Range-PR VUS max buffer size: `500`

## Per-KPI

| KPI | Date | Range-PR AUC | VUS-PR | Buffer |
|---|---:|---:|---:|---:|
| 02e99bd4f6cfb33f | 2017-05-12 | 0.627995 | 0.635698 | 186 |
| 09513ae3e75778a3 | 2017-07-06 | 0.764699 | 0.573249 | 4 |
| 18fbb1d5a5dc099d | 2017-05-09 | 0.455979 | 0.556122 | 60 |
| 1c35dbf57f55f5e4 | 2017-06-28 | 0.552695 | 0.573407 | 140 |
| 40e25005ff8992bd | 2017-07-26 | 0.205441 | 0.325759 | 19 |
| 71595dd7171f4540 | 2017-05-23 | 0.571447 | 0.631792 | 49 |
| 7c189dd36f048a6c | 2017-04-14 | 0.318712 | 0.361951 | 95 |
| 88cf3a776ba00e7c | 2017-04-26 | 0.396200 | 0.461251 | 33 |
| 8bef9af9a922e0b3 | 2017-05-23 | 0.237140 | 0.298964 | 34 |
| 8c892e5525f3e491 | 2017-04-05 | 0.149757 | 0.219209 | 64 |
| 9bd90500bfd11edb | 2017-05-04 | 0.246090 | 0.264774 | 139 |
| 9ee5879409dccef9 | 2017-05-19 | 0.557300 | 0.531563 | 281 |
| a40b1df87e3f1c87 | 2017-05-11 | 0.281986 | 0.412683 | 4 |
| a5bf5d65261d859a | 2017-05-10 | 0.337059 | 0.147186 | 3 |
| affb01ca2b4f0b45 | 2017-05-23 | 0.581083 | 0.629746 | 35 |
| c58bfcbacb2822d1 | 2017-07-17 | 0.003472 | 0.099142 | 7 |
| cff6d3c01e6a6bfa | 2017-05-23 | 0.533180 | 0.602862 | 51 |
| da403e4e3f87c9e0 | 2017-07-08 | 0.469223 | 0.388587 | 12 |
| e0770391decc44ce | 2017-04-05 | 0.165445 | 0.239751 | 62 |

