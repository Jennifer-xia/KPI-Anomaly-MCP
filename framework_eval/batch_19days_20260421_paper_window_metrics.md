# Paper-Style Failure-Window Evaluation

- Log dir: `D:\AIOps\mcp\logs\batch_19days_20260421`
- Evaluated runs: `19`
- Evaluation logic: `raw minute-level failure-window classification on observed points only`
- No point adjustment, no observed-run filtering, no tolerance window
- Prediction source: `pred_label_1d_final`; skipped windows contribute all-zero predictions

## Overall

- Precision / Recall / F1 / Accuracy: `0.268585` / `0.12844` / `0.173778` / `0.921674`

## Per-KPI

| KPI | Date | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 02e99bd4f6cfb33f | 2017-05-12 | 0.812500 | 0.209677 | 0.333333 |
| 09513ae3e75778a3 | 2017-07-06 | 0.750000 | 0.750000 | 0.750000 |
| 18fbb1d5a5dc099d | 2017-05-09 | 0.689655 | 0.165289 | 0.266667 |
| 1c35dbf57f55f5e4 | 2017-06-28 | 0.760000 | 0.067616 | 0.124183 |
| 40e25005ff8992bd | 2017-07-26 | 0.222222 | 0.052632 | 0.085106 |
| 71595dd7171f4540 | 2017-05-23 | 0.500000 | 0.122449 | 0.196721 |
| 7c189dd36f048a6c | 2017-04-14 | 0.500000 | 0.063158 | 0.112150 |
| 88cf3a776ba00e7c | 2017-04-26 | 0.365854 | 0.223881 | 0.277778 |
| 8bef9af9a922e0b3 | 2017-05-23 | 0.357143 | 0.073529 | 0.121951 |
| 8c892e5525f3e491 | 2017-04-05 | 0.024590 | 0.046875 | 0.032258 |
| 9bd90500bfd11edb | 2017-05-04 | 0.239130 | 0.079137 | 0.118919 |
| 9ee5879409dccef9 | 2017-05-19 | 0.560000 | 0.049822 | 0.091503 |
| a40b1df87e3f1c87 | 2017-05-11 | 0.250000 | 0.444444 | 0.320000 |
| a5bf5d65261d859a | 2017-05-10 | 0.038462 | 0.666667 | 0.072727 |
| affb01ca2b4f0b45 | 2017-05-23 | 1.000000 | 0.142857 | 0.250000 |
| c58bfcbacb2822d1 | 2017-07-17 | 0.000000 | 0.000000 | 0.000000 |
| cff6d3c01e6a6bfa | 2017-05-23 | 0.600000 | 0.145631 | 0.234375 |
| da403e4e3f87c9e0 | 2017-07-08 | 0.278912 | 0.854167 | 0.420513 |
| e0770391decc44ce | 2017-04-05 | 0.020979 | 0.048387 | 0.029268 |

