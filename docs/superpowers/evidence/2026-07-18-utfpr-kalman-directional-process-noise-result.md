# UTFPR Kalman 纵向过程噪声 H3 结果冻结

## 冻结结论

- 数据边界：仅 UTFPR Set01；Set03 与 Set02/04/05 保持关闭。
- 结果提交：`ca3c9b772b1a09595affc48e6ef27999d8b3bb8c`，`git_dirty=false`。
- 固定主候选：`kalman_filtered_velocity_q0.20_zero`。
- 固定队列：`101 -> 78 -> 72`，72/72 预测成功，覆盖率为 1.0。
- 开发结论：主候选不晋级，继续保留 `baseline_regression`。
- Set03 门禁：`may_trigger_set03=false`。

## 主结果

| 指标 | baseline | H3 主候选 | 相对变化 |
|---|---:|---:|---:|
| MAE (km/h) | 1.055941 | 0.791868 | -25.01% |
| RMSE (km/h) | 1.326043 | 1.030872 | -22.26% |
| 覆盖率 | 1.000000 | 1.000000 | 0 |

四个 60 秒 block 的 MAE 与 RMSE 均优于 baseline，lane 1 也未退化。
主候选仍未通过两个预注册门槛：

1. pre-gate NIS 为 42/2161 (`1.943545%`) 大于 9.21，超过 `<=1%` 门槛；
2. mature track-age 的 MAE 从 `0.842386` 升至 `0.903533`，RMSE 从
   `1.249802` 升至 `1.280773`。

NIS mean 为 `1.004041`，P95 为 `5.275136`，均通过各自门槛；失败不能通过
改变倍率、分母、阈值或候选网格来修复。

## 可复算证据

- v2 manifest SHA256：
  `637281f29c653147fc11587491d9ae209b0784f51decf85566c132a5ab1c45a6`
- v2 ledger SHA256：
  `b27b8845905c2197f2256762bdaf0fa61a1ee7d78f50a4165bdb5ac722d20831`
- predictions SHA256：
  `0a4b0b262c9504dc861841ff38883ff61cab2c9322eb4be89bb052a188a3947e`
- candidate metrics SHA256：
  `f2486e926d0554497337618def72b82710a37679be70836b69030fc877c7db9b`
- pre-gate NIS SHA256：
  `21eebefaab2e11867170e1c064ab5f4f852ffcf0258fa0f18fb8e91edc1e3e92`
- observation cache hash：
  `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a`
- 72-event measurement IDs hash：
  `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214`

`set01_kalman_directional_process_noise_v1` 的点预测有效，但其 Set03 门禁
provenance 已由 v2 取代。v1 与 v2 的 predictions、candidate metrics、block
metrics、stratified metrics、pre/post NIS、uncertainty calibration、lineage
audit 和 structure queue 均逐字节相同；只有 manifest/ledger 的决策来源不同。

## 下一假设边界

H3 只改变过程协方差，未改变恒速状态的均值预测，且高 NIS 尾部数量仍为 42。
下一实验只能预注册一个均值动态模型 treatment；不得继续扫描过程噪声倍率。
