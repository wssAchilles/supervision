# UTFPR Kalman 测量协方差下限实验结果

## 1. 结论

预注册的 `0.01 m²` 逐坐标 measurement covariance floor 明显改善了
`kalman_filtered_velocity_q0.20_zero` 的点误差和 NIS 一致性，但没有通过全部
admission gate。

主候选在固定 72 事件共同队列上达到 `72/72` 覆盖率，MAE/RMSE 为
`0.79532/1.04122 km/h`，相对 baseline 改善 `24.68%/21.48%`。其 scale=1
pre-gate NIS mean 和 P95 已进入门槛，但 `NIS > 9.21` 比例仍为 `1.9435%`，高于
预注册的 `1%`。因此没有非 baseline 候选晋级，正式建议仍为
`baseline_regression`，Set03 继续关闭。

## 2. 代码、审查与运行

- H2 预注册提交：`07bdc1b`
- covariance floor 实现提交：`bb3bdad`
- 共享默认 RMSE 修复提交：`22190d8`
- 独立运行配置提交：`e9a9bd7`
- 运行 Git commit：`e9a9bd7add0617dd5275018b4d978e1437bf903d`
- `git_dirty=false`
- 配置：`data/tests/utfpr_set01_kalman_covariance_floor_v1.yaml`
- 输出：`data/outputs/evidence/utfpr/set01_kalman_covariance_floor_v1/`
- manifest SHA256：
  `ed97aaaad651bde83fbb62f64f7e284751e0962659bce14c4ed5c1d4d0dd58a4`
- config SHA256：
  `6a44a1418c45dc6a4bf53670f6eb67e5ad2eaa1af6b6122e028125968cba5e05`
- configuration hash：
  `1c5b0553e879fbfbb1dcc4f582bee161eab38f15d23e028b9d45cc3cd7808c39`
- dependency lock hash：
  `8aff9917ce544314db7ba2223208968793fd32283b3327546dd79b6c64eb972d`
- model weights hash：
  `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`
- local asset receipt SHA256：
  `02e60109e8407bc7f845b589e545376c1be90db9bd1936c24d4339909d762826`

规格审查和独立代码质量审查均为 `APPROVED`。质量审查记录一个延期 Minor：极端
约 `1e308` 的有限 covariance 在对称化时可能溢出。该输入不属于当前 V2 观测范围，
且默认生产路径未启用 H2，因此不阻塞本次实验。

## 3. 冻结输入核验

| 合同 | 结果 |
|---|---:|
| eligible truth | 101 |
| frozen associated | 78 |
| structure/common cohort | 72 |
| candidates | 19 |
| output hashes | 10/10 匹配 |

固定 measurement IDs hash：

```text
fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214
```

observation cache hash：

```text
052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a
```

candidate grid hash：

```text
72117ad8689d9ba57de24676071eaa90fab4c78bf319f4afcd4727f4dadc2dfd
```

baseline 的 72 条 prediction 和完整 candidate metrics 与 H1 字段级完全相等，证明
H2 没有改变对照路径。`structure_queue.json` 和 `nis_post_gate.json` 也保持原哈希。

## 4. 点误差与覆盖率

| 候选 | 成功 | MAE | RMSE | Median AE | P95 AE | bias |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 72/72 | 1.05594 | 1.32604 | 0.87397 | 2.45808 | 0.35117 |
| H1 q0.20 zero | 72/72 | 0.82253 | 1.07285 | - | 1.80404 | -0.11382 |
| H2 q0.20 zero | 72/72 | 0.79532 | 1.04122 | 0.65382 | 1.73995 | -0.09063 |

H2 相对 H1 同一候选进一步改善 MAE `3.31%`、RMSE `2.95%`。H2 的 block-macro
MAE/RMSE 为 `0.83518/1.03370 km/h`，baseline 为
`1.06753/1.33492 km/h`。

四个固定 60 秒 block 均同时改善 MAE 和 RMSE：

| block | n | H2 MAE | baseline MAE | H2 RMSE | baseline RMSE |
|---|---:|---:|---:|---:|---:|
| D0 | 13 | 0.89333 | 1.07533 | 1.04889 | 1.40314 |
| D1 | 27 | 0.80285 | 1.12466 | 1.18528 | 1.41077 |
| D2 | 22 | 0.62727 | 0.91511 | 0.76966 | 1.11590 |
| D3 | 10 | 1.01726 | 1.15503 | 1.13097 | 1.40987 |

## 5. NIS 判定

主候选在 admission scale 1 的变化为：

| 指标 | H1 | H2 | 门槛 | H2 判定 |
|---|---:|---:|---:|---|
| sample count | 2161 | 2161 | 必须完整 | 通过 |
| invalid count | 0 | 0 | 0 | 通过 |
| mean | 1.66316 | 1.02455 | 1 到 3 | 通过 |
| P95 | 8.23639 | 5.29650 | <= 5.99 | 通过 |
| NIS > 9.21 | 3.93336% | 1.94354% | <= 1% | 失败 |

H2 将超阈值 tail 比例降低约 `50.59%`，但仍未达到预注册门槛。diagnostic scale 2
和 4 虽继续降低 P95/tail，其 mean 分别降到 `0.62098` 和 `0.40009`，低于允许范围，
因此不得用全局 scale 取代固定 runtime floor，也不得按 NIS 事后选择 scale。

## 6. 不确定性与分层

主候选的 Set01 60 秒 block OOF interval calibration 为：

| 区间 | coverage | mean width |
|---|---:|---:|
| P50 | 48.61% | 1.36716 km/h |
| P90 | 90.28% | 3.48692 km/h |

72 个事件均有 uncertainty，未发生 uncertainty failure。P90 覆盖接近目标，P50
少覆盖 1 个事件。

lane、distance 和 track-age 共 9 个预设分层中，8 个分层的 MAE/RMSE 均优于
baseline。唯一同时退化的是 mature track-age 组：

| 分层 | n | H2 MAE | baseline MAE | H2 RMSE | baseline RMSE |
|---|---:|---:|---:|---:|---:|
| mature track-age | 21 | 0.91276 | 0.84239 | 1.30670 | 1.24980 |

该退化不改变已经由 NIS tail 触发的拒绝结论，但说明总体改善尚未覆盖全部轨迹阶段。

## 7. 科研判定与边界

- H2 证明固定 measurement covariance floor 是有效的物理修正方向，但当前版本仍有
  heavy-tail innovation，不能作为论文主方法晋级。
- 不放宽 `NIS > 9.21 <= 1%` 门槛，不缩小 72 事件分母，不按结果搜索新 floor，
  不使用 covariance scale 2/4 作为修复。
- ledger 中 `may_trigger_set03=true` 仍只是 schema 能力标志。本次
  `development_recommendation=baseline_regression` 且没有非 baseline 候选 admitted，
  因此没有获准运行 Set03。
- 未运行或读取 Set03，也未访问 Set02/04/05 的视频、XML、真值、缓存或实验结果。
