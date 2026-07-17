# UTFPR Kalman 状态推进修复结果

## 1. 结论

预注册的 legacy Kalman 小位移状态推进修复成功消除了固定队列中的 7 个
`invalid_metric_speed_lineage` 失败。原 6 个 Kalman 候选均由 65/72 恢复为
72/72，且每个候选均使用 2161 个 `filtered_velocity` source frames。

该结果只证明覆盖率正确性问题已修复。没有任何 Kalman 候选通过全部晋级门槛，
正式选择仍为 `baseline_regression`，Set03 继续关闭。

## 2. 代码与运行

- 预注册提交：`4a2a61e`
- 实现提交：`1fdddc7`
- 运行配置提交：`a06e815`
- 运行 Git commit：`a06e8157d67d6e584202a39b14c7783551f3f2fa`
- `git_dirty=false`
- 配置：`data/tests/utfpr_set01_kalman_state_advancement_v1.yaml`
- 输出：`data/outputs/evidence/utfpr/set01_kalman_state_advancement_v1/`
- manifest SHA256：
  `e8d45d74098717aebbc595310d0cc2ca5a870aceb9acd761c61ed850d37343c9`
- configuration hash：
  `8a76fa12b00d63d820897c7a43e2f5b6639c171857e771dfd48663f4ff11bc48`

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

baseline candidate payload 与历史 `set01_stage_isolated_v1` 完全相等。
`structure_queue.json`、`nis_pre_gate.json` 和 `nis_post_gate.json` 的 SHA256
也与历史运行相同，证明本处理变量只改变 runtime Kalman 状态推进及其点预测，
没有改变固定队列或 NIS 诊断实现。

## 4. 主要结果

| 候选 | 成功 | MAE | RMSE | P95 AE | bias |
|---|---:|---:|---:|---:|---:|
| baseline | 72/72 | 1.05594 | 1.32604 | 2.45808 | 0.35117 |
| q0.10 zero | 72/72 | 0.88159 | 1.23526 | 1.99014 | -0.27074 |
| q0.20 zero | 72/72 | 0.82253 | 1.07285 | 1.80404 | -0.11382 |

`q0.10 zero` 恢复了覆盖率并改善总体 MAE/RMSE，但 D1 block RMSE 高于
baseline，且 NIS 仍失败。因此它没有满足原预注册的逐 block 与 NIS 门槛。

`q0.20 zero` 是原 6 个冻结 Kalman 候选中唯一同时满足以下点预测条件的候选：

- 72/72 覆盖率，无拒绝或失败；
- 总体 MAE 和 RMSE 同时低于 baseline；
- D0、D1、D2、D3 每个 block 的 MAE 和 RMSE 均低于 baseline。

其 block-macro MAE/RMSE 为 `0.86017/1.06084 km/h`，baseline 为
`1.06753/1.33492 km/h`。

## 5. NIS 判定

`q0.20 zero` 在 admission scale 1 的 pre-gate NIS 为：

| 指标 | 结果 | 门槛 |
|---|---:|---:|
| sample count | 2161 | 必须完整 |
| invalid count | 0 | 0 |
| mean | 1.66316 | 1 到 3 |
| P95 | 8.23639 | <= 5.99 |
| NIS > 9.21 | 3.93336% | <= 1% |

mean 合格，但 P95 和 tail 不合格。因此 ledger 正确保留
`baseline_regression`，拒绝原因仅为：

- `nis_p95_above_5_99`
- `nis_tail_above_1_percent`

诊断 scale 2 虽使 P95 和 tail 合格，但 mean 降至 `0.95286`，低于门槛。
因此不得把全局 covariance scale 当作修复，也不得按 MAE 选择 scale。

## 6. 科研边界

- H1 被接受为 correctness fix，不被接受为论文主方法选择。
- 后续只允许测试一个独立、物理定义固定的 covariance floor 假设。
- 该假设必须在代码修改前预注册，并继续使用同一 72 事件队列和原参数网格。
- 未运行或读取 Set03，也未访问 Set02/04/05 实体资产。

manifest 和 ledger 中的 `may_trigger_set03=true` 仅表示当前 schema 具备在未来
满足全部 admission gate 后触发受控验证的能力，不表示本次运行已经获准访问 Set03。
本次 admission 明确失败，因此 Set03 仍关闭。
