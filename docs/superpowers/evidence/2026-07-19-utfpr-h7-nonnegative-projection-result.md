# UTFPR H7 非负投影 OOF 结果

> **协议勘误（2026-07-19）**：本文保留 H7 原始机器输出及其机械判定记录，
> 但其科研处置已由
> `2026-07-19-utfpr-h7-nonnegative-projection-erratum.md` 取代。正式运行前的
> repository-wide pytest 曾对真实 Set03 geometry 路径发起受禁的 `open` 操作；即使
> 该操作以 `ENOENT` 结束且未读取内容，也已触发预注册停止条件。因此 H7 阶段现为
> `invalidated`、`not_admitted`，不得作为 retained winner 或 Set03 授权依据。

## 已作废的原机械判定

- 阶段：`utfpr_h7_nonnegative_projection_oof_v1`。
- 唯一候选：`h7_nonnegative_projection_oof_v1`。
- 运行提交：`4d3bc58f786e484ad5f4d3e3321874013cdc27f3`，manifest 记录
  `git_dirty=false`。
- 固定队列：`eligible=101 -> associated=78 -> common=72`；measurement IDs hash 为
  `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214`。
- observation cache hash：
  `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a`。
- 预注册机械门禁通过：`promotion_status=admitted`，ledger 将 retained winner 记为
  `h7_nonnegative_projection_oof_v1`。
- `may_trigger_set03=false`；本阶段不运行 Set03，也不访问 Set02/04/05、TUMTraf
  或 INFRA-3DRC。

H7 在全部 72 个事件上执行了一次 `max(0, signed_speed)`，但投影前速度全部为正，
`negative_before_projection_count=0`，且 72 行 projected point 与 signed point 逐行相同。
因此，H7 满足预注册的非劣与完整性门禁，但没有产生可识别的经验点预测变化。论文不得
声称非负投影改善了 MAE/RMSE、修复了真实负预测，或已证明相对 retained OLS 的总体
等效性。

## 研究门禁与冻结输入

研究门禁 receipt：

```text
data/tests/utfpr_h7_research_gate_receipt_v1.json
SHA256 = 9f8cc55262ed63245028965a579dacfdda1b998deb7d007f10292c9713f20760
```

三个预注册产物 SHA256：

- literature review：`153c7a396aa75fe4927000c5d13ed496d7b109a2cb3074cf69101a36400ca1aa`；
- idea-to-code matrix：`182977cedeb0ef374aaf39479cb955c6e9a03c9935dacbf2b463b7c2beeaf0ad`；
- preregistration：`e0a6c4944dfa370e025c3dfabc32245c317ffbf56d0c30fb53305c29c37554b0`。

关键冻结绑定：

| binding | SHA256 / value |
| --- | --- |
| dependency lock | `8aff9917ce544314db7ba2223208968793fd32283b3327546dd79b6c64eb972d` |
| association | `30b86d13f900c8c8c5c40c8a499263d417523877dc6071dc8a3357c3253fc0eb` |
| observation cache | `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a` |
| queue | `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214` |
| truth window | `c451c1afb00d333bfcc8fb856fd70b0e5322608aaa5eb890d7056d126427d2a9` |
| point calibration | `dcdb1f8aa4248c4d8149db8d075c027505d543cfc609a82f6d08f9f6bd749576` |
| H5 raw projection | `5cd613644be1747d8ae89dc864ba43363d5d09eb73820fff666f6b66e9cc9bff` |

## 点结果

所有点指标使用固定 72 事件分母，无 rejection 或 failure。

| candidate | MAE (km/h) | RMSE (km/h) | Median AE (km/h) | bias (km/h) | success |
| --- | ---: | ---: | ---: | ---: | ---: |
| `interval_ols_stage_isolated` | 0.682315 | 0.924291 | 0.507748 | 0.003136 | 72/72 |
| `h7_nonnegative_projection_oof_v1` | 0.682315 | 0.924291 | 0.507748 | 0.003136 | 72/72 |

预注册 scope 的 MAE/RMSE：

| scope | retained OLS | H7 | gate |
| --- | ---: | ---: | --- |
| pooled | 0.682315 / 0.924291 | 0.682315 / 0.924291 | pass, equal |
| D0 (`n=13`) | 0.706043 / 0.882489 | 0.706043 / 0.882489 | pass, equal |
| D1 (`n=27`) | 0.751865 / 1.054446 | 0.751865 / 1.054446 | pass, equal |
| D2 (`n=22`) | 0.534227 / 0.764429 | 0.534227 / 0.764429 | pass, equal |
| D3 (`n=10`) | 0.789478 / 0.922521 | 0.789478 / 0.922521 | pass, equal |
| lane 1 (`n=18`) | 0.766679 / 1.105469 | 0.766679 / 1.105469 | pass, equal |
| mature (`n=21`) | 0.791564 / 1.192147 | 0.791564 / 1.192147 | pass, equal |

投影审计：

```text
projection_count = 72
negative_before_projection_count = 0
zero_after_projection_count = 0
signed_vs_projected_changed_count = 0
minimum_signed_speed_kmh = 19.676679
```

`projection_count=72` 表示运算按合同逐事件执行，并不表示 72 个点发生变化。H7 的
经验处理激活数为 0，故当前 Set01 不能估计该投影对负预测的经验收益或风险。

## 区间诊断

区间使用固定 72 分母；uncertainty、calibration、point 和 nonfinite interval failure
均为 0。

| interval | coverage | fixed-denominator coverage | mean width (km/h) |
| --- | ---: | ---: | ---: |
| P50 | 44/72 | 0.611111 | 1.524302 |
| P90 | 68/72 | 0.944444 | 12.807841 |

按 D0-D3 四个完整时间块执行 10,000 次、seed 0 cluster bootstrap：

| statistic | 95% CI |
| --- | ---: |
| MAE (km/h) | [0.567813, 0.764254] |
| RMSE (km/h) | [0.787047, 1.032373] |
| P50 coverage | [0.486486, 0.742857] |
| P90 coverage | [0.872340, 1.000000] |
| P50 mean width (km/h) | [1.359610, 1.757220] |
| P90 mean width (km/h) | [5.218946, 25.459265] |

这些区间只能称为 `block-purged empirical calibration`。P90 width CI 很宽，且
retained OLS 没有完整、同合同的 interval comparator；不得宣称相对 OLS 的区间改进。

## 确定性与输出

正式输出目录：

```text
data/outputs/evidence/utfpr/set01_h7_nonnegative_projection_oof_v1/
```

运行器在同一进程、同一冻结输入上计算两次，9 个 manifest 前科研文件逐字节一致：

```text
computation_count = 2
byte_identical = true
all_scientific_files_byte_identical = true
```

确定性 receipt：

```text
data/tests/utfpr_h7_deterministic_rerun_receipt_v1.json
SHA256 = 28df9a9bb2f448f85e8ace6b91096445030b17e29d0c245d03dab31c4544540f
```

关键输出 SHA256：

- manifest：`a2b1d3221d3ab10b89c9fe61910d32cd9b577bdd2842329e94ac9ad9e5857778`；
- ledger：`c07b165d44fb753c3282356d2dad6e807107d1e23d4d06134278228b294a3c67`；
- predictions：`24f4d690a2dc4214109d342893dfd2c6c3c0c37040bcc202e5f9a8cec77bc294`。

manifest 的数据访问记录为 Set01 `true`，Set03、Set02/04/05、TUMTraf 和
INFRA-3DRC `false`。该字段只描述 H7 runner 自身路径，不是进程级文件系统 trace。
repository-wide pytest 在正式运行前对刻意未同步的 Set03 geometry fixture 发起
`open` 并以 `ENOENT` 失败。虽然没有读取 Set03 内容，该受禁操作仍触发了预注册停止
条件并使整个 H7 阶段作废；详见边界事件摘录和勘误 receipt。

## 验证状态

- H5/H6/H7 与不可覆盖发布器相关回归：全部通过。
- Ruff、改动文件 format、H7 runner scoped Mypy、`uv lock --check`：通过。
- repository-wide pytest：未通过；失败均来自隔离 worktree 未同步的既有忽略资产，
  包括演示视频、旧 Set01 输出和缺失的 Set03 geometry fixture。未为测试恢复 Set03。

## 已作废的原机械处置与当前停止规则

冻结机器结果：

```text
mechanical_gate_status = passed
promotion_status = admitted
retained_winner_candidate_id = h7_nonnegative_projection_oof_v1
may_trigger_set03 = false
projection_activation_count = 0
empirical_point_identity_to_signed_ols = true
```

上述数值只能作为协议作废诊断，说明原机器计算曾在 Set01 固定队列上产生 72/72 点与
区间结果；它不构成论文科研结论、晋级证据或 retained-winner 依据。即使单独观察数值，
本队列也没有激活投影，因而没有提供非负投影改善点误差或修正负预测的经验依据。

生效处置为 `invalidated/not_admitted`，retained winner 延续
`interval_ols_stage_isolated`。不得在看到结果后增加最小激活数、扩展参数网格、切换
HAC/Huber/Kalman/CA/IMM、改变分母或重跑 H7。H7 不触发 Set03；任何下一阶段必须先
完成新的只读文献与工程实践审查、三项版本化科研产物和独立预注册。
