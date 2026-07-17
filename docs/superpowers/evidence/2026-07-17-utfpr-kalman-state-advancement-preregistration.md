# UTFPR Kalman 状态推进修复预注册

## 1. 研究问题

在 Set01 固定 72 事件队列上，`kalman_filtered_velocity_q0.10_zero` 仅成功
65 个事件。逐轨谱系审计显示，7 个失败事件各自仍有 25 至 40 个合法
filtered-velocity 帧，但少量小位移帧没有产生当前时刻的 Kalman state，最终被
聚合器判为 `invalid_metric_speed_lineage`。

本次实验只回答：

> legacy Kalman 是否应在相邻 source observation 位移低于
> `min_displacement_m` 时仍吸收当前观测并推进状态时间戳？

## 2. 冻结输入

- 代码基线：`39a477a`
- 数据集：UTFPR Set01
- observation cache hash：
  `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a`
- 固定 72 事件 measurement IDs hash：
  `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214`
- point calibration hash：
  `dcdb1f8aa4248c4d8149db8d075c027505d543cfc609a82f6d08f9f6bd749576`
- 处理候选：`kalman_filtered_velocity_q0.10_zero`
- 对照：`baseline_regression`
- q、初始化、检测器、跟踪器、FPS、几何、关联、lane affine 和固定队列均不变。

Set03 在本实验中关闭。不得读取或运行 Set03。Set02/04/05 实体资产继续禁止访问。

## 3. 唯一处理变量

旧行为：

```text
filtered_displacement == 0
    -> 输出零速记录
    -> 不调用 Kalman update
    -> Kalman timestamp 停留在上一帧
```

预注册新行为：

```text
legacy Kalman enabled
    -> 每个有效、时间递增的 source observation 都调用 Kalman update
    -> min-displacement 零速分支只保留给非 Kalman baseline
```

不修改 measurement aggregation 的 fail-closed 规则，不跳过 lineage 无效帧，也不新增
超参数。这样能够区分状态推进正确性问题与聚合宽松化。

## 4. RED/GREEN 合同

RED 必须证明旧代码在第二个小位移观测后：

- 当前 timestamp 的 `get_filtered_kalman_state()` 返回 `None`；
- metric replay 的该帧缺失 `filtered_velocity_speed_kmh`；
- 非 Kalman baseline 的小位移零速语义保持可单独断言。

GREEN 必须证明：

- legacy Kalman 小位移帧推进 `_last_timestamp`；
- 当前 timestamp 可获得只读 filtered state、速度和协方差；
- baseline 非 Kalman 小位移仍输出 0 km/h；
- replay 不再因该小位移帧产生 `missing_source_speed`；
- 相同输入重复 replay 的谱系输出确定。

## 5. Set01 判定规则

修复后只重跑冻结的 Set01 72 事件对照，不扩展 q/init/gap 网格。

必须报告：

- 72 固定分母上的成功、拒绝和失败数；
- MAE、RMSE、Median AE、P95 AE 和 bias；
- 60 秒 block-macro 及逐 block 指标；
- lane、distance、track-age 分层；
- scale=1 的 pre-gate NIS mean、P95 和 `NIS > 9.21` 比例；
- 点预测、source count 和 lineage 哈希。

覆盖率修复成功条件为 72/72，且不得通过删除或忽略无效帧实现。候选只有同时满足
原预注册的误差、覆盖率、逐 block 和 NIS 门槛才可晋级。若覆盖恢复但 NIS 仍失败，
本次修复只能记为覆盖率正确性修复，不能使 Kalman 成为论文主方法。

## 6. 明确延期的第二假设

`world_covariance_m2` 的低方差帧可能缺少现有 `position_rmse_m ** 2` 对角下限。
该假设会改变 measurement covariance 与 NIS，必须在状态推进修复完成并发布独立
Set01 结果后另行预注册、单独实现和单独对照。禁止在本次修复中同时加入 covariance
floor，也禁止按 MAE 或事后选择 covariance scale。
