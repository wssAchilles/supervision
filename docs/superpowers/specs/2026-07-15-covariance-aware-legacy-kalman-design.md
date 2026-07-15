# UTFPR 协方差感知 Legacy Kalman 设计

## 背景与目标

Set01 geometry-tail v1 的 `world_covariance_m2` 缩放进入了独立 NIS 诊断，却没有进入
`kalman` profile 的点速度估计。原因是 `SpeedEstimator.update()` 对非 adaptive profile 直接进入
`_legacy_update()`，而该路径调用 `KalmanFilter2D.update()` 时没有传递测量协方差。

本设计只修复 treatment delivery：让 UTFPR V2 离线 replay 可以显式把已经位于世界坐标系的
`world_covariance_m2` 作为 legacy Kalman 的测量噪声矩阵 `R`。默认行为、生产视频路径、四个
profile 定义、V2 cache、关联、逐车道 affine 和现有归档 run 均保持不变。

## 决策

采用共享实现的逐调用 opt-in，不复制离线 Kalman：

- `SpeedEstimator.update()` 追加 keyword 参数
  `legacy_kalman_measurement_covariance_m2: list[list[float]] | None = None`。
- `_legacy_update()` 接收同一参数；只有存在 Kalman `process_noise` 且协方差非空时，才把该矩阵
  直接传给已有 `KalmanFilter2D.update(measurement_noise=...)`。
- `replay_metric_observations_v2()` 追加
  `covariance_aware_legacy_kalman: bool = False`。仅当该值为 `True` 且 profile 与
  `SpeedExperimentProfile.named("kalman")` 全字段相等时，将每行 `world_covariance_m2` 传入
  estimator。同名但 flags 不同的自造 profile 也必须拒绝。
- 显式为其他 profile 开启该开关，或把 covariance 传入没有 `process_noise` 的 legacy 分支，均属于
  调用错误并抛出 `ValueError`，避免再次产生 scientific no-op。

不采用 replay 私有 adapter。它需要复制 `_legacy_update()` 的 warm-up、最小位移、限速、速度历史、
五帧 median、方向和加速度语义，会使同名 profile 不再共享同一算法实现。不采用 adaptive 分支模拟
basic Kalman，因为该分支还包含回归、门控和自适应噪声，会破坏消融独立性。

## 数据流与单位

```text
MetricObservationV2.world_point_m
  + MetricObservationV2.world_covariance_m2
  -> identity ViewTransformer
  -> SpeedEstimator legacy Kalman opt-in
  -> KalmanFilter2D.update(position_m, measurement_noise=R_m2)
  -> 现有限速与五帧 median
  -> 现有 reconstruction/profile stage
  -> 冻结逐车道 affine
  -> 官方 evaluation interval 聚合
```

`world_covariance_m2` 已是米制 2x2 协方差，因此不得再次经过 homography Jacobian，也不得通过
`SpeedEstimator._measurement_covariance()` 叠加 adaptive 路径的 `0.01 m^2` floor。矩阵仍由现有
`KalmanFilter2D` 做对称化、`1e-6` 对角下限和 PSD jitter。初始化帧只接收参数但不执行
measurement update；从第二次状态校正开始消费 `R`，本任务不修改滤波器初始化。

## 兼容性与边界

- 新参数均有默认关闭值；未显式启用时，调用路径和序列化输出必须与改动前一致。
- FastAPI、WebSocket、视频处理器、普通 observation replay 和 synthetic benchmark 不传新参数。
- `baseline_regression`、`adaptive_fusion` 和 `full` 不使用该 opt-in。
- `MetricReplayTuning` 不增加 covariance scale；现有冻结搜索空间保持不变。
- 不修改 `KalmanFilter2D`、`SpeedExperimentProfile`、`MetricObservationV2` 或 cache schema。
- 不读取或运行 Set03、Set02、Set04、Set05；本阶段也不运行真实 Set01。

## Manipulation Gate

实现必须先通过纯合成测试：

1. 默认关闭：相同轨迹只改变 V2 covariance，legacy Kalman 的速度序列保持相同；同一输入下显式
   `False` 与省略参数的 canonical reports 字节相同。跨 covariance 的报告仍会因 source lineage
   字段而不同，不能要求整份报告相同。
2. treatment engagement：相同轨迹使用 `C` 与 `100C`，显式开启后至少一个 Kalman state velocity
   和未校准 frame speed 不同。
3. 完整矩阵：交换运动轴上的低/高方差后，响应随对应轴变化，不能只使用 trace 或标量。
4. 精确传递：非对角矩阵直接进入 `KalmanFilter2D.update()`，不得经过 Jacobian 或额外 floor。
5. 分支隔离：三个非目标 profile 的默认 replay 输出不变；为它们显式开启开关会被拒绝。

测试至少使用三个非匀整且逐步位移超过 `min_displacement_m` 的点，避免把初始化帧忽略 `R` 或
位移门限跳过 Kalman update 误判为 treatment no-op。只检查报告中保存的 source covariance 不足以
证明 treatment engagement，必须同时检查滤波产生的速度和状态差异。

## 后续 Corrective Set01 边界

本设计通过并提交后，另立 corrective v2 runner。它必须同时重算 covariance-aware nominal control
(`scale=1`) 和 scaled treatment，不能拿忽略 covariance 的历史 lane-tail 点预测作为唯一 control，
否则“启用协方差”与“缩放协方差”会混杂。

control 与 treatment 必须在同一 fold 内共享 72 队列、canonical `kalman` profile、`q=0.20`、
zero initialization、gap=0、世界点、lane affine、聚合与门槛；scale 只能由对应 training IDs 的
GT-speed-blind NIS 拟合。历史 lane-tail/geometry v1 只能作历史 comparator。

v1 工件保持不可变；v2 继续使用冻结的 101/78/72 队列、fold、bands、P97.5、`[0.5, 2.0]`
scale bounds、affine 和统计门槛，只允许一次 Set01 development run。corrective manifest/config hash
必须绑定 opt-in bool、control/treatment covariance input hash、fold scales/hash、`scaled_R_count` 和
`state/raw_prediction_changed_count`；任一 engagement count 为 0 时只能标为
`treatment_not_engaged/invalid`。无论结果如何均保持 `selection_eligible=false`、
`may_trigger_set03=false`。
