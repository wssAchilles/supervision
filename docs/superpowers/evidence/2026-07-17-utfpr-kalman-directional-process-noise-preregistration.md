# UTFPR Kalman 纵向过程噪声 H3 预注册

## 状态与边界

- 预注册时间：2026-07-17。
- 数据边界：只使用 UTFPR Set01 开发集。
- Set03 保持关闭；不得读取 Set02/04/05 的任何实体资产。
- 固定 observation cache：`052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a`。
- 固定共同队列：`101 -> 78 -> 72`，measurement IDs hash 为
  `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214`。
- H2 control 为 `set01_kalman_covariance_floor_v1`，不得修改或覆盖。

## GT-blind 根因证据

H2 的 `kalman_filtered_velocity_q0.20_zero` 在 2161 个固定物理窗口观测中有
42 个 `NIS > 9.21`。只读审计未读取速度真值或 truth lane，审计产物 SHA256 为
`c405c89515c5585b661707fd91f1687922debcc18c07062cc53a78755dbfeae0`。

- 42/42 个尾部观测由车辆运动纵向创新主导；全部观测中的对应比例为
  1686/2161（78.02%）。
- 纵向 Shapley NIS 占比均值为 98.40%。
- 41/42 个尾部观测的 world-y innovation 同号，22/42 连续成簇。
- 40/42 的 source-frame gap 为 1，只有 2 个紧随缺帧。
- 尾部纵向 `R/S` 均值为 0.618，低于全部观测的 0.743；尾部并不表现为
  measurement `R` 独占不足。
- 对每个尾部点执行单步反事实后，跳过当前 update 在 42/42 情况下都使下一
  source observation 的 NIS 更差；均值从 nominal update 的 9.254 上升到 18.841。

因此 H3 不使用 hard gate，也不放大 measurement covariance。可证伪假设为：
H2 剩余尾部主要来自恒速模型沿道路运动方向的预测滞后，给该方向更多过程协方差
可在不牺牲固定分母覆盖率的情况下改善 NIS 与点速度。

## 唯一处理变量

只增加一个默认关闭的离线 treatment：

```text
parallel_process_noise_multiplier = 4.0
```

保持原候选的 `q_low`、初始化、measurement covariance 和全部其他设置不变。
对预测前的 Kalman 速度方向 `u`，加速度过程协方差固定为：

```text
A = q * (I + 3 * u * u^T)
```

然后按现有恒速模型离散化：

```text
Q = [[dt^4/4 * A, dt^3/2 * A],
     [dt^3/2 * A, dt^2     * A]]
```

固定规则：

- `q_low` 仍只取既有 `{0.05, 0.10, 0.20}`，不得新增 q 值。
- multiplier 只运行 `4.0`，不得扫描其他倍率。
- `u` 只能来自 update 前的预测状态速度，不得来自当前 innovation、真值或 lane。
- 速度范数不大于 `1e-9 m/s` 时回退 H2 各向同性 Q。
- H2 的 `0.01 m^2` measurement covariance floor 保持不变。
- baseline 与 full 候选必须逐字节复现 H2；treatment 只作用于 covariance-aware
  legacy Kalman 候选。
- 生产和历史配置默认 multiplier 为 `1.0`，外部 API 行为不变。

## TDD 与实现范围

先建立 RED 测试，再写生产代码：

1. multiplier 为 1 时 Q 与 H2 完全相等。
2. 非零预测速度时，纵向过程协方差恰为横向的 4 倍，Q 对称且 PSD。
3. 零速度时确定性回退各向同性 Q。
4. 非有限或小于 1 的 multiplier fail closed。
5. replay treatment 默认关闭，且仅 canonical Kalman profile 可启用。
6. point replay 与 pre-gate NIS replay 使用同一处理语义。
7. 相同输入重复运行产生相同 prediction/NIS/provenance hash。

允许的生产修改保持在 `kalman.py`、`estimator.py`、`metric_replay.py`、
`metric_nis.py` 和 Set01 runner 及其直接测试内。不引入新生产 profile、通用噪声框架、
runtime gate 或 Set03 runner 修改。

## 冻结实验与判定

版本化配置与新输出目录固定为：

```text
data/tests/utfpr_set01_kalman_directional_process_noise_v1.yaml
data/outputs/evidence/utfpr/set01_kalman_directional_process_noise_v1/
```

仍运行既有 19 候选；baseline 与 full 是 H2 control，六个 Kalman 候选是 treatment。
主候选仍预先固定为 `kalman_filtered_velocity_q0.20_zero`，不得事后改选。

晋级必须同时满足：

- 固定分母成功 `72/72`，覆盖率不低于 baseline。
- 配对 MAE、RMSE 同时优于 baseline。
- 四个 60 秒 block 均有预测，且 MAE/RMSE 均不退化。
- pre-gate NIS sample count `2161`、invalid count `0`。
- scale=1 的 NIS mean 在 `[1, 3]`、P95 `<= 5.99`、`NIS > 9.21` 比例
  `<= 1%`。
- lane、distance、track-age 分层中不得出现 H2 已见的系统性退化；尤其单独报告
  mature track-age 与 lane 1。

如果任一条件失败，H3 不晋级，保留 `baseline_regression` 为开发结论；不得改变
分母、门槛、倍率或参数网格，也不得因此打开 Set03。
