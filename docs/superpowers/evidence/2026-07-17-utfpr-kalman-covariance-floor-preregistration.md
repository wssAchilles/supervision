# UTFPR Kalman 测量协方差下限实验预注册

## 1. 研究问题

H1 已修复 legacy Kalman 小位移帧不推进状态的问题。在 Set01 固定 72 事件
共同队列上，`kalman_filtered_velocity_q0.20_zero` 的点预测优于 baseline，且覆盖率
恢复到 72/72，但 scale=1 的 pre-gate NIS 尾部仍不合格：P95 为 `8.23639`，
`NIS > 9.21` 比例为 `3.93336%`。

本次 H2 只回答：

> `world_covariance_m2` 的逐坐标边际方差低于现有
> `SpeedEstimator.position_rmse_m=0.1 m` 所表达的测量精度下限时，给 legacy
> Kalman 和对应 pre-gate NIS 使用同一个固定 `0.01 m²` 对角下限，能否在不降低
> 覆盖率和不损害点误差的条件下改善 NIS 一致性？

## 2. 冻结输入与主候选

- 代码基线：`119bc23`
- 数据集：UTFPR Set01
- observation cache hash：
  `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a`
- 固定 72 事件 measurement IDs hash：
  `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214`
- point calibration hash：
  `dcdb1f8aa4248c4d8149db8d075c027505d543cfc609a82f6d08f9f6bd749576`
- 主处理候选：`kalman_filtered_velocity_q0.20_zero`
- 对照：`baseline_regression`
- 固定 variance floor：`0.1² = 0.01 m²`
- q、初始化、检测器、跟踪器、FPS、几何、关联、lane affine、固定队列和
  19 候选网格均不变。

Set03 在本实验中关闭。不得读取或运行 Set03。Set02/04/05 的视频、XML、真值、
缓存和实验结果继续禁止访问。

## 3. 唯一处理变量

本实验把 `position_rmse_m=0.1 m` 按现有 estimator full 路径的语义解释为每个
世界坐标轴的各向同性 1-sigma 下限。对原始 2x2 covariance：

```text
R_sym = (R_raw + R_raw.T) / 2
R_floor[0, 0] = max(R_sym[0, 0], 0.01)
R_floor[1, 1] = max(R_sym[1, 1], 0.01)
R_floor[0, 1] = R_sym[0, 1]
R_floor[1, 0] = R_sym[1, 0]
```

保留非对角项和值未触 floor 的轴。若数值误差使最小特征值小于 `1e-9`，沿用现有
Kalman measurement covariance 规则，加 `(1e-9 - lambda_min) I`；不把全部特征值
截断到 `0.01`，也不把 `0.01 I` 作为额外独立噪声相加。

runtime replay 固定使用：

```text
R_runtime = diag_floor(R_raw, 0.01)
```

pre-gate NIS 的 covariance scale 是对 runtime covariance 的事后诊断，不是新的
运行时 treatment：

```text
R_diagnostic = covariance_scale * R_runtime
```

因此顺序固定为先 floor、后 diagnostic scale。只有 `covariance_scale=1` 参与
admission；scale 2 和 4 只报告敏感性，不按 MAE、RMSE 或 NIS 选择。floor 数值不做
搜索。

该变换只在显式 covariance-aware legacy Kalman 路径和与其配对的 pre-gate NIS
中启用。不得全局修改 `_measurement_noise_matrix()` 的默认 floor，不得改变 scalar
measurement noise、adaptive/full profile、生产 profile 或 baseline。

## 4. RED/GREEN 合同

RED 必须证明旧实现：

- replay 将小于 `0.01 m²` 的原始 covariance 对角项原样交给 legacy Kalman；
- pre-gate NIS 直接缩放原始 covariance，没有应用相同的 runtime floor。

GREEN 必须证明：

- 共享纯函数执行对称化、逐坐标对角 floor、非对角保留和既有 PSD 修正；
- replay 的 covariance-aware legacy Kalman 在首帧和后续帧均使用 `R_runtime`；
- pre-gate NIS 使用 `covariance_scale * R_runtime`，锁定 floor-before-scale；
- covariance 缺失路径和非 covariance-aware 路径字节级行为不变；
- adaptive/full、scalar noise 和普通 Kalman 默认路径不受影响；
- 非有限、形状错误或非法 floor fail closed；
- 相同输入重复运行产生相同结果。

最小实现范围：

```text
backend/domain/speed/kalman.py
backend/domain/speed/estimator.py
backend/ops/evidence/utfpr/metric_nis.py
```

以及对应的 Kalman、metric replay 和 metric NIS 单元测试。`metric_replay.py` 已把
原始 V2 covariance 传给 estimator，本次无需修改其接口。

## 5. Set01 执行与判定

实现和双审查完成后，在新的独立配置和输出目录重跑原冻结 19 候选。所有候选继续
共享同一 observation hash、association、truth window、structure queue 和固定 72
事件分母。缺预测必须计为 rejection 或 failure。

主候选必须同时满足：

- MAE 和 RMSE 均优于 baseline；
- 72/72 覆盖率，无新增 rejection 或 failure；
- 每个 60 秒 block 的 MAE 和 RMSE 均不明显退化；
- scale=1 的 pre-gate NIS mean 在 1 到 3；
- scale=1 的 NIS P95 不高于 5.99；
- scale=1 的 `NIS > 9.21` 比例不高于 1%；
- NIS 无缺失或非有限样本。

必须报告 pooled、block-macro、逐 block、lane、distance、track-age、pre/post NIS、
coverage、rejection、failure、speed source counts 和全部 provenance hashes。baseline
预测必须与 H1 字节级一致。

H2 即使通过 Set01 admission，也不得自动运行 Set03。必须先冻结新的实现、配置、
stage boundary、source policy、uncertainty、association、queue、calibration、cache、
model 和输出哈希，再按 controlled-revalidation 协议单独决定 Set03 行为。

## 6. 失败解释边界

- 若 NIS 通过但点误差或覆盖率退化，H2 不晋级。
- 若点误差保持改善但 NIS 仍失败，保留 baseline 为正式选择。
- 若只有 diagnostic scale 2 或 4 通过，不得据此修改 runtime covariance 或晋级。
- 若结果显示应扫描其他 floor、增加额外噪声或更改协方差定义，必须作为新的研究
  假设重新预注册，不能在看到本次结果后扩展 H2。
