# UTFPR H8 思想到代码与证伪矩阵

## 唯一正式主假设

```text
candidate_namespace = utfpr_h8_newey_west_hac_oof_v1
primary_hypothesis = h8_newey_west_bartlett_lag1_uncorrected_v1
point_estimator = frozen_interval_ols_stage_isolated
uncertainty_change = slope covariance only
sensitivity_control = none
status = feasibility_rejected_before_implementation
```

H8 原本只允许改变 retained OLS 的 sigma；raw/final point prediction、OOF affine、固定 72 分母和所有
点指标必须逐字节不变。GT-blind 时间结构已经在代码修改前证伪标准 HAC 的等间隔前提，因此下面的代码
位置是复用审计，不是实现授权。

| 论文思想 | 数学假设 | 当前代码位置与复用决定 | 可证伪实验 | 主要风险与结论 |
| --- | --- | --- | --- | --- |
| 所选 `statsmodels` 兼容的 source-frame lag-1 Newey-West Bartlett 合同 | `psi_i=x_i e_i` 是有序、等物理时间间隔、弱依赖 score；事件内样本满足渐近近似 | `backend/domain/speed/interval_estimation.py::_linear_fit()` 可保持 OLS slope；若门禁通过，只需新增离线 covariance helper | 在读取 truth 前，固定 72 事件逐一验证相邻 source frame 全为 `1` 且 timestamp step 为 `1/30.15` | 9 个事件含 16 个非单位 gap，所选 observation-lag-1 的物理含义不一致；`feasibility_failed`，不写 helper；该结论不外推到所有 HAC 理论 |
| OLS 点预测与 HAC covariance 分离 | sandwich covariance 不改变 `beta_hat` | `estimate_interval_speed()` 与 H5 raw OLS predictions 可直接复用；禁止新增生产 profile 或重算不同 point path | H8 point projection/hash 必须与 retained OLS byte-identical | 尚未运行；结构门禁先失败，不能用点结果反向选择 uncertainty 方法 |
| OOF affine 与区间校准 | 同一 fold 的 `final_sigma=abs(a_lane)*raw_sigma`；P50/P90 score 使用固定 outer/inner block | 可复用 H5 `evaluate_h5_candidate()`、`strict_order_statistic()`、`fixed_denominator_interval_metrics()` 与 `cluster_bootstrap_metrics()` | 只有 72/72 合法 sigma 才允许校准；任何失败不得缩小分母 | H8 未进入该阶段；不能在 63 个规则事件上报告正式 coverage |
| 缺失观测 HAC | missingness indicator 与底层序列/回归量独立；二阶平稳；事件内 `T -> infinity`；固定 missing-data estimator | 项目没有实现；Federal Reserve Matlab/Stata 代码无明确复用许可证 | 在不读 truth 的条件下证明 missingness independence、事件内渐近和固定 bandwidth | 当前无法证明；working paper 不能替代同行评审依据，禁止作为 fallback |
| 依赖数据经验校准 | 四个 60 秒 block 只提供 block-purged empirical calibration | H5 已有固定 fold、purge 和 bootstrap 工具 | 固定 72 分母报告 coverage/width/失败数与 cluster-bootstrap CI | 不能宣称严格 conformal、IID 或条件 coverage；本阶段未运行 |
| 单目测速测量合同 | 相机视角、FPS、几何、官方标注物理窗口和 truth 定义必须冻结 | V2 cache、association、truth window、point calibration 与 queue 均只读 | 任一 input hash 漂移立即失败 | CVPR/TITS 参数不能直接迁移；H8 不调整任何视觉或跟踪参数 |

## 数据与数学语义兼容性

| 维度 | 文献或工程来源 | UTFPR H8 冻结口径 | 兼容性结论 |
| --- | --- | --- | --- |
| 相机视角 | 单目测速论文讨论固定道路监控相机，但各自相机姿态和标定属于其数据集 | Set01 固定单目道路相机与既有官方/冻结几何；H8 不读取视频或重估几何 | 仅研究问题相似；任何视角参数均不可迁移 |
| FPS | 文献与软件 HAC 合同不提供 UTFPR 帧率参数 | 真实 timestamp 来自 source frame，`fps=30.15`；相邻步长实测为 `1/FPS..5/FPS` | 文献参数不兼容；H8 只审计冻结时间结构 |
| 真值定义 | 引用的单目测速论文使用各自数据集的外部速度参考；HAC 文献不定义车辆真值 | XML legacy `radar` 字段由适配器明确映射为 `utfpr_inductive_loop`；truth speed 仅供被冻结后的评估，本阶段未读取 | 不同来源不可混合；HAC 可行性门禁必须 GT-blind |
| 测量窗口 | HAC 渐近理论面向单条有序时间序列，不提供 UTFPR 车辆窗口 | 每辆车使用冻结 `frame_start..frame_end` 物理窗口，含 22--41 个真实 source observations | 事件内短序列与缺帧使所选合同不适用 |
| 协方差语义 | Newey-West 估计 OLS score 的异方差/自相关 sandwich covariance | 候选原计划只替换 OLS slope covariance；V2 `world_covariance_m2` 是空间投影测量协方差，本候选不使用且不得与 HAC covariance 相加 | 两类 covariance 不同层级；禁止互换、相加或照搬 scale |

## 固定但未执行的数学合同

若全部 72 事件原本通过等间隔门禁，唯一允许的 H8 covariance 为：

```text
X_i = [1, t_i]
e_i = z_i - X_i beta_OLS
psi_i = X_i e_i

S = sum_i psi_i psi_i^T
    + 0.5 * sum_i>=1 (psi_i psi_(i-1)^T + psi_(i-1) psi_i^T)

V_HAC = (X^T X)^-1 S (X^T X)^-1
raw_sigma_kmh = 3.6 * sqrt(V_HAC[slope, slope])
```

固定 `lag=1`、Bartlett、无有限样本修正、无 prewhitening、无自动 bandwidth、无 kernel/lag grid。
该合同没有被运行，也没有产生数值结果。

## RED -> GREEN 门禁结论

1. RED（已由既有 GT-blind receipt 证明）：所选 statsmodels 兼容 source-frame lag-1 合同要求相邻 observation 具有同一物理时间步。
2. RED（已触发）：9/72 事件存在非单位 gap，时间步覆盖 `1/FPS..5/FPS`。
3. STOP：固定分母不得从 72 缩到 63；删除、插值、重采样、压缩时间或 missing-data fallback 均禁止。
4. GREEN 未开始：未新增算法、测试、配置、输出目录或候选运行。

## 排除路线

- Datta--Du Amplitude Modulated / Equal Spacing：缺少同行评审最终版本、missingness independence 未证明、官方代码无明确许可证。
- irregular-time kernel、prewhitening、自动 bandwidth、lag grid、HC1/HC2/HC3 finite-sample variants、GLS/GLSAR：均为不同候选，未通过本阶段科研门禁。
- Huber、WLS、Kalman、CA、IMM、Q/covariance scale、检测器/ByteTrack/FPS/几何/关联/affine：不属于 H8。
- 删除 9 个不规则事件或把它们从 interval coverage 分母中移除：禁止。

## 冻结结论

H8 的可证伪前置假设已经失败，状态固定为 `feasibility_rejected_before_implementation`。retained winner
保持 `interval_ols_stage_isolated`；H8 不运行 Set01 truth evaluation、不触发 Set03、不参与 TUMTraf，且不得
因外部数据重新晋级。
