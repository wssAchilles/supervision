# UTFPR H5 协方差感知区间回归预注册

## 决策状态

- 预注册日期：2026-07-18。
- 实现分支：`codex/utfpr-h5-interval-wls`。
- 预注册基线提交：`b50d98866039941a509528afb06d07d8e04d4f50`。
- H4 已判定 `not_admitted`；CA、IMM、Kalman Q、measurement covariance scale
  和新增 Huber 网格永久退出本阶段。
- 唯一正式 treatment：`h5_covariance_wls_floor0.01`。
- 候选命名空间：`utfpr_h5_interval_regression_v1`。
- 候选 grid hash：
  `d99af01740d9cd127a2175689c9d59b8a4ba33febc06152acbe0614d697b07bf`。

本预注册先于 H5 代码、Set01 四候选新结果和任何 H5 Set03 运行提交。旧 interval
OLS/Huber 数字来自不同候选网格与 OOF 语义，只能用于历史差异审计，不能作为本阶段
正式结果。

## 数据访问合同

只允许读取 UTFPR Set01 的冻结 observation cache、association、truth physical
window、point calibration 合同来源与本地资产 receipt。冻结 point calibration 中
由全部 72 个事件拟合的 affine 参数不得应用；四候选必须从 raw speed 开始并只应用
一次 fold-specific OOF affine。Set03 的视频、真值、缓存与实验结果
在开发、实现、调试和 Set01 判定期间均不得读取；Set02/04/05 保持完全锁定。

历史 Set03 baseline 已存在，因此若 H5 晋级，后续最多一次 H5 Set03 只能称为受控
非盲验证。未晋级时不运行 H5 Set03。

Drive 允许新建、上传或用新版本覆盖研究归档，但禁止修改或删除原始视频和原始 XML。
若租户安全策略阻塞上传，只保留可验证本地归档与失败 receipt，不尝试绕过策略。

## 冻结输入与共同队列

```text
eligible truth = 101
frozen associated = 78
common queue = 72
measurement IDs hash = fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214
observation cache hash = 052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a
association hash = 30b86d13f900c8c8c5c40c8a499263d417523877dc6071dc8a3357c3253fc0eb
point calibration hash = dcdb1f8aa4248c4d8149db8d075c027505d543cfc609a82f6d08f9f6bd749576
```

结构条件固定为 `min_samples=8`、`min_span_s=0.4`、
`min_frame_coverage=0.5`、`max_source_frame_gap=20`、`fps=30.15`、
`longitudinal_axis=[0.0,1.0]`。固定 72 事件同时是点指标与区间 coverage 分母。

## 候选与正式假设

固定候选只有：baseline、stage-isolated OLS、Huber delta 0.2 敏感性控制和 H5
covariance WLS。WLS 在看本阶段真值指标前已被指定为唯一正式主 treatment；不能在
结果后切换到 Huber 或扩展网格。

Baseline raw estimator 固定为既有 stage-isolated `raw_position` 每帧速度在物理
窗口内的中位数聚合；其余三候选直接在同一窗口内执行纵向 interval regression。
四候选运行时均不得传入全 Set01 lane affine。

WLS 使用 `z_i=u^T p_i`、`v_i=max(u^T Sigma_i u,0.01)`、`w_i=1/v_i`。
速度为 `3.6*abs(beta_1)`，known-covariance 标准差为
`3.6*sqrt(1/S_tt)`，不乘 residual scale。OOF lane affine 对速度和标准差各应用
一次，标准差乘 `abs(slope)`。

工作假设固定为
`independent_working_covariance_with_temporal_dependence_diagnostic`。它不声称时间
独立性已被证明；每辆车独立拟合 residual Q，block 和 pooled 只加和事件 Q/自由度，
禁止跨车辆重拟合。

## OOF 校准与门禁

四个冻结 block 为 D0 `[0,60)`、D1 `[60,120)`、D2 `[120,180)`、D3
`[180,229.45]`，仅 D3 包含右端点；事件时间为物理窗口 midpoint，purge 固定 5 秒。
每个 outer held-out block 的 calibration score 必须由 outer-training 内三个 inner
fold cross-fit affine 产生；完整 purged outer-training 另行拟合最终 affine，只应用到
outer held-out。

有限样本顺序统计量为 `k=ceil((n_train+1)*tau)`，tau 为 P50/P90。空训练集、k
超界、任一点失败、任一 uncertainty 失败或非有限 score 都使该折失败；禁止截断或
删除样本。

上述 failure gate 只作用于 H5；Huber 的预注册区间状态为 `not_applicable`，不参与
该 gate。OLS 无合法 sigma 时为 `interval_unavailable`，并使 H5 相对 OLS 的 Pareto
状态为 `undefined`。

Quantile 固定为 `sorted(scores)[k-1]`；held-out 区间为未截断的对称区间
`final_speed +/- q_tau*final_sigma`，radius 为 `q_tau*final_sigma`，full width 为
`2*q_tau*final_sigma`。只有固定 72 个区间全部可用才报告 72-event mean width，
否则 width 为 null。

Residual gate 只判定 working-covariance 区间模型。双侧 reference 固定 99%、
`alpha=0.01`、每侧 0.005，边界计为通过；自由度不正或统计非有限即失败。失败时
仍保存点误差，但 H5 不晋级、不运行 Set03。
H5 还必须保持 72/72，pooled/四 block/lane 1/mature 不退化，P50 至少 35/72、
P90 至少 64/72，相对 OLS 点误差不劣且 Interval Pareto 有定义并通过。
其中 H5 和 retained OLS 的 pooled MAE/RMSE 还必须分别不超过历史冻结 baseline
`1.055941 / 1.326043`；D0-D3、lane 1 和 mature 则与同合同 H5 OOF baseline 比较。

分层门禁复用 Set01 stage-isolated 合同的冻结阈值：距离阈值
`[8.424386653777736, 8.823666832684635]`、track-age 阈值 `[0.0, 4.0]`，
源配置 `data/tests/utfpr_set01_stage_isolated_v1.yaml` 的 SHA256 固定为
`65b154bf56d10f1434e1df5449596ee45ecb982597d4d87e73749e8912d4cc3b`。
lane gate 固定为 lane `1`，mature gate 固定为 `track_age=mature`；禁止运行时重算阈值。

Interval Pareto 比较 coverage shortfall 后再比较 width，容差仅 `1e-9`；OLS 无完整
合法区间时 Pareto 为 undefined，H5 不能宣称相对 OLS 的区间改进。

## 停止规则与外部交接

任一门禁失败即冻结完整负结果，不改阈值、不扩候选、不运行 H5 Set03。Set01 ledger
在外部访问前冻结 retained winner：H5 通过则保留 H5；否则仅当 OLS 在所有指定点
误差层面不劣且 72/72 时保留 OLS，否则保留 baseline。Huber 不可成为 retained
winner，TUMTraf 也不可反向改变该选择。
