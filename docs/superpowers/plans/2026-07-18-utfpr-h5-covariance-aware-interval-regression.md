# UTFPR H5：阶段隔离的协方差感知区间速度回归

## 1. 研究目标与数据边界

唯一正式主假设为 `h5_covariance_wls_floor0.01`：在冻结的 UTFPR Set01
物理测量窗口内，协方差感知纵向 WLS 应在保持固定 72/72 点预测覆盖率的同时，
改善点速度误差并产生可审计的经验区间。

- Set01 只用于开发、预注册检验与 block-purged OOF 校准。
- Set03 只有在 H5 晋级且全部哈希冻结后，才允许执行一次受控非盲验证。
- Set02/04/05 保持完全锁定。
- 不调整检测器、ByteTrack、FPS、官方几何、关联、逐车道 affine 或生产 profile。
- 不扩展 Huber、CA、IMM、Kalman、Q 或 covariance-scale 网格。
- Drive 只允许新建、上传或以新版本覆盖研究归档；不得修改或删除原始视频、
  原始 XML 或其云端对象。租户策略阻塞时保留失败 receipt，不绕过策略。

## 2. 已冻结基线

H4 已以负结果收口：

```text
eligible / associated / common = 101 / 78 / 72
baseline MAE / RMSE = 1.055941 / 1.326043
H4 MAE / RMSE = 1.844757 / 2.852299
H4 promotion_status = not_admitted
```

冻结输入：

```text
observation cache hash = 052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a
association hash = 30b86d13f900c8c8c5c40c8a499263d417523877dc6071dc8a3357c3253fc0eb
measurement IDs hash = fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214
point calibration hash = dcdb1f8aa4248c4d8149db8d075c027505d543cfc609a82f6d08f9f6bd749576
legacy 27-grid hash = 223f40737bcdd986b9b4b17b9943c065b65baa9953da7f5b9c8f05b5530c7eec
legacy 19-grid hash = 72117ad8689d9ba57de24676071eaa90fab4c78bf319f4afcd4727f4dadc2dfd
```

历史 Set03 baseline 已经存在，因此未来 H5 Set03 必须称为
`controlled_non_blind_validation`，不得称为首次盲测。

## 3. 固定结构协议

YAML、运行时和 manifest 必须逐项相等：

```text
min_samples = 8
min_span_s = 0.4
min_frame_coverage = 0.5
max_source_frame_gap = 20
fps = 30.15
longitudinal_axis = [0.0, 1.0]
```

不得回退到 interval estimator 的默认 gap `5`。四个候选共享相同 cache、
association、truth-window、point-calibration 合同来源和固定 72-event queue hash；
缺失预测必须计为 rejection 或 failure，不能缩小分母。

冻结的全 Set01 `point_calibration.json` 只绑定 lane affine 的算法族、lane universe、
历史比较语义和来源哈希；其中使用全部 72 个事件拟合的 affine 参数不得直接应用于
H5 预测。四候选均先输出未校准 raw speed，再在 nested OOF 中拟合并应用一次新的
fold-specific affine。历史冻结 baseline `1.055941 / 1.326043` 作为额外数值门禁；
同合同的候选配对比较使用新计算的 H5 OOF baseline。

H5 baseline 的 raw estimator 固定为既有 stage-isolated `raw_position` 每帧速度在
物理窗口内的中位数聚合，运行时不传 lane affine；OLS、Huber 和 WLS 则分别在同一
物理窗口内直接进行纵向 interval regression。两条路径都只能在 outer fold 末端
应用该折 affine。

## 4. 候选命名空间

H5 使用独立 `H5CandidateSpec`，命名空间固定为
`utfpr_h5_interval_regression_v1`，不得修改全局 `CandidateKind`、
`development_candidates()` 或 `stage_isolated_candidates()`。

固定四候选：

```text
baseline_regression
interval_ols_stage_isolated
interval_huber_delta0.2
h5_covariance_wls_floor0.01
```

四个 `H5CandidateSpec` 的 canonical JSON SHA256 固定为
`d99af01740d9cd127a2175689c9d59b8a4ba33febc06152acbe0614d697b07bf`。

只允许离线 `IntervalSpeedMethod` 增加 `COVARIANCE_WLS`。Huber 永远是非晋级
敏感性控制，不能成为 retained winner。

## 5. WLS 数学合同

对每个事件窗口内的 V2 观测，令：

```text
z_i = u^T p_i
s_i^2 = u^T Sigma_i u
v_i = max(s_i^2, 0.01 m^2)
w_i = 1 / v_i

t_bar = sum(w_i t_i) / sum(w_i)
z_bar = sum(w_i z_i) / sum(w_i)
S_tt = sum(w_i (t_i - t_bar)^2)

beta_1 = sum(w_i (t_i - t_bar)(z_i - z_bar)) / S_tt
beta_0 = z_bar - beta_1 t_bar
raw_speed = 3.6 * abs(beta_1)
raw_sigma = 3.6 * sqrt(1 / S_tt)
```

采用 known-covariance 口径，`raw_sigma` 不乘 residual scale。协方差必须先使用
现有 PSD 合同验证；非有限、维度错误或明显非 PSD 输入 fail closed。OOF lane affine
只应用一次：

```text
final_speed = a * raw_speed + b
final_sigma = abs(a) * raw_sigma
```

manifest 固定记录：

```text
observation_covariance_assumption =
independent_working_covariance_with_temporal_dependence_diagnostic
```

## 6. Residual 统计合同

每辆车先独立拟合：

```text
e_i = z_i - (beta_0 + beta_1 t_i)
Q_event = sum(e_i^2 / v_i)
nu_event = n_event - 2
```

block 与 pooled 只做事件统计量加和：

```text
Q_block = sum_event Q_event
nu_block = sum_event (n_event - 2)
Q_pooled = sum_block Q_block
nu_pooled = sum_block nu_block
```

禁止拼接多辆车后重拟合公共截距和斜率。同时报告 `reduced_chi2`、
`effective_n`、`max_weight_share` 和 `floor_hit_rate`，以 pooled 和每个冻结 block
的双侧 99% chi-square working-model reference 判定 interval model。

Reference 固定 `alpha=0.01`，两侧各 `0.005`，通过条件包含上下边界；任一事件或
聚合统计的自由度 `<=0`、Q 非有限或 reference 无法计算均使 interval model gate
失败。`effective_n=(sum w)^2/sum(w^2)`、
`max_weight_share=max(w)/sum(w)`、
`floor_hit_rate=count(raw_variance < 0.01)/n`。

点模型与区间模型状态必须分开。Residual gate 失败仍保存点误差，但
`interval_model_status=failed`、H5 不晋级且不运行 H5 Set03。
Residual Q/chi-square gate 以及 `uncertainty_failure=0`、`calibration_failure=0`
只适用于 H5 WLS。Huber 缺少 sigma 的预期状态为 `not_applicable`，不得把它误计为
H5 failure；OLS 区间不完整则仅通过 `interval_pareto_status=undefined` 阻止 H5 晋级。

## 7. OOF affine 与经验区间

每个 candidate/fold 记录 candidate、held-out block、训练 measurement IDs hash、
affine 参数、参数 hash 和 fit source。训练元数据只允许来自训练折；held-out lane
metadata 不得进入训练 calibration。

同一折的 `final_speed` 与 `final_sigma` 形成 score：

```text
score = abs(gt_speed - final_speed) / final_sigma
k = ceil((n_train + 1) * tau), tau in {0.50, 0.90}
```

`n_train == 0`、`k > n_train`、训练点失败、训练 uncertainty 失败或非有限 score
均使该折校准失败；禁止截断 k 或静默删除失败样本。点指标和区间 coverage 均以
固定 72 为分母。Huber 固定标记 `not_applicable` 且不参与 uncertainty/calibration
failure gate；OLS 无合法 sigma 时标记 `interval_unavailable`，coverage 和 width
为 null。

有效 calibration quantile 固定为 `sorted(scores)[k-1]`。Outer held-out 区间固定为
`[final_speed - q_tau*final_sigma, final_speed + q_tau*final_sigma]`，下界不截零；
radius 为 `q_tau*final_sigma`，full width 为 `2*q_tau*final_sigma`。只有固定 72 个
区间全部可用时才报告 72-event arithmetic mean width，否则 mean width 为 null，
不得删除失败事件后计算。

Set01 使用四个冻结 block：D0 `[0,60)`、D1 `[60,120)`、D2 `[120,180)`、
D3 `[180,229.45]`；仅 D3 包含右端点。事件时间固定为
`(frame_start + frame_end) / (2 * 30.15)`，训练事件在所有非训练 block 边界应用
`purge_seconds=5.0`。

对每个 outer held-out block，outer-training 中三个 inner fold 分别拟合训练 affine，
并在对应 inner validation block 产生 cross-fitted calibration score；随后用完整的
purged outer-training 拟合最终 affine，只应用到 outer held-out block。禁止用同一批
outer-training 事件同时拟合 affine 并直接生成 in-sample calibration score。

四个冻结 block 作为 cluster 单位执行 10,000 次、seed 0 bootstrap；结论只称
`block-purged empirical calibration`，不得称为四个完整 60 秒 block。

## 8. Interval Pareto

```text
shortfall_tau = max(0, nominal_tau - fixed_denominator_coverage_tau)
```

H5 相对 stage-isolated OLS 必须同时满足：P50/P90 shortfall 均不增加；在 shortfall
相同或更低时，P50/P90 mean width 均不增加；shortfall 或 width 至少一项严格改善。
等价容差固定 `1e-9`。OLS 区间不完整时 Pareto 为 `undefined`，H5 不得宣称相对
OLS 的区间改进，也不满足完整 interval 晋级条件。

## 9. 实施波次

1. 冻结本计划、H5 预注册和 Set01-only YAML。
2. 审计旧 interval 结果与当前 stage contract 差异；旧数字仅标记
   `historical_exploratory_not_comparable`。
3. 按 RED -> GREEN 实现离线 covariance WLS，并冻结旧 27/19 grid hash。
4. 建立独立 H5 runner，完成事件 residual、OOF affine、有限样本校准、bootstrap、
   Pareto、ledger 与 retained winner。
5. 在看结果前核验全部输入 hash，然后仅运行一次 Set01 四候选。
6. 冻结输出哈希；仅当 H5 admitted 后才规划和执行一次新的 H5 Set03。

同一模块只允许一个实现者；其他智能体只做只读分析或按顺序进行规格、质量审查。
每项新行为必须先观察 RED，再写最小 GREEN 实现。

## 10. 晋级与停止

H5 admitted 必须同时满足：

分层阈值不从本轮结果重算：固定复用 Set01 stage-isolated 配置
`65b154bf56d10f1434e1df5449596ee45ecb982597d4d87e73749e8912d4cc3b` 中的距离阈值
`[8.424386653777736, 8.823666832684635]` 与 track-age 阈值 `[0.0, 4.0]`。

1. point success 为 72/72；
2. pooled、D0-D3、lane 1、mature 的 MAE/RMSE 不劣于 H5 OOF baseline，且 H5
   pooled MAE/RMSE 不劣于历史冻结 baseline `1.055941 / 1.326043`；
3. lane 1 与 mature 不退化；
4. residual interval gate 通过；
5. uncertainty/calibration failure 均为 0；
6. P50 coverage 至少 35/72，P90 至少 64/72；
7. 相对 OLS，MAE/RMSE 不劣且至少一项改善；
8. Interval Pareto 有定义且通过；
9. 全部 fold affine、calibration 和输出 hash 完整。

点误差比较和“至少一项严格改善”的数值容差均固定为 `1e-9`。

任一失败即保存完整负结果、设为 `promotion_status=not_admitted`、不修改门槛、
不扩网格、不运行 H5 Set03。

## 11. Retained winner

Set01 ledger 必须在任何新的 Set03 或 TUMTraf 访问前冻结：

- H5 admitted：retained winner 为 `h5_covariance_wls_floor0.01`。
- H5 not admitted：永久排除 H5；若 stage-isolated OLS 保持 72/72 且 pooled、
  D0-D3、lane 1、mature 的 MAE/RMSE 均不劣于 H5 OOF baseline，并且 pooled
  MAE/RMSE 不劣于历史冻结 baseline `1.055941 / 1.326043`，则保留 OLS；否则
  保留 `baseline_regression`。
- Huber 永远不能成为 retained winner。

H5 not admitted 时，TUMTraf R2 只能使用已经冻结的 retained winner，且外部数据
不能使 H5 重新晋级。

## 12. 输出与验收

Set01 输出目录固定为：

```text
data/outputs/evidence/utfpr/set01_h5_interval_regression_v1/
```

包含 manifest、historical audit、structure queue、predictions、candidate/block/
stratified metrics、residual diagnostics、interval calibration、lineage audit 和 ledger。
所有输出哈希必须由 canonical serialization 生成并在重复运行中稳定。

独立 H5 manifest 至少绑定 `artifact_kind`、`config_sha256`、`protocol_hash`、全部
source hashes、queue 与 fold protocol、candidate grid/specs、inner/outer affine hashes、
calibration hashes、residual diagnostics、point/interval/Pareto status、promotion status、
retained winner、`may_trigger_set03`、output hashes 和 repository provenance。

最终验收：

```bash
PYTHONPATH=backend uv run --locked pytest -q
PYTHONPATH=backend uv run --locked ruff check backend
PYTHONPATH=backend uv run --locked ruff format --check <改动模块>
PYTHONPATH=backend uv run --locked mypy <改动证据链模块>
uv lock --check
```

Set03 若获准执行，输出到
`data/outputs/evidence/utfpr/set03_h5_interval_validation_v1/`，并明确
`controlled_non_blind_validation=true`、`historical_set03_exists=true`。TUMTraf R2
只称为 LiDAR 标注轨迹导出的参考速度验证；INFRA-3DRC 只做几何 sanity audit。
