# UTFPR H6 思想到代码与证伪矩阵

## 唯一正式主假设

```text
candidate_namespace = utfpr_h6_physical_positive_scale_oof_v1
primary_hypothesis = h6_physical_positive_scale_oof_v1
point_estimator = interval_ols_stage_isolated
oof_calibration = per_lane_positive_scale_through_origin
allowed_dataset = UTFPR Set01 only
```

H6 不新增 OLS/Huber/Kalman/WLS 点估计候选，不调整检测器、ByteTrack、FPS、几何、
association、lane affine 之外的校准语义或固定 72 分母。H5 保持 `not_admitted`，不重判、
不覆盖、不运行 H5 Set03。HAC 是 H7 的独立 uncertainty 假设；inner signed prediction
加部署非负投影的路线 C 本轮拒绝。

## 论文思想到代码矩阵

| 论文思想 | 数学假设 | 现有代码位置 | 可证伪实验 | 预期风险 |
| --- | --- | --- | --- | --- |
| 单视图度量先恢复物理尺度；来源：Criminisi et al. 2000、Dubská et al. 2014、Sochor et al. 2019 | 冻结几何后的剩余速度校准可近似为正尺度；`raw=0` 对应 `truth=0` | `backend/domain/speed/interval_estimation.py::_linear_fit` 与 `estimate_interval_speed()` 已产生 stage-isolated OLS raw speed；H6 必须复用而非重写 | 在同一 72-event queue 上固定 raw prediction hash，证明 H6 与 retained OLS 的 raw speed 逐事件完全一致 | 单应/检测误差可能含加性偏差、道路非平面效应或时间漂移，乘法模型可能失配 |
| 已知物理零点时采用过原点回归；来源：Eisenhauer 2003 | 每 lane `y_i=a_l*x_i+epsilon_i`、`b_l=0`；`x_i` 是正 raw speed，truth 只用于 OOF training | `backend/ops/evidence/utfpr/h5_interval_regression/evaluation.py::_fit_training_affine()` 当前调用 `PER_LANE_AFFINE`；H6 应使用独立 scale-only mode/函数，旧 H5 路径不改 | 合成 RED：现有带截距 affine 可对低速 held-out 产生负值；GREEN：闭式 scale-only 输出 `b=0`，且 training/validation IDs 无交集 | 删除真实存在的加性偏差会使 pooled 或某个 block/lane/mature 误差退化 |
| 正系数约束；来源：Lawson-Hanson 1995、Bro-De Jong 1997、SciPy `nnls` | `a_l=sum(x_i*y_i)/sum(x_i^2)` 必须有限且 `>0`；非正解不是可裁剪结果，而是模型失败 | `backend/domain/speed/lane_scale_calibration.py` 已承载 lane calibration contract；优先在该边界加入最小独立模式，不扩展 H5 candidate kind | 合成 golden 与 SciPy `nnls` 对齐；分母 0、非有限、`a<=0`、空 lane 训练均 fail closed | SciPy NNLS 允许 0，而论文协议要求严格正；必须显式拒绝 0，不能以 epsilon 修复 |
| OOF 校准必须训练/验证隔离 | 对 outer held-out block 的 `a_l` 只能由 purged outer training 拟合；inner interval calibration 只能使用相同 fold 的 scale | `backend/ops/evidence/utfpr/h5_interval_regression/evaluation.py::_fit_nested_interval_calibration()`、`_fit_training_affine()`、`_build_oof_measurement()` 已有 nested OOF 结构和 hash 语义 | 每 fold 冻结 training measurement IDs hash、validation block、scale hash；验证 held-out lane/truth 不影响训练 metadata | lane 样本稀疏可能导致空 fold；禁止用 held-out lane、多数 lane 或全局参数补全 |
| 正比例速度与 sigma 必须 exactly-once | `final_speed=a_l*raw_speed`；`final_sigma=a_l*raw_sigma`，因为 `a_l>0`；offset 永远为 0 | `backend/ops/evidence/utfpr/h5_interval_regression/evaluation.py::apply_affine_speed_and_sigma()` 当前支持一般 affine 并要求 final 非负；H6 需独立策略，不能修改 H5 函数语义 | 验证速度和 sigma 各乘一次；重复应用 guard 必须在任何输出写入前失败；同输入 hash 稳定 | 与旧一般 affine 共用含糊接口会造成 double application 或错误继承 offset |
| 固定共同队列上的可证伪点比较 | H6 不能靠拒绝负事件改善均值；主分母始终 72 | `backend/ops/evidence/utfpr/h5_interval_regression/evaluation.py::evaluate_h5_candidate()` 和 adjudication 已有 fixed-denominator、block、lane、mature 指标结构；H6 复用合同而非 H5 判决 | H6 必须 point success 72/72；pooled、D0-D3、lane 1、mature 的 MAE/RMSE 均不劣于 retained OLS | 小分层可能由少量事件主导；不得因 bootstrap CI 宽而放宽确定性门槛 |
| HAC 只修正 OLS covariance；来源：Newey-West 1987/1994、Andrews 1991 | OLS slope 保持不变；score sequence 近等间隔、短记忆、弱平稳；HAC 是渐近 working covariance | `backend/domain/speed/interval_estimation.py::estimate_interval_speed()` 当前 OLS sigma 使用 iid residual 公式 | H7 feasibility 必须先做 source frame/timestamp 的 GT-blind gap 与 n 审计；H7 point hash 必须与 retained OLS 完全相等 | H6 的 D2 负 final speed 不会消失；每事件最少 8 点和允许 gap 20 可能使 HAC 条件不成立 |
| 绝对残差 conformal score；来源：Lei et al. 2018、Chernozhukov et al. 2018 | `score=|y-f|`；严格有限样本保证需要交换性，时间依赖时只能在额外条件下近似成立 | `backend/ops/evidence/utfpr/h5_interval_regression/evaluation.py::_fit_nested_interval_calibration()` 已有 block-purged empirical score；现有 4 block 不足以宣称严格 group P90 | 本轮不运行；未来独立阶段若启动，必须保持 72 分母并把结论限定为 block-purged empirical calibration | 把普通 empirical quantile 重命名为 conformal 会夸大保证；4 groups 的 P90 顺序统计量不可用 |
| 非负 truth 的凸集投影；来源：Bauschke-Combettes 2017 | `g(f)=max(0,f)` 且 `y>=0` 时 `|y-g(f)|<=|y-f|` | `backend/ops/evidence/utfpr/h5_interval_regression/evaluation.py::_build_oof_measurement()` 当前明确将 `final_speed<0` 标为 `invalid_oof_speed` | 本轮拒绝：不得把 H5 的已知负 D2 结果改成 projected success；未来只能新 namespace 预注册 | 在已见 H5 结果后改变失败规则会构成事后门槛修改，并掩盖 unconstrained affine 的物理失配 |

## H6 最小实现边界

后续实现只能新增使以下合同成立的最小代码：

1. 一个独立的逐 lane positive scale-through-origin 校准入口；
2. 一个独立 H6 candidate namespace，不扩展或重排旧 H5/H4 候选；
3. 复用现有 nested OOF block/purge、truth window、queue 和指标代码；
4. 逐 fold 记录 `training_measurement_ids_hash`、`validation_block`、`a_lane`、
   `b_lane=0`、`scale_parameters_hash` 和 fit source；
5. 对空训练、缺 lane、分母不正、非有限或 `a_lane<=0` fail closed；
6. no-replace H6 输出和完整 provenance hash。

不得加入 fallback、epsilon、scale grid、带截距 sensitivity、HAC、projection、Huber、
Kalman、WLS 或新的 detection/tracking/geometric 参数。

## RED 到 GREEN 合同

| 阶段 | 必须证明的行为 |
| --- | --- |
| RED-1 | 现有一般 affine 在合法正 raw speed 上可能得到负 held-out final speed |
| RED-2 | 现有 `PER_LANE_AFFINE` 不满足 `b=0` 和 `a>0` 的 H6 合同，不能被静默复用 |
| GREEN-1 | 合成正比例数据恢复闭式 `a_l`，时间/行顺序变化不改变 canonical hash |
| GREEN-2 | scale-only 对所有正 raw speed 输出严格正 final speed，offset 恒为 0 |
| GREEN-3 | `a<=0`、空 lane、零分母和非有限输入全部失败，不产生部分报告 |
| GREEN-4 | held-out truth/lane metadata 不进入训练，outer/inner fold 无 ID 重叠 |
| GREEN-5 | speed/sigma exactly-once，旧 H5 predictions/ledger/hash 语义不变 |
| GREEN-6 | Set02/04/05、Set03、TUMTraf、INFRA-3DRC 路径无文件系统访问 |

## Set01 证伪与停止规则

H6 运行前的 `preregistration.yaml` 必须继续冻结 `101 -> 78 -> 72`、现有 cache、
association、truth-window、queue、raw OLS source、D0-D3、5 秒 purge、lane 1 和 mature
定义。H6 只允许一个正式 treatment，不设置敏感性控制。

至少满足以下条件才能成为候选晋级结果：

- 72/72 point success；
- 每个 inner/outer fold 的所需 lane 均有合法 `a_l>0`；
- pooled、D0-D3、lane 1、mature 的 MAE 和 RMSE 均不劣于同合同 retained OLS；
- 不靠拒绝、删除、projection 或缩小分母改善指标；
- uncertainty failure 和 calibration failure 均为 0；
- 所有 fold、prediction、metrics、ledger 和 provenance hash 完整可复验。

任一条件失败即冻结：

```text
promotion_status = not_admitted
may_trigger_set03 = false
stop_reason = feasibility_negative_not_run | set01_gate_failed
```

若在实现前的 GT-blind 结构审计已证明任一所需 lane/fold 无训练支持，则不运行点实验，
记录 `feasibility_negative_not_run`。看到 Set01 结果后不得切换到路线 C、HAC、全局 scale、
带截距 affine、fallback 或新网格。

## 阶段交接

- H6 通过：先冻结全部 hash 和 retained point method；不授权或预注册 Set03。
- H6 未通过：retained winner 仍为既有 `interval_ols_stage_isolated`，H5/H6 均不得被
  外部数据重新晋级。
- H7 仅在新的阶段级文献审查和预注册后研究 OLS HAC uncertainty；其 point predictions
  必须与 retained OLS 完全一致。只有 H7 冻结 uncertainty、point 与 uncertainty 的
  完整方法合同成立后，才能另行决定是否规划一次受控非盲 Set03。
- 路线 C 不进入 H6 或 H7；若未来启动，必须有独立 namespace、独立主问题和新的
  Set01-only 预注册。

## 数据访问声明

本矩阵由只读代码与文档审查形成。编写期间未读取 UTFPR 数值资产，也未访问 Set03、
Set02/04/05、TUMTraf 或 INFRA-3DRC 的视频、真值、缓存、实验结果或文件系统对象。
