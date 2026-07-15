# UTFPR Set01 Geometry-tail Corrective v2 设计

## 背景与目标

`set01_geometry_tail_scale_v1` 已证明其 covariance scale 会改变独立 NIS 诊断，但当时
legacy `kalman` replay 没有消费 `world_covariance_m2`，所以 treatment 没有进入点速度状态更新。
该归档结果只能解释为 treatment-delivery failure，不能解释为算法无效。

Corrective v2 只回答一个 Set01 开发集问题：在 canonical `kalman` replay 已显式消费米制测量
协方差后，冻结的 distance-band scale 是否同时改变 Kalman 状态和物理窗口原始速度，并在相同
72 事件共同队列上相对 covariance-aware nominal control 改善误差。v1 工件保持不可变，v2
不具备触发 Set03 或锁定测试集的权限。

## 固定协议

- experiment ID：`kalman_q0.20_zero_geometry_tail_scale_corrective_v2`。
- profile：canonical `SpeedExperimentProfile.named("kalman")`。
- replay：`q_low=0.20`、zero initialization、gap fill=0、
  `covariance_aware_legacy_kalman=True`。
- fixed queue：eligible truth=101、frozen associated=78、structure/common cohort=72。
- conditioning：沿用 v1 的世界坐标 `y` 三分位 bands、P97.5 NIS、目标 5.99 和
  `[0.5, 2.0]` scale bounds。
- detector、tracker、FPS=30.15、V2 cache、点标定、逐车道 affine、关联和统计门槛全部冻结。
- 只允许一次真实 Set01 OOF run；无论结果如何均保持
  `selection_eligible=false`、`may_trigger_set03=false`。

主比较必须是同 fold 的 covariance-aware treatment 对 covariance-aware control。历史 lane-tail
和 geometry v1 只允许作为带明确标签的历史参考，不能作为 control。

## 两阶段执行边界

### 阶段 A：GT-blind engagement

engagement gate 前只允许读取：

- v2 config 和 source manifest；
- `structure_queue.json`；
- `predictions.jsonl` 中 `kalman_q0.20_zero` 行的身份字段；
- V2 metric observation cache；
- frozen point calibration。

从旧 predictions 只投影 `dataset_id`、`clip`、`camera_id`、`measurement_id`、`frame_start`、
`frame_end`、`tracker_id`。旧的 raw/calibrated speed、lane、status、reason 和 sample count 均不得
进入 queue、fold、scale 或 engagement 计算。

阶段 A 不得调用 `lane._verify_static_inputs()`、读取 truth CSV、association CSV、
`candidate_metrics.json`、`block_metrics.json`、历史 comparator，或调用
`evaluate_oof_candidate()`。冻结 folds 必须用 `build_nested_folds()`、事件物理窗口中点和固定
block assignment 重建。

投影后的 72 个身份窗口构造 `FrozenAssociationWindows(101, 78, windows)`，再仅用 V2 cache
重建 structure queue。重建结果必须精确等于 101/78/72 和冻结 measurement IDs hash。lane
只能来自 V2 tracker observations；mixed、unknown 或未冻结 lane 必须拒绝。

### 阶段 B：truth/effect evaluation

只有全部 fold 的 engagement gate 通过后，才允许读取 truth、association、candidate/block metrics
和历史 comparator。此阶段重新验证 source hashes，并确认 GT-blind folds 与冻结 source folds 完全
一致，然后分别对 control 和 treatment 调用现有 OOF affine/evaluation 管线。

## 双臂执行

每个 outer fold 共享同一 queue、candidate、世界点、lane affine、聚合器和 validation IDs：

- control：原始 V2 covariance，covariance-aware replay 显式开启；
- treatment：用该 fold training IDs 的 GT-speed-blind pre-gate NIS 拟合 band scales，再对固定
  queue tracker 的所有 source rows 缩放 covariance，covariance-aware replay 显式开启。

scale 只由 training IDs 拟合。validation covariance、NIS、truth 或速度不得进入 scale 拟合。
两臂均先完成 replay 和 raw prediction 聚合；truth 只能在 engagement 通过后用于 OOF affine 和
指标计算。

## Engagement Gate

每个 fold 必须同时满足：

1. `scaled_R_count > 0`：仅统计 validation trackers，control/treatment 身份键相同且实际送入
   replay 的 `world_covariance_m2` 不同的 source rows。
2. `state_changed_count > 0`：相同 `(frame_index, tracker_id)` 的
   `(velocity_x_mps, velocity_y_mps)` 至少一行不同。
3. `raw_prediction_changed_count > 0`：仅 validation IDs、两臂均为 finite success 时，聚合的
   `raw_speed_kmh` 至少一个不同。
4. control/treatment validation `status/reason` mask 完全一致，禁止依赖覆盖率变化证明 engagement。

任一 fold 失败都标记为 `treatment_not_engaged`。runner 必须先原子发布只包含
`engagement.json` 和 `manifest.json` 的 invalid 工件，然后抛出明确错误；不得加载 truth/effect，
不得生成效果指标。

## 确定性哈希与 lineage

每个 fold 保存：

- training/validation measurement ID hashes；
- distance-band scales、training event/innovation counts、公式和 bounds；
- control/treatment covariance input hashes；
- control/treatment state hashes；
- control/treatment raw prediction hashes；
- 三项 engagement count 和两臂 status/reason mask hash。

所有 hash 都使用 `canonical_hash()`，先投影允许字段，再按稳定身份键排序。输入顺序变化不得改变
hash；covariance、state、raw prediction 或 scale lineage 的任一有效字段变化必须改变对应 hash。
manifest 保存每 fold `fold_scale_hash`，以及按 validation block 排序后的 `fold_scales_hash`。

成功 manifest 还必须绑定 config hash、cache hash、projection hash、point calibration hash、
covariance-aware opt-in=`true`、全部 fold arm hashes、三项总计数和
`engagement_gate_passed=true`。invalid manifest 只绑定阶段 A 实际读取的输入，不得伪称已验证
truth/effect 文件。

## 成功输出与结论边界

成功输出目录：

```text
data/outputs/evidence/utfpr/set01_geometry_tail_scale_corrective_v2/
  engagement.json
  audit.json
  control_predictions.jsonl
  treatment_predictions.jsonl
  stratified_metrics.json
  manifest.json
```

`audit.json` 同时报告 control/treatment 的固定 72 分母 pooled、60 秒 block、覆盖率、拒绝率、
NIS 和 replacement gates。缺预测仍留在分母中。结果只能表述为 Set01 development-only corrective
evidence；不得宣称独立泛化、Set03 验证或锁定测试表现。

## 明确排除项

- 不修改 v1 输出或重跑 v1。
- 不新增 profile、滤波器、cache schema、检测/跟踪参数或通用发布框架。
- 不读取或运行 Set03、Set02、Set04、Set05。
- 不因结果调整 bands、quantile、bounds、affine、association 或统计门槛。
- 不在本任务中合并 `main`。
