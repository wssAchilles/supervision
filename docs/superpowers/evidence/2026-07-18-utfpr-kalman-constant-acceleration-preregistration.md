# UTFPR Kalman 恒加速度 H4 预注册

## 状态与数据边界

- 预注册时间：2026-07-18。
- 唯一允许的数据：UTFPR Set01 开发集。
- Set03 保持关闭；不得读取 Set02/04/05 的任何实体资产。
- H3 冻结提交：`8be0ec46548b7fc9ad4a984f72bd53877d5a80da`，结论为
  `baseline_regression`，不得回改。
- observation cache：
  `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a`。
- 固定共同队列：`101 -> 78 -> 72`，measurement IDs hash：
  `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214`。

## GT-blind 根因证据

审计只使用 observation、时间、冻结物理窗口和滤波诊断，不读取 `gt_speed`
或 truth lane 来选择 H4：

- H2 与 H3 的 `NIS > 9.21` 集合完全相同，均为 42/2161；交集为 42，
  H2-only 与 H3-only 均为 0。
- H3 相比 H2 的尾部 NIS 均值只下降 `0.0181`；沿运动方向的创新协方差
  `S` 仅放大 `1.00042` 倍。30 Hz 下的 directional Q 没有实质改变预测分布。
- 42/42 个尾部创新由运动纵向主导，41/42 沿运动方向同号，22/42 连续
  成簇，40/42 的 source-frame gap 为 1。
- 38 个可计算局部加速度代理的尾部观测中，30 个与创新同号且超过全体代理
  P75；尾部 `|a_proxy|` 中位数为 `29.36`，全体为 `2.53 m/s^2`。该代理只
  表示局部轨迹曲率，不解释为真实物理加速度。
- mature 事件承载 35/42 个尾部观测。H3 相对 H2 的速度变化绝对值均值在
  mature 为 `0.0241 km/h`，在 non-mature 为 `0.00459 km/h`，但与
  `|a_proxy|` 的相关仅 `r=0.045`。H3 主要随 track age 累积，而非按动态需要
  改变均值预测。

审计输入由以下 SHA256 锚定：

- cache manifest：`2e0ddbb8a88b0effb113db3ca283fcadba005a379b6d970a2467b3fe1072e439`
- observation rows：`fcbd8005cef95359c2698fd19d890600f06dc7262e90457a6f12ef46b37c163a`
- H2 predictions：`6be936a0b45a2c6c07b8aac30d25c4e56fd73b08c23c13007f539071e0a8b9c8`
- H2 pre-NIS：`96ad2823013ce799773e1e7d8a94d61344f7fe4f370875366eb8920f264a8343`
- H3 predictions：`0a4b0b262c9504dc861841ff38883ff61cab2c9322eb4be89bb052a188a3947e`
- H3 pre-NIS：`21eebefaab2e11867170e1c064ab5f4f852ffcf0258fa0f18fb8e91edc1e3e92`

最小复现使用 `load_metric_observation_cache()`，按 tracker/frame/timestamp 排序，
分别以 multiplier 1 和 4 执行 `predict_measurement()` 后 `update()`，并且只在
冻结 72 事件物理窗口内比较 NIS 身份。运动分解只使用预测前速度方向；局部曲率
代理使用相隔 +/-5 个 source frame 的 chord velocity 差。正式复现命令为：

```bash
PYTHONPATH=backend uv run --locked python -m \
  ops.evidence.utfpr.metric_development.h4_root_cause_audit \
  --repo-root .
```

版本化工件与实现锚点：

- 审计模块 SHA256：
  `7a8db3f547fe2a126d351191745442c80681f5f967bb7affde8bc31e7a789ea5`
- 审计测试 SHA256：
  `e4ab87add5a06d4d3ce0fa5b7f7fac6e52a384ab5e00e88135ec18524e2cbadd`
- artifact：`docs/superpowers/evidence/artifacts/utfpr_h4_root_cause_audit_v1.json`
- artifact SHA256：
  `ddd17c445b3ba5265a1796c8d25c52dd8389cd4d58a1683a5004088d81a0e3c6`
- artifact model hash：
  `0e043bc30809f7f671f926d037564c19821922d3ce14ccc4d7c8b40a78fa6d46`
- artifact result hash：
  `b82c0f1e6d120ae2add9130af0c18103ebe699d680e787a61e824be5818c1c70`

连续运行两次得到相同 artifact SHA256；测试同时拒绝任何 Set02/03/04/05 输入
路径以及带 `gt_` 或 `truth_` 字段的 observation/prediction。审计还解析两个已
哈希的冻结 `nis_pre_gate.json`，对主候选 scale=1 的 sample count、invalid
count、mean、P95 和 tail ratio 逐项核对；artifact 记录 H2/H3 均
`match=true`、`all_match=true`，相对和绝对容差均为 `1e-12`。

因此 H4 不继续扫描过程协方差倍率，也不放大 measurement covariance。唯一
可证伪假设为：在冻结主候选上使用已有恒加速度状态，可减少持续同号的纵向预测
滞后，同时不牺牲固定分母误差、mature 分层和不确定性一致性。

## 唯一 treatment

仅对冻结主候选：

```text
candidate_id = kalman_filtered_velocity_q0.20_zero
kalman_motion_model = constant_acceleration_existing_v1
low_process_noise = 0.20
velocity_initialization = zero
parallel_process_noise_multiplier = 1.0
```

固定规则：

- 每个 tracker 的唯一 factory 固定为：

  ```python
  ConstantAccelerationKalmanFilter2D(
      kalman_config_for_motion_profile(
          route_class(class_id).process_noise,
          low_process_noise=0.20,
          velocity_initialization="zero",
          parallel_process_noise_multiplier=1.0,
      )
  )
  ```

- `low_process_noise=0.20` 只替换 motion profile 为 `low` 时的 process noise；
  `high` 和默认 profile 继续由现有 factory 分别映射为 `4.0` 和 `0.5`，不得强制
  所有 class 使用 `q=0.20`。
- 复用 `ConstantAccelerationKalmanFilter2D`，状态为 `[x,y,vx,vy,ax,ay]`。
- 该类现有初始 covariance 固定为 `diag(10,10,10,10,4,4)`，不读取 config 的
  `initial_position_variance` 或 `initial_velocity_variance`；它也不在类内使用
  `velocity_initialization` 或 directional multiplier。`zero` 与 multiplier=1 是
  H4 接入边界，禁止实现时借此改变 CA 类内部语义。
- 现有 process Q 精确保持为
  `q * diag(dt^4/4, dt^4/4, dt^2, dt^2, max(dt,1e-3), max(dt,1e-3))`；
  不补交叉项、不改成 white-jerk Q。
- 使用该类现有 transition、初始 covariance、process Q 和 update 语义；H4 只接入
  离线 replay 与 pre-gate NIS，不借实验名义重写滤波器。
- H2 的 `0.01 m^2` measurement covariance floor 保持不变。
- 仅主候选使用 CA；其余 18 个候选保持 CV，候选总数仍为 19。
- 不运行其他 CA 的 q、初始化、初始加速度、Q、倍率或 gate 阈值。
- CA treatment 只允许 canonical covariance-aware Kalman；生产默认和外部 API
  继续使用 CV，不新增 `SpeedExperimentProfile`。
- replay 与 pre-gate NIS 必须选择同一 motion model。
- 速度不确定性继续只取状态 covariance 的 `[2:4,2:4]` velocity block；不得把
  acceleration covariance 混入位置差分或重复传播 lane affine。
- baseline、full 和五个非主 Kalman 候选必须保持各自 CV control 的点预测、
  uncertainty 与 pre-gate NIS 不变。
- 不使用 `LightweightIMMEstimator`；它依赖中心/未来梯度且没有当前 NIS 契约。

该 treatment 同时改变 CA 的均值状态、Q 和 velocity update 语义，所以论文中只能
称为“已有 CA 滤波处理”，不能把结果归因于纯粹的均值模型单因素。

## RED/GREEN 范围

1. 默认 CV 路径的候选级点预测、uncertainty 和 pre-gate NIS 与 H2 兼容；
   manifest/ledger 可因 H4 provenance 不同而变化。
2. CA 仅允许 `low_process_noise=0.20`、`zero`、multiplier=1 的冻结 canonical
   Kalman 主候选。
3. 非主候选、two-point、directional multiplier、非 canonical profile 使用 CA 时
   fail closed。
4. replay 与 pre-gate NIS 在同一合成恒加速度序列上使用相同 CA 状态语义。
5. CA lineage 保存 6x6 covariance，速度不确定性只读取 `[2:4,2:4]`。
6. 固定 measurement floor、真实 timestamp、19 候选和 72 事件分母不变。
7. manifest 明确记录 motion model、冻结主候选和 treatment contract hash。
8. 相同输入重复 replay 产生相同 prediction、NIS 和 provenance hash。

允许修改 `kalman.py`、`estimator.py`、`metric_replay.py`、`metric_nis.py`、Set01
runner 及其直接测试和版本化 YAML。不得修改生产 profile、Set03 runner、关联、
几何、FPS 或 lane affine。

## 冻结实验与判定

```text
data/tests/utfpr_set01_kalman_constant_acceleration_v1.yaml
data/outputs/evidence/utfpr/set01_kalman_constant_acceleration_v1/
```

仍运行 19 候选，但只有冻结主候选是 H4 treatment。晋级必须同时满足：

- 固定分母成功 72/72，coverage=1。
- 配对 MAE 与 RMSE 同时优于 baseline。
- 四个 60 秒 block 的 MAE/RMSE 均不退化。
- pre-gate NIS sample count=2161、invalid count=0。
- scale=1 的 NIS mean 在 `[1,3]`、P95 `<=5.99`、`NIS>9.21` 不超过
  21/2161 (`<=1%`)。
- lane 1 与 mature track-age 的成功率、MAE、RMSE 均不劣于 baseline。
- treatment 主候选的 prediction signature 必须不同于 H2；18 个 CV control 的
  point prediction signature、uncertainty signature 与 scale=1 pre-gate NIS
  candidate-slice canonical hash 必须分别与对应 H2 control 相同。manifest/ledger
  不参与控制候选字节一致性比较。

任一条件失败即判定 H4 不晋级，停止整个 CA 方向；不得调整 q、初始 acceleration、
Q、分母、门槛或扩展网格，Set03 继续关闭。只有全部条件通过，才能先冻结全部哈希，
再进行一次新的 Set03 controlled revalidation。
