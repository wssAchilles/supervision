# TUMTraf R2_S1 冻结 OLS 核心外部验证预注册

## 研究角色

本阶段只验证 UTFPR Set01 ledger 在访问外部结果前冻结的
`interval_ols_stage_isolated` 方法核心。由于 UTFPR 的逐车道 OOF affine、固定
`fps=30.15` 和 Set01 区间校准不具有跨数据集同义性，TUMTraf treatment 固定命名为：

```text
retained_method_core_identity_external_transform
```

它表示使用相同 ordinary interval OLS kernel，在 TUMTraf 官方 metric geometry 中采用
真实相机时间戳和 identity affine。它不是完整 UTFPR lane-calibrated pipeline 的原样复现。
外部结果不得改变 retained winner，不得使 H5 重新晋级，也不得触发新的 UTFPR Set03。

TUMTraf R2 的评价量只称为“由 LiDAR 标注三维轨迹导出的参考速度”，不称为直接 LiDAR
真值。R2_S1 为本次唯一允许的 subset；R0/R1 与 R2_S2/S3/S4 不进入本次运行。

## R2_S1 源工件冻结

严格配置在任何真实 R2_S1 数据读取前冻结以下来源身份。配置加载阶段只校验这些路径、
哈希和元数据字符串，不 `stat` 或打开原始数据及被忽略的历史输出。

```text
pilot config path                     data/tests/tumtraf_r2_s1_pilot.yaml
pilot config SHA256                   c66239e28d70ff18fed7e4c1707baf322907151b8d1041e486256612a2d04838
asset manifest path                   data/tests/thesis_datasets.yaml
asset manifest SHA256                 beb22b31d0bd8f25382edb98b3fbc7b112c3a011fe416726b26d769723e26031
asset id / name                       a9_dataset_r02_s01.zip
Drive file ID                         1mFAoJ9aSba3c9Q2w_WhGwhB5qPb3YP8Y
asset size                            841710200 bytes
Drive MD5                             ecf5821be5baf8845223c128803ceb0e
asset SHA256                          38ec70cb5efd12a948179dd7fb1595bf3328072666e0e671f90702bd5500eda5
asset role / split                    lidar_annotation_derived_reference / external_validation
expected extraction root              tumtraf/R2/R2_S1/a9_dataset_r02_s01
historical inventory manifest         data/outputs/evidence/tumtraf/r2_s1_reference_inventory_v3/manifest.json
historical manifest SHA256             9b31820ed68878c796e59bccc3fd3e86a54cb9fc7b0f23b8f387fc6caf6d7ec2
historical inventory hash              954cf6236cc6991a3812ab5c58cd08291b0b7b8ef78fa3100b26db8b2cd9cf4f
camera linkage audit                  data/outputs/evidence/tumtraf/r2_s1_camera_linkage_audit_v4.json
camera linkage audit SHA256           bbcacb53c615dbb4d64986a2c673173f6ef41518d9c10989efb850ebeac69072
```

这些 source artifacts 仅适用于 R2_S1。原始 ZIP、图像和 OpenLABEL 在本地与 Drive 均不得
覆盖、移动或删除；派生研究归档可新建、上传、下载和覆盖。

## 冻结 H5 交接

外部 runner 必须在任何 TUMTraf 像素或动态标注读取前验证以下锚点：

```text
H5 source commit                 b3177e0c02b75a87ebd80bc4bc501c1035c42b1c
H5 manifest SHA256              cf3daf71b27c4bfadf30b970eb22290411196450be676e88c83ef767f204831e
H5 ledger SHA256                b637d240f9aea4a4cc29aa3a0521a7791fe58d005058e0888c582cde0ef28886
H5 Drive receipt SHA256         81a1ada1438d69b28c7cbe6a74e0a1534cc0d8e80915a9edc0389fa471a885da
candidate namespace             utfpr_h5_interval_regression_v1
candidate grid hash             d99af01740d9cd127a2175689c9d59b8a4ba33febc06152acbe0614d697b07bf
promotion status                not_admitted
retained winner                 interval_ols_stage_isolated
retained winner contract hash   6fac6d9cf7d076dbc974c458c553693a15d1dc2c0b9f8a1d979b98cab2a83710
may trigger Set03               false
```

## 双相数据隔离

正式运行严格分成两个不可逆阶段。

### Phase A：camera-only prediction seal

1. 只读取相机图像、图像文件名真实纳秒时间戳和官方静态 camera-to-road geometry。
2. 使用冻结 detector、ByteTrack 和 GT-blind bottom-center contact point 生成相机轨迹。
3. 禁止读取或使用 LiDAR cuboid、center、UUID、track history、投影 bbox、reference speed
   或任何 reference association。
4. 道路平面和纵向单位向量必须来自官方静态坐标合同，并在 prediction 前冻结和哈希；
   不得从 LiDAR 轨迹或误差结果推导。如果官方资产不能确定平面与方向，停止在 feasibility。
   静态投影同时冻结 `cond(K) <= 1e6`、归一化 ray-plane incidence cosine `>=0.01`
   和 camera-to-road intersection distance `<=300m`；失败点不得进入 OLS。
5. 冻结以下 ordinary OLS kernel；可输出每个完整相机轨迹的 GT-blind diagnostic，但不得把
   完整轨迹 diagnostic 冒充同窗外部预测：

   ```text
   z_i = u_camera^T p_i
   t_i = (image_timestamp_ns_i - origin_ns) / 1e9
   raw_speed_kmh = 3.6 * abs(OLS_slope(t_i, z_i))
   final_speed_kmh = raw_speed_kmh
   ```

   同窗预测的结构门槛冻结为 `min_samples=8`、`min_span_s=0.4`、
   `min_frame_coverage=0.5`、`max_source_frame_gap=20`。帧覆盖率和缺口必须使用
   prediction seal 中的真实 source `frame_index`，成功、拒绝和实际支持范围由
   sealed track 自动派生，不得由 Phase B 调用参数指定。

6. 不应用 UTFPR lane affine、point calibration、P50/P90 multiplier、固定 FPS 或 truth refit。
7. 发布不含 reference 字段的 observation cache、tracker trajectories 和 manifest，并冻结
   `camera_manifest_hash`、`geometry_hash`、`observation_cache_hash`、`track_hash` 与
   `prediction_kernel_hash`。

只有 Phase A 的 no-replace prediction seal 通过验证后，Phase B 才可读取 reference。

### Phase B：association 与 evaluation

1. 打开冻结 R2_S1 reference inventory 和动态 LiDAR 标注。
2. 一对一关联只使用时间重叠和空间兼容性，禁止使用 reference speed；关联表保留
   unmatched、ambiguous、rejected 和 failed 行，并独立哈希。
3. 关联表冻结后，reference 的 `start/end timestamp` 只用于切片已封存的 camera trajectory；
   在该窗口内执行 Phase A 已冻结的 OLS kernel。禁止用 reference speed、lane 或误差改变
   camera observations、窗口门槛或 estimator。
4. camera/reference 时钟转换必须由预先冻结并哈希的同步合同完成；prediction 与 reference
   分别记录请求窗口、实际首尾 source timestamp、sample span 和 window coverage，不得把
   camera clock 的边界静默当作 LiDAR clock 边界。
5. 用与相机 predictor 相同的冻结 road plane、纵向单位向量和真实时间窗，在 reference 侧
   独立计算 longitudinal OLS reference；现有三维 path-magnitude inventory 只作为来源审计，
   不直接与一维纵向 camera OLS 比较。
6. 每个 camera stream 独立报告，不将同一 LiDAR segment 在两路相机中重复 pooled；可报告
   两相机 macro 作为 secondary diagnostic。
7. 每路相机确定性人工审计 10 个关联，报告实际 `x/n` 和 Wilson 95% 区间；重复性错误使
   对应运行作废。

## 固定分母与指标

每个 camera stream 的固定分母 `N_ref` 是通过既有 R2 reference quality gate、且被官方
静态几何判定为该相机可评价的 reference-longitudinal events。检测或关联失败不得缩小分母。

```text
N_ref = N_associated + N_unmatched + N_ambiguous
N_associated = N_point_success + N_rejected + N_failed
association coverage = N_associated / N_ref
fixed-denominator point coverage = N_point_success / N_ref
```

点成功 cohort 报告 MAE、RMSE、Median AE、P95 AE 和 signed bias，同时始终显示固定分母。
按车辆类别及预注册 duration strata `<=1s`、`(1s,2s]`、`>2s` 分层；不根据结果增加阈值。
使用完整 60 秒时间块执行
10,000 次、seed 0 cluster bootstrap；少于 4 个非空块时 CI 为 unavailable。

Set01 retained OLS 的正式区间校准失败，因此 TUMTraf 不报告正式 P50/P90，不在 R2 拟合
multiplier、affine 或 residual scale。`within_track_speed_sigma_mps` 仅是轨迹内离散度诊断，
不得作为独立真值方差、NIS 权重或筛选条件。

## 晋级与停止

- 每相机 `N_point_success >= 30` 才允许称为外部点误差验证；否则只报告 feasibility 和覆盖。
- prediction seal、输入哈希、官方几何或关联审计任一失败时停止，不输出性能结论。
- 数值性能不佳时保存为外部负结果，不改参数、不换候选、不重新晋级 H5。
- 不与 UTFPR 合并 MAE；不读取 UTFPR Set02/04/05，也不运行新的 Set03。
- 如果 OLS 核心在外部数据失败，retained winner 的 Set01 选择保持不变，仅收窄泛化结论。

## Drive 权限边界

原始 TUMTraf ZIP、图像和 OpenLABEL JSON 在本地与 Drive 均为不可变输入：不得覆盖、移动、
重命名、修改或删除。允许在独立研究归档目录中新建、上传、下载和覆盖版本化派生产物，
包括 prediction seal、evaluation 输出、ZIP、SHA256 sidecar 与 receipt。归档复验必须重新下载
到新临时路径并核验 size、Drive MD5 和 SHA256。
