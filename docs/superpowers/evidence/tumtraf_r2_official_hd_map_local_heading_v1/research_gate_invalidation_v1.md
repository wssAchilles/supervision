# TUMTraf R2 官方 HD Map 局部航向 v1 研究门禁作废说明

## 结论

`tumtraf_r2_official_hd_map_local_heading_v1` 在 Phase A 前作废，状态固定为
`invalidated_before_phase_a`。不得生成 geometry freeze receipt，不得运行相机预测，
不得读取动态 OpenLABEL、LiDAR 轨迹、reference speed、图像或实验结果。

本次复审只读取了钉位官方 dev-kit 的代码、`map.zip`、两份静态相机标定和仓库内
源码/科研合同。UTFPR Set03/Set02/Set04/Set05、TUMTraf 动态资产和 INFRA-3DRC
均未访问。

## Critical 1：官方标量角度插值不满足无向轴合同

预注册把官方 `heading` 当作 modulo-pi 的无向几何切线，但钉位
`src/map/hd_map.py` 先计算 `atan2` 角度，再直接执行标量重心插值
`sum(w_i * theta_i)`。该运算对 `theta -> theta + pi` 的等价表示不具有不变性，
后置 `lookup_histogram()` 无法恢复已经写入栅格的错误角度。

South1 官方 FOV 内存在以下纯静态反例：

```text
road_id = 3132600
lane_section = 0
lane_boundaries = 1/2
segment = 16
triangle = second
grid_point_s110_base_m = [1.65, 20.35]
vertex_heading_deg = [175.6839875, -177.5311250, 176.7126090]
barycentric_weight = [0.5710050, 0.2986946, 0.1303004]
official_scalar_interpolation_deg = 70.3145785
axial_mean_deg = -2.1601831
axial_error_deg = 72.4747617
```

三个顶点作为无向轴彼此仅相差约 6.8 度，不属于真实多 heading 状态。正确的轴向
参照计算为：

```text
theta_axial = 0.5 * atan2(sum(w_i * sin(2 * theta_i)),
                          sum(w_i * cos(2 * theta_i)))
```

钉位静态地图按官方 200 m/FOV section 过滤后，South1 的 5,030 个可见三角形中
有 20 个三角形的 centroid 标量插值与轴向均值相差超过 30 度；South2 的 8,594
个可见三角形中有 210 个，最大差异为 88.216 度。该审计不使用动态图像点，不能
判断实际事件是否落入这些三角形；但它足以否定当前合同对 heading 有效性的静态保证。

## Critical 2：provenance 可以由调用者绕过

现有 `LocalHeadingStaticContract` 可公开构造，`authorize_local_heading()` 只比较调用者
同时提供的 contract 和 receipt。调用者因此可以用任意自洽 hash 铸造 token。

`HeadingCandidate` 与 `LocalHeadingObservation` 同样可公开构造。即使 token 合法，调用者
仍可注入由 reference、LiDAR 或误差选择的 road、angle 和 ground point；当前速度核不能
证明输入来自钉位地图 resolver 和 GT-blind 相机投影。代码图确认这些函数目前只有合成
单元测试调用，没有 Phase A runner，因此尚未形成动态数据污染。

## 其他阻塞项

- `histogram_ordering=select_unique_max_or_reject` 与“任意第二 road hit 均拒绝”冲突，接受集合未冻结。
- `literature_review.md` 仍标记 pending，而预注册标记 approved；三项产物状态不一致。
- idea-to-code 矩阵缺少逐行来源分类、复用决定、数据兼容性和许可证结论。
- dev-kit 脚本为 MIT；`lane_samples.json`/数据集不能据此声明为 MIT，官方 README 另列
  CC BY-NC-ND 4.0。许可边界未澄清前不得复制或再分发地图 archive。
- 自定义累计坐标是离散近似；现有文献不直接证明它等于参考曲线弧长，且合同未冻结
  空间步长、曲率或近似误差界。

## 处置

- v1 的 `implementation_authorized`、`phase_a_authorized`、candidate run 和动态 reference
  访问均视为 `false`；原预注册中的实现批准由本作废凭据取代。
- 已有静态 helper 和测试仅保留为历史实现证据，不得接入 runner 或用于科研结论。
- 不修改 UTFPR retained winner；仍为 `interval_ols_stage_isolated`。
- 不运行 Set03，不打开 TUMTraf Phase A/B，不上传或改写原始地图/视频/OpenLABEL。
- 若以后采用轴向插值或分支不连续三角形拒绝，必须以新的版本化阶段重新完成
  `literature_review.md`、`idea_to_code_matrix.md` 和 `preregistration.yaml`；不得修改 v1
  后继续运行。

机器可读凭据：
`data/tests/tumtraf_r2_official_hd_map_local_heading_research_gate_invalidation_v1.json`。
