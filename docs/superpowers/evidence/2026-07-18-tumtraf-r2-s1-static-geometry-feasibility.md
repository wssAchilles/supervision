# TUMTraf R2_S1 官方静态几何可行性审计

## 结论

当前预注册的 TUMTraf Phase A 不获授权。官方 dev-kit 足以支持
`s110_base` 坐标系中的 `z=0` 地面平面和两路相机投影，但没有定义适用于 S110
交叉口所有车辆的单一全局道路纵向轴。按预注册规则，本阶段停止在 feasibility，
不得打开动态 reference 来推导方向，也不得发布有效的 geometry freeze receipt。

机器可读结论位于：
`data/tests/tumtraf_r2_s1_static_geometry_feasibility_v1.json`。

## 只读官方证据

审查对象是官方仓库 `tum-traffic-dataset/tum-traffic-dataset-dev-kit`，固定到
commit `efa1963dd64277ac9de9251e449bdc1f47e765b1`。仓库 LICENSE 为 MIT，固定 blob
`be589228aaeefc03c864cb568f344b94f54e2a6c`；该许可记录仅适用于引用和复用官方
dev-kit 静态实现，不改变原始 TUMTraf 数据的不可变约束。

| 官方文件 | Blob SHA | 可核验结论 |
| --- | --- | --- |
| `src/utils/perspective.py` | `134b6f8619623d8fcb67dc32bce1cd491c55e50f` | `project_to_ground()` 默认与 `ground_plane_height=0` 求交 |
| `src/utils/transformation.py` | `3479d2b189e0f2e1c99c8b5c5855643228acbfb7` | LiDAR 点转到 `s110_base` 后显式设为 `z=0` |
| `src/map/hd_map.py` | `6629a994a67efe01b911aa7ea05ccca579d545e3` | 地图按位置和 road ID 提供 heading；交汇处允许多个 heading 候选 |
| `calib/s110_camera_basler_south1_8mm.json` | `08fe0ec9e8303c3510f3b232f3b91765a7a143f6` | 提供 south1 相机内外参与投影矩阵 |
| `calib/s110_camera_basler_south2_8mm.json` | `0eb86ee9e1d7bc5aaecad7a5f39506046f2051dc` | 提供 south2 相机内外参与投影矩阵 |

`hd_map.py` 的 `HeadingGridSet` 会为不同 road 分别渲染 heading，并在同一位置保留
多个候选方向。这与“一个官方全局纵向单位向量”不是同一合同。直接采用 `[1,0,0]`
或 `[0,1,0]` 会把坐标轴误写成道路纵轴，因此不被本审计接受。

## 数据隔离

本审计只读取官方静态仓库代码和标定元数据。没有打开或解析 R2_S1 动态 OpenLABEL、
LiDAR 点云、相机图像、参考速度或实验结果。原始 ZIP 与已解压原始资产均未修改、
覆盖、移动、重命名或删除。

## 协议后果

- `road_plane = (normal=[0,0,1], offset=0)` 可被官方静态实现支持。
- `longitudinal_axis` 保持 `null`，因此不得生成有效的 Phase A geometry receipt。
- Phase A camera prediction seal 和 Phase B association/evaluation 均不得开始。
- 不得从动态 LiDAR 轨迹、reference speed 或外部误差反推纵向方向。
- 若后续采用官方 HD map 的 lane/route-specific heading，它属于新算法假设，必须先按
  `2026-07-18-algorithm-stage-research-gate.md` 生成文献审查、思想到代码矩阵和预注册。

该停止结论不改变 UTFPR Set01 retained winner，也不触发新的 UTFPR Set03。
