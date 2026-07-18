# TUMTraf R2 官方 HD Map 局部航向研究门禁

## 状态与读取边界

- 阶段 ID：`tumtraf_r2_official_hd_map_local_heading_v1`
- 审查日期：2026-07-19
- 当前状态：`research_gate_pending_spec_review`
- 本文件只读审查了论文元数据/摘要、官方开源代码和官方静态地图。未读取 TUMTraf 任何动态 OpenLABEL、LiDAR 轨迹、相机图像或实验结果。
- UTFPR Set03/Set02/Set04/Set05 、INFRA-3DRC 和 TUMTraf 外部结果不参与本门禁。

## 来源分级

### 同行评审论文

1. **Poggenhans et al., Lanelet2: A high-definition map framework for the future of automated driving**, ITSC 2018, DOI [10.1109/ITSC.2018.8569929](https://doi.org/10.1109/ITSC.2018.8569929).

   支持的主张：高清地图可以以车道级几何和拓扑表示道路。它支持“用车道局部几何定义运动坐标”，但不证明任意相机观测都能唯一匹配到车道。本审查访问了 DOI 元数据和公开索引，未完整读取论文 PDF。

2. **Hery et al., Map-based curvilinear coordinates for autonomous vehicles**, ITSC 2017, DOI [10.1109/ITSC.2017.8317775](https://doi.org/10.1109/ITSC.2017.8317775).

   支持的主张：沿地图车道曲线建立纵向/横向曲线坐标，可以避免把交叉口地图误读为单一全局轴。适用条件是车道曲线和位置匹配可重现。本审查未完整读取 PDF，不将论文中未确认的匹配参数引入本项目。

3. **Naumann et al., Lanelet2 for nuScenes: Enabling Spatial Semantic Relationships and Diverse Map-based Anchor Paths**, CVPRW 2023, DOI [10.1109/CVPRW59228.2023.00327](https://doi.org/10.1109/CVPRW59228.2023.00327).

   支持的主张：地图语义和多条可行路径可用于位置关联，多候选应被保留而不被静默消歧。本审查访问 DOI 元数据，未完整读取 PDF。

4. **Masi et al., Augmented Perception with Cooperative Roadside Vision Systems for Autonomous Driving in Complex Scenarios**, ITSC 2021, pp. 1140--1146, HAL [hal-03521341](https://hal.science/hal-03521341/document).

   全文可读。该工作用 HD-map 车道中心线与相机单应射建立共同 ENU 坐标，并在“车辆通常沿车道曲线行驶”的假设下用地图辅助 EKF 匹配。但其设备是桥上固定相机、GNSS/NTP 同步、10 Hz和 PPK-GNSS 真值，并且论文明确假设基础设施可信和车道遵从。它不支持把地图切线当作 TUMTraf 速度真值；本阶段保留多候选并在无法判断时 fail closed。

5. **Li et al., Estimating Localization Uncertainty Using Multi-hypothesis Map-Matching on High-Definition Road Maps**, ITSC 2017, DOI [10.1109/ITSC.2017.8317804](https://doi.org/10.1109/ITSC.2017.8317804), HAL [hal-01629119](https://hal.science/hal-01629119/document).

   全文可读。其核心是分叉/交叉口保留多个 map hypotheses，并以完整性概率约束返回集合，而不是任意选择一个切线；作者也列出车道变换、低质量车道标线和高曲率是失配来源。该结果直接支持本阶段的 tie/multiple-road rejection，而不是用误差结果选择候选。


6. **Schoepflin & Dailey, Dynamic camera calibration of roadside traffic management cameras for vehicle speed estimation**, IEEE TITS 2003, DOI [10.1109/TITS.2003.821213](https://doi.org/10.1109/TITS.2003.821213).

   支持的主张：路侧相机测速需要明确相机几何和道路测量关系。该工作不提供 TUMTraf 官方 HD Map 的局部航向，也不允许把其标定参数移植到当前交叉口。本审查访问 DOI 元数据，未完整读取 PDF。

7. **Kumar et al., A Semi-Automatic 2D Solution for Vehicle Speed Estimation from Monocular Videos**, CVPRW 2018, DOI [10.1109/CVPRW.2018.00026](https://doi.org/10.1109/CVPRW.2018.00026).

   公开摘要说明其使用图像矫正和场景特定尺度补偿；本审查未找到可核验作者官方代码，全文不可访问。它支持“测速必须是场景几何契约”，但不提供本阶段的 HD Map 候选解歧方法；不直接移植其尺度。

8. **Zimmer et al., TUMTraf Intersection Dataset: All You Need for Urban 3D Camera-LiDAR Roadside Perception**, ITSC 2023, DOI [10.1109/ITSC57777.2023.10422289](https://doi.org/10.1109/ITSC57777.2023.10422289).

   支持的主张：TUMTraf 提供交叉口场景中多模态路侧感知数据，可以用于独立外部评估。该论文不证明“一个全局纵轴”或“地图航向就是速度真值”。本审查访问 DOI 元数据，未完整读取 PDF。

9. **Zhang et al., High-Definition Maps: Comprehensive Survey, Challenges, and Future Perspectives**, IEEE Open Journal of Intelligent Transportation Systems 2023, DOI [10.1109/OJITS.2023.3295502](https://doi.org/10.1109/OJITS.2023.3295502).

   支持的主张：HD Map 是具有空间语义的多层地图，但地图覆盖、定位和动态匹配误差是独立的有效性条件。本审查访问 DOI 和公开元数据，未完整读取 PDF。

### 官方实现

1. **TUM Traffic Dataset dev-kit**, MIT licensed, pinned commit `efa1963dd64277ac9de9251e449bdc1f47e765b1`.

   - `src/map/hd_map.py` Git blob `6629a994a67efe01b911aa7ea05ccca579d545e3`, raw SHA256 `41030479d4199de3487fee15b7235098e561a8e20be3500e53cbf47a4225e7cc`.
   - `src/map/map.zip` Git blob `ac87c3c67d99b7c24e9194b2d884e6501e401cc7`, 6,802,813 bytes, raw SHA256 `08a90aee654aadcdca6b60e3876aaa55b1130d0502d92c1517ccec6b1497db91`.
   - ZIP 只有 `lane_samples.json`，CRC 测试通过，解压后 47,960,649 字节，SHA256 `c0bcee6c52a5e8256d89ac27fe30a03c8680c9e05752d7dd1e25a6995cce3ecd`.
   - 静态统计：368 roads、1,807 sections、12,768 lane polylines、229,345 samples。
   - `load_map_for_local_frame("s110_base", zero_plane=True)` 给出地图到本地坐标的可重现变换；`HeadingGridSet.lookup()` 可返回多个 heading；`lookup_histogram()` 按 road ID 保留候选并对相反数字化方向做分簇。
   - 官方代码含 3 个 `HEADING_OVERRIDES`，原注释仅为 `glitched lane line geometry`；本阶段将固定引用其代码版本，不将 override 当作参数搜索。
   - 固定版本的 `lookup()` 注释写“9-patch”，但 NumPy 的两个等长 advanced-index 数组实际配对取三个对角格，不是 3x3 全部格；必须用 golden test 锁定，不静默替换搜索策略。
   - 官方 `lane` 字段是车道边界序列，不是可直接作为行驶车道 ID 的标签；不将 `laneId` 的大整数顺序当作方向证据。
   - 固定 map.zip 不包含其对应 XODR 源文件；本阶段只信赖 pinned bytes 和官方实现，不声称已完成 XODR 独立溯源。
   - 该实现只能证明静态地图计算可重现，不能单独证明相机观测与车道的唯一匹配。

### 成熟实践与非正式材料

- 官方 dev-kit 只作为实现源；其他成熟实现如 Lanelet2 官方仓库采 BSD-3-Clause，不与 TUMTraf 原始数据许可混合。仓库当前将 TUMTraf 原始数据许可标为 `upstream_terms_unverified`，本阶段不作再分发授权声明，不修改原始资产。

## “论文思想 -> 数学假设”结论

1. 地图车道局部切线可作为路段坐标方向，但仅在车道候选唯一、地图覆盖连续、相机接触点在地面平面上时成立。
2. 交叉口的多 road/multiple heading 不是参数可调的噪声；必须作为几何不可识别状态拒绝。
3. 纵向速度只可使用相机时钟、GT-blind 地面接触点和固定静态地图；不能使用 reference speed、LiDAR lane、reference association 或误差。
4. 当地图方向反转时，只在连续定向可复现且速度取绝对值时允许整体反向；不能用真值决定符号。

**术语合同**：本阶段把官方 API 的 `heading` 解释为 lane-polyline 的无向几何切线角，不解释为有向 travel heading。官方 `Detection.pick_yaw` 将相差 pi 的方向视为同一轴向；因此任何方向性结论、车道行驶方向结论和基于真值的符号选择都被禁止。

## 已发现的静态实现风险

- 官方 `HeadingGridSet` 的默认 `max_cam_distance=200m`、AABB 角点 FOV 筛选和空可视集的 `concatenate([])` 异常都必须在适配器中显式转为可审计的 rejection；不得设默认轴。
- 官方车道样本中存在边界方向相反、退化三角形和局部 heading 跳变；另有单样本 polyline 会让 official renderer 断言失败。这些只能用固定的连续性/唯一性门禁测试，不能用真值或结果后修复。
- 如果没有足够的静态证据定义相机帧和道路坐标的同步，阶段在 geometry feasibility 结束，不打开动态资产。

## 兼容性与不可直接移植的内容

| 条件 | 文献/实现语义 | TUMTraf 适配判断 |
|---|---|---|
| 相机视角 | 路侧固定相机和地面投影是前提 | 只使用官方 south1/south2 标定；静态标定不足时停止 |
| 帧率/时钟 | 文献常假设固定帧率或同步时间 | 使用图像文件名的实际纳秒时间戳，不用 UTFPR FPS=30.15 |
| 真值 | 论文中的车速真值定义不统一 | TUMTraf 只称“由 LiDAR 标注轨迹导出的参考速度”，不称直接真值 |
| 协方差 | 所引用论文没有与 V2 `world_covariance_m2` 同义的证据 | 不将地图方向与协方差直接相加；不使用 UTFPR 的 NIS 阈值 |

## 唯一主假设与可证伪性

唯一正式主假设为：

> 在 TUMTraf R2 固定相机的 GT-blind 地面观测中，如果官方 HD Map 能为整个测量窗口提供唯一且连续的 road/heading 候选，则用该局部切线构造累积纵向坐标，并用冻结的 interval OLS 测速；如果候选不唯一、不连续或地图不覆盖，就拒绝而不补全。

可证伪条件：静态地图载入不可重现、任意测量窗口存在多 road/heading、任意源观测无地图覆盖、累积坐标没有有限斜率、或 Phase A 出现任何 reference 字段。任一条成立即冻结为几何不可行，不扩展参数。
