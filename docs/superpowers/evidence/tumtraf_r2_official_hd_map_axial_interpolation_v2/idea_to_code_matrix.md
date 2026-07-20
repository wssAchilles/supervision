# TUMTraf R2 轴向插值 v2：论文思想到现有代码矩阵

## 阶段边界

阶段 `tumtraf_r2_official_hd_map_axial_interpolation_v2` 只验证官方静态 map 的
axial renderer/lookup。它不运行 Phase A/B，不读取动态数据，不改变 UTFPR retained
winner，也不修补已作废的 v1 namespace。

| 来源分类 | 论文/工程思想 | 数学假设 | 当前代码位置 | 复用决定 | 静态可证伪实验 | 数据兼容性 | 许可证结论 | 主要风险 |
|---|---|---|---|---|---|---|---|---|
| `peer_reviewed_paper` | Berens 2009 p-axial 变换与 weighted resultant | `theta == theta+pi`；先把有限非零 segment 归一化为 unit `u`，再令 `q=(u_x²-u_y²,2u_xu_y)`；非负有限权重和大于零 | v1 `local_heading.py` 只有插值后 angle，没有 axial kernel | 新增最小纯函数；不复制 CircStat | 对三顶点 unit axis 执行全部 8 种独立 `u->-u` 符号翻转；规范 signed zero 后 `q`、输出 doubled axis 和 `R` 的 binary64 bytes 必须完全相同；正交等权的计算零显式拒绝 | 与相机/FPS/真值无关；只迁移轴数学 | 文章 CC-BY；随文代码 GPL-2/3，公式重写、不复制代码 | Berens 不证明 HD-map triangle 语义，也不给正 `R_min`；精确零规则不能识别近歧义 |
| `peer_reviewed_paper` | Knutsson et al. orientation tensor | `T=sum(w*u*u^T)/sum(w)` 为 PSD；最大特征轴唯一当 eigen-gap 非零 | 当前仓库无 tensor/resultant 实现 | orientation tensor 只作独立测试 oracle；生产用等价 2D doubled vector | doubled-vector axis/R 与 `numpy.linalg.eigh(T)` 一致；整体 `u->-u` 不变 | `R` 不是位置/速度协方差 | 只引用公式，不复制出版文本 | extrinsic/chordal mean 不能称 intrinsic/geodesic mean |
| `peer_reviewed_paper` | Chessel directed S1 orientation interpolation | directed angle 属于 S1，不允许普通线性标量插值 | 官方 dev-kit 当前用 scalar `sum(w*theta)` | 仅作错误空间边界对照，不复用算法 | v1 静态反例必须由 v2 修正；不得把 S1 AMLE 当 RP1 证明 | 论文不包含 TUMTraf 相机/地图 | HAL 作者全文只引用 | directed S1 与无向 RP1 混淆会产生错误论证 |
| `peer_reviewed_paper` | Li et al. multi-hypothesis map matching | road/结构候选唯一性先于 heading 聚合 | v1 `_selected_candidates()` 拒绝第二 road，但官方 histogram 又允许 unique-max 语义 | 固定为任意第二 road 或第二结构 cluster 拒绝；不按 hits 选择 | high-hit road + low-hit road、tie、多 strip、空 coverage 均拒绝 | 不读取 LiDAR/reference 来消歧 | HAL/IEEE 只引用思想 | `R` 高不能覆盖第二 road，也不是 map-match 概率 |
| `official_implementation` | TUM dev-kit transform/FOV/triangle/override/三对角 lookup | 钉位 bytes、JSON 顺序、0.1 m grid、200 m/FOV、bounding extent、`w1/w2/w3>=0` inside predicate 和 override 固定 | 无本地官方 map adapter；v1 只接收 caller-supplied candidates | 先生成独立 geometry-only triangle/raw/occupied/lookup inventory，再让 renderer 消费冻结 row IDs；替换 scalar angle raster 和覆盖式写入；不复制地图 | 固定 5,030/8,594 可见 triangle；逐相机 inventory count/hash、CRC/hash/count、outside-triangle、退化 triangle、overlap collision、clamped stencil 去重 | 只读 static map/calibration；无图像/动态标签 | scripts MIT；map archive 按 CC BY-NC-ND 保守处理且不再分发，派生逐 cell 几何不对外发布 | pinned implementation 本身不是 heading 正确性证明；inventory 若由 renderer 自己决定会形成循环分母 |
| `official_implementation` | Lanelet2 lane-level geometry | 地图保存几何/拓扑但不保证唯一定位 | 本阶段不用 Lanelet2 | 不新增依赖，只引用边界 | 不允许把 strip key 宣称为 lane/route/travel direction | 无参数可迁移 | BSD-3-Clause | 结构 identity 被误解为语义 lane |
| `mature_engineering_practice` | NumPy/stdlib 加权和与 binary64 | 输入有限、权重非负；仅 `C==0 and S==0` 表示计算零；没有正 coherence 阈值 | NumPy 已安装；Python 3.11 锁定 | 直接使用现有依赖；不新增包；不使用未经逐项证明的 `gamma_32` | 非有限、负权重、零权重和、计算零、`R_raw>1` 诊断钳制、置换和重复运行测试 | 静态计算，不进入 speed sigma | NumPy BSD-3-Clause | 精确零不能识别近歧义；平台 libm 差异需 manifest 记录，不可夸大跨平台 byte identity |
| `mature_engineering_practice` | SciPy circular mean | directed mean 可在 doubled angle 上作测试 oracle，但无权重/resultant | SciPy 已安装 | 仅合成测试交叉核验，不用于 renderer | 简单等权 doubled-angle 与 SciPy 一致 | 不直接对原始轴角调用 | BSD-3-Clause | resultant 为零时 SciPy 返回值未定义，必须先 fail closed |
| `mature_engineering_practice` | strict config/preflight provenance | 输入路径、bytes、hash 和 schema 必须由 loader 绑定 | `contracts.py:280-363` 与 `preflight.py:163-333`；v1 public contract 已作废 | 新 v2 strict loader/opaque static token；不复用 v1 token，不接受 caller-supplied road/angle/weight | 直接 dataclass、未知字段、symlink、hash drift、v1 token 全部拒绝 | 在任何静态 map open 前先验证版本化 config；动态路径永不打开 | 项目自有代码 | 若纯函数与 adapter 边界混淆，仍可注入 reference-derived input |
| `public_benchmark` | TUMTraf 仅作冻结后外部验证 | v2 static feasibility 不等于速度外部验证 | retained winner 已冻结为 `interval_ols_stage_isolated` | 本阶段不接 OLS、projection、association 或 evaluation runner | manifest 必须声明所有动态授权为 false | 不读取图像/OpenLABEL/LiDAR/reference/results | dataset CC BY-NC-ND 4.0 | 静态成功被误写成跨数据集精度结论 |

## 最小实现边界

- 新模块只包含 v2 轴向插值/静态 renderer 审计；不改 v1 helper、不改生产 profile。
- 使用原始 lane segment unit vector 的 `u*u^T`/double-angle 表示，避免先生成可分支的
  scalar angle；三条官方 override 以钉位常量生成固定 doubled vector。
- renderer 保存原始 `(road_id, lane_section_s, strip_index, triangle_index, grid_cell)`
  provenance；不得覆盖已有 cell contribution。
- renderer 不得自建评估分母；先由 geometry-only preflight 冻结逐相机 triangle、bounding-grid
  raw row、inside-triangle occupied cell 与 lookup stencil inventory，再消费其 row IDs。
- lookup 先检查 road 和结构 cluster 唯一，再对唯一 cell axes 做等权 axial mean；不使用
  hit-count winner、角阈值 cluster 或 scalar fallback。
- 本阶段不得实现 ground projection、speed、uncertainty、association、Phase A/B 或 Drive
  原始资产归档。

## RED 测试清单

1. v1 反例当前 scalar 输出 `70.3145785 deg`，而 v2 应输出轴等价于
   `-2.1601831 deg`。
2. 同一 triangle 三个 unit vertex axes 的 8 种独立 `u->-u` 符号翻转，在规范 signed zero
   后必须得到逐字节相同的 `q`、输出 doubled axis 与 `R`；不使用三角函数参数归约测试替代该合同。
3. 正交轴等权、负权重、零权重和、非有限值和退化 triangle 必须 fail closed。
4. 任意第二 road 必须先进入 `multiple_roads`，同一 road 的第二结构 cluster 才进入
   `multiple_structural_clusters`；仅在唯一 road/cluster 内检查同 cell 非同一 contribution
   的 `overlap_collision`，不能依赖 set/文件遍历顺序。
5. geometry-only inventory 必须独立冻结每个 camera 的 row count/hash；即使所有 heading
   计算都失败，分母也不能缩小，且每个 camera 至少一个 valid lookup 才能 admitted。
6. 固定 South1/South2 静态输入重复运行 manifest bytes/hash 必须一致。
