# TUMTraf R2 官方 HD Map 轴向插值 v2 文献与工程实践审查

## 1. 状态与边界

- 阶段 ID：`tumtraf_r2_official_hd_map_axial_interpolation_v2`
- 审查日期：2026-07-20
- 当前状态：`research_gate_pending_spec_review`
- 唯一研究范围：钉位官方静态地图在 South1/South2 固定 FOV 内的 modulo-pi
  axial barycentric renderer/lookup 可行性。
- 本阶段不实现相机投影、测速、association、Phase A 或 Phase B。
- 本审查未读取 TUMTraf 图像、视频、OpenLABEL、LiDAR 轨迹、reference、实验结果，
  也未读取 UTFPR Set03/Set02/Set04/Set05 或 INFRA-3DRC。

v1 已由
`data/tests/tumtraf_r2_official_hd_map_local_heading_research_gate_invalidation_v1.json`
作废。v2 改变 heading raster/interpolation 的数学表示，是独立理论阶段，不是 v1
补丁，也不得复用 v1 token 或 namespace。

## 2. 检索范围

### 2.1 数据源

- Crossref 与 OpenAlex DOI/元数据；
- JSS、HAL、Springer 和机构作者稿；
- TUM Traffic dev-kit、Lanelet2、SciPy、CircStat、pycircstat 与 CRAN 官方仓库/文档；
- 当前仓库代码图、严格配置 loader、preflight、v1 helper 与合成测试。

### 2.2 关键词

```text
axial data double angle circular statistics
weighted axial mean resultant length
orientation tensor unoriented line field
orientation interpolation S1 RP1
HD map multi-hypothesis map matching
Lanelet2 lane-level geometry
barycentric interpolation floating point gamma_n
```

优先检查 ITSC、ICIP 及同行评审期刊；未找到直接针对 TUMTraf 路侧相机 HD-map
轴向插值的 TPAMI/TITS/CVPR/ICCV/ECCV 公式。故只迁移可核验的轴数学，不迁移任何
阈值、相机参数、FPS、真值或协方差语义。

## 3. 同行评审论文

### 3.1 Berens 2009：p-axial 倍角与带权 resultant

- 分类：`peer_reviewed_paper`
- 来源：Philipp Berens, *CircStat: A MATLAB Toolbox for Circular Statistics*, Journal of
  Statistical Software 31(10), 2009。
- DOI：[10.18637/jss.v031.i10](https://doi.org/10.18637/jss.v031.i10)
- 访问程度：JSS 全文 PDF 和随文 source package 可读。
- 支持的主张：对 p-axial 数据执行 `theta -> p*theta mod 2*pi`，在变换尺度上计算
  mean resultant vector 后再除以 p。`circ_mean` 和 `circ_r` 支持非负权重，因此对
  `p=2` 可得到：

```text
z = sum_i(w_i * exp(2j*theta_i)) / sum_i(w_i)
theta_axial = 0.5 * arg(z)
R = abs(z)
```

- 适用边界：论文中的权重主要用于 binned incidences；该代数可用于非负 barycentric
  weights，但论文没有证明 HD-map triangle 的语义正确，也没有提供通用正阈值
  `R_min > 0`。
- 许可证：JSS 文章为 CC-BY；2009 随文软件为 GPL-2/GPL-3 或兼容许可。当前
  `circstat-matlab@302acc161d33bdb5c432243b946b178d88c361b8` 无仓库级 LICENSE。
  本项目只引用公式，不复制代码。

### 3.2 Landler et al. 2018：预知轴性后的倍角变换

- 分类：`peer_reviewed_paper`
- 来源：Landler, Ruxton, Malkemper, *Circular data in biology: advice for effectively
  implementing statistical procedures*, Behavioral Ecology and Sociobiology, 2018。
- DOI：[10.1007/s00265-018-2538-y](https://doi.org/10.1007/s00265-018-2538-y)
- 访问程度：Springer 全文 HTML 可读。
- 支持的主张：当二重轴对称是事前已知的数据语义时，可将角度乘 2 转换为普通圆周
  问题，再把结论映回原尺度。
- 适用边界：本文不涉及道路地图、重心插值或 TUMTraf；它不能提供 `R_min` 或覆盖率
  门槛。

### 3.3 Knutsson et al. 2011：无符号 orientation tensor

- 分类：`peer_reviewed_paper`
- 来源：Knutsson, Westin, Andersson, *Representing Local Structure Using Tensors II*,
  SCIA 2011。
- DOI：[10.1007/978-3-642-21227-7_51](https://doi.org/10.1007/978-3-642-21227-7_51)
- 访问程度：机构作者稿全文可读；Springer 出版文本不复制。
- 支持的主张：`u*u^T` 对 `u -> -u` 不变；非负加权 PSD tensor 的主特征向量表示
  无符号 orientation，eigen-gap 表示方向可识别程度。二维下它与
  `(cos(2*theta), sin(2*theta))` 等价。
- 适用边界：orientation tensor 不是 map-match 概率、位置协方差或速度不确定性。

### 3.4 Kass & Witkin 1987：orientation 不是 directed vector

- 分类：`peer_reviewed_paper`
- 来源：Michael Kass, Andrew Witkin, *Analyzing oriented patterns*, Computer Vision,
  Graphics, and Image Processing, 1987。
- DOI：[10.1016/0734-189X(87)90043-0](https://doi.org/10.1016/0734-189X(87)90043-0)
- 访问程度：元数据与摘要可核验，全文关闭。
- 支持的主张：line orientation 必须区别于 directed vector。
- 适用边界：摘要不足以支持本项目的具体插值、阈值或代码实现。

### 3.5 Chessel et al. 2006：仅作 directed S1 边界对照

- 分类：`peer_reviewed_paper`
- 来源：Chessel, Fablet, Cao, Kervrann, *Orientation Interpolation and Applications*,
  ICIP 2006。
- DOI：[10.1109/ICIP.2006.312605](https://doi.org/10.1109/ICIP.2006.312605)
- 作者全文：[HAL hal-02344272](https://hal.science/hal-02344272/document)
- 访问程度：作者全文可读。
- 支持的主张：普通标量角度插值不能代表圆周变量，应在正确空间中处理 orientation。
- 不支持的主张：该文定义 `theta in [0, 2*pi)` 和 directed `S1` 向量，不是
  modulo-pi `RP1`，也不使用倍角 lifting；不能单独作为 v2 轴向公式依据。

### 3.6 Li et al. 2017：多假设不得静默消歧

- 分类：`peer_reviewed_paper`
- 来源：Li, Bonnifait, Ibanez-Guzman, *Estimating localization uncertainty using
  multi-hypothesis map-matching on high-definition road maps*, ITSC 2017。
- DOI：[10.1109/ITSC.2017.8317804](https://doi.org/10.1109/ITSC.2017.8317804)
- 访问程度：HAL 作者全文可读。
- 支持的主张：交叉口/分支处应保留多 map hypotheses；不能因 hit count 或下游误差
  静默选择一个 road。
- 适用边界：其概率模型不迁移到本阶段；v2 只采用“多 road/结构 cluster 明确拒绝”。

### 3.7 Poggenhans et al. 2018：lane-level geometry 边界

- 分类：`peer_reviewed_paper`
- 来源：Poggenhans et al., *Lanelet2: A high-definition map framework for the future of
  automated driving*, ITSC 2018。
- DOI：[10.1109/ITSC.2018.8569929](https://doi.org/10.1109/ITSC.2018.8569929)
- 访问程度：论文元数据可核验；官方仓库可读。
- 支持的主张：HD map 可保存 lane-level geometry/topology。
- 不支持的主张：地图不保证相机点唯一 map match，也不证明地图切线是真实 travel
  heading 或速度真值。

## 4. 官方实现与公开 benchmark

### 4.1 TUM Traffic dev-kit

- 分类：`official_implementation`
- 仓库：[tum-traffic-dataset-dev-kit](https://github.com/tum-traffic-dataset/tum-traffic-dataset-dev-kit)
- 钉位 commit：`efa1963dd64277ac9de9251e449bdc1f47e765b1`
- 代码许可：MIT。
- 已核验静态输入（以下 hash 与 schema 计数继承自已经冻结的 v1 作废审计；v2
  研究门禁没有重新打开 map archive）：

```text
src/map/hd_map.py SHA256
  41030479d4199de3487fee15b7235098e561a8e20be3500e53cbf47a4225e7cc
src/map/map.zip SHA256
  08a90aee654aadcdca6b60e3876aaa55b1130d0502d92c1517ccec6b1497db91
lane_samples.json SHA256
  c0bcee6c52a5e8256d89ac27fe30a03c8680c9e05752d7dd1e25a6995cce3ecd
south1 calibration SHA256
  39aff2b1716e9bd22bbc6fcac94aadfd45144243e5860b47eb68aebb78dc8f1a
south2 calibration SHA256
  2de9d5f7a859e71448a05693a1666275206a04bdfe81eb6cc81dc3f3ddb0bab5
```

官方实现提供 `load_map_for_local_frame("s110_base", zero_plane=True)`、FOV section
过滤、triangle raster、heading overrides 和三对角 lookup。v2 保留钉位 transform、
0.1 m grid、200 m/FOV 过滤、JSON 顺序和 override 值，但不复用其
`sum(w_i*theta_i)` 标量插值或覆盖式 cell 写入。

钉位静态 schema 有 1,806 个有效 section、10,954 个稳定 strip key
`(road_id, lane_section_s, strip_index)`，均无重复。该 key 仅是 pinned bytes 内的
结构身份，不声明 lane、route 或 travel direction。

### 4.2 TUMTraf 数据集

- 分类：`public_benchmark`
- 论文：Zimmer et al., *TUMTraf Intersection Dataset*, ITSC 2023，DOI
  [10.1109/ITSC57777.2023.10422289](https://doi.org/10.1109/ITSC57777.2023.10422289)。
- 许可：官方 README 将 dev-kit scripts 标为 MIT，将 dataset 标为
  CC BY-NC-ND 4.0。`map.zip`/`lane_samples.json` 未被证明属于 MIT，按 dataset
  条款保守处理。
- 研究门禁阶段只复用 v1 作废凭据中已冻结的静态 hash 和计数。门禁批准后，独立的
  geometry-only preflight 才可在本机只读打开钉位静态 bytes 并冻结分母 inventory；
  不提交、上传、修改、移动或再分发 map archive，也不对外发布足以重建地图几何的
  派生 raster 或逐 cell 数据。

### 4.3 Lanelet2 官方仓库

- 分类：`official_implementation`
- 仓库：[Lanelet2](https://github.com/fzi-forschungszentrum-informatik/Lanelet2)
- 审查时 HEAD：`ae39c8d673264afac2339c4f0252df53a7ba82dd`
- 许可：BSD-3-Clause。
- 复用决定：不引入 Lanelet2 依赖；只引用其 lane-level geometry 边界。

## 5. 成熟工程实践

### 5.1 NumPy

- 分类：`mature_engineering_practice`
- 项目依赖：`numpy>=1.24`，Python 3.11 lock 为 2.4.6。
- 复用决定：使用现有 NumPy/stdlib 表达非负加权 tensor/double-angle 和静态数组；
  不增加依赖。
- 许可：BSD-3-Clause。

### 5.2 SciPy

- 分类：`mature_engineering_practice`
- 项目依赖：`scipy>=1.11`，Python 3.11 lock 为 1.17.1。
- 语义：`scipy.stats.circmean` 是无权重 directed mean；`directional_stats` 官方明确
  不适用于 axial data。
- 复用决定：不作为生产实现；最多在合成测试中对 doubled angles 提供数值交叉核验。
- 许可：BSD-3-Clause。

### 5.3 pycircstat 与 CRAN circular

- 分类：`mature_engineering_practice`
- pycircstat：仓库 [circstat/pycircstat](https://github.com/circstat/pycircstat)，审查时
  HEAD `bcfe6aa02b99ac590e6a79091f550c9ad79592e5`；PyPI 0.0.2，MIT，支持
  `axial_correction=2` 和权重，但未安装且发布陈旧。
- CRAN circular：0.5-2，GPL-2；weighted mean 是 directed mean，轴向仍需调用者倍角。
- 复用决定：均不引入、不复制；几行 NumPy/stdlib 公式已经覆盖本阶段需求。

### 5.4 Higham 浮点误差界的非适用边界

- 分类：`mature_engineering_practice`（权威数值分析专著）
- 来源：Nicholas J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
  SIAM, 2002，DOI [10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027)。
- 访问程度：官方元数据与有限预览可读，全文关闭。
- 支持的主张：在运算序列和误差模型已经逐项确定时，可用
  `gamma_n = n*u/(1-n*u)` 表达有限次 binary64 算术的保守舍入界。
- 适用边界：本阶段使用 `math.fsum`、`math.hypot` 和向量归一化，没有完成能够证明
  固定 `n=32` 的运算级误差预算，因此不把 `gamma_32` 或任何正数用作运行时阈值。
  v2 只在计算出的 `C == 0.0 and S == 0.0` 时拒绝；它只能识别“计算结果为零”，
  不能识别语义上的近歧义。任何正 `R_min` 都必须启动新的独立理论阶段。

## 6. 兼容性审计

| 条件 | 外部来源语义 | 本阶段决定 |
|---|---|---|
| 相机视角 | 方向统计论文不包含 South1/South2 路侧投影 | 只用官方静态 FOV/calibration 选择 section；不读图像 |
| FPS/时间 | 轴插值是静态空间运算 | 不使用 FPS 或 timestamp；不运行速度链 |
| 真值 | 文献任务真值定义不同 | 不读取 reference、LiDAR、truth、误差或结果 |
| 协方差 | resultant/eigen-gap 是 orientation coherence | 不等同或写入 `world_covariance_m2`、speed sigma 或 NIS |
| map matching | 多候选需保留 | 任意第二 road/结构 cluster 明确拒绝，不用 hit-count winner |
| 许可证 | code 与 dataset 条款不同 | 只实现公式；不复制受限源码或地图 bytes |

## 7. 只读结论

倍角/orientation-tensor 对无向轴有独立理论依据，足以启动一个新的静态 v2 门禁。
正式主假设必须只有一个，且不得设置 sensitivity 或可调 `R_min`。只在 binary64
计算结果满足 `C == 0.0 and S == 0.0` 时拒绝；该规则不声称检测近歧义，`R` 分布也
不得用于事后选择阈值。

v2 若通过，只能证明静态 renderer/lookup 在固定输入上表示不变、确定且 fail closed；
它不能授权 Phase A、相机投影、测速、association、动态 reference 或论文外部精度结论。
