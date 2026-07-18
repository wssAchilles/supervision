# UTFPR H6 物理正比例 OOF 校准文献审查

## 门禁结论

本文件是新算法阶段 `utfpr_h6_physical_positive_scale_oof_v1` 的只读文献与实践审查。
它先于 H6 代码、H6 Set01 结果和任何后续完整方法的 Set03 决策产生。

唯一允许进入后续预注册的主假设为：

```text
h6_physical_positive_scale_oof_v1
```

该假设保持 `interval_ols_stage_isolated` 的物理窗口、纵向 OLS 原始速度和固定 72
事件不变，只把逐 lane OOF 点校准限制为严格正比例、零截距映射：

```text
final_speed_i = a_lane(i) * raw_speed_i
a_lane > 0
b_lane = 0
```

H5 已冻结为 `not_admitted`，不得使用 H6 规则重新判定 H5，也不得覆盖 H5 manifest、
ledger 或输出。HAC 只改变 OLS slope uncertainty，不能解决 H5/OLS inner OOF 在 D2
出现的负 `final_speed`，因此顺延为独立 H7 候选。对 unconstrained affine 的 inner
signed prediction 使用绝对残差、再在部署边界投影为非负的路线具有一般数学依据，
但若本阶段采用会直接改变已见 H5 `invalid_oof_speed` 的失败语义，故路线 C 本轮拒绝。

本阶段只允许 UTFPR Set01。Set03、Set02/04/05、TUMTraf 和 INFRA-3DRC 不得用于
候选生成、实现调试、门槛选择或反向改变结论。

## 当前证据边界

H5 Set01 已冻结以下事实：

- 固定队列为 `101 -> 78 -> 72`；
- `interval_ols_stage_isolated` 为 retained winner，点结果为 72/72；
- H5 WLS 为 `not_admitted`，不运行 H5 Set03；
- WLS 与 OLS 的区间校准均因 outer D2 inner OOF lane-1 affine 对低速事件产生负
  `final_speed` 而失败；
- 负速度没有被裁剪、取绝对值、回退或从固定分母中删除。

这些事实只能说明现有 unconstrained affine 的支持边界失败，不能单独证明零截距模型
正确。H6 必须作为新假设重新预注册和证伪，不能被写成 H5 修复或 H5 补跑。

## 来源分级与访问审计

### 同行评审论文与权威专著

| 来源 | 年份 | 可核验 URL | 全文访问状态 | 许可证/使用边界 | 本阶段可支持的主张 |
| --- | ---: | --- | --- | --- | --- |
| Criminisi, Reid, Zisserman, *Single View Metrology*, IJCV | 2000 | [DOI](https://doi.org/10.1023/A:1026598000963) | Crossref 元数据已核验；本轮未完整审读全文 | Springer 出版内容，未核验可复用代码许可证；只引用思想，不复制材料 | 单视图平面度量需要几何参考恢复尺度；支持“尺度是物理校准量”，不直接支持逐 lane 后校准 |
| Dubská, Herout, Sochor, *Automatic Camera Calibration for Traffic Understanding*, BMVC | 2014 | [DOI](https://doi.org/10.5244/C.28.42) | 元数据与公开摘要入口已核验；全文实现细节未完整审读 | BMVA 出版条款未在本轮核验；不复制实现 | 交通单目测速依赖相机几何与度量尺度；不直接证明零截距或逐 lane 模型 |
| Sochor et al., *Comprehensive Data Set for Automatic Single Camera Visual Speed Measurement*, IEEE TITS | 2019 | [DOI](https://doi.org/10.1109/TITS.2018.2825609), [作者预印本](https://arxiv.org/abs/1702.06441) | 摘要和公开预印本地址已核验；本轮未逐页复核全文 | IEEE VOR 受 IEEE 条款约束；作者预印本仅用于阅读引用 | 相机标定是单目测速的重要误差源；其相机、道路和真值定义不能直接提供 UTFPR 参数 |
| Eisenhauer, *Regression through the Origin*, Teaching Statistics | 2003 | [DOI](https://doi.org/10.1111/1467-9639.00136) | Crossref 摘要已访问；全文未完整审读 | Wiley 出版内容；只引用统计条件 | 只有理论零点成立时才适合过原点回归；同时提醒不能仅因拟合结果方便而删除截距 |
| Lawson, Hanson, *Solving Least Squares Problems* | 1995 | [DOI](https://doi.org/10.1137/1.9781611971217) | 元数据和 SciPy 引用已核验；本轮未完整审读专著 | SIAM 出版内容；不复制书中代码 | 非负最小二乘的标准约束框架；本项目一维问题可直接使用闭式解 |
| Bro, De Jong, *A Fast Non-negativity-constrained Least Squares Algorithm*, Journal of Chemometrics | 1997 | [DOI](https://doi.org/10.1002/(SICI)1099-128X(199709/10)11:5%3C393::AID-CEM483%3E3.0.CO;2-L) | 元数据已核验；全文未完整审读 | Wiley 出版内容；不复制实现 | 正系数约束具有成熟数值算法，但不能替代项目对物理零点的论证 |
| Newey, West, *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix*, Econometrica | 1987 | [DOI](https://doi.org/10.2307/1913610) | 元数据已核验；JSTOR 全文未访问；公式语义由 `sandwich` 文档交叉核验 | 论文内容不复制；仅用于 H7 理论审查 | HAC 可在异方差和短程自相关下修正 OLS covariance；不改变 OLS slope |
| Andrews, *Heteroskedasticity and Autocorrelation Consistent Covariance Matrix Estimation*, Econometrica | 1991 | [DOI](https://doi.org/10.2307/2938229) | 元数据已核验；JSTOR 全文未访问；官方实践文档已交叉核验 | 同上 | 核与带宽定义的 HAC 框架；依赖渐近、时间顺序和短记忆条件 |
| Newey, West, *Automatic Lag Selection in Covariance Matrix Estimation*, Review of Economic Studies | 1994 | [DOI](https://doi.org/10.2307/2297912) | 元数据及作者维护实现说明已核验；本轮未完整审读全文 | 同上 | 为 H7 提供 GT-blind 自动 lag 理论来源，不是 H6 正比例校准依据 |
| Lei et al., *Distribution-Free Predictive Inference for Regression*, JASA | 2018 | [DOI](https://doi.org/10.1080/01621459.2017.1307116) | 元数据和作者复现仓库说明已核验；本轮未完整审读出版全文 | 作者仓库 README 未确认明确许可证，禁止复制源码 | 绝对残差是标准 conformal regression score；其保证依赖交换性，不能直接覆盖本项目时间块依赖 |
| Chernozhukov, Wüthrich, Zhu, *Exact and Robust Conformal Inference Methods for Predictive Machine Learning with Dependent Data*, COLT/PMLR | 2018 | [PMLR](https://proceedings.mlr.press/v75/chernozhukov18a.html) | 论文页面、摘要和 PDF 入口可访问；本轮未逐页审读 PDF | PMLR 页面可公开阅读；未发现并核验作者官方实现许可证 | block permutation 可处理时间依赖，但本项目只有 4 个完整时间块，不足以据此宣称严格 group-level P90 coverage |
| Bauschke, Combettes, *Convex Analysis and Monotone Operator Theory in Hilbert Spaces* | 2017 | [DOI](https://doi.org/10.1007/978-3-319-48311-5) | 元数据已核验；本轮未完整审读专著 | Springer 出版内容；不复制材料 | 投影到已知非负凸集不会增加到非负 truth 的欧氏距离；支持路线 C 的一般边界事实，不足以重判 H5 |

### 官方实现

| 实现 | 状态与许可证 | 可复用边界 |
| --- | --- | --- |
| [SciPy `optimize.nnls`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.nnls.html) | SciPy 官方实现；BSD-3-Clause；文档引用 Lawson-Hanson | 当前项目已依赖 SciPy，但一维正比例拟合有闭式解，不应增加通用求解器路径；可作为合成 golden oracle |
| [`sandwich::NeweyWest`](https://sandwich.r-forge.r-project.org/reference/NeweyWest.html) | Zeileis/Lumley 维护；GPL-2/3 | 只作为 H7 公式和数值 oracle；不得把 GPL 源码复制进项目 |
| [statsmodels `cov_hac`](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html) | statsmodels 官方文档；BSD-3-Clause | 文档明确假设连续等间隔时间，且备注部分修正验证有限；不得在缺帧事件上无审计照搬 |
| [ryantibs/conformal](https://github.com/ryantibs/conformal) | 论文作者维护的 R 复现仓库；README 未确认明确许可证 | 只核验方法与复现入口，不复制源码 |
| [yromano/cqr](https://github.com/yromano/cqr) | 论文作者官方 Python 实现；MIT | 可核验 conformal score/coverage 实践；CQR 不是本阶段候选 |

### 成熟实践与非正式材料

- [MAPIE](https://github.com/scikit-learn-contrib/MAPIE) 是 BSD-3-Clause 的成熟 Python
  conformal 工具，但不是本阶段论文作者官方实现，且项目当前未依赖它；不得为一个绝对
  残差顺序统计量新增依赖。
- 未使用博客、媒体文章或未审稿教程支持 H6 主张。
- 本轮未找到同行评审论文直接规定“对单一平面单应结果进行逐 lane、正比例、零截距
  速度后校准”。H6 的证据链是“单视图尺度的乘法物理语义 + 已知零点下过原点回归 +
  正系数约束”的组合。论文必须把逐 lane 项称为 `working calibration`，不能称为
  单应几何定理或标定精度证明。

## 三条路线的适用性审查

### A：HAC 只替换 OLS slope uncertainty

对 `x_i=[1,t_i]^T`、OLS residual `e_i` 和 estimating function
`psi_i=x_i*e_i`，Newey-West/Andrews HAC 估计 score 的 long-run covariance，
再形成 OLS coefficient sandwich covariance。它不会改变 OLS slope、raw speed、
OOF affine 参数或 `final_speed`。

因此路线 A 有独立且权威的统计依据，但不能消除 D2 的负 `final_speed`，也不能让
现有 22 个 point/calibration failure 自动变为可用。UTFPR 每事件最少只有 8 个观测，
结构协议还允许 source-frame gap 达 20；经典 HAC 的渐近和等间隔条件不能预设成立。
该路线顺延 H7，并须先进行只读取 Set01 source frame/timestamp 的 GT-blind 等间隔与
样本长度 feasibility audit。若不满足，不得压缩缺帧时间索引或搜索 lag/kernel。

### B：逐 lane 正比例零截距 OOF 校准

若 raw speed 与 truth speed 的剩余差异代表度量尺度，则物理零点要求
`raw_speed=0 -> final_speed=0`，正尺度要求 `a_lane>0`。对一个 outer/inner training
fold 和一个冻结 lane，唯一闭式拟合为：

```text
a_lane = sum(raw_speed_i * gt_speed_i) / sum(raw_speed_i^2)
b_lane = 0
```

分母必须有限且大于 0，解必须有限且严格大于 0；否则 fold 失败。禁止把非正解裁为
0，禁止增加 epsilon、shrinkage、truth-lane fallback、全局 fallback 或候选网格。

该模型直接保证正 raw speed 得到正 final speed，且只有一个可解释尺度参数。其关键
反例是实际残差可能包含加性检测偏差、局部非平面道路误差或时间相关漂移；零截距约束
可能使所有 block 的点误差变差。因此它是可证伪 working hypothesis，而不是必然改进。

路线 B 通过 Gate F0，作为 H6 唯一主假设。它只能在新的 H6 namespace 和 no-replace
输出中运行；H5 继续保持负结果。

### C：inner signed affine、绝对残差 score、部署时非负投影

对于非负 truth `y` 和任意 signed prediction `f`，投影
`g=max(0,f)` 满足 `|y-g| <= |y-f|`。使用 `|y-f|` 作为 empirical/conformal score
具有独立的一般理论依据；如果先形成 signed interval 再与 `[0,+inf)` 相交，在 truth
确实非负时不会降低 coverage。

但当前 H5 预注册明确把 `final_speed<0` 定义为 `invalid_oof_speed`，并把这些事件计入
固定分母失败。看到 D2 后将其改为 signed inner success 或部署投影，会改变已经冻结的
H5 失败规则和训练/评估输出合同。它不能作为 H5 补救，也不与 B 同时进入 H6。
因此路线 C 本轮拒绝；未来若有独立研究问题，必须以新 namespace、新预注册和新的
Set01-only 门禁启动，且只能称 block-purged empirical calibration，不能宣称四 block
提供严格 group conformal P90 保证。

## 相机、采样与真值兼容性

- 单视图论文支持平面几何和尺度恢复的一般原理，但其相机高度、视角、道路、FPS 和
  真值定义与 UTFPR 不同；不得复制论文参数。
- H6 不改变 UTFPR `fps=30.15`、官方几何、纵向轴、物理测量窗口、检测器、ByteTrack、
  association、lane 或固定 72 分母。
- UTFPR truth 是冻结物理窗口内 radar speed，只能进入 OOF training calibration 和
  预注册评估；不得进入 raw OLS、eligibility 或 lane assignment。
- H6 不使用 `world_covariance_m2` 拟合 scale，因此不继承 H5 的 known-covariance
  独立性主张；它也不对 H5 residual gate 作新解释。

## 停止与结论边界

H6 只能在以下条件全部预注册后运行：每 fold/lane 训练 ID、正比例参数和 hash；严格
无 fallback；固定 72 分母；pooled、D0-D3、lane 1、mature 的点误差门禁；负解、缺 lane、
空训练或非有限值的 fail-closed 规则。

任一 Set01 门禁失败时必须冻结：

```text
promotion_status = not_admitted
stop_reason = feasibility_negative_not_run | set01_gate_failed
may_trigger_set03 = false
```

失败后不得切换 HAC、路线 C、全局 scale、带截距 affine、shrinkage 或新参数网格。
H6 Set01 全部通过时只冻结 retained point method，不授权或预注册 Set03。H7 必须以
独立阶段预注册并冻结 HAC/区间模型；只有 point 与 uncertainty 的完整方法冻结后，
才能另行决定是否规划一次受控非盲 Set03。

## 审查操作声明

本轮只读取代码、现有版本化 H5 文档、论文元数据、公开论文页面和官方实现文档。
未读取 UTFPR Set01 数值资产，也未访问 Set03、Set02/04/05、TUMTraf 或 INFRA-3DRC
的本地数据、缓存、真值或结果。
