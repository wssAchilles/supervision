# UTFPR H8 Newey-West HAC 区间不确定性文献审查

## 审查状态

- 阶段：`utfpr_h8_newey_west_hac_oof_v1`
- 审查日期：`2026-07-20`
- 审查目的：在提出或实现 H8 前，判断 HAC 是否能在固定 UTFPR Set01 事件窗口内只替换 retained OLS 的 slope covariance。
- 检索词：`Newey-West HAC`、`automatic lag selection`、`missing observations`、`short time series`、`single-camera vehicle speed measurement`、`dependent conformal inference`。
- 数据边界：只读取版本化代码、既有研究文档和 Set01 GT-blind 帧/时间结构 receipt；未读取 truth speed、Set03、Set02/04/05、TUMTraf 或 INFRA-3DRC 动态数据与实验结果。
- 结论：标准等间隔 HAC 和现有缺失观测 HAC 扩展均未通过实施前可行性门禁；H8 在写算法代码前冻结为负结果。

## 同行评审论文

| 来源 | 年份 | 分类与访问程度 | 可支持的主张 | 对 UTFPR 的限制 |
| --- | ---: | --- | --- | --- |
| Newey, West, *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix*, *Econometrica*, DOI [10.2307/1913610](https://doi.org/10.2307/1913610) | 1987 | `peer_reviewed_paper`；Crossref 题录和 DOI 已核验，JSTOR 全文未访问 | Bartlett 型 HAC sandwich 可在弱依赖、渐近时间序列条件下估计工作协方差，并保持 PSD | 不改变 OLS slope；不证明事件内仅 22--41 点、缺帧或不等间隔时有效 |
| Andrews, *Heteroskedasticity and Autocorrelation Consistent Covariance Matrix Estimation*, *Econometrica*, DOI [10.2307/2938229](https://doi.org/10.2307/2938229) | 1991 | `peer_reviewed_paper`；题录已核验，出版全文未访问 | 核函数和 bandwidth 属于 HAC 渐近合同的一部分 | 不提供可直接移植到 UTFPR 的 kernel、lag 或有限样本保证 |
| Newey, West, *Automatic Lag Selection in Covariance Matrix Estimation*, *Review of Economic Studies*, DOI [10.2307/2297912](https://doi.org/10.2307/2297912) | 1994 | `peer_reviewed_paper`；题录已核验，出版全文未访问 | 自动 lag selection 需要独立冻结，不能看结果后选择 | 自动 bandwidth 仍不修复缺帧、不规则时间或短事件渐近不足 |
| Chernozhukov, Wuthrich, Zhu, *Exact and Robust Conformal Inference Methods for Predictive Machine Learning with Dependent Data*, COLT/PMLR 75, [公开页面](https://proceedings.mlr.press/v75/chernozhukov18a.html) | 2018 | `peer_reviewed_paper`；页面和 PDF 入口可访问，本轮未逐页复核 | 时间依赖必须进入校准协议和结论边界 | 四个 60 秒 block 不能自动产生严格 IID、条件或 group-level coverage 保证 |
| Sochor et al., *Traffic Surveillance Camera Calibration by 3D Model Bounding Box Alignment for Accurate Vehicle Speed Measurement*, CVPR, DOI [10.1109/CVPR.2017.742](https://doi.org/10.1109/CVPR.2017.742) | 2017 | `peer_reviewed_paper`；题录已核验 | 单目测速误差强依赖视角、几何和物理测量定义 | 不支持 HAC 公式，也不能把论文相机、FPS 或参数移植到 UTFPR |
| Sochor et al., *Comprehensive Data Set for Automatic Single Camera Visual Speed Measurement*, IEEE TITS, DOI [10.1109/TITS.2018.2825609](https://doi.org/10.1109/TITS.2018.2825609) | 2019 | `peer_reviewed_paper`；题录与[公开预印本](https://arxiv.org/abs/1702.06441)入口已核验 | 单相机速度比较必须绑定相机几何、FPS、真值与测量窗口 | 不能证明 tracker 缺帧独立于位置、遮挡、残差或运动状态 |

没有检索到 TPAMI、TITS、CVPR、ICCV、ECCV、IV 或 ITSC 论文为“检测/跟踪导致的非随机缺帧、每事件 22--41 点”提供可直接采用的 HAC 有限样本保证。

## 缺失观测扩展

Datta、Du，*Nonparametric HAC Estimation for Time Series Data with Missing Observations*，DOI
[10.17016/IFDP.2012.1060](https://doi.org/10.17016/ifdp.2012.1060)，属于
`informal_material`：Federal Reserve International Finance Discussion Paper No. 1060 明确称其为
“preliminary materials circulated to stimulate discussion and critical comment”。截至审查日，官方页面、
Crossref/OpenAlex 精确题名检索和作者公开列表均未发现后续同行评审期刊版本；Crossref 的
`journal-article` 注册类型不能覆盖官方 working-paper 声明。

- [官方全文](https://www.federalreserve.gov/pubs/ifdp/2012/1060/ifdp1060.htm)可访问，本轮核验了假设和回归扩展，不仅依据摘要。
- Amplitude Modulated 与 Equal Spacing estimator 要求底层序列与完整 missingness indicator 序列独立、二阶平稳、自协方差绝对可和，并使用事件内 `T -> infinity` 的渐近条件。
- source observation 缺失可能由遮挡、检测失败、目标位置、运动状态或跟踪策略触发；本项目没有证据证明 missingness 与回归量或残差独立。
- 72 是事件数，不是每个事件内部的 `T`；不能用跨事件数量替代每事件 22--41 点的渐近条件。
- Equal Spacing 会重标时间索引；Amplitude Modulated 会改变缺失配对的协方差估计。二者都是不同数学候选，不能作为标准 Newey-West 的 fallback。

## 官方实现、公开实践与许可证

| 实现 | 分类、版本与许可证 | 核验结果 | 复用决定 |
| --- | --- | --- | --- |
| [`statsmodels.stats.sandwich_covariance.cov_hac`](https://www.statsmodels.org/v0.14.6/generated/statsmodels.stats.sandwich_covariance.cov_hac.html) | `mature_engineering_practice`；tag `v0.14.6`；官方仓库 commit `40e6a84d26ac74623c6b94b718f0987ef0351c53`；BSD-3-Clause | 文档明确要求单时间序列、连续且等间隔；默认 Bartlett；源代码注释称非零 lag 验证和 small-sample correction 仍有限 | 只作语义与合成数值 oracle；不新增依赖、不复制实现 |
| Federal Reserve [`IFDP1060_PROGRAMS.ZIP`](https://www.federalreserve.gov/pubs/ifdp/2012/1060/IFDP1060_PROGRAMS.ZIP) | `official_implementation`；2012；Matlab implementation + Stata instructions；SHA256 `0f1c311e13218f682dee96a4ff8276a215821e3f68a1f8077aa18676f720130a` | ZIP 含 `NWmissings.m`、模拟程序、Stata 操作说明和 README，但没有 LICENSE 或明确源码复用许可；Crossref 对论文元数据给出的 USA.gov public-domain label 是否覆盖独立 Related Materials ZIP 并不明确，需权利人确认 | 只能核验行为；不得复制代码，也不能补足同行评审与 missingness 假设缺口 |
| [`sandwich::NeweyWest`](https://sandwich.r-forge.r-project.org/reference/NeweyWest.html) | `mature_engineering_practice`；CRAN `3.1-2`；源码包 SHA256 `d096fe24aba3f118f82ea2ac7c5d607dcdf2926c2c76fcf97ae14c81d4b58161`；GPL-2/GPL-3 | 区分固定 lag/无 prewhite 与自动 bandwidth，并暴露 finite-sample adjustment | 只作数值 oracle；GPL 源码不得复制进本项目 |
| Stata [`newey`](https://www.stata.com/manuals/tsnewey.pdf) | `mature_engineering_practice`；专有许可；版本未固定；仅访问官方命令手册，未访问实现 | 官方命令文档支持等间隔 time-series HAC，是工程参照而非本项目依赖 | 不引入、不复制，不能推导缺失观测合同 |

本阶段未使用博客、营销材料或维基百科支持任何关键主张。

## 现有能力审计

项目已经具备：

- `backend/domain/speed/interval_estimation.py::_linear_fit()` 的冻结 OLS slope/intercept；
- `estimate_interval_speed()` 的真实 timestamp、固定物理窗口和结构门禁；
- H5 的固定 72 队列、OOF lane affine、严格顺序统计量、固定分母 interval metrics 和 10,000 次 block bootstrap；
- H7 的 GT-blind 结构 receipt，绑定 cache 与 measurement IDs hash。

项目没有 HAC/Newey-West、missing-observation HAC 或 irregular-time kernel 实现。新增标准 HAC 本可只增加
一个离线 slope-covariance helper；但现有结构 receipt 已在读取 truth 前证伪其等间隔适用条件，因此没有
必要写该代码。

## GT-blind 可行性事实

版本化 receipt `data/tests/utfpr_h7_set01_structure_audit_v1.json` 记录：

```text
fixed events                    72
samples per event               22..41
strictly frame-consecutive      63
events with frame gaps           9
non-unit adjacent gaps          16
maximum adjacent gap             5 frames
timestamp step             1/FPS..5/FPS
duplicate/nonmonotonic time      0
truth speed read             false
```

所选 `statsmodels` 兼容的 source-observation lag `1` 合同，在 9 个事件中对应不同的物理时间。
删除这些事件会把分母降至 63；插值、重采样、时间压缩或 missing-data fallback 都会改变候选定义。
因此该特定合同在固定 72 分母下的 feasibility 已经失败；这不表示所有 Newey-West 或不规则时间 HAC
理论均要求 source frame 连续。

## 审查结论

唯一被审查的正式假设是“retained OLS 点预测不变，只以固定 lag-1、Bartlett、无有限样本修正的
statsmodels 兼容 Newey-West 合同替换 slope sigma”。它具有一般理论依据，但该特定合同不满足本项目
固定数据结构的适用条件。

Datta--Du 不能作为补救：来源不是同行评审论文、官方代码没有明确复用许可、missingness independence
未证明、事件内渐近条件不成立。H8 因此冻结为 `feasibility_rejected_before_implementation`；不得实现、
不得读取 truth、不得运行 Set01 候选、不得触发 Set03，也不得切换到 missing-data、irregular-kernel、
prewhitening、自动 bandwidth 或新 lag 网格。
