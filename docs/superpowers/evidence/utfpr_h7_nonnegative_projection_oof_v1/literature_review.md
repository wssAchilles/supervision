# UTFPR H7 非负支持约束 OOF 区间校准文献审查

## 审查状态

- 阶段：`utfpr_h7_nonnegative_projection_oof_v1`
- 审查目的：在提出新候选前，审计支持约束预测和依赖数据区间校准是否有独立理论依据。
- 数据边界：只读取版本化代码、H5/H6 文档和 Set01 的 GT-blind 结构摘要；未读取 Set03、Set02/04/05、TUMTraf 或 INFRA-3DRC 的动态数据。
- 结论：允许以独立 working hypothesis 进入 Set01 预注册；不得把本方法称为已有论文或官方实现的直接复现。

## 来源分级与可核验主张

### 同行评审论文和权威理论

| 来源 | 年份 | 来源与访问状态 | 本阶段可支持的主张 | 不支持的主张 |
| --- | ---: | --- | --- | --- |
| Lei, G'Sell, Rinaldo, Tibshirani, Wasserman, *Distribution-Free Predictive Inference for Regression*, JASA, DOI [10.1080/01621459.2017.1307116](https://doi.org/10.1080/01621459.2017.1307116) | 2018 | Crossref 题录和公开 DOI 已核验；本轮未完整访问出版全文 | 绝对残差可作为 split/conformal 风格的预测 score；有限样本结论需要 exchangeability | 不支持四个时间块自动具有交换性，也不支持本项目的 lane affine 或投影组合 |
| Chernozhukov, Wuthrich, Zhu, *Exact and Robust Conformal Inference Methods for Predictive Machine Learning with Dependent Data*, COLT/PMLR, [PMLR 75](https://proceedings.mlr.press/v75/chernozhukov18a.html) | 2018 | PMLR 页面和 PDF 入口可访问；本轮未逐页复核全文 | 依赖数据需要显式处理时间/块结构；block 方法的保证依赖额外条件 | 四个 block 不足以宣称严格 group-level P90 保证 |
| Bauschke, Combettes, *Convex Analysis and Monotone Operator Theory in Hilbert Spaces*, DOI [10.1007/978-3-319-48311-5](https://doi.org/10.1007/978-3-319-48311-5) | 2017 | Crossref 题录已核验；未复制或逐章复核 | 闭凸集上的度量投影不增加到该集合内真值的欧氏距离；对 `C=[0,+inf)` 有 `|y-max(0,f)| <= |y-f|`（`y>=0`） | 不支持投影后仍有条件覆盖保证，也不支持本项目的 OOF fold 语义 |
| Newey, West, *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix*, Econometrica, DOI [10.2307/1913610](https://doi.org/10.2307/1913610) | 1987 | Crossref 题录和 DOI 跳转已核验；JSTOR 全文返回 403，未声称全文阅读 | HAC 可在明确的弱依赖条件下估计工作协方差 | H7 不采用 HAC；不把该理论当作投影校准依据 |

### 官方实现和成熟实践

| 实现 | 状态/许可证 | 可复用边界 |
| --- | --- | --- |
| `statsmodels` `cov_hac` 文档，[官方 API](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html) | BSD-3-Clause；文档明确 Bartlett 默认和连续等间隔假设 | 仅作为 H8 HAC 研究的语义 oracle；本阶段不复制代码、不引入依赖 |
| `yromano/cqr` 作者实现，[GitHub](https://github.com/yromano/cqr) | 公开仓库；本轮未确认仓库许可证边界 | 仅核验 conformal score 的工程实践；不包含本项目的 signed affine + nonnegative projection 合同 |
| MAPIE，[GitHub](https://github.com/scikit-learn-contrib/MAPIE) | BSD-3-Clause；成熟 Python 实践 | 不新增依赖；不能把通用工具的 coverage 语义移植为四 block 保证 |

### 非正式来源

本阶段没有使用博客、营销材料或论文摘要以外的非正式材料支持主假设。不能访问全文的来源已明确标记，未根据摘要臆测实现细节。

## 现有实现审计

H5 已经冻结的 `evaluation.py::_build_oof_measurement()` 将负的 signed affine 结果标为
`invalid_oof_speed`，并使区间 calibration 失败。H6 的 literature review 已记录：正比例零截距
校准改善了完整性但点误差退化；HAC 只改变 sigma，不能消除该负值。H7 因此提出独立的
支持约束假设，不修改 H5/H6 函数或 hash。

可复用边界：

- H5 的 raw OLS predictions、固定 101 -> 78 -> 72 队列、nested block/purge、OOF fold ID 和 bootstrap 工具；
- H5 的 lane affine 拟合数学，但使用独立的 signed-to-projected wrapper；
- `strict_order_statistic` 和 canonical hash 工具。

禁止复用的语义：

- H5 的负值即失败分支；
- `domain/speed/interval_calibration.py` 中要求预测非负的通用接口承载 signed 输入；
- H5/WLS/Kalman 候选枚举、旧 grid hash、H5/H6 manifest 或输出目录。

## 相机、采样和真值兼容性

- UTFPR 相机、FPS `30.15`、官方几何、lane affine 和物理 radar window 不变。
- truth speed 是非负物理速度幅值，只能进入 OOF training、预注册 score 和评估；不得进入 raw estimator、eligibility、lane assignment 或投影阈值。
- `max(0, f)` 是速度支持约束，不是把负结果隐藏；每个 fold 必须记录投影前后状态、负值计数和 hash。
- 四个 60 秒 block 只支持 `block-purged empirical calibration` 的表述；不宣称严格 conformal、条件 coverage 或 group-level P90 保证。

## 结论和独立性

文献支持两个可分离事实：非负闭凸集投影的点误差不增性质，以及绝对残差用于经验预测区间的常见做法。没有同行评审论文或作者官方实现直接规定本项目的完整组合，因此 H7 是新的、可证伪的 working hypothesis。它不能重判 H5/H6，也不能由外部数据晋级。

若 H7 Set01 失败，必须冻结负结果；不得改为 HAC、正比例、带截距、全局 fallback、删除负样本或扩展参数网格。HAC 作为后续 H8，必须重新执行本门禁。

## GT-blind 结构审计

仅针对 Set01 V2 cache 和已冻结 structure queue 的帧/时间字段进行审计：

```text
events = 72
eligible -> associated -> common = 101 -> 78 -> 72
source samples per event = 22..41
events without frame gaps = 63
events with frame gaps = 9
non-unit frame gaps = 16
maximum observed source-frame gap = 5
timestamp step = 1/30.15 .. 5/30.15 seconds
```

该审计没有读取 truth speed，也没有打开 Set03 或锁定测试资产。版本化 receipt 为
`data/tests/utfpr_h7_set01_structure_audit_v1.json`；运行前必须绑定其 SHA256。
它只说明 H7 的投影校准不依赖等间隔 HAC；HAC 不作为本阶段候选。
