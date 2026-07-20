# UTFPR post-H8 Set01 误差分解与候选筛查收口

## 状态

本文件是只读诊断，不是新算法阶段、H9 预注册或候选运行授权。

```text
diagnostic_id = utfpr_post_h8_set01_error_decomposition_v1
new_candidate_authorized = false
implementation_authorized = false
new_set01_candidate_run_authorized = false
set03_authorized = false
retained_winner_candidate_id = interval_ols_stage_isolated
```

H8 已冻结为 `feasibility_rejected_before_implementation`。本轮随后审查了三个独立方向，
但没有任何方向同时满足理论合同、短样本可识别性和固定 72 分母要求。因此不创建
`literature_review.md`、`idea_to_code_matrix.md` 或 `preregistration.yaml`，也不把诊断结果
包装为新候选。

## 冻结输入与访问边界

本诊断只读取已冻结的 UTFPR Set01 H5 输出及其绑定的 Set01 truth CSV：

| 输入 | SHA256 / 身份 |
| --- | --- |
| H5 manifest | `cf3daf71b27c4bfadf30b970eb22290411196450be676e88c83ef767f204831e` |
| H5 predictions | `1826c27e99a949328a8ee209c593f0dc4d1f70127f56a0f772d050502878bf27` |
| Set01 truth events | `56923c408f78493d130bf8cc6b2bf48c766b0bdbc1a4e17821378863a78d5ade` |
| observation cache | `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a` |
| measurement IDs | `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214` |
| common denominator | `72` |

代码路径复用
`backend/ops/evidence/utfpr/h5_interval_regression/evaluation.py::evaluate_h5_candidate()`，
从冻结 raw predictions 重新构造原 H5 OOF 行，再计算描述性 Pearson 相关和 WLS/OLS
逐事件配对差值。该 replay 按冻结 H5 合同确定性重放既有 outer affine 和 nested interval
calibration；没有拟合或运行新候选、改变 fold、写实验输出或覆盖已有 H5 结果。

本轮没有对 UTFPR Set03、Set02/04/05、TUMTraf 或 INFRA-3DRC 的真实资产、缓存或
实验结果执行 `stat`、`open`、`hash`、解析或目录遍历。

## Retained OLS 误差分解

retained OLS 保持原冻结点结果：`72/72`，MAE `0.682315 km/h`，RMSE
`0.924291 km/h`。以下相关均为 Set01 开发集描述性统计，不是显著性检验、验证集结论
或新候选选择分数。

| 特征 | 与 signed error 的 Pearson r | 与 absolute error 的 Pearson r |
| --- | ---: | ---: |
| GT speed | `-0.051928` | `-0.271895` |
| raw OLS sigma | `-0.060105` | `-0.044332` |
| source sample count | `-0.031697` | `0.177341` |
| physical window frames | 未定义 | 未定义 |

全部窗口均为 40 source frames，因此 window-frame 相关不可识别。raw OLS sigma 与绝对
端到端误差几乎无相关；`absolute_error/raw_sigma` 的分布为：

```text
mean = 5.253383
P50  = 3.484521
P90  = 12.818654
P95  = 16.572730
```

OOF affine exactly-once 后，`final_sigma` 与绝对误差的 Pearson 相关仍仅为
`-0.051603`；`absolute_error/final_sigma` 的 mean、P50、P90、P95 分别为
`5.352761`、`3.554686`、`13.152818`、`16.866091`。因此结论不依赖选择 affine 前或
affine 后 sigma。这只证明当前 raw/final sigma 对端到端绝对误差的事件级排序很弱、
尺度不匹配；无法分解几何、关联、校准和时间依赖各自的贡献，也不证明某个替代
covariance 模型正确。

最大的两个 OLS 绝对误差均处于低速事件，但来自不同 lane/block：

| measurement | lane / block | GT speed | absolute error | raw sigma | samples |
| --- | --- | ---: | ---: | ---: | ---: |
| `Set01:Set01_video01.h264:000029` | `1 / D1` | `23.19` | `3.513321` | `0.223292` | `41` |
| `Set01:Set01_video01.h264:000079` | `3 / D2` | `23.44` | `2.795434` | `0.190241` | `37` |

仅凭两个事件不得创建低速专用模型、阈值或分层门禁。

## WLS 与 OLS 配对审计

H5 WLS 的 pooled MAE 比 OLS 低 `0.000184 km/h`，但逐事件方向并不稳定：

```text
WLS absolute error improved = 30/72
WLS absolute error worsened = 42/72
mean paired improvement      =  0.000184 km/h
median paired improvement    = -0.007335 km/h
paired range                 = [-0.141783, 0.159443] km/h
```

因此 pooled 小数差异不能作为重启 covariance floor、scale 或 WLS 网格的依据。H5
working-covariance residual gate 和 interval calibration 已经失败，原 `not_admitted`
结论保持不变。

## OOF affine 失稳定位

冻结 `interval_calibration.json` 显示，D0+D3 training support 对 lane 1 的 signed affine
拟合为：

```text
slope  =  1.7455921015708997
offset = -30.25480642666168 km/h
```

同一训练支持在 outer-D2 的 nested calibration 中产生非物理负 final speed，使该 fold 在
累计 13 个 score 后以 `final_speed_kmh must be finite and non-negative` 失败。其他 outer
fold 的 lane-1 slope 约为 `0.97--0.98`、offset 约为 `4.75--5.04 km/h`。这只定位到
D0+D3 fold-specific affine 外推失稳或 covariate-range mismatch；现有诊断没有该
lane/fold 的完整样本范围与 leverage 证据，不能归因于小 training support，也不是 raw
OLS trajectory slope 的失败。

## 三条候选路线的只读判定

### Absolute-residual OOF interval

Lei et al.（JASA 2018，DOI `10.1080/01621459.2017.1307116`）支持 exchangeable
split-conformal absolute-residual score；Barber et al.（AOS 2021，DOI
`10.1214/20-AOS1965`）的 jackknife+/CV+ 要求每个 OOF residual 与对应 fold-specific
test prediction 配对；Chernozhukov et al.（COLT 2018）使用 block randomization 处理
依赖。本项目当前“合并多个 purged OOF residual，再围绕单一 retained/refit OLS 中心”
不等于上述任一算法，四个 block 也不足以宣称严格 group P90 coverage。

结论：`rejected_before_preregistration`。不得把 empirical quantile 重命名为 conformal。

### Continuous-time AR(1) GLS

Jones 与 Vecchia（JASA 1993，DOI `10.1080/01621459.1993.10476362`）以及 R
`nlme::corCAR1` 支持不规则时间的连续相关模型，但每事件仅 22--41 observations；现有
证据不能保证 correlation time 在全部 72 个事件内可识别。每事件 REML 可能出现平坦
likelihood 或边界解；固定参数没有物理依据；全 Set01 参数会破坏 OOF 隔离。

结论：`rejected_before_preregistration`。不得使用 OLS fallback、参数网格或缩小分母。

### Hierarchical lane affine

Lindley--Smith（JRSS-B 1972）、Laird--Ware（Biometrics 1982）和一般 empirical-Bayes
理论支持 partial pooling，但本项目只有三个 lane。随机截距+斜率需要估计的 variance
components 对三个 group 弱识别；固定 shrinkage 又缺少独立依据。代码库已经覆盖
`global`、`per_lane_{0,2,5,10,20}` 和 `per_lane_affine`。H6 的有效负结果覆盖 positive
through-origin scale；H7 版本化代码路径覆盖 signed affine + projection，但其结果已作废，
这里只用于重复实现审计，不作为科研效果证据。

结论：`rejected_before_preregistration`。不得继续搜索 shrinkage strength、hyperprior、
随机效应结构或约束变体。

## 收口决定

```text
promotion_status = no_new_candidate
retained_winner_candidate_id = interval_ols_stage_isolated
h8_status = feasibility_rejected_before_implementation
h9_stage_created = false
set03_trigger = false
tumtraf_repromotion_trigger = false
```

在出现新的、独立且可核验的理论依据前，停止相似 covariance、support projection 和 lane
calibration 变体搜索。后续可以继续整理 retained OLS 的论文误差边界或执行已经冻结且不
反向调参的外部验证，但不得据此创建 H9、修改 Set01 门槛，或重新解释 H5/H6 科学负
结果、H7 `invalidated` 边界记录及 H8 实施前可行性拒绝。
