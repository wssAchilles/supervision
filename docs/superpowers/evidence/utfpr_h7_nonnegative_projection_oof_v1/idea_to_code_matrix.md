# UTFPR H7 思想到代码与证伪矩阵

## 唯一正式主假设

```text
candidate_namespace = utfpr_h7_nonnegative_projection_oof_v1
primary_hypothesis = h7_nonnegative_projection_oof_v1
point_estimator = interval_ols_stage_isolated_then_projected
calibration = signed_per_lane_affine_then_nonnegative_projection
allowed_dataset = UTFPR Set01 only
```

H7 是新的点+区间候选。H5 retained OLS 是冻结 comparator；H7 必须保存并复验
H5 raw OLS prediction hash，但 projected final speed 允许改变，不能声称 point identity。

| 论文思想 | 数学假设 | 现有代码/复用边界 | 可证伪实验 | 预期风险 |
| --- | --- | --- | --- | --- |
| 非负闭凸集投影 | `y>=0`, `P(f)=max(0,f)`, 因而 `|y-P(f)|<=|y-f|` | `backend/ops/evidence/utfpr/h5_interval_regression/evaluation.py` 的 raw prediction 和 fold 结构；新增 H7 wrapper，不改 H5 `_build_oof_measurement` | 合成 signed affine 数据验证投影不增加绝对点误差；Set01 固定 72 分母比较 H7 projected point 与 retained OLS | 物理速度幅值若包含符号语义，投影会错误；投影可能改变点误差，必须以门禁决定 |
| 单视图尺度的 lane working calibration | 冻结 lane universe `1,2,3`；每 lane `f=a_l x+b_l` 由 purged training truth 的 OLS 拟合；每 lane 至少 2 个 finite positive raw samples、至少 2 个 distinct x；缺 lane、非有限参数、常量 x 或不足样本直接 calibration failure | 复用 H5 的 fold/purge 和样本结构，但新增独立 signed-affine 函数；不得调用会 global fallback 的 `fit_lane_speed_calibration` 默认路径 | training/validation ID hash 无交集；所有 fold 覆盖三个 lane；无 fallback/epsilon；参数 hash 稳定 | lane 样本稀疏、加性偏差和时间漂移可能使 affine 失配 |
| 支持约束后的经验区间 score | `score=|y-P(f)|/sigma`, `sigma=abs(a_l)*raw_sigma`; projection exactly once | 新模块保存 signed、projected、sigma、score；不使用 H5 的负值失败语义 | 重复 projection guard；`sigma<=0`、非有限和空训练 fail closed；P50/P90 固定顺序统计 | score 仍只具 block-purged empirical 解释，不是严格 conformal |
| 时间块净化校准 | D0-D3 作为独立 cluster，outer/inner 5 s purge；固定 72 分母 | 复用 H5 fold contract、queue 和 bootstrap；禁止读 Set03 | outer/inner measurement IDs 不重叠；每事件 point/interval 状态均保留；重复运行 hash 一致 | 只有四个 block，coverage CI 可能很宽；不能声称条件 coverage |
| 负值状态可审计 | 投影前负数不删除，`negative_before_projection`、`zero_after_projection`、`point_projection_count=1` 全部记录；interval lower 的 support clipping 单独计数 | H7 专用 dataclass/JSONL；H5/H6 输出只读 | 任何负值删除或分母缩小立即失败；point projection exactly-once hash，lower clipping 不重复投影 center | 事后投影可能被误解为“修复模型”；论文必须保留 signed diagnostics |

## 排除路线

- HAC-only：有统计依据，但只改 sigma，不能解决 H5 OOF 负值支持失败；保留为未来独立 H8。
- H5 重新解释：禁止改变 `invalid_oof_speed` 语义或覆盖旧结果。
- 正比例、Huber、CA、IMM、Kalman、Q、covariance scale、fallback、epsilon、删除负样本：全部不属于 H7。

## RED -> GREEN 合同

1. RED：旧 H5 signed affine 在合成合法 raw speed 上可产生负 validation prediction，并按旧合同失败。
2. GREEN：H7 只在独立 namespace 中 project `max(0,f)`，保留 signed/projected 两套值。
3. GREEN：projection、sigma 和 score exactly once；重复调用在写报告前失败。
4. GREEN：空训练、缺 lane、非有限值、负/零 sigma、重复 ID 和 fold overlap 全部 fail closed。
5. GREEN：固定 72 分母、raw OLS point hash 与 H5 完全一致；projected point 单独评估，不得伪称 identity。
6. GREEN：同一输入两次输出 predictions、scores、calibration、ledger canonical hash 一致。
7. GREEN：Set03/Set02/04/05/TUMTraf/INFRA 路径无文件系统访问。

## 结论边界

H7 若通过，只能称为“在 UTFPR Set01 固定队列上的支持约束 OOF 经验区间方法”；若失败，冻结
`promotion_status=not_admitted`，不运行 H7 Set03，不由 TUMTraf 或 INFRA 重新晋级。
