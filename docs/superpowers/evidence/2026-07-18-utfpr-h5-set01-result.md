# UTFPR H5 Set01 研发结果

## 冻结状态

- 运行分支：`codex/utfpr-h5-interval-wls`
- 运行提交：`b3177e0c02b75a87ebd80bc4bc501c1035c42b1c`
- 工作树：clean；manifest `git_dirty=false`
- 配置：`data/tests/utfpr_set01_h5_interval_regression_v1.yaml`
- 输出：`data/outputs/evidence/utfpr/set01_h5_interval_regression_v1/`
- manifest SHA256：`cf3daf71b27c4bfadf30b970eb22290411196450be676e88c83ef767f204831e`

固定队列为 `eligible=101 -> associated=78 -> common=72`，measurement IDs hash 为
`fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214`。本次仅读取
UTFPR Set01 的冻结 cache、association、truth physical window 和 point calibration
合同；Set02/04/05 以及 Set03 文件系统对象均未访问。

## 点结果

| candidate | MAE (km/h) | RMSE (km/h) | success | interval status |
| --- | ---: | ---: | ---: | --- |
| `baseline_regression` | 1.097578 | 1.325774 | 72/72 | available |
| `interval_ols_stage_isolated` | 0.682315 | 0.924291 | 72/72 | calibration failure |
| `interval_huber_delta0.2` | 0.685842 | 0.923349 | 72/72 | not applicable |
| `h5_covariance_wls_floor0.01` | 0.682132 | 0.923459 | 72/72 | calibration failure |

WLS 点模型仍保存为有效诊断，但不是正式晋级结果。它的 pooled MAE/RMSE
`0.682132/0.923459`，没有改变预注册候选或 72-event 分母。

## 区间诊断

WLS 事件残差按每车独立拟合后只聚合 Q 和自由度。结果为：

```text
pooled Q=619.321647, dof=2043, reduced_chi2=0.303143
D0=0.389361, D1=0.324711, D2=0.246167, D3=0.277040
```

四个 block 和 pooled 均低于预注册双侧 99% working-covariance reference 下界，故
`interval_model_status=failed`。这说明当前 bbox-size heuristic 投影协方差对轨迹
残差偏保守/存在时间相关性诊断，不否定点速度估计，也不允许用 covariance scale
搜索修复。

P50/P90 分别为 `25/72` 和 `48/72`。WLS 有 22 个严格记录的 calibration failure，
来源是 outer D2 的 inner OOF lane-1 affine 对低速验证事件产生非物理负 final speed；
OLS 出现同一 OOF 支持问题。没有裁剪负速度、回退 truth lane 或修改 affine。
由于固定 72 分母存在失败，区间 bootstrap 保留点误差 CI，但区间 CI 为 null，
`interval_valid_iterations=0`。

## 决策

```text
promotion_status = not_admitted
retained_winner_candidate_id = interval_ols_stage_isolated
may_trigger_set03 = false
```

H5 不运行新的 Set03 controlled non-blind validation；外部数据不得反向晋级 H5。
Huber 仍是敏感性控制，不能成为 retained winner。旧 interval 数字只保存在
`historical_interval_audit.json`，并标记为 `historical_exploratory_not_comparable`。

最终输出的 10 个文件 hash 由 `manifest.json` 绑定，另有 `ledger.json` 的 pre-ledger
hash。source lineage 已聚合全部 72 条预测：baseline `raw_position=2161`，三个
interval 候选各 `2187` source frames。

## 复验命令

```bash
PYTHONPATH=backend uv run --locked python -m ops.evidence.utfpr.h5_interval_regression \
  --config data/tests/utfpr_set01_h5_interval_regression_v1.yaml \
  --repo-root .
```

输出目录采用 no-replace 发布；再次运行同一版本会拒绝覆盖，需先使用新的版本号和
新的配置合同。Drive 归档只包含本结果、manifest、ledger、配置和本说明，不包含原始
视频或 XML。
