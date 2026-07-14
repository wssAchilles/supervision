# UTFPR Set01/Set03 算法研发记录

日期：2026-07-15

本文记录当前冻结协议下的算法结果和选择边界。Set01 是开发集。现行协议要求 Set03 只
用于已冻结候选的验证和不确定性校准，但仓库历史中已有多次 Set03 运行，因此 Set03 已经
暴露，不能再视为独立未见验证。Set02/04/05 的视频、XML 真值和实验结果在本阶段均未读取。

## 1. V2 metric observation cache

版本化配置为 `data/tests/utfpr_metric_observation_cache_v1.yaml`。在空输出目录生成缓存的
命令为：

```bash
PYTHONPATH=backend uv run --locked python \
  -m ops.evidence.utfpr.metric_observation_cache.prepare \
  --config data/tests/utfpr_metric_observation_cache_v1.yaml \
  --set-id Set01

PYTHONPATH=backend uv run --locked python \
  -m ops.evidence.utfpr.metric_observation_cache.prepare \
  --config data/tests/utfpr_metric_observation_cache_v1.yaml \
  --set-id Set03
```

已生成缓存的冻结摘要：

| Set | source observation hash | projection hash | rows hash | cache hash |
|---|---|---|---|---|
| Set01 | `3bd474482eb38da6b19694a23e2a5aa38667dc9d3e7ee12cba89385cccffa80a` | `6c01161f5e1006d5d99c1bbb8ee88e3cedb089ae65468a2d12e795263d2a9f75` | `f347163028b61c9f5d7881a150db4a3493b81bb6935a9302ab77616550709454` | `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a` |
| Set03 | `6e17a38eca40b0ceb4cca2ef568284aeecc85e8ddfeed076048d7de72cdf8f62` | `6c01161f5e1006d5d99c1bbb8ee88e3cedb089ae65468a2d12e795263d2a9f75` | `041485419992dc668039b6b26d9d9a5f65097c64182bbc09267d9d2269b47bca` | `4bbf55d4a8b5613ae41aeb95b25592fc080dcf1c772cf3f6a49d7b1c393bb2f1` |

两份 manifest 均声明 `observation_schema_version=2` 和
`speed_calibration_applied=false`。Set01 的全部候选共享同一个 cache hash；profile、真值、
点标定哈希、速度和非空辅助速度均不进入缓存行。

## 2. Set01 固定队列

固定瀑布为：

```text
eligible truth 101 -> frozen associated 78 -> structure/common cohort 72
```

结构条件固定为 `min_samples=8`、`min_span_s=0.4`、
`min_frame_coverage=0.5`、`max_source_frame_gap=20`。四个 profile 和全部搜索候选使用
同一 72 事件分母；缺失预测计为拒绝或失败。

初始参数（`q_low=0.05`、`velocity_initialization=zero`、full gap fill off）的 purged OOF
结果如下：

| profile | 成功/拒绝/失败 | MAE | RMSE | Median AE | P95 AE | bias | coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 72/0/0 | 1.228721 | 1.577704 | 1.114827 | 2.929987 | 0.067508 | 1.000000 |
| Kalman | 72/0/0 | 1.291319 | 2.033409 | 0.951016 | 2.721736 | -0.283261 | 1.000000 |
| adaptive fusion | 50/22/0 | 2.739670 | 4.720333 | 1.422787 | 12.347169 | -0.652313 | 0.694444 |
| full | 72/0/0 | 1.403501 | 2.469771 | 0.936629 | 3.512089 | -0.385227 | 1.000000 |

## 3. 限定搜索和选择

正式搜索只改变预注册参数：`q_low in {0.05, 0.10, 0.20}`、初始化为 `zero` 或
`two_point`，以及 full gap fill 为 off 或 3 source frames。covariance scale
`{1, 2, 4}` 只用于 NIS 诊断，没有按 MAE 选择。

误差最小的 Kalman 参数为 `q_low=0.20, zero`：MAE `0.813973`、RMSE
`1.152885`、覆盖率 `1.0`。scale 1 的 NIS mean 为 `1.232004`，但 P95 为
`6.592759`，`NIS > 9.21` 比例为 `2.7911%`，违反 `5.99` 和 `1%` 门槛，因此不晋级。
adaptive fusion 没有候选同时改善误差并保持覆盖率；full 的最优候选也没有同时优于
baseline 的 MAE 和 RMSE。正式选择因此保持 `baseline_regression`。

`interval_ols` 和 `interval_huber` 是正式选择冻结后的探索性诊断，不属于本轮可触发
Set03 的参数搜索。其 Set01 OOF 结果分别为 `0.682315/0.924291` 和
`0.685842/0.923349`（MAE/RMSE）；ledger 明确记录 `may_trigger_set03=false`。额外的
inverse-variance WLS 内存诊断仅得到 `0.681247/0.921686`，但 D1、D2 同时退化，且
covariance-error Spearman 为 `-0.045`，故不实现、不晋级。

## 4. Set01 误差审计

审计包位于 `data/outputs/evidence/utfpr/set01_error_audit_v1/`。修正后的
`audit_manifest.json` SHA256 为
`4183debea732d806a3e3c2dcef0b46b07ebbcacbc9c366fe7feefe8c04bfe96f`；视频 SHA256 为
`79b59efd6842e38c89a1f58654b432d5ba3eba4a4baedcba33594ff51403ddda`。

对 OLS OOF 绝对误差最大的 10 个事件检查起点、中点和终点帧：未发现直接的错车关联
证据；4 个事件以低速偏差为主，2 个以强透视/画面边缘几何为主，4 个在窗口结束前目标
已经离开画面。三帧审计不能排除中间帧短暂 ID switch，也不能证明 homography、时间同步
或窗口内加减速无误，因此该结论只用于失败模式分类，不作为无错误证明。

## 5. Set03 已暴露的冻结基线快照

当前 v1 冻结候选在干净工作树 `a52cdc271c8c9fe1cc1b19f4e9635e37c7623a30` 上生成了一个
baseline 快照，run ID 为 `utfpr-set03-baseline-candidate-v1`。该 v1 目录只有一个 manifest，
但仓库中还保留早于本合同冻结的 Set03 candidate、corrected-dev 和 verified attempts；因此
它不是首次、唯一或独立未见的 Set03 结果。现有输出必须保留，禁止删除、覆盖或重跑。

当前 v1 快照的瀑布为
`409 eligible truth -> 256 frozen associated -> 239 structure eligible`；17 个关联事件因结构
条件排除。固定 239 分母上的结果为：

| n | MAE | RMSE | Median AE | P95 AE | bias | coverage | rejection |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 239 | 1.870971 | 3.302842 | 1.278326 | 4.880232 | -0.134655 | 1.000000 | 0.000000 |

14 个 60 秒块的 macro MAE/RMSE 为 `2.004408/3.202836`。同一 Set03 split 上拟合的
P50/P90 半径为 `0.096204/0.222615`，校准后覆盖率为 `0.502092/0.899582`；这是验证集
内部不确定性校准结果，不能表述为独立测试覆盖率。全部输出文件哈希已按 manifest 复验。

正式候选仍是 baseline。任何基于历史或当前 Set03 结果扩展搜索空间、改变参数或再次执行
Set03 都会继续增加验证复用；探索性 OLS 不得据此晋级。下一次独立确认只能在算法、参数、
关联规则和统计方法冻结后使用仍锁定的测试集，当前不得打开 Set02/04/05。
