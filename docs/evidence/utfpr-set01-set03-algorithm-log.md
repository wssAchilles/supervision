# UTFPR Set01/Set03 算法研发记录

日期：2026-07-15（2026-07-16 更新）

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

修正物理窗口 NIS 后的不可覆盖 v3 run 位于
`data/outputs/evidence/utfpr/set01_metric_development_v3/`。manifest SHA256 为
`0497550834adef37ba8f544a2f977d32f5353699b564db3ad1aa4a1257988865`，ledger SHA256 为
`da10f9b6fc346c6c744a68776db8654050a6b20fcc0cda708d1714d15966b744`。它绑定干净 commit
`609d01f8ddda60683c7eece74a4bc5497595d0b6`；预测、候选指标、block 指标、分层指标和
固定队列与 v2 逐字节一致，只有 NIS、ledger 和 manifest 按正确窗口口径变化。

误差最小的 Kalman 参数为 `q_low=0.20, zero`：MAE `0.813973`、RMSE
`1.152885`、覆盖率 `1.0`。保留完整 warm-up、仅累计物理窗口的 scale 1 NIS mean 为
`1.663155`，但 P95 为 `8.236393`，`NIS > 9.21` 比例为 `3.9334%`，违反 `5.99` 和
`1%` 门槛，因此不晋级。
adaptive fusion 没有候选同时改善误差并保持覆盖率；full 的最优候选也没有同时优于
baseline 的 MAE 和 RMSE。正式选择因此保持 `baseline_regression`。

允许参数的敏感性结果为：

| 候选 | MAE | RMSE | coverage | 结论 |
|---|---:|---:|---:|---|
| Kalman `.05/zero` | 1.291319 | 2.033410 | 1.000000 | 误差不优于 baseline |
| Kalman `.10/zero` | 0.828352 | 1.333023 | 1.000000 | D1 与 NIS 失败 |
| Kalman `.20/zero` | 0.813973 | 1.152885 | 1.000000 | 点误差最佳，但 NIS 失败 |
| adaptive `.20/zero` | 2.391470 | 3.692075 | 0.763889 | 误差、覆盖率和 NIS 均失败 |
| full gap off | 1.403501 | 2.469771 | 1.000000 | q/init 对结果几乎无影响 |
| full gap 3 | 1.400450 | 2.491676 | 1.000000 | MAE 改善 0.003，RMSE 恶化 0.022 |

Kalman 的 q 从 `.05` 增至 `.20` 时误差和 NIS 尾部持续下降，但网格上限仍未通过门槛。
`.20/two_point` 的 NIS P95 `7.896541`、尾部 `3.8408%`，略好于 `.20/zero`，但点误差
更差。covariance scale 2 将两者的 P95/尾部压到门槛内，却同时把 NIS mean 降为
`0.811417/0.952859`，低于允许的 1；单一倍率不能同时修复中心和重尾。

对 `.20/zero`、covariance scale 1 的 2,161 个窗口内 pre-gate innovation，按固定 72
事件的唯一 tracker 保留完整 warm-up 做 Set01 NIS 分层诊断后，重尾呈明显异质性：

| 分层 | NIS mean | P95 | `>9.21` |
|---|---:|---:|---:|
| distance low/mid/high | 2.325 / 1.407 / 1.358 | 10.789 / 6.575 / 6.832 | 6.636% / 2.489% / 3.012% |
| lane 1/2/3 | 2.759 / 0.713 / 1.710 | 11.480 / 3.481 / 8.647 | 7.270% / 0.432% / 4.545% |
| age young/middle/mature | 0.796 / 1.322 / 2.962 | 4.009 / 6.591 / 13.715 | 0.659% / 1.975% / 9.524% |
| block D0/D1/D2/D3 | 2.001 / 1.880 / 1.081 / 2.111 | 10.091 / 9.140 / 4.484 / 8.751 | 5.706% / 4.867% / 1.690% / 4.706% |

该结果说明全局倍率会同时过度放大 lane 2 和 young-track 协方差，却仍难覆盖 low-y、
lane 1/3、mature-track 及 D0/D1/D3 的重尾。下一轮算法假设应是预注册的几何条件化
重尾不确定性模型；本轮不据此新增候选或改变门槛。

`Kalman .20/zero` 的点误差改善覆盖全部预注册分层：

| 分层 | baseline MAE/RMSE | Kalman MAE/RMSE |
|---|---:|---:|
| distance low/mid/high | 0.973/1.345, 1.285/1.480, 1.428/1.862 | 0.663/0.863, 0.783/0.996, 0.995/1.500 |
| lane 1/2/3 | 1.303/1.614, 1.006/1.265, 1.363/1.769 | 1.045/1.567, 0.773/0.993, 0.708/0.964 |
| age young/middle/mature | 0.968/1.189, 1.515/1.939, 1.210/1.520 | 0.565/0.823, 0.967/1.110, 0.940/1.500 |

因此停止继续扩大滤波网格：当前瓶颈是误差分布重尾和不确定性模型，而不是尚未搜索的
q、初始化或 gap-fill 组合。

### 3.1 几何分层预测区间预注册

在不改变点估计的边界下，后验缩放 innovation score 不能称为 NIS，也不能用来绕过
卡方门槛。下一项 Set01-only 研究因此限定为预测区间校准：固定
`kalman_q0.20_zero` 的全部点预测、状态和 72 事件分母，只用物理窗口内 V2
`world_point_m[1]` 中位数和 v3 已冻结阈值划分三个距离 band，再以四个 60 秒时间块做
purged nested blocked OOF 的 P50/P90 绝对残差分位数校准。每个外层验证块完全排除在
对应的内层点 affine 与残差半径拟合之外，避免外层真值通过其他块的 cross-fit 残差间接
回流；最终 72 个外层点预测仍须逐值复现 v3 OOF 结果。

完整不可事后扩展的协议位于
`data/tests/utfpr_set01_geometry_interval_v1.yaml`。它明确保留 raw NIS 失败状态，禁止把
区间覆盖改善解释为 Kalman covariance 一致，也禁止该结果触发 Set03。若任一 fold/band
校准样本少于 9、固定点预测发生变化或预注册覆盖/宽度门槛失败，研究在 Set01 停止，不做
global fallback、不改 band，也不读取 Set03。

该协议的唯一正式 Set01 run 位于
`data/outputs/evidence/utfpr/set01_geometry_interval_v1/`。运行绑定干净 commit
`416686b73537283972dcec2f66164fffc6e77f4a`，manifest SHA256 为
`8d921e5131ef8517a4dbb25fdea5a5514d7463c0354d7fd0cc6eeae8cd41610c`，配置 SHA256 为
`9ebc7322300e303e27a95223aa9ad4183a53a99229a97c6a43c4fee03e49ff42`，点预测 hash 为
`6cd4ca0a040e6a4312a900fffd4f8f63b44a686c2801149b3606a9786a9b5551`。区间层逐值保持
72 个点预测不变，MAE/RMSE 仍为 `0.813973/1.152885` km/h，预测成功率为 1.0。

| 区间方法 | P50 覆盖率 | P50 平均宽度 | P90 覆盖率 | P90 平均宽度 |
|---|---:|---:|---:|---:|
| distance-conditioned | 0.652778 | 2.094735 km/h | 0.944444 | 7.743263 km/h |
| single-global comparator | 0.652778 | 1.691205 km/h | 0.944444 | 5.192968 km/h |

该假设未通过预注册门槛。P50 总体覆盖误差为 `0.152778`，超过 `0.05`；分块和分距离
band 的 Wilson 门槛均失败；P50 加权 band 校准误差为 `0.180556`，差于 global 的
`0.152778`；P90 平均宽度比为 `1.491105`，超过 `1.05`。raw NIS 仍为 mean
`1.663155`、P95 `8.236393`、`>9.21` 比例 `3.9334%`，没有被预测区间结果掩盖。
因此该 geometry-conditioned interval 不晋级、不触发 Set03，也不事后修改 band、分位数或
fallback；当前正式速度选择继续保持 `baseline_regression`。

### 3.2 候选共享校准归因预注册

固定 72 事件的 paired decomposition 显示，未校准 raw estimator 上 baseline 的
MAE/RMSE 为 `2.143059/2.732895`，优于 Kalman `.20/zero` 的
`2.409489/2.941035`；Kalman 只在 25/72 个事件上有更小 raw 绝对误差。各自执行 purged
OOF 逐车道 affine 后，结果反转为 baseline `1.228721/1.577704`、Kalman
`0.813973/1.152885`，Kalman 在 52/72 个事件上更好。affine 分别降低二者 MAE
`0.914338/1.595516`，所以最终优势不能单独归因于滤波器，而是 estimator 与候选专属
calibration 的交互。

下一项审计协议冻结在 `data/tests/utfpr_set01_shared_calibration_audit_v1.yaml`。它在相同
purged outer folds 上比较 raw、各自 affine、baseline-shared、Kalman-shared 和等权 pooled
shared affine。协议只读取 `predictions.jsonl.raw_speed_kmh`，以
`(frame_start + frame_end) / (2 * 30.15)` 分块，并要求 training/validation ID 与已哈希的
`block_metrics.json` 完全一致。baseline 与 Kalman 的 outer-training affine 组成显式 2×2
交叉应用；pooled affine 对每个候选赋予总权重 1/2，所有比较必须逐 measurement、逐 fold、
逐场景共享同一成功掩码。

只有当 Kalman 在三个 shared 场景的总体 MAE/RMSE 均严格低于 baseline，且每个 block 的
MAE/RMSE 均不高于 baseline（绝对浮点容差 `1e-12`）时，才记录“共享校准下仍有描述性
优势”。同时报告 MAE 与 MSE 尺度的四格交互，RMSE 只展示各 cell，不在 RMSE 尺度计算
交互。该结论仅限固定 Set01 72 事件和此前已选定的 `.20/zero` 候选，不构成独立或可推广的
算法效应确认。该审计固定 `selection_eligible=false`、`may_trigger_set03=false`；
`interval_huber` 仍不晋级。

`interval_ols` 和 `interval_huber` 是正式选择冻结后的探索性诊断，不属于本轮可触发
Set03 的参数搜索。其 Set01 OOF 结果分别为 `0.682315/0.924291` 和
`0.685842/0.923349`（MAE/RMSE）；v3 ledger 将二者固定为 `admitted=false`、
`outside_preregistered_search_space`，并记录 `may_trigger_set03=false`。额外的
inverse-variance WLS 内存诊断仅得到 `0.681247/0.921686`，但 D1、D2 同时退化，且
covariance-error Spearman 为 `-0.045`，故不实现、不晋级。

### 3.3 共享校准归因结果

正式审计目录为 `data/outputs/evidence/utfpr/set01_shared_calibration_audit_v1/`。
它绑定干净 commit `443e2a2d5b332bb0e416259351fe6faef61d5204`（`git_dirty=false`）、
配置 SHA256 `df9d8e6e1ceb4b20c5586bc8ad9d384a2e71e252d2cb8e232404b5602bcd2cc3`、
固定队列 hash `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214` 和
V2 cache hash `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a`。
`audit.json` SHA256 为
`42eeadc18461a4189f38d62b736e775822f12882588ba07d3b21c229f7ce7baf`，manifest SHA256
为 `8b4c26d53485a57f5085e32ed889f25b752860563c7939c60add8ca8a2a22437`。

五个场景的固定 72 事件总体结果如下；每个场景 baseline 和 Kalman 均为 72/72
成功，未因失败而缩小分母。

| 校准场景 | baseline MAE/RMSE | Kalman `.20/zero` MAE/RMSE | Kalman 改善事件 |
|---|---:|---:|---:|
| raw none | 2.143059 / 2.732895 | 2.409489 / 2.941035 | 25/72 |
| candidate own | 1.228721 / 1.577704 | 0.813973 / 1.152885 | 52/72 |
| baseline shared | 1.228721 / 1.577704 | 0.999466 / 1.322533 | 47/72 |
| Kalman shared | 1.332697 / 1.696599 | 0.813973 / 1.152885 | 52/72 |
| pooled shared (等权) | 1.247531 / 1.595351 | 0.840797 / 1.193231 | 49/72 |

三个 shared 场景均通过预注册 gate：Kalman 总体 MAE/RMSE 严格更低，D0–D3 每个
block 的两项误差均不高于 baseline，且逐 measurement 成功掩码一致。四格交互为
MAE `-0.289469`、MSE `-0.809249`（RMSE 不计算交互）；负值表示在本固定队列中，
Kalman 相对 baseline 的误差差距并非只在其 own affine 下出现。该结果缓解了“优势完全由
候选专属校准造成”的疑虑，但仍不能区分更广泛数据上的算法因果效应。

因此，本审计只支持“固定 Set01、已选定 `.20/zero` 候选上的描述性共享校准优势”。
`selection_eligible=false`、`may_trigger_set03=false` 保持不变；先前 raw NIS
`P95=8.236393`、尾部 `3.9334%` 的不确定性门禁仍失败，正式主方法仍为
`baseline_regression`。在 NIS 协议修复并重新预注册前，不得把 Kalman 结果升级为论文主结论，
也不得打开 Set03 或锁定测试集。

### 3.4 逐车道 gate 前重尾协方差缩放预注册

下一项唯一算法假设冻结在
`data/tests/utfpr_set01_lane_tail_scale_v1.yaml`，配置 SHA256 为
`4fb20166c32af86ccb0513943989ab4fa510c9103378e448ad63d0e3086749da`。它保留
`kalman_q0.20_zero` 的检测、跟踪、FPS、关联、profile、q、初始化、逐车道 affine 和固定
72 事件队列，只允许改变 V2 `world_covariance_m2` 的逐车道标量。

每个 purged outer fold 只使用该 fold 的训练 measurement/tracker。训练 tracker 从首个 source
row 开始 warm-up，`MetricGroundSpeedFilter` 在每个观测更新前记录 pre-gate NIS，并在记录后
仍以 nominal covariance 更新，包含所有高 NIS 观测，不做 accepted-only 截尾。对每个 V2
lane，使用不插值的有限样本 `p=0.975` 阶统计量，按
`clip(p975_NIS / 5.99, 0.5, 2.0)` 冻结一个倍率；每 lane 至少需要 9 个训练事件和 100 个
innovation，否则整个 fold 失败且不 fallback。倍率随后应用到该 outer fold 全部 tracker 的
全部 source rows（包含物理窗口前 warm-up），同一份 scaled observations 同时用于该折
training affine 拟合和 validation replay；最终只组合该折 validation rows，避免不同 fold 的
scale 混入 OOF calibration。该语义修正发生在真实 run 前，并已更新协议哈希。

该拟合函数禁止读取 `gt_speed_kmh`、truth lane、已校准速度或 profile 字段。真值只在全部
倍率冻结、validation 点预测产生后用于既有 purged OOF 速度指标。验收仍使用固定 72 分母：
总体 MAE/RMSE 必须同时严格优于 `baseline_regression`，覆盖率不得降低，D0--D3 任一 block
的 MAE/RMSE 不得退化；scaled validation pre-gate NIS 必须满足 mean 位于 `[1,3]`、P95
不高于 `5.99`、`>9.21` 比例不高于 `1%`。分块 NIS 只报告，不额外事后设门槛。

该模型是 Set01 诊断后提出的经验 covariance-matching 假设，不是完整 Student-t filter，也不
证明 Q/R 可辨识或跨数据集泛化。Student-t 重尾文献用于说明 Gaussian KF 在异常观测下的
局限和为何必须使用 gate 前 innovation；本实现没有把 Student-t 的 F gate 或自由度参数伪装
成卡方 NIS。协议固定 `selection_eligible=false`、`may_trigger_set03=false`，正式实现和唯一
Set01 run 通过审查前不得读取 Set03 或锁定测试集。

唯一 Set01 run 已在干净 commit `fe8caed3c1be01d698738b1b19691da6d12e2f1e` 上完成，输出目录为
`data/outputs/evidence/utfpr/set01_lane_tail_scale_v1/`。manifest SHA256 为
`8e88a162e05264c6454f68b556841fa45bb0f66e51d98b059eba0bcaed1bcfd1`，其中
`git_dirty=false`、固定分母为 72，配置 SHA256 为
`4fb20166c32af86ccb0513943989ab4fa510c9103378e448ad63d0e3086749da`。audit、prediction 和
分层结果的 SHA256 分别为
`c7654edd79467903b9de99ccdb91fae33ce8f12a766b82063935977a796058a4`、
`01fe52eefaff2b1ef399469bc7172d5c50acfeba729cc40434827711ae106f9d` 和
`1fe334b29de23a7ba527f46ceeb04fa8fb4aead7db459138496a8cd386a26e32`。

该 run 的共同 72 事件结果为 MAE `0.813973`、RMSE `1.152885`、Median AE `0.643589`、
P95 AE `2.031748`、bias `-0.009342`、成功 `72/72`；baseline 的对应 MAE/RMSE 为
`1.228721/1.577704`。验证窗口内 2,161 个 scaled pre-gate innovation 的 NIS mean 为
`1.070638`、P95 为 `4.858928`、`>9.21` 比例为 `0.9255%`。点误差、覆盖率、D0--D3
分块门槛和三项 NIS 门槛全部通过，但 `hypothesis_passed` 只表示该 Set01 诊断假设通过，
`selection_eligible=false`、`may_trigger_set03=false` 仍保持；不得将它写成独立泛化或
直接 LiDAR 真值结论。

分层误差的剩余高点是 high-y（24 事件，MAE/RMSE `0.995496/1.500342`）、lane 1
（18 事件，`1.045319/1.566585`）和 mature track（21 事件，`0.939950/1.500432`）。
60 秒块的描述性 NIS 中，D0 与 D3 的 `>9.21` 比例仍为 `1.5015%/1.5686%`，D2 的 mean
则为 `0.700898`；这些分层高度重叠，且 block 不是预注册的额外 gate。总体 NIS 和全部点
误差门槛已经通过后，不再据此增加 distance×lane×age 或 time-block 条件网格，否则会在同一
72 事件上追逐小样本噪声。下一项科学动作应是独立验证，而不是继续扩大 Set01 调参空间；
由于历史 Set03 已暴露，本轮不把它重新包装成未见验证集。

方法依据记录：Roth、Ardeshiri、Özkan 与 Gustafsson 的 Student-t filter 工作说明重尾观测
会改变 Gaussian KF 的更新行为；Tronarp、Karvonen 与 Särkkä 的工作将 gate 前 innovation
用于尺度重估，并提醒结构性 Q/R 错配不能由单一 NIS 唯一辨识；Piché 将 pre-gate NIS
作为无需真值的滤波一致性检验。实现因此只采用一个可审计的 lane scalar，不引入自由度
在线估计、VB/IMM 或 Q/R 联合拟合。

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

### 5.1 interval OLS 单次受控复核（非独立验证）

2026-07-16 在干净提交
`24159255a749b00adac442b1bb0d84b2599de762`、Python `3.11.9` 和
`uv --locked` 环境中，按冻结配置
`data/tests/utfpr_set03_interval_ols_candidate_v1.yaml` 执行了一次且仅一次受控 Set03
复核。配置 SHA256 为
`ca7ed584468299cec45bab451119a3fa5a04ac5f2395168d3e25fd63f8769256`，run ID 为
`utfpr-set03-interval-ols-prospective-v1`。内部 artifact 名称中的 `prospective` 只表示
该候选及规则在本次执行前已经冻结；由于 Set03 历史结果早已暴露，本结果不是独立未见验证。

运行前重新计算 Set01 nomination 和逐车道 affine，得到 `interval_ols`、固定 72 事件
measurement hash
`fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214` 与 calibration
artifact hash
`fa45debe0eae69d1bb1d360690fc89814e666a52cf10402f680834f3263899a6`。随后才原子创建
attempt marker 并读取 Set03。最终 marker 为 `completed`；manifest SHA256 为
`8a73f72701385c5b80cb91c7bbb769791b94d2fcdeebc8e0561fa3a7c96f8de3`，result contract
hash 为
`cc1af9cb8de0fe79687b34983747fc77879a15978c0bb15340ee6718eedd4fe8`。9 个输出文件的
SHA256、marker 到 manifest 的绑定和 structure queue hash 均已独立复验。

瀑布保持
`409 eligible truth -> 256 frozen associated -> 239 structure eligible`。固定 239 分母上
预测和匹配均为 `239/239`，无拒绝、失败、歧义或未匹配事件。point 结果为：

| 方法 | n | MAE | RMSE | Median AE | P95 AE | bias | coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| 历史 baseline | 239 | 1.870971 | 3.302842 | 1.278326 | 4.880232 | -0.134655 | 1.000000 |
| interval OLS | 239 | 1.118434 | 1.916848 | 0.709449 | 3.677293 | 0.041289 | 1.000000 |

冻结 comparison 的 MAE/RMSE delta 为 `-0.752537/-1.385994 km/h`，coverage delta 为
`0`，所以三个预注册 point 条件均通过，`advanced=true`。14 个 60 秒块的 macro
MAE/RMSE 从 `2.004408/3.202836` 降到 `1.175012/1.772934`；14/14 个块的 MAE 和
RMSE 都改善。lane 1/2/3、low/mid/high distance 与 new/established/mature track-age
的每个分层也同时改善。剩余高误差集中在 high-y（92 个事件，MAE/RMSE
`1.700061/2.837606`）和 mature track（97 个事件，`1.573973/2.725214`），这两个分层
不得用于事后扩展参数网格。

原始 OLS slope standard error 严重欠离散：未校准 P50/P90 覆盖率仅为
`0.100418/0.221757`，平均区间宽度 `0.566863 km/h`，预测不确定性与实际 RMSE 的比值为
`11.124150`。因此 raw uncertainty 不得进入论文可信区间主结论。Set03 同分割诊断以 14 个
60 秒块、10,000 次 cluster bootstrap、seed 0 拟合 P50/P90 标准化半径
`4.428559/15.237265`；校准后同分割覆盖为 `0.502092/0.899582`，平均宽度
`5.251190 km/h`。该 artifact 的输入 hash 为
`ac748580f0bf54c9ef9c4fc178c7238971407a56379c99dee3ea6b0630a45be9`，文件 SHA256 为
`5486c9cdeede0c6cc4a53cadbcbf6725d0233c1d44f37f8f8b1caeba6b06417a`。

结论边界：`advanced=true` 只把 interval OLS 提升为锁定测试候选，不证明跨 Set 泛化，
也不把同分割校准覆盖当作独立测试覆盖率。自此禁止再运行 Set03、改变 OLS、逐车道 affine、
关联、分层阈值、bootstrap 或区间半径。Set02/04/05 在本次实现、运行和审计中始终未打开；
只有在上述 artifact 与正式测试协议一并冻结后，才允许执行一次锁定测试。

## 6. TUMTraf R2_S1 外部参考 inventory 预注册

Set01 的限定搜索已停止，历史 Set03 不再复用为新的盲验证。下一步先对 TUMTraf R2_S1
执行一次只读 reference inventory pilot；其角色固定为
`lidar_annotation_trajectory_derived_reference`，不得称为直接 LiDAR 真值，也不得用于改变
UTFPR 的算法、profile、参数、关联规则或统计门槛。该阶段不运行相机速度、四 profile、MAE
或不确定性校准。

读取 OpenLABEL 内容前只允许检查 ZIP 成员路径，以冻结唯一标签目录和 `openlabel_glob`。
随后一次性解析该目录中的全部时间戳 JSON，复用既有 `load_r2_frame()` 和
`derive_lidar_annotation_speeds()`；输出只包含 `references.csv`、`exclusions.csv` 和绑定
配置、归档、源文件树及输出文件哈希的 `manifest.json`。任一源文件解析失败、subset 漂移、
哈希缺失或 reference/exclusion 计数不守恒时，不发布 inventory。

进入后续相机外部验证的预注册门槛固定为：派生 reference 不少于 30；R2_S1 同时存在与
标签时间重叠的相机帧、明确的 camera stream 和可复验标定。任一条件不满足时，研究在
descriptive inventory 处停止。即使全部通过，TUMTraf 也只运行已冻结的 UTFPR 方法并单独
报告，禁止依据其误差继续调参，禁止与 UTFPR 合并总体 MAE。

### 6.1 R2_S1 inventory 实际结果

2026-07-15 在本地 Python 3.11、`uv --locked` 环境中完成一次性 inventory。归档文件
`a9_dataset_r02_s01.zip` 的 Drive MD5 为
`ecf5821be5baf8845223c128803ceb0e`，下载后 SHA256 为
`38ec70cb5efd12a948179dd7fb1595bf3328072666e0e671f90702bd5500eda5`；源 OpenLABEL
目录包含 282 个时间戳文件。输入共 5,178 个样本、41 条 `(sensor_id, uuid)` 轨迹，守恒
校验通过（无未记账轨迹）。按已冻结的点数、持续时间、路径长度和类别规则得到 35 条
trajectory-derived reference（CAR 30、TRUCK 5），211 个排除片段；速度范围为
0.545–67.452 km/h。外部验证门槛为 `35/30`，因此 inventory gate 通过。

产物目录为
`data/outputs/evidence/tumtraf/r2_s1_reference_inventory_v3/`，`inventory_hash` 为
`954cf6236cc6991a3812ab5c58cd08291b0b7b8ef78fa3100b26db8b2cd9cf4f`。其中
`references.csv`、`exclusions.csv` 和 `manifest.json` 的哈希分别为
`e73cee0ecd9bb400fad1d72f95662ef722c0db971222b1e073d78f5eee9acbfa`、
`c234ab303f1bc77a9af099f196c35d3e7ec9cbaf725ecc235d450d8bcde0b776` 和
`9b31820ed68878c796e59bccc3fd3e86a54cb9fc7b0f23b8f387fc6caf6d7ec2`。

只读相机链路审计显示：282 个 LiDAR 标签均能关联 south1 与 south2 图像（各 282
张），两路 stream 的内参与相机坐标系位姿均存在，标签时间跨度约 29.901 s。图像与
LiDAR 文件名时间差的 south1 范围为 -51.503–184.098 ms（中位数 -8.913 ms，绝对
偏移 P95 29.799 ms），south2 范围为 -58.686–300.367 ms（中位数 80.178 ms，绝对
偏移 P95 109.679 ms）。版本化元数据审计产物为
`data/outputs/evidence/tumtraf/r2_s1_camera_linkage_audit_v4.json`，SHA256 为
`bbcacb53c615dbb4d64986a2c673173f6ef41518d9c10989efb850ebeac69072`；它由干净提交
`fea28464f38d762d4265a26fe8056d9085a5c4d9` 生成，并绑定配置、
inventory、282 个标签文件哈希和每帧 `camera -> south LiDAR -> base -> map` 坐标父链，
并明确记录 `pixel_data_read=false`。这些结果只证明
后续相机外部验证的帧、标定和候选时间链路可建立；由于同步偏移已经暴露且尚未预注册
质量阈值，不能将其表述为同步门禁通过，也没有运行相机速度或把该参考当作直接 LiDAR
真值。

因此本次研究状态是“R2_S1 描述性 inventory 通过、相机外部验证可行性待冻结方法后
单独执行”。该结果不回写 UTFPR 参数，不改变 Set01/Set03 结论，也不打开
Set02/Set04/Set05。

## 7. Set01 几何条件化尾部协方差缩放预注册

下一项且唯一一项 Set01 算法假设冻结在
`data/tests/utfpr_set01_geometry_tail_scale_v1.yaml`，配置 SHA256 为
`ef217c6c5b7cdd69b4936726c3878b72be41c209ea324aa83613096d4e738ae6`。它保持
`kalman q=0.20/zero`、检测器、跟踪器、FPS、V2 cache、101/78/72 队列、关联和逐车道
affine 评估流程不变，只改变 `world_covariance_m2` 的一个 GT-blind 标量。

每个 measurement 只在 inclusive `[frame_start, frame_end]` 内计算一次
`median(world_point_m[1])`，使用已冻结且不读 `gt_speed` 的阈值
`8.4243866538/8.8236668327 m` 分为 low/mid/high；边界规则固定为 `<=`。每个 outer fold
只从 training measurement 的 nominal pre-gate NIS 按 band 拟合有限样本 P97.5，缩放值为
`clip(P97.5 / 5.99, 0.5, 2.0)`。随后按
`training NIS 拟合 scale -> scaled replay -> outer-training truth 拟合 affine ->
outer-validation 评估` 执行，validation NIS 和真值不进入任何拟合。

四折最小 training 支持为 10 个事件、312 个 innovation，超过冻结的 `9/100` 门槛，
不允许 fallback。预审已发现部分 fold/band 的 scale 会触及 2.0 上界；这被视为模型结果，
运行后不得提高上界、改变阈值、增加 lane×distance×age 交互或重跑。主门槛仍为固定 72
分母上同时改善 baseline MAE/RMSE 且不降低 coverage，并要求每个时间块不退化；若要替代
lane-tail，还必须在点指标、overall NIS P95/tail 及每个 distance band 的 NIS 门槛上通过。
无论结果如何，`selection_eligible=false`、`may_trigger_set03=false`。

该假设保持高斯创新与二维 `chi-square` 一致性门槛；NIS 只用于一致性诊断，不按 MAE
选择协方差。[Piche 2015](https://doi.org/10.1002/acs.2571) 支持 NIS 一致性检验，
[JCGM 100:2008](https://www.bipm.org/documents/20126/2071204/JCGM_100_2008_E.pdf)
支持通过局部几何传播测量不确定性。Student-t 创新的门槛应使用缩放 F 分布而非当前
`chi-square` 门槛（[Roth et al. 2013](https://doi.org/10.1109/ICASSP.2013.6638770)），
因此本轮明确不实现 Student-t；若三带内仍重尾，必须另立预注册协议。

### 7.1 实际结果、处理生效审计与协议偏差

2026-07-15 在干净提交
`1010c35a7a287279f0834c555bbd9cf1b596635f`、本地 Python 3.11、`uv --locked`
环境中发布归档 run：
`data/outputs/evidence/utfpr/set01_geometry_tail_scale_v1/`。manifest 记录
`git_dirty=false`，绑定 14 个 Set01 输入文件、依赖锁哈希
`8aff9917ce544314db7ba2223208968793fd32283b3327546dd79b6c64eb972d` 和 V2 cache
哈希 `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a`。
`manifest.json`、`audit.json`、`predictions.jsonl`、`stratified_metrics.json` 的 SHA256
分别为：

- `2b3dc76bd95bdb3872f24bf4e946cc979565090416258e84d197d45fb32379e8`
- `df528e6b7ced672a3190a9efea17b7abb404036b90901ec9c016fdf951f86ce5`
- `01fe52eefaff2b1ef399469bc7172d5c50acfeba729cc40434827711ae106f9d`
- `78de72bf79c30895a408163fce86b28edf13130ea88a0d7f5bfa1244d449d064`

瀑布和固定分母保持 `101 eligible -> 78 associated -> 72 structure eligible`，72 个事件均成功
预测，coverage 为 `1.0`，无拒绝或失败。点指标为 MAE `0.813973`、RMSE
`1.152885`、Median AE `0.643589`、P95 AE `2.031748`、bias `-0.009342`；四个
60 秒块均优于 baseline，因此 point gate 通过。该数值与 frozen lane-tail 完全相同，且两个
`predictions.jsonl` 逐字一致；不能将这组点指标归因于 distance-band covariance scale。

处理生效审计给出了确定原因：`SpeedExperimentProfile.named("kalman")` 固定
`use_adaptive_fusion=false`，`SpeedEstimator.update()` 因而进入 `_legacy_update()`；该路径
只接收 process-noise 类别，不消费 replay 传入的 `pixel_covariance_px`。所以
`world_covariance_m2` 缩放只进入独立的 pre-gate NIS replay，没有进入速度状态更新。点指标
反映的是原有 `kalman q=0.20/zero` 候选，不是本次 covariance treatment 的速度收益；本次
run 对“协方差缩放能否改善速度误差”没有处理效应识别能力。

NIS 部分仍可解释。overall NIS mean/P95/tail 为
`1.114192/5.315571/0.012957`：mean 和 P95 通过，但 tail 超过 `1%`。low band 的
P95/tail 为 `5.835531/0.007716`，通过；high band 为 `5.224321/0.016867`，mid band 为
`4.871041/0.013177`，两者 tail 失败。相对 lane-tail 的 overall
P95/tail `4.858928/0.009255` 也退化。因此 point gate 虽为 true，overall NIS、per-band
NIS 和 replacement gate 均为 false，最终 `hypothesis_passed=false`、
`selection_eligible=false`、`may_trigger_set03=false`。不得据此打开或重跑 Set03。
这里的 `hypothesis_passed=false` 是预注册 gate 的机械聚合结果：对 NIS endpoint 可判定
distance-band 处理未达到门槛；对 point endpoint 应标为
`partial treatment delivery / point-estimation no-op`，不能表述为协方差缩放科学假设被否证。

执行纪律另有一项必须披露的偏差：早期
`test_runner_publishes_fixed_queue_and_never_promotes` 实际调用了完整 runner。本次会话命令
记录显示，在发现并删除该行为前发生 4 次临时 Set01 OOF 计算，其中 1 次在发布前因 helper
签名失败，3 次写入 pytest 临时目录。测试输出没有展示 MAE、RMSE、NIS 或 gate，协议和参数
也未依据这些临时结果改变，因此没有形成可见结果驱动的选择；但 `stop_after_one_set01_oof_run`
的字面条件已经违反。上述归档 run 只能称为首次且唯一被读取、永久保留的 run，不能称为唯一
计算。该测试现已替换为输入读取前的 existing-output 早拒绝测试，后续 pytest 不再执行 OOF。

本假设到此停止，不提高 scale cap、不改变 band、不重跑。若继续研究 covariance-aware
Kalman，必须先另立新协议并增加 treatment-engagement 单元测试，证明改变 R 会改变滤波状态或
raw speed；新实验不得复用当前失败结果扩展参数网格，也不得触发 Set03。
