# UTFPR 阶段隔离速度研发计划

## 1. 目标与研究边界

本阶段回答以下问题：

> Kalman 的点误差改善，能否在速度来源可追溯、不确定性定义正确且覆盖率不下降的条件下，成为论文主方法？

固定边界：

- 只允许读取 UTFPR Set01 开发集和 Set03 验证集。
- Set02/04/05 只能作为代码或配置文本中的路径字符串出现。不得对其目标执行 `stat`、`open`、`hash`、解压、解析、目录遍历或 symlink resolve。
- 不调整检测器、ByteTrack、FPS=30.15、官方几何、关联规则或逐车道 affine。
- 不修改 FastAPI、WebSocket、前端、TTC、交通流量或 LLM 报告。
- formal runner、Drive 门禁、frozen index 和锁定测试 runner 在本阶段继续暂停。
- 不新增生产 `SpeedExperimentProfile`。新名称只是离线 `speed_source_policy`。
- 不恢复用户删除的内容，不改动无关未跟踪目录。
- 所有 Python 命令使用 Python 3.11 和 `uv run --locked`。

## 2. 阶段 0：动态资产扫描与同步

资产数量、总字节数和 SHA256 必须由实际扫描生成，不得人工预填。

扫描只允许：

1. 读取代码、YAML 和测试文本以提取路径字符串。
2. 对明确属于 Set01/Set03 的允许资产执行读取、`stat` 和 SHA256。

从 `.worktrees/evidence-chain/data/` 向主工作树复制真实文件，不使用符号链接：

- Tier A：由当前测试失败和测试引用形成的最小闭包。
- Tier B：由 Set01/Set03 replay 配置形成的科学实验闭包。
- 不复制原始视频、锁定测试集或无关大型中间缓存。

目标文件已存在时：同哈希跳过，异哈希立即失败，禁止覆盖。

资产 receipt 固定为：

```text
data/cache/evidence/local_sync/main_1a31d7c_set01_set03_v1/manifest.json
```

receipt 记录每个文件的相对路径、大小、SHA256、来源 worktree、数据角色和 tier，并记录实际文件数、总字节数、forbidden reference strings 与 receipt self-hash。稳定 asset-set hash 只绑定 schema version 及排序后的路径、大小和 SHA256，不绑定 worktree 绝对路径或复制时间。

只有资产恢复完成、主工作树测试可解释，且 `codex/evidence-chain` 没有独有未提交修改后，才允许删除旧 worktree。

## 3. 阶段 1：速度阶段谱系

允许修改的主要模块：

```text
backend/ops/evidence/utfpr/metric_replay.py
backend/domain/speed/trajectory_reconstruction.py
backend/ops/evidence/utfpr/metric_development/runner.py
backend/domain/speed/estimator.py
backend/ops/evidence/utfpr/metric_nis.py
backend/domain/speed/uncertainty_propagation.py
```

`backend/domain/speed/uncertainty.py` 继续负责实时启发式不确定性。`uncertainty_propagation.py` 只负责离线、协方差驱动的物理传播，不提供同名实时 API。

### 3.1 Raw position 精确定义

对同一 tracker 的当前 V2 source observation 和前一个真实 source observation：

```text
p_t    = 当前 world_point_m
p_prev = 前一个 source world_point_m
dt     = timestamp_t - timestamp_prev

raw_position_speed_kmh = 3.6 * ||p_t - p_prev|| / dt
```

固定语义：

- lag 是前一个 source observation，不是重建帧。
- 允许 source frame 缺帧，但使用真实时间戳。
- 不插入 synthetic gap frame，不使用 Kalman、RTS、IMM、median smoothing、adaptive fusion、truth speed 或 lane affine。
- `dt <= 0`、缺前一观测或非有限值时记为缺失。
- 速度门控在计算后执行，不得改写 raw 字段。

每条记录同时保存：

```text
speed_window_frame_start
speed_window_frame_end
speed_window_duration_s
```

window 表示该 speed source 的观测支持范围，与 truth 物理窗口分开保存。

- `raw_position`：前后相邻 source observation 的帧范围。
- `filtered_velocity`：估计器实际使用的历史支持范围。
- `reconstructed_position`：传入 reconstruction 的 source 帧范围。
- `reconstructed_gap_fill`：gap 两端 source 帧范围。

### 3.2 统一谱系字段

每条 replay track 必须包含：

```text
raw_position_speed_kmh
filtered_velocity_speed_kmh
reconstructed_position_speed_kmh
final_speed_kmh
metric_speed_source
```

所有阶段值先保存 affine 前速度：

```text
uncalibrated_speed_kmh = speed source 选中的 affine 前速度
final_speed_kmh        = lane affine 应用一次后的最终速度
speed_kmh              = final_speed_kmh
```

`metric_speed_source` 只能是 `raw_position`、`filtered_velocity`、`reconstructed_position` 或 `reconstructed_gap_fill`。非法 source、窗口、lineage 或 double affine 必须 fail closed，失败时不允许部分修改报告。

| 离线候选族 | 允许的 final source |
|---|---|
| `baseline_regression` | `raw_position` |
| `kalman_filtered_velocity` | `filtered_velocity` |
| `full_stage_isolated_gap0` | `reconstructed_position` |
| `full_stage_isolated_gap3` | `reconstructed_position`, `reconstructed_gap_fill` |

## 4. 阶段 2：Set01 固定 19 候选

版本化配置：

```text
data/tests/utfpr_set01_stage_isolated_v1.yaml
data/tests/utfpr_stage_isolated_candidate_v1.yaml
```

第二个配置只能在 Set01 结果产生后，根据真实 ledger 冻结入选候选及哈希，不得预测或手工伪造结果哈希。

候选网格固定为：

```text
baseline_regression                            1
kalman_filtered_velocity: 3 q * 2 init         6
full_stage_isolated_gap0: 3 q * 2 init         6
full_stage_isolated_gap3: 3 q * 2 init         6
总计                                           19
```

只允许搜索：

```text
q_low in {0.05, 0.10, 0.20}
velocity_initialization in {zero, two_point}
gap_fill in {off, 3_source_frames}
```

`covariance_scale in {1, 2, 4}` 只用于 NIS 诊断，不得进入 MAE/RMSE 排序。

固定队列：

```text
eligible truth       101
frozen associated     78
structure/common      72
```

四个方法家族和所有参数候选共享 observation cache hash、association hash、truth window hash、structure queue hash 和 72 事件固定分母。缺预测必须记为 rejection 或 failure，不得缩小分母。

每个候选输出 MAE、RMSE、Median AE、P95 AE、bias、成功/拒绝/失败数、固定分母覆盖率、60 秒 block macro、lane/距离/track age 分层、pre/post-gate NIS、speed source counts 和 identifiability status。

晋级比较必须在 baseline 与候选的共同成功 measurement IDs 上计算配对 MAE/RMSE，同时保留各候选全部可用 cohort 指标作为次要结果。晋级需满足：

1. 配对 MAE 和 RMSE 同时优于 baseline。
2. 72 事件固定分母覆盖率不低于 baseline。
3. 每个 60 秒 block 有成功预测且无误差退化。
4. scale=1 的 pre-gate NIS mean 在 1 到 3，P95 <= 5.99，NIS > 9.21 的比例 <= 1%。
5. 任何 NIS 缺失、非有限值或无效值都使候选无资格，不得静默过滤后继续晋级。

最终点预测签名仅绑定 measurement ID、点预测状态和最终校准速度。不确定性与 source-count lineage 使用独立签名。若 full 的 q/init 改变后最终点预测完全不变，必须记录 `reconstruction_dominant_non_identifiable`。

## 5. 阶段 3：协方差传播与不确定性

协方差层级严格区分：

- `world_covariance_m2` 只用于位置差分速度。
- Kalman state covariance `[2:4, 2:4]` 只用于滤波速度。
- 两种 covariance 不得相加、互换或重复应用 lane affine。

输入 covariance 先对称化。最小特征值在 `[-1e-9, 0)` 时截断为 0；小于 `-1e-9`、非有限或维度错误时拒绝。

位置差分：

```text
d = p1 - p0
u = d / ||d||
Var(distance) = u^T (Sigma0 + Sigma1) u
Var(v) = Var(distance) / dt^2
sigma_kmh = 3.6 * sqrt(Var(v))
```

滤波速度：

```text
Sigma_v = P[2:4, 2:4]
J = 3.6 * [vx, vy] / ||v||
Var(speed) = J Sigma_v J^T
```

固定规则：`dt <= 0` 失败；零速返回有限结果；lane affine 后 sigma 乘 `abs(slope)`；gap covariance 使用确定性凸组合；时间戳不确定性固定为 0 并写入 manifest。

P50/P90 使用 Set01 四个 60 秒 block 做 leave-one-block-out 诊断，并以 10,000 次 cluster bootstrap、seed 0 生成 95% CI。最终用全 Set01 拟合冻结的 calibration，只允许在 Set03 应用；same-split 结果只能标为 diagnostic。单次 fit 必须来自同一 Set namespace，禁止 Set01/Set03 block 混合。

## 6. 输出与 provenance

Set01 结果目录：

```text
data/outputs/evidence/utfpr/set01_stage_isolated_v1/
  manifest.json
  structure_queue.json
  predictions.jsonl
  candidate_metrics.json
  block_metrics.json
  stratified_metrics.json
  nis_pre_gate.json
  nis_post_gate.json
  uncertainty_calibration.json
  lineage_audit.json
  ledger.json
```

manifest 至少绑定：

```text
speed_lineage_schema_version
stage_boundary_contract_hash
speed_source_policy
candidate_final_speed_source
speed_source_counts
source_completeness_counts
identifiability_status
uncertainty_model_id
uncertainty_formula_hash
uncertainty_calibration_split
pre_gate_nis_hash
post_gate_nis_hash
local_asset_receipt_sha256
local_asset_set_hash
observation_cache_hash
structure_measurement_ids_hash
point_calibration_hash
uncertainty_calibration_hash
model_weights_hash
git_commit
```

输出使用临时目录后原子发布，目标已存在时失败，不得覆盖已有结果。

## 7. Set03 controlled revalidation

只有在 Set01 运行结束、审计 ledger 并冻结真实哈希后，才生成 `data/tests/utfpr_stage_isolated_candidate_v1.yaml` 并执行 Set03。

比较新旧运行的：

```text
stage_boundary_contract_hash
speed_source_policy_hash
uncertainty_formula_hash
candidate_config_hash
association_hash
queue_hash
calibration_hash
```

规则：

| 变化 | Set03 行为 |
|---|---|
| 阶段边界、source policy、不确定性公式、候选或校准改变 | 必须在新目录执行一次 |
| 仅恢复资产或补 provenance，上述哈希全部不变 | 可跳过，但生成 skip receipt |
| 阶段语义改变但无新候选晋级 | 仍以 baseline 新跑一次 |
| 看到 Set03 结果后想扩展网格 | 禁止 |

新目录固定为：

```text
data/outputs/evidence/utfpr/set03_stage_isolated_validation_v1/
```

不得覆盖历史 `set03_metric_validation_v3`。Set03 runner 必须消费 Set01 冻结的 interval calibration，禁止使用 Set03 truth 重拟合区间半径。overall、block 和 stratified metrics 必须共享同一冻结 calibration。

执行时 manifest 必须记录 `controlled_revalidation=true`、run ID、Git commit、configuration/cache/model/calibration hash。跳过时 receipt 必须记录 `controlled_revalidation=false`、`skip_reason` 和全部 compared hashes，且不得把旧 Set03 结果宣称为新算法验证。

## 8. TDD、审查与执行顺序

1. 同步 Tier A，恢复可解释的测试基线；同步 Tier B 并验证 receipt。
2. 为 speed lineage 建立 RED，再实现 GREEN；阶段 1 未 GREEN 前禁止运行 19 候选。
3. 为 covariance、NIS、Set namespace 和区间校准建立 RED/GREEN。
4. 完成一次独立规格审查和一次独立代码质量审查。只有 Critical/Important 修复阻塞执行，Minor 记录延期。
   同一模块同时只允许一个实现者修改，其他智能体只做独立只读分析或审查。
5. 在干净提交上运行 Set01 19 候选，核对 101/78/72、19 candidates、共享哈希、覆盖率、NIS 和 identifiability。
6. 根据预注册门槛选择候选。复杂方法不能通过时保留 baseline 最优结论，不放宽门槛。
7. 冻结所有哈希后，最小改造 Set03 runner 并执行一次 controlled revalidation。
8. 完成最终质量门禁和证据文档。本阶段暂不合并 `main`。

## 9. 验收命令和完成标准

```bash
PYTHONPATH=backend uv run --locked pytest -q
PYTHONPATH=backend uv run --locked ruff check backend
PYTHONPATH=backend uv run --locked ruff format --check backend
PYTHONPATH=backend uv run --locked mypy <新增及改动的证据链模块>
uv lock --check
```

必须满足：

- 资产数量、大小和 SHA256 均来自实际 receipt。
- Set02/04/05 只在报告中作为字符串出现，没有文件系统访问。
- Set01/Set03 V2 cache 和资产可复验；四个方法家族共享同一 V2 observation hash。
- raw、filtered、reconstructed 和 final speed 可追溯，raw 定义和 speed window 可审计。
- 实时 `uncertainty.py` 行为不变；离线协方差模型具有独立名称、测试和输入层级。
- Set01 完整产生 19 候选、72 固定分母、配对晋级指标、分层指标、NIS 和区间校准产物。
- 候选、stage/source/formula、association、queue、calibration、cache、model 和 Git 哈希全部冻结。
- Set03 按哈希变化规则最多执行一次新的受控验证，不覆盖历史结果。
- 用户原有删除和无关未跟踪目录未被改动。
