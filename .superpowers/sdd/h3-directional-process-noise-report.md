# H3 Motion-Aligned Longitudinal Process Covariance 实施报告

## 修改说明

- 在 `KalmanConfig` 增加默认关闭的 `parallel_process_noise_multiplier=1.0`。
- `KalmanFilter2D` 在 multiplier=1 或预测速度不大于 `1e-9 m/s` 时直接返回原 H2 各向同性 Q；其余情况使用 `A = q * (I + (multiplier - 1) * u u^T)` 离散化 Q。
- `update` 在 two-point 当前观测写入速度之前快照 posterior velocity；`predict_measurement` 使用同一未更新 posterior velocity，方向不依赖当前 innovation。
- point replay 与 pre-gate NIS replay 均通过同一 `KalmanConfig`/`KalmanFilter2D` 语义接入；离线入口只接受 1.0 或冻结的 4.0。
- treatment 仅允许 canonical covariance-aware legacy Kalman；baseline/full 始终传 1.0，候选网格保持 19。
- 新 Set01 配置输出固定为 `set01_kalman_directional_process_noise_v1`，runner 保留既有 no-overwrite 行为。
- H3 使用 Set01-only 本地资产 receipt；在读取任何 receipt 实体前拒绝共享 Set01/Set03 receipt。
- H3 在任何实验输入或实体访问前执行限定到 `backend`、版本化配置、`pyproject.toml` 与 `uv.lock` 的 Git provenance 检查，并在发布前复查同一 clean commit。
- H3 冻结 primary candidate 为 `kalman_filtered_velocity_q0.20_zero`，其 pre-gate NIS 样本数必须为 2161；不通过时仅回退 baseline，不允许其他候选替代。
- H3 primary 还必须满足固定分母 72/72、coverage=1，且 lane 1 与 mature track-age 分层的成功率、MAE、RMSE 均不劣于 baseline；selection 与 `stratified_metrics.json` 复用同一次分层计算。
- H3 的 `may_trigger_set03` 由冻结 primary 的 recommendation 与 admission 共同决定；manifest 结构化读取并复制 ledger 的同一布尔值，缺失或类型错误时 fail closed。无 primary 的历史 schema-2 路径继续保持 `true`。
- H3 manifest 显式记录 `parallel_process_noise_multiplier: 4.0`、`primary_candidate_id` 与 `git_dirty: false`；H2 multiplier=1 时不增加 treatment 字段，避免改变既有 manifest 字节。

## RED 证据

### 核心、point replay、NIS

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/test_kalman_speed.py backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py::test_metric_replay_tuning_rejects_parameters_outside_fixed_search backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py::test_directional_process_noise_requires_covariance_aware_canonical_kalman backend/tests/unit/ops/evidence/utfpr/test_metric_nis.py::test_pre_gate_nis_uses_directional_process_noise_multiplier
```

结果：退出码 1，4 个既有测试通过，8 个新增断言失败。失败均为缺少 multiplier 字段、Q 速度方向参数或 replay/NIS 参数（`TypeError`/`AttributeError`），符合 RED 预期。

### runner 配置与 NIS 转发

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_nis_diagnostics_forwards_directional_multiplier backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_stage_config_freezes_directional_process_noise_treatment
```

结果：退出码 1，2 failed；`build_nis_diagnostics` 尚无 multiplier 参数，candidate protocol 尚不接受 treatment 字段。

### 固定倍率范围

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py::test_metric_replay_tuning_rejects_parameters_outside_fixed_search backend/tests/unit/ops/evidence/utfpr/test_metric_nis.py::test_pre_gate_nis_uses_directional_process_noise_multiplier
```

结果：退出码 1，2 failed；replay/NIS 当时仍接受未预注册的 2.0。

### manifest provenance

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_stage_runner_publishes_frozen_lineage_and_separate_nis_contracts
```

结果：退出码 1，1 failed；manifest 缺少 `parallel_process_noise_multiplier`，触发 `KeyError`。

### Set01-only receipt 预访问范围

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_treatment_rejects_shared_receipt_before_asset_access
```

结果：退出码 1；旧实现先对 Set01 实体执行 `stat`，之后才发现 receipt 同时包含 Set03，符合 RED 预期。

### scoped Git provenance 与冻结 primary

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_selection_uses_only_frozen_primary_or_baseline backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_runner_rejects_scoped_dirty_git_before_asset_access
```

结果：退出码 1，2 failed；selection 尚无 `primary_candidate_id` 参数，runner 在 scoped Git gate 前触达 receipt，符合 RED 预期。

### primary 固定分母与重点分层

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_selection_uses_only_frozen_primary_or_baseline backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_selection_rejects_primary_with_71_of_72_successes backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_selection_rejects_degraded_preregistered_stratum
```

结果：退出码 1，4 failed；selection 尚无 `stratified_metrics` 参数，四个 case 均触发 `TypeError`，符合 RED 预期。

### Set03 gate provenance

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_selection_uses_only_frozen_primary_or_baseline backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_stage_runner_publishes_frozen_lineage_and_separate_nis_contracts backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_stage_ledger_set03_authorization_fails_closed
```

结果：退出码 1，6 failed；admitted primary 仍记录 `false`，manifest 仍从 schema version 泛化为 `true`，且缺少 fail-closed ledger parser，符合 RED 预期。

## Set01-only receipt 锚点

- 路径：`data/cache/evidence/local_sync/main_1a31d7c_set01_only_v1/manifest.json`
- receipt SHA256：`3d49aa77c89ff1eae195b78c209997b5053b4eb688913b397f506cc401a69707`
- asset-set hash：`7f80b8d15126fe3e887ac6a88494832eb82e753ef78b964de8c46b13e4aeca7e`
- receipt 由共享 receipt 的 JSON 元数据筛选生成，共 49 个 Set01 条目、16,400,494 bytes；未读取 Set03 实体。

## GREEN 与最终验证

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/test_kalman_speed.py backend/tests/unit/test_kalman_covariance_noise.py backend/tests/unit/test_speed_evidence.py backend/tests/unit/test_physics_speed_model.py backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py backend/tests/unit/ops/evidence/utfpr/test_metric_nis.py backend/tests/unit/ops/evidence/utfpr/test_metric_development.py
```

结果：退出码 0，176 passed。

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_selection_uses_only_frozen_primary_or_baseline backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_stage_runner_publishes_frozen_lineage_and_separate_nis_contracts backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_stage_ledger_set03_authorization_fails_closed backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_versioned_directional_v2_changes_only_output_path
```

结果：退出码 0，7 passed；覆盖 primary 通过/失败、manifest-ledger 一致、四类 malformed ledger fail closed，以及 v2 除 output path 外与 v1 完全相同。

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_selection_uses_only_frozen_primary_or_baseline backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_selection_rejects_primary_with_71_of_72_successes backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_selection_rejects_degraded_preregistered_stratum backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_stage_build_produces_19_candidates_on_fixed_72_queue
```

结果：退出码 0，5 passed；覆盖 72/72 全门槛通过、71/72 回退、lane 1 退化回退、mature track-age 退化回退，以及单次分层计算在 selection/输出间复用。

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_selection_uses_only_frozen_primary_or_baseline backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_runner_rejects_scoped_dirty_git_before_asset_access backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_directional_treatment_rejects_shared_receipt_before_asset_access backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_versioned_directional_config_uses_set01_only_receipt backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_stage_runner_publishes_frozen_lineage_and_separate_nis_contracts backend/tests/unit/ops/evidence/utfpr/test_metric_development.py::test_stage_config_freezes_directional_process_noise_treatment
```

结果：退出码 0，6 passed；覆盖 receipt、scoped provenance、冻结 primary、版本化配置与 manifest 合同。

```text
PYTHONPATH=backend uv run --locked ruff check backend/domain/speed/kalman.py backend/domain/speed/estimator.py backend/ops/evidence/utfpr/metric_replay.py backend/ops/evidence/utfpr/metric_nis.py backend/ops/evidence/utfpr/metric_development/runner.py backend/tests/unit/test_kalman_speed.py backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py backend/tests/unit/ops/evidence/utfpr/test_metric_nis.py backend/tests/unit/ops/evidence/utfpr/test_metric_development.py
```

结果：退出码 0，`All checks passed!`。

```text
PYTHONPATH=backend uv run --locked ruff format --check backend/domain/speed/kalman.py backend/domain/speed/estimator.py backend/ops/evidence/utfpr/metric_replay.py backend/ops/evidence/utfpr/metric_nis.py backend/ops/evidence/utfpr/metric_development/runner.py backend/tests/unit/test_kalman_speed.py backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py backend/tests/unit/ops/evidence/utfpr/test_metric_nis.py backend/tests/unit/ops/evidence/utfpr/test_metric_development.py
```

结果：退出码 0，9 files already formatted。

```text
PYTHONPATH=backend uv run --locked mypy backend/domain/speed/kalman.py backend/domain/speed/estimator.py backend/ops/evidence/utfpr/metric_replay.py backend/ops/evidence/utfpr/metric_nis.py backend/ops/evidence/utfpr/metric_development/runner.py
```

结果：退出码 1，仅命中 `estimator.py` 未修改调用点已有的 48 个 `SpeedRecord(**dict)` `[arg-type]` 错误；变更后的 runner 单独 Mypy 通过。

```text
PYTHONPATH=backend uv run --locked mypy --disable-error-code=arg-type backend/domain/speed/kalman.py backend/domain/speed/estimator.py backend/ops/evidence/utfpr/metric_replay.py backend/ops/evidence/utfpr/metric_nis.py backend/ops/evidence/utfpr/metric_development/runner.py
```

结果：退出码 0，`Success: no issues found in 5 source files`。仅屏蔽上述既有错误码，未屏蔽其他类型错误。

```text
uv lock --check
```

结果：退出码 0，`Resolved 114 packages in 3ms`。

## 提交

- `feat(speed): 增加纵向过程协方差处理`
- 本报告与实现位于同一提交；最终提交 SHA 由 `git rev-parse HEAD` 获取。

## v1 结果替代

- v1 manifest SHA256：`aea6b078f2adaee7700a39b48d9b02f81fdaed0f88e30b7c68ff76f0d6a62a48`
- v1 ledger SHA256：`0de0e1849acc24fc37fd193abf303ecba6d8b84d0ccc97f288abe4bd1c934efd`
- v1 recommendation 为 `baseline_regression`，primary admission 为 `false`，原因是 `mature_track_age_degraded` 与 `nis_tail_above_1_percent`。
- v1 点预测仍是有效 Set01 实验工件，但其错误的 `may_trigger_set03: true` 不得驱动 Set03；v1 输出保留不修改，由 `data/tests/utfpr_set01_kalman_directional_process_noise_v2.yaml` 的独立输出 supersede gate provenance。
- 详细替代说明：`.superpowers/sdd/h3-directional-process-noise-v1-supersession.md`。

## 风险与未执行项

- 按任务边界未运行真实 Set01 的 19 候选，因此 72/72、MAE/RMSE、四个 block 与 NIS 晋级门槛仍需主线程执行冻结实验后判定。
- 未读取 Set03，也未对 Set02/04/05 实体执行 stat/open/hash/遍历。
- scoped Mypy 的 48 个既有 `arg-type` baseline 未在本任务扩展修复。
