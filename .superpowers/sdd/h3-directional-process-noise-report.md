# H3 Motion-Aligned Longitudinal Process Covariance 实施报告

## 修改说明

- 在 `KalmanConfig` 增加默认关闭的 `parallel_process_noise_multiplier=1.0`。
- `KalmanFilter2D` 在 multiplier=1 或预测速度不大于 `1e-9 m/s` 时直接返回原 H2 各向同性 Q；其余情况使用 `A = q * (I + (multiplier - 1) * u u^T)` 离散化 Q。
- `update` 在 two-point 当前观测写入速度之前快照 posterior velocity；`predict_measurement` 使用同一未更新 posterior velocity，方向不依赖当前 innovation。
- point replay 与 pre-gate NIS replay 均通过同一 `KalmanConfig`/`KalmanFilter2D` 语义接入；离线入口只接受 1.0 或冻结的 4.0。
- treatment 仅允许 canonical covariance-aware legacy Kalman；baseline/full 始终传 1.0，候选网格保持 19。
- 新 Set01 配置输出固定为 `set01_kalman_directional_process_noise_v1`，runner 保留既有 no-overwrite 行为。
- H3 manifest 显式记录全局 `parallel_process_noise_multiplier: 4.0`；H2 multiplier=1 时不增加该字段，避免改变既有 manifest 字节。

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

## GREEN 与最终验证

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/test_kalman_speed.py backend/tests/unit/test_kalman_covariance_noise.py backend/tests/unit/test_speed_evidence.py backend/tests/unit/test_physics_speed_model.py backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py backend/tests/unit/ops/evidence/utfpr/test_metric_nis.py backend/tests/unit/ops/evidence/utfpr/test_metric_development.py
```

结果：退出码 0，164 passed。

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

结果：退出码 1，仅命中 `estimator.py` 未修改调用点已有的 48 个 `SpeedRecord(**dict)` `[arg-type]` 错误。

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

## 风险与未执行项

- 按任务边界未运行真实 Set01 的 19 候选，因此 72/72、MAE/RMSE、四个 block 与 NIS 晋级门槛仍需主线程执行冻结实验后判定。
- 未读取 Set03，也未对 Set02/04/05 实体执行 stat/open/hash/遍历。
- scoped Mypy 的 48 个既有 `arg-type` baseline 未在本任务扩展修复。
