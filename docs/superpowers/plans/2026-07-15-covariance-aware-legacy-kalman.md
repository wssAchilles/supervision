# UTFPR 协方差感知 Legacy Kalman Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 UTFPR V2 离线 `kalman` replay 显式消费米制测量协方差，同时证明默认生产和其他 profile 行为不变。

**Architecture:** 在现有 `SpeedEstimator` legacy 路径追加默认 `None` 的逐调用测量协方差，并直接复用 `KalmanFilter2D.update(measurement_noise=...)`。V2 replay 只增加默认关闭的 evidence 开关，不新增滤波器、profile、配置对象或依赖。

**Tech Stack:** Python 3.11、NumPy、pytest、uv、Ruff、Mypy。

---

### Task 1：锁定 replay manipulation 契约

**Files:**
- Modify: `backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py`

- [ ] **Step 1: 写 treatment-engagement 失败测试**

先让现有 `_observation()` 接受显式 covariance：

```python
def _observation(
    *,
    frame_index: int = 10,
    tracker_id: int = 7,
    lane_id: str | None = "1",
    world_point_m: tuple[float, float] = (3.0, 5.0),
    world_covariance_m2: tuple[tuple[float, float], tuple[float, float]] = (
        (0.04, 0.0),
        (0.0, 0.09),
    ),
) -> MetricObservationV2:
    return MetricObservationV2.from_mapping(
        {
            # 保留现有字段；只把 covariance 行替换为：
            "world_covariance_m2": [list(row) for row in world_covariance_m2],
        }
    )
```

增加完整的合成 replay helper：

```python
def _covariance_kalman_replay(
    covariance: tuple[tuple[float, float], tuple[float, float]],
    *,
    enabled: bool | None,
):
    points = (
        (0.0, 0.0),
        (0.1, 0.0),
        (0.2, 0.0),
        (0.6, 0.0),
        (0.4, 0.0),
        (0.5, 0.0),
        (0.6, 0.0),
        (0.7, 0.0),
    )
    observations = tuple(
        _observation(
            frame_index=frame_index,
            world_point_m=point,
            world_covariance_m2=covariance,
        )
        for frame_index, point in enumerate(points, start=1)
    )
    kwargs = {}
    if enabled is not None:
        kwargs["covariance_aware_legacy_kalman"] = enabled
    return replay_metric_observations_v2(
        observations,
        profile=SpeedExperimentProfile.named("kalman"),
        lane_affines={"1": (1.0, 0.0)},
        point_calibration_hash="c" * 64,
        clip="synthetic",
        camera_id="synthetic",
        tuning=MetricReplayTuning(
            q_low=0.20,
            velocity_initialization="zero",
            full_gap_fill_source_frames=0,
        ),
        **kwargs,
    )


def _uncalibrated_speeds(result) -> tuple[float, ...]:
    return tuple(
        float(track["uncalibrated_speed_kmh"])
        for report in result.reports
        for track in report["active_tracks"]
        if track.get("uncalibrated_speed_kmh") is not None
    )


def _velocity_x_series(result) -> tuple[float, ...]:
    return tuple(
        float(track["velocity_x_mps"])
        for report in result.reports
        for track in report["active_tracks"]
        if track.get("velocity_x_mps") is not None
    )
```

再写 RED：

```python
def test_covariance_aware_legacy_kalman_changes_speed_response() -> None:
    low = _covariance_kalman_replay(((0.01, 0.0), (0.0, 0.01)), enabled=True)
    high = _covariance_kalman_replay(((1.0, 0.0), (0.0, 1.0)), enabled=True)

    assert _uncalibrated_speeds(low) != _uncalibrated_speeds(high)
    assert _velocity_x_series(low) != _velocity_x_series(high)
```

该测试使用真实 replay 和真实 Kalman，不以 source covariance 字段代替状态响应。

- [ ] **Step 2: 运行 RED 并确认失败原因**

Run:

```bash
PYTHONPATH=backend uv run --locked pytest \
  backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py::test_covariance_aware_legacy_kalman_changes_speed_response -q
```

Expected: FAIL，原因是 `replay_metric_observations_v2()` 尚不接受
`covariance_aware_legacy_kalman`。

- [ ] **Step 3: 增加兼容性和边界 RED 测试**

在测试文件导入 `json` 和 `KalmanFilter2D`，增加以下完整测试：

```python
def _canonical_reports(result) -> bytes:
    return json.dumps(
        result.reports,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def test_covariance_aware_legacy_kalman_is_default_off() -> None:
    covariance = ((0.04, 0.01), (0.01, 0.09))
    omitted = _covariance_kalman_replay(covariance, enabled=None)
    explicit_false = _covariance_kalman_replay(covariance, enabled=False)
    other_covariance = _covariance_kalman_replay(
        ((1.0, 0.0), (0.0, 1.0)),
        enabled=False,
    )

    assert _canonical_reports(omitted) == _canonical_reports(explicit_false)
    assert _uncalibrated_speeds(omitted) == _uncalibrated_speeds(other_covariance)


def test_covariance_aware_legacy_kalman_uses_full_matrix() -> None:
    low_x = _covariance_kalman_replay(((0.01, 0.0), (0.0, 1.0)), enabled=True)
    high_x = _covariance_kalman_replay(((1.0, 0.0), (0.0, 0.01)), enabled=True)

    assert _uncalibrated_speeds(low_x) != _uncalibrated_speeds(high_x)


def test_covariance_aware_legacy_kalman_passes_exact_metric_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    covariance = ((0.04, 0.01), (0.01, 0.09))
    captured: list[object] = []
    original_update = KalmanFilter2D.update

    def recording_update(self, position, timestamp_sec, measurement_noise=None):
        captured.append(measurement_noise)
        return original_update(self, position, timestamp_sec, measurement_noise)

    monkeypatch.setattr(KalmanFilter2D, "update", recording_update)
    _covariance_kalman_replay(covariance, enabled=True)

    assert captured
    assert captured == [[list(row) for row in covariance]] * len(captured)


def test_covariance_aware_legacy_kalman_rejects_other_profiles() -> None:
    observation = _observation()

    with pytest.raises(ValueError, match="only valid for the kalman profile"):
        replay_metric_observations_v2(
            (observation,),
            profile=SpeedExperimentProfile.named("full"),
            lane_affines={"1": (1.0, 0.0)},
            point_calibration_hash="c" * 64,
            clip="synthetic",
            camera_id="synthetic",
            covariance_aware_legacy_kalman=True,
        )
```

用 `dataclasses.replace(SpeedExperimentProfile.named("kalman"), use_adaptive_fusion=True)` 再调用一次，
并断言同样报错，锁定 canonical profile 全字段比较而不是只检查 `name`。

### Task 2：最小传递米制 covariance

**Files:**
- Modify: `backend/domain/speed/estimator.py:89`
- Modify: `backend/ops/evidence/utfpr/metric_replay.py:98`
- Test: `backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py`

- [ ] **Step 1: 扩展 estimator 的默认关闭参数**

在 `SpeedEstimator.update()` 参数末尾增加：

```python
legacy_kalman_measurement_covariance_m2: list[list[float]] | None = None,
```

两个 legacy 入口将其传给 `_legacy_update()`。在 `_legacy_update()` 参数末尾增加同名参数；创建或
更新 `KalmanFilter2D` 后，仅在参数非空时调用：

```python
kalman_state = kalman_filter.update(
    world_position,
    timestamp_sec,
    measurement_noise=legacy_kalman_measurement_covariance_m2,
)
```

参数为空时保留原来的双参数调用。warm-up 和后续更新两处必须使用相同分支。

- [ ] **Step 2: 在 V2 replay 中增加 evidence-only opt-in**

在 `replay_metric_observations_v2()` 增加 keyword-only 参数：

```python
covariance_aware_legacy_kalman: bool = False,
```

验证显式开启时
`profile == SpeedExperimentProfile.named("kalman")`。调用 estimator 时增加：

```python
legacy_kalman_measurement_covariance_m2=(
    covariance if covariance_aware_legacy_kalman else None
),
```

不要调用 `_measurement_covariance()`，不要修改 `MetricReplayTuning`，不要增加 covariance scale。
若该参数进入 adaptive 分支或 `process_noise is None` 的 legacy 分支，立即抛出 `ValueError`。

- [ ] **Step 3: 运行目标测试到 GREEN**

Run:

```bash
PYTHONPATH=backend uv run --locked pytest \
  backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py -q
```

Expected: 全部 PASS；manipulation test 的两组速度不同，默认关闭的 canonical reports 相同。

### Task 3：证明默认路径没有回归

**Files:**
- Test: `backend/tests/unit/test_speed_evidence.py`
- Test: `backend/tests/unit/test_kalman_covariance_noise.py`
- Test: `backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py`

- [ ] **Step 1: 运行共享 estimator 与 Kalman 回归**

```bash
PYTHONPATH=backend uv run --locked pytest \
  backend/tests/unit/test_speed_evidence.py \
  backend/tests/unit/test_kalman_covariance_noise.py \
  backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py -q
```

Expected: 全部 PASS。

- [ ] **Step 2: 执行改动文件质量检查**

```bash
uv run --locked ruff check \
  backend/domain/speed/estimator.py \
  backend/ops/evidence/utfpr/metric_replay.py \
  backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py
uv run --locked ruff format --check \
  backend/domain/speed/estimator.py \
  backend/ops/evidence/utfpr/metric_replay.py \
  backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py
PYTHONPATH=backend uv run --locked mypy \
  backend/ops/evidence/utfpr/metric_replay.py
uv lock --check
```

Expected: 所有命令退出码为 0。`estimator.py` 的既有 scoped Mypy baseline 不在本任务扩展。

### Task 4：审查、全量验证与提交

**Files:**
- Modify only if Critical/Important review findings require it:
  `backend/domain/speed/estimator.py`
  `backend/ops/evidence/utfpr/metric_replay.py`
  `backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py`

- [ ] **Step 1: 独立审查**

规格审查只检查：默认兼容、米制单位、完整矩阵传递、profile 隔离、无真实数据读取。代码质量审查
只阻塞 Critical/Important finding；Minor 记录后延期。

- [ ] **Step 2: 运行全量 pytest**

```bash
PYTHONPATH=backend uv run --locked pytest -q
```

Expected: 全部 PASS。

- [ ] **Step 3: 提交实现**

```bash
git add \
  backend/domain/speed/estimator.py \
  backend/ops/evidence/utfpr/metric_replay.py \
  backend/tests/unit/ops/evidence/utfpr/test_metric_replay.py
git commit -m "fix(evidence): 传递基础 Kalman 米制协方差" -m "- 默认关闭并保持生产与既有 profile 行为不变
- 用合成 manipulation 测试证明测量协方差进入状态更新"
```

本计划结束时只证明 treatment wiring 正确，不运行 Set01/Set03，也不生成新的科研效果结论。
