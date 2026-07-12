# 多数据集单目速度论文证据链 Implementation Plan

> **Superseded:** 本历史计划已由[当前证据链说明](../../evidence/README.md)取代。现行 UTFPR
> 真值是 inductive-loop scalar；`frame_start`/`frame_end` 是冻结的 annotation
> evaluation/aggregation interval，并采用本地 inclusive endpoint，不是传感器平均窗口。
> 下文仅保留为历史实施记录。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 以 UTFPR 形成单目速度主结果，以 TUMTraf 完成 LiDAR 外部验证，以 INFRA-3DRC 完成标定与跨传感器审计，并让全部论文数字可从不可变运行清单重建。

**Architecture:** Google Drive 只保存不可变原始资产；本地按数据集和片段下载、校验、解压并生成 observation cache。三个基础设施适配器统一输出既有 `SpeedGroundTruthEvent` 或审计记录，继续复用现有 matcher、四档 `SpeedExperimentProfile`、manifest、verify 和论文导出，不改动 FastAPI、WebSocket 与前端接口。

**Tech Stack:** Python 3.11、uv、stdlib `urllib/zipfile/xml.etree.ElementTree`、OpenCV、Ultralytics、Supervision、NumPy、SciPy、PyYAML、pytest、Ruff、Mypy。

---

## 交付节奏

| 周次 | 交付物 | 退出条件 |
|---|---|---|
| 1 | Drive 资产清单与按需恢复工具 | 三数据集可按 file ID 下载并校验，不长期占用本地原始 ZIP 空间 |
| 2 | UTFPR 真值适配器与单视频缓存 | Set01 的 XML 真值、测量线和 observation cache 可确定性生成 |
| 3 | UTFPR 单视频纵向 run | 手工抽查 30 个匹配，系统性匹配错误为 0 |
| 4 | UTFPR 五视频协议与四组消融 | 四个 profile 共用每个视频的 observation cache hash |
| 5 | 验证集不确定性校准与参数冻结 | Set03 只用于校准；冻结配置产生唯一 SHA256 |
| 6 | UTFPR 锁定测试和主结果 | Set02/04/05 合计至少 300 个无歧义匹配 |
| 7 | TUMTraf R2 LiDAR 外部验证 | 四个 R2 子集产生独立速度结果和质量门控统计 |
| 8 | TUMTraf R1/R0 鲁棒性与 INFRA 审计 | 有真值结果与无真值覆盖率结果严格分表 |
| 9 | 论文表图与干净环境复现 | 一条命令从 run 索引重建主表、图和证据索引 |

## Task 1：冻结云端数据资产清单与按需下载

**Files:**
- Create: `data/tests/thesis_datasets.yaml`
- Create: `backend/ops/evidence/fetch_drive_asset.py`
- Test: `backend/tests/unit/ops/evidence/test_fetch_drive_asset.py`
- Modify: `.gitignore`

- [ ] **Step 1: 写失败测试，锁定 Range 续传、大小和 SHA256 契约**

```python
def test_completed_asset_requires_expected_size_and_sha256(tmp_path: Path) -> None:
    file = tmp_path / "asset.bin"
    file.write_bytes(b"dataset")
    assert verify_asset(file, expected_size=7, expected_sha256=sha256(b"dataset").hexdigest())


def test_partial_asset_is_not_promoted(tmp_path: Path) -> None:
    partial = tmp_path / "asset.bin.part"
    partial.write_bytes(b"data")
    with pytest.raises(ValueError, match="size mismatch"):
        promote_verified_asset(partial, tmp_path / "asset.bin", 7, "unused")
```

- [ ] **Step 2: 运行测试并确认因模块不存在而失败**

Run: `PYTHONPATH=backend uv run pytest backend/tests/unit/ops/evidence/test_fetch_drive_asset.py -q`

Expected: FAIL with `ModuleNotFoundError: ops.evidence.fetch_drive_asset`。

- [ ] **Step 3: 实现最小 Drive 下载入口**

公开命令固定为：

```bash
PYTHONPATH=backend uv run python -m ops.evidence.fetch_drive_asset \
  --config data/tests/thesis_datasets.yaml \
  --dataset utfpr \
  --asset Set01_video01.h264 \
  --output-root data/cache/evidence/raw
```

实现要求：

- 使用 `gcloud auth print-access-token`，不新增 OAuth 依赖。
- 对 `https://www.googleapis.com/drive/v3/files/{file_id}?alt=media` 使用从当前 `.part` 字节数开始的 HTTP `Range`。
- 下载到 `.part`；大小和 Drive `sha256Checksum` 同时通过后原子改名。
- 清单记录 `dataset_id/file_id/name/size_bytes/sha256/license/role`。
- 配置固定三套根目录 ID：UTFPR `1HPCruFrPWiiVRfatXH8Am8NIatKRBykg`、TUMTraf `1tUGV7SerUYJ-KKW5r0InVOC7vMNfGh-P`、INFRA-3DRC `1tH3KHoomfHhoUH7dXBxUgMUXRBwThvTw`。
- `.gitignore` 忽略 `data/cache/evidence/raw/`、`extracted/` 和 `*.part`，但不忽略 YAML 清单。

- [ ] **Step 4: 运行单元检查**

Run:

```bash
PYTHONPATH=backend uv run pytest backend/tests/unit/ops/evidence/test_fetch_drive_asset.py -q
uv run ruff check backend/ops/evidence/fetch_drive_asset.py backend/tests/unit/ops/evidence/test_fetch_drive_asset.py
uv run mypy backend/ops/evidence/fetch_drive_asset.py
```

Expected: PASS，且清单中没有空 SHA256。

- [ ] **Step 5: 提交**

```bash
git add .gitignore data/tests/thesis_datasets.yaml backend/ops/evidence/fetch_drive_asset.py backend/tests/unit/ops/evidence/test_fetch_drive_asset.py
git commit -m "feat(evidence): 建立论文数据资产恢复链" -m "- 固化三套云端数据的文件标识与校验值
- 支持按需下载、断点续传和原子校验"
```

## Task 2：实现 UTFPR XML 真值适配器

**Files:**
- Create: `backend/infrastructure/benchmarks/utfpr.py`
- Test: `backend/tests/unit/test_utfpr_adapter.py`
- Create: `data/tests/utfpr_evidence.yaml`

- [ ] **Step 1: 用真实 XML 形状写失败测试**

```python
def test_utfpr_adapter_reads_inductive_loop_speed(tmp_path: Path) -> None:
    xml = tmp_path / "Set01_video01.xml"
    xml.write_text(
        """<GroundTruthRoot><gtruth>
        <vehicle iframe="71" lane="3" moto="False" radar="True">
          <region h="35" w="106" x="1632" y="930"/>
          <radar frame_start="71" frame_end="111" speed="56.65"/>
        </vehicle></gtruth><videoframes total="6918"/></GroundTruthRoot>"""
    )
    events = UTFPRSpeedAdapter(fps=30.15).load_ground_truth(xml, set_id="Set01")
    assert events[0].gt_speed_kmh == 56.65
    assert events[0].frame_index == 71
    assert events[0].lane_id == "3"
    assert events[0].source == "utfpr_inductive_loop"
```

同时覆盖：`radar=False`、缺少 `<radar>`、非法速度、重复 measurement ID、摩托车类别和带 `（副本）` 的云端文件名规范化。

- [ ] **Step 2: 运行失败测试**

Run: `PYTHONPATH=backend uv run pytest backend/tests/unit/test_utfpr_adapter.py -q`

Expected: FAIL with missing `UTFPRSpeedAdapter`。

- [ ] **Step 3: 用 stdlib ElementTree 实现适配器**

固定映射：

```python
SpeedGroundTruthEvent(
    dataset_id="utfpr",
    clip=canonical_video_stem,
    camera_id=f"utfpr_{set_id.lower()}",
    measurement_id=f"{set_id}:{canonical_video_stem}:{ordinal}",
    measurement_line="speed_belt",
    frame_index=int(vehicle.attrib["iframe"]),
    timestamp_s=int(vehicle.attrib["iframe"]) / 30.15,
    lane_id=vehicle.attrib["lane"],
    class_name="motorcycle" if vehicle.attrib["moto"] == "True" else "vehicle",
    gt_speed_kmh=float(radar.attrib["speed"]),
    source="utfpr_inductive_loop",
    confidence=1.0,
)
```

只接收 `vehicle@radar=True` 且具有有限、非负 `radar@speed` 的事件。测量线从同一 XML 中所有有效 `region` 的底边 `y+h` 中位数生成水平线 `(0, median_y) -> (1920, median_y)`；速度值不得参与测量线生成。

- [ ] **Step 4: 固定数据划分**

`data/tests/utfpr_evidence.yaml` 固定：

- `Set01`: `dev`，高质量。
- `Set03`: `validation`，自然/人工噪声。
- `Set02`: `test`，严重光照。
- `Set04`: `test`，噪声与雨。
- `Set05`: `test`，严重光照与运动模糊。
- FPS 固定为论文报告的 `30.15`；分辨率固定 `1920x1080`。
- 每个 set 声明 Drive file ID、视频字节数、XML file ID 和 SHA256。

- [ ] **Step 5: 验证并提交**

```bash
PYTHONPATH=backend uv run pytest backend/tests/unit/test_utfpr_adapter.py -q
uv run ruff check backend/infrastructure/benchmarks/utfpr.py backend/tests/unit/test_utfpr_adapter.py
uv run mypy backend/infrastructure/benchmarks/utfpr.py
git add backend/infrastructure/benchmarks/utfpr.py backend/tests/unit/test_utfpr_adapter.py data/tests/utfpr_evidence.yaml
git commit -m "feat(evidence): 接入 UTFPR 感应线圈真值" -m "- 将官方 XML 转换为统一速度事件
- 固定开发验证测试划分与测量线生成规则"
```

## Task 3：生成一次检测跟踪、多 profile 复用的 observation cache

**Files:**
- Create: `backend/ops/evidence/build_observation_cache.py`
- Modify: `backend/infrastructure/cv/video_processor.py`
- Test: `backend/tests/unit/ops/evidence/test_build_observation_cache.py`

- [ ] **Step 1: 写失败测试，证明缓存不含 profile 输出**

测试注入已有 fake detector/adapter，断言每条记录仅含 `_OBSERVATION_FIELDS`：`frame_index/timestamp_s/tracker_id/class_name/bbox/detection_confidence/ground_contact_point/world_point/calibration_quality`，并断言同一输入重复生成相同 hash。

- [ ] **Step 2: 运行失败测试**

Run: `PYTHONPATH=backend uv run pytest backend/tests/unit/ops/evidence/test_build_observation_cache.py -q`

Expected: FAIL because command and extraction helper do not exist。

- [ ] **Step 3: 增加最小原始观测导出边界**

在 `SupervisionVideoProcessor` 中增加只读方法：

```python
def evidence_observations(self) -> list[dict[str, Any]]:
    """Extract profile-independent tracking observations from frame_reports."""
```

运行 processor 时强制 `trajectory_reconstruction_enabled=False`；从每帧报告的 track、接地点和世界点构造缓存，丢弃已计算的速度、置信区间和离线修复字段。不得为此重写 `process_frames()`。

- [ ] **Step 4: 实现命令**

```bash
PYTHONPATH=backend uv run python -m ops.evidence.build_observation_cache \
  --dataset-config data/tests/utfpr_evidence.yaml \
  --split dev \
  --model yolo11n.pt \
  --output-root data/cache/evidence/observations
```

缓存目录固定为 `data/cache/evidence/observations/{dataset}/{clip}/{hash}/`，继续调用既有 `write_observation_cache()`。metadata 必须包含模型哈希、视频哈希、标定配置哈希、检测阈值、tracker 配置、帧范围和命令。

- [ ] **Step 5: 验证并提交**

```bash
PYTHONPATH=backend uv run pytest backend/tests/unit/ops/evidence/test_build_observation_cache.py backend/tests/unit/test_evidence_ops.py -q
uv run ruff check backend/ops/evidence/build_observation_cache.py backend/infrastructure/cv/video_processor.py
uv run mypy backend/ops/evidence/build_observation_cache.py
git add backend/ops/evidence/build_observation_cache.py backend/infrastructure/cv/video_processor.py backend/tests/unit/ops/evidence/test_build_observation_cache.py
git commit -m "feat(evidence): 生成可复用观测缓存" -m "- 将检测跟踪观测与速度 profile 解耦
- 固化模型标定和输入数据哈希"
```

## Task 4：打通 UTFPR Set01 单视频纵向实验

**Files:**
- Create: `backend/ops/evidence/prepare_utfpr.py`
- Create: `backend/ops/evidence/audit_matches.py`
- Test: `backend/tests/integration/test_utfpr_evidence_pipeline.py`

- [ ] **Step 1: 写小型端到端失败测试**

用 60 帧固定 fixture 运行：XML → truth CSV → observation cache → `full` replay → matcher → `write_evidence_run()` → `verify_run()`。断言 `manifest.json`、`truth_events.csv`、`match_results.csv`、`metrics.json`、`stratified_metrics.csv`、`exclusions.csv`、表格和图片均存在。

- [ ] **Step 2: 实现准备命令**

`prepare_utfpr` 只负责恢复指定资产、规范化 `（副本）` 后缀、验证哈希、写真值 CSV 和测量线 JSON；不运行检测器。

- [ ] **Step 3: 实现匹配审计导出**

`audit_matches` 从 run 中按固定 seed `0` 抽取 30 个 matched event，输出 `audit/index.csv` 和每个事件前后各 15 帧的带测量线、tracker ID、预测/真值速度叠加图。审计者只填写 `correct/incorrect/ambiguous`，不得修改预测或真值。

- [ ] **Step 4: 运行 Set01 全链路**

先运行 `full`，默认匹配阈值 `0.5s`、歧义 margin `0.05s`。若 30 个审计事件出现系统性时间偏移，只允许修复事件时间或测量线定义后重新生成全部结果，不允许为单车手工配对。

- [ ] **Step 5: 验证并提交**

```bash
PYTHONPATH=backend uv run pytest backend/tests/integration/test_utfpr_evidence_pipeline.py -q
SET01_RUN=$(ls -dt data/outputs/evidence/*-full | head -1)
PYTHONPATH=backend uv run python -m ops.evidence.verify_run --run-dir "$SET01_RUN"
git add backend/ops/evidence/prepare_utfpr.py backend/ops/evidence/audit_matches.py backend/tests/integration/test_utfpr_evidence_pipeline.py
git commit -m "feat(evidence): 打通 UTFPR 单视频证据链" -m "- 串联真值缓存匹配与运行校验
- 增加确定性人工匹配抽查包"
```

Set01 运行完成后立即执行上述命令；run 路径来自程序输出，不进入版本化配置。

## Task 5：支持多片段聚合与数据集级验收策略

**Files:**
- Create: `backend/ops/evidence/run_dataset_benchmark.py`
- Modify: `backend/ops/evidence/core.py`
- Test: `backend/tests/unit/test_evidence_ops.py`

- [ ] **Step 1: 写失败测试替换硬编码 3 地点/9 相机规则**

```python
def test_utfpr_final_policy_requires_three_test_sets_and_300_matches(tmp_path: Path) -> None:
    policy = EvidenceAcceptancePolicy(
        minimum_matches=300,
        minimum_groups={"camera_id": 3},
        minimum_matches_per_group={"camera_id": 50},
    )
    assert verify_run(tmp_path, require_final=True, policy=policy) == []
```

保留 Brno 原有策略测试，证明默认 Brno 协议仍可要求 3 地点、9 相机和每相机 20 个匹配。

- [ ] **Step 2: 实现不可变验收策略**

新增 frozen dataclass：

```python
@dataclass(frozen=True)
class EvidenceAcceptancePolicy:
    minimum_matches: int
    minimum_groups: Mapping[str, int]
    minimum_matches_per_group: Mapping[str, int]
    require_clean: bool = True
    reject_proxy_ground_truth: bool = True
```

`verify_run` 从 manifest 的 `acceptance_policy` 读取并复核，不接受命令行临时降低正式阈值。UTFPR 正式策略为：测试总匹配 ≥300、三个测试 set 均有结果、每 set ≥50。

- [ ] **Step 3: 实现数据集级 runner**

一次加载每个 clip 的 truth 和 observation cache，对四个 profile 分别聚合所有 clip 后各写一个 run。四个 run 的 `dataset_file_hashes`、模型哈希和按 clip 排序的 `observation_cache_hashes` 必须完全相同；`aggregate_ablation_runs` 接受 cache hash 映射的 canonical hash。

- [ ] **Step 4: 验证并提交**

```bash
PYTHONPATH=backend uv run pytest backend/tests/unit/test_evidence_ops.py -q
uv run ruff check backend/ops/evidence/core.py backend/ops/evidence/run_dataset_benchmark.py
uv run mypy backend/ops/evidence/core.py backend/ops/evidence/run_dataset_benchmark.py
git add backend/ops/evidence/core.py backend/ops/evidence/run_dataset_benchmark.py backend/tests/unit/test_evidence_ops.py
git commit -m "feat(evidence): 支持数据集级速度实验" -m "- 聚合多片段并复用统一观测缓存
- 将最终验收规则改为协议驱动"
```

## Task 6：验证集不确定性校准与 UTFPR 锁定测试

**Files:**
- Create: `backend/domain/speed/interval_calibration.py`
- Create: `backend/ops/evidence/calibrate_uncertainty.py`
- Modify: `backend/ops/evidence/replay.py`
- Test: `backend/tests/unit/test_interval_calibration.py`

- [ ] **Step 1: 写失败测试**

使用 split conformal 的绝对标准化残差 `abs(pred-gt)/max(raw_sigma, 0.1)`；断言固定验证样本得到确定性 P50/P90 multiplier，测试数据不参与 `fit()`，空验证集和非有限区间明确报错。

- [ ] **Step 2: 实现最小校准器**

```python
@dataclass(frozen=True)
class IntervalCalibration:
    p50_multiplier: float
    p90_multiplier: float
    validation_run_ids: tuple[str, ...]
    validation_hash: str
```

分位数使用有限样本 conformal 下标 `ceil((n + 1) * coverage) - 1`。输出 `data/tests/utfpr_uncertainty_calibration.json`，内容包含验证 run ID、样本数、分位乘数和输入哈希。

- [ ] **Step 3: 将冻结校准注入 full profile replay**

`run_dataset_benchmark --calibration-file ...` 只改变预测区间，不改变点速度；baseline、kalman、adaptive_fusion 同样应用相同的冻结展示校准以保证覆盖率比较口径一致。manifest 记录校准文件哈希。

- [ ] **Step 4: 执行协议**

1. Set01 开发调试。
2. Set03 运行四 profile，选择所有非测试参数并拟合区间校准。
3. 提交冻结的 `utfpr_evidence.yaml` 与校准 JSON。
4. 确认工作树干净后，首次运行 Set02/04/05。
5. 对测试集只运行一次正式配置；代码错误导致作废时保留作废 run 及原因。

- [ ] **Step 5: 验证并提交**

```bash
PYTHONPATH=backend uv run pytest backend/tests/unit/test_interval_calibration.py backend/tests/unit/test_evidence_ops.py -q
git add backend/domain/speed/interval_calibration.py backend/ops/evidence/calibrate_uncertainty.py backend/ops/evidence/replay.py backend/tests/unit/test_interval_calibration.py data/tests/utfpr_uncertainty_calibration.json
git commit -m "feat(evidence): 冻结速度区间校准" -m "- 使用验证集校准 P50 与 P90 区间
- 阻止锁定测试数据参与参数选择"
```

## Task 7：实现 TUMTraf R2 LiDAR 参考速度适配器

**Files:**
- Create: `backend/infrastructure/benchmarks/tumtraf.py`
- Create: `backend/ops/evidence/prepare_tumtraf.py`
- Test: `backend/tests/unit/test_tumtraf_adapter.py`
- Create: `data/tests/tumtraf_evidence.yaml`

- [ ] **Step 1: 写 OpenLABEL fixture 失败测试**

fixture 包含同一 object UUID 的连续 3D box、纳秒时间戳、相机/激光雷达外参和图像帧。断言适配器按 UUID 排序、投影地面接触点、在 speed belt 过线时插值时间，并由世界坐标轨迹计算参考速度。

- [ ] **Step 2: 实现 R2 参考轨迹质量门控**

固定规则：

- 只接受官方 machine-readable object UUID，不以相机 tracker ID 作为真值 ID。
- 至少 1.0 秒、至少 10 个同步点、累计位移至少 2 米。
- 时间戳严格递增；间隔超过 0.2 秒的轨迹在缺口处分段。
- 用 5 点二阶 Savitzky–Golay 平滑世界坐标；速度为过线时刻前后 0.5 秒中心差分的中位数。
- 类别只映射 car/truck/bus/motorcycle；行人、自行车不进入车辆速度主结果。
- 3D 点投影到相机后超出图像、深度非正或多候选关联差小于 0.05 秒时排除。
- 输出 `source="tumtraf_lidar_track"`，confidence 由轨迹长度、同步完整率和投影有效率的最小值给出。

- [ ] **Step 3: 固定 R2 外部验证配置**

`R2_S1–R2_S4` 全部为 `external_test`，不用于 UTFPR 参数校准。每个子集单独输出指标，最终只做 macro average，不把事件与 UTFPR 混成一张总体 MAE。

`prepare_tumtraf` 将按官方时间戳排序的相机图像暴露为既有 `VideoFrame` 迭代器，因此 observation cache 和四档 replay 仍走 Task 3/5 的同一入口，不为图像序列建立第二套检测跟踪实现。

- [ ] **Step 4: 验证并提交**

```bash
PYTHONPATH=backend uv run pytest backend/tests/unit/test_tumtraf_adapter.py -q
uv run ruff check backend/infrastructure/benchmarks/tumtraf.py backend/ops/evidence/prepare_tumtraf.py
uv run mypy backend/infrastructure/benchmarks/tumtraf.py
git add backend/infrastructure/benchmarks/tumtraf.py backend/ops/evidence/prepare_tumtraf.py backend/tests/unit/test_tumtraf_adapter.py data/tests/tumtraf_evidence.yaml
git commit -m "feat(evidence): 接入 TUMTraf LiDAR 参考速度" -m "- 从官方三维轨迹生成独立速度事件
- 增加同步投影和轨迹质量门控"
```

## Task 8：TUMTraf 恶劣条件与 INFRA-3DRC 标定审计

**Files:**
- Create: `backend/infrastructure/benchmarks/infra_3drc.py`
- Create: `backend/ops/evidence/audit_multisensor_calibration.py`
- Test: `backend/tests/unit/test_multisensor_benchmarks.py`
- Create: `data/tests/infra_3drc_evidence.yaml`

- [ ] **Step 1: 写多传感器投影 fixture 失败测试**

构造已知内外参、相机 bbox、雷达点和 LiDAR 点，断言投影像素、bbox 内点比例、最近 3D 距离和无效深度排除原因。

- [ ] **Step 2: 实现 INFRA 审计**

使用官方 `calibration.json/scene.json`、camera annotation 和同步雷达/LiDAR帧。每 scene 输出：有效投影率、camera bbox 内雷达点比例、bbox 与投影点中心距离、距离分层统计、白天/黄昏/夜间分层和排除原因。不得从稀疏帧推导连续速度 MAE。

- [ ] **Step 3: 固定 TUMTraf R0/R1 结论边界**

先执行 schema audit：

- 若 R0/R1 提供稳定官方 object UUID 和连续世界坐标，复用 Task 7 生成速度真值。
- 若缺少任一条件，只报告检测覆盖率、轨迹连续率、标定质量和拒绝率，结果标记 `no_speed_ground_truth=true`，禁止进入 MAE/RMSE 表。
- R1_S1 标记 `snow`，R1_S2 标记 `fog`；R0 作为常规条件，不参与 UTFPR 参数冻结。

- [ ] **Step 4: 验证并提交**

```bash
PYTHONPATH=backend uv run pytest backend/tests/unit/test_multisensor_benchmarks.py -q
uv run ruff check backend/infrastructure/benchmarks/infra_3drc.py backend/ops/evidence/audit_multisensor_calibration.py
uv run mypy backend/infrastructure/benchmarks/infra_3drc.py
git add backend/infrastructure/benchmarks/infra_3drc.py backend/ops/evidence/audit_multisensor_calibration.py backend/tests/unit/test_multisensor_benchmarks.py data/tests/infra_3drc_evidence.yaml
git commit -m "feat(evidence): 增加跨传感器标定审计" -m "- 量化相机雷达与激光雷达投影一致性
- 隔离无速度真值的鲁棒性结果"
```

## Task 9：统一论文导出、证据索引和干净环境复现

**Files:**
- Modify: `backend/ops/evidence/export_thesis_results.py`
- Create: `backend/ops/evidence/reproduce_thesis.py`
- Test: `backend/tests/integration/test_thesis_reproduction.py`
- Create: `docs/evidence-reproduction.md`

- [ ] **Step 1: 写失败集成测试**

给定三个小型已验证 run 索引，断言一条命令生成：UTFPR 主表、四档消融表、区间校准图、TUMTraf 外部验证表、INFRA 标定审计表、匹配敏感性图、失败案例索引和 `evidence_index.json`。LaTeX 数字必须与源 JSON 精确一致。

- [ ] **Step 2: 实现唯一论文入口**

```bash
PYTHONPATH=backend uv run python -m ops.evidence.reproduce_thesis \
  --run-index data/outputs/evidence/frozen_run_index.yaml \
  --output-dir data/outputs/evidence/thesis
```

`frozen_run_index.yaml` 只引用通过 `verify_run` 的 run ID 和 manifest hash。导出器拒绝 dirty 正式 run、代理真值、缺失四 profile、cache hash 不一致、测试集配置与冻结哈希不一致或手改输出。

- [ ] **Step 3: 完成最终验证**

```bash
PYTHONPATH=backend uv run pytest -q
uv run ruff check backend/ops/evidence backend/infrastructure/benchmarks backend/domain/speed
uv run mypy backend/ops/evidence backend/infrastructure/benchmarks/utfpr.py backend/infrastructure/benchmarks/tumtraf.py backend/infrastructure/benchmarks/infra_3drc.py backend/domain/speed/interval_calibration.py
PYTHONPATH=backend uv run python -m ops.evidence.reproduce_thesis --run-index data/outputs/evidence/frozen_run_index.yaml --output-dir /tmp/thesis-reproduction
```

Expected：测试全部通过；`/tmp/thesis-reproduction/evidence_index.json` 中每个论文产物均有 SHA256 和上游 run ID。

- [ ] **Step 4: 独立复现审计**

在新 worktree 中执行 `uv sync --all-extras`，只从 Drive 和版本化清单恢复所需资产，从空 cache/output 开始运行。记录总耗时、峰值磁盘、失败重试、最终 commit 和环境版本；完成后删除本地原始 ZIP，保留 observation cache、run 和复现日志。

- [ ] **Step 5: 提交**

```bash
git add backend/ops/evidence/export_thesis_results.py backend/ops/evidence/reproduce_thesis.py backend/tests/integration/test_thesis_reproduction.py docs/evidence-reproduction.md
git commit -m "feat(evidence): 自动重建论文结果" -m "- 汇总三数据集表图与证据索引
- 增加干净环境的一命令复现入口"
```

## 最终验收

- UTFPR Set02/04/05 合计至少 300 个无歧义匹配，每个 set 至少 50 个。
- 四档 profile 对每个 clip 使用完全相同的 observation cache hash、模型哈希和真值哈希。
- P50/P90 区间仅由 Set03 校准，锁定测试不参与任何参数选择。
- TUMTraf R2 四个子集独立报告；R0/R1 无机器可读连续真值时不输出速度误差。
- INFRA-3DRC 只输出标定和空间一致性结论。
- 30 个 UTFPR 匹配及每个 TUMTraf R2 子集 10 个关联完成人工抽查；系统性错误使对应 run 作废。
- 所有主表、消融表和图都能追溯到 run ID、Git commit、uv.lock、模型、数据、配置和 cache 哈希。
- 正式结论只能表述为“在多个真实道路公开数据集上验证”，不能表述为作者已完成自建硬件现场部署。
