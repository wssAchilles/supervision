# 论文级速度证据链

该目录描述如何把项目的速度估计结果转换为可复现、可审计的论文证据。检测、ByteTrack 和过线基础能力沿用 [Roboflow Supervision](https://github.com/roboflow/supervision)；真实速度真值采用 [BrnoCompSpeed](https://github.com/JakubSochor/BrnoCompSpeed) 官方 `gt_data.pkl`。

## 1. 环境与数据

```bash
uv sync --all-extras --frozen
export SUPERVISION_BENCHMARK_ROOT=/absolute/path/to/BrnoCompSpeed/dataset
```

公开数据不纳入 Git。版本化配置 `data/tests/brnocompspeed_evidence.yaml` 固定 session1/2/3 为 dev/validation/test，每个地点包含 left/center/right 三个视角和官方 SHA1。准备阶段会额外生成 SHA256，原始长视频与缓存目录均受 `.gitignore` 保护。

```bash
PYTHONPATH=backend uv run python -m ops.evidence.prepare_brno \
  --config data/tests/brnocompspeed_evidence.yaml \
  --split dev \
  --output-root data/benchmarks/brnocompspeed/dev
```

默认抽取前 6 分钟片段。`--no-video` 只校验文件、真值和清单，不运行 FFmpeg。准备命令不会自动删除原视频；需要释放空间时，必须显式调用受控清理。清理会先重新验证所有源视频和片段的 SHA256，任一文件不一致则不删除任何源文件。

```bash
PYTHONPATH=backend uv run python -m ops.evidence.prepare_brno \
  --cleanup-manifest data/benchmarks/brnocompspeed/dev/dataset_manifest.json
```

## 2. 预测事件

检测与跟踪应只运行一次，并把逐帧观测写入：

```text
data/cache/evidence/<dataset>/<clip>/<observation_hash>/
  observations.jsonl
  cache_manifest.json
```

每条观测至少包含 `frame_index`、`timestamp_s`、`tracker_id`、类别、边界框、检测置信度、接地点、世界点和标定质量。四组消融必须引用同一个 `observation_cache_hash`。

测速阶段输出 `predicted_events.csv`：

```text
clip,camera_id,measurement_line,tracker_id,timestamp_s,frame_index,
lane_id,class_name,predicted_speed_kmh,speed_uncertainty_kmh,
speed_confidence,distance_band,occlusion_band
```

不得把真值 vehicle ID 写入预测事件；匹配只能在运行时根据相机、测量线、车道、类别和过线时间完成。

也可以直接把同一份缓存重放到所选 profile，避免事先生成预测 CSV：

```bash
PYTHONPATH=backend uv run python -m ops.evidence.run_speed_benchmark \
  --truth-events data/benchmarks/brnocompspeed/dev/truth_events.csv \
  --observation-cache /path/to/<observation_hash> \
  --clip session1_left_0_360.mp4 --camera-id session1_left \
  --measurement-line X1 Y1 X2 Y2 --profile full \
  --output-root data/outputs/evidence
```

## 3. 运行和验证

对四个 profile 分别运行同一份观测缓存：

```bash
PYTHONPATH=backend uv run python -m ops.evidence.run_speed_benchmark \
  --truth-events data/benchmarks/brnocompspeed/dev/truth_events.csv \
  --predictions /path/to/predicted_events.csv \
  --profile full \
  --observation-cache-manifest /path/to/cache_manifest.json \
  --model yolo11n.pt \
  --output-root data/outputs/evidence
```

固定 profile 为 `baseline_regression`、`kalman`、`adaptive_fusion`、`full`。每个 run 生成真值、匹配、排除原因、总体与分层指标、消融记录和 `manifest.json`。默认匹配阈值为 0.5 秒，论文还需运行 0.25/0.5/1.0 秒敏感性分析。

```bash
PYTHONPATH=backend uv run python -m ops.evidence.verify_run \
  --run-dir data/outputs/evidence/<run-id> \
  --require-final

PYTHONPATH=backend uv run python -m ops.evidence.export_thesis_results \
  --run-dir data/outputs/evidence/<run-id>
```

最终测试运行必须满足：工作树干净、依赖锁一致、输出哈希无变化、非代理真值匹配数不少于 300、每个相机不少于 20。当前工具不会伪造样本数；不满足条件时不得把结果写入论文主表。

四个 run 使用同一 cache hash 后，可重复传入 `--run-dir` 并指定 `--output-dir`，自动生成四行消融表和对比图。

## 4. 当前外部阻塞

仓库不包含约 200 GB 的 BrnoCompSpeed 原始数据。官方仓库要求联系数据集维护者取得数据，因此本提交能够完成环境、适配、匹配、消融配置、审计与导出代码，但不能在没有数据的情况下生成 9 相机最终指标。
