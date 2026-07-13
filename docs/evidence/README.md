# 论文级速度证据链

该目录描述如何把项目的速度估计结果转换为可复现、可审计的多数据集论文证据。检测、
ByteTrack 和过线基础能力沿用 [Roboflow Supervision](https://github.com/roboflow/supervision)。
现行数据角色为：UTFPR 是速度主基准；TUMTraf R2 是 LiDAR annotation derived-reference
外部参考；TUMTraf R0/R1 与 INFRA-3DRC 只用于描述性、投影和跨传感器审计。
[BrnoCompSpeed](https://github.com/JakubSochor/BrnoCompSpeed) 保留为历史适配器，不是现行
唯一真值来源。

## 1. 环境与数据

```bash
uv sync --python 3.11 --all-extras --frozen
# 仅运行历史 BrnoCompSpeed 适配器时需要
export SUPERVISION_BENCHMARK_ROOT=/absolute/path/to/BrnoCompSpeed/dataset
```

Drive 资产下载器还需要系统安装 [Google Cloud CLI](https://cloud.google.com/sdk/docs/install)，
该工具不由 `uv sync` 提供。macOS 可在运行 fetch 命令前执行：

```bash
brew install --cask google-cloud-sdk
gcloud auth login
gcloud auth print-access-token >/dev/null
```

最后一条命令与 downloader 的认证调用一致；exit 0 表示当前登录可生成访问令牌。

### UTFPR Set01 关联 pilot

UTFPR 论文 [DOI 10.1109/TITS.2016.2606369](https://doi.org/10.1109/TITS.2016.2606369)
说明速度真值来自 inductive loop detector。XML 中的 `radar=True` 与 `<radar>` 是遗留
schema 名称，不表示雷达传感器；其中 `speed` 是每辆车的线圈标量速度，不是
`frame_start` 到 `frame_end` 的平均值。

官方代码固定在
[`7f1ac866d06c6b51dc55c16546d25f0e00c7b037`](https://github.com/dluvizon/vehicle-dsm/tree/7f1ac866d06c6b51dc55c16546d25f0e00c7b037)，
其[标注写出代码](https://github.com/dluvizon/vehicle-dsm/blob/7f1ac866d06c6b51dc55c16546d25f0e00c7b037/gst-plugin/tools/groundtruth/cvplayer.py#L103-L126)
将 `iframe` 转为 0-based，并写入 `frame_start=iframe`、`frame_end=iframe+40`；
[遗留 XML 读取器](https://github.com/dluvizon/vehicle-dsm/blob/7f1ac866d06c6b51dc55c16546d25f0e00c7b037/gst-plugin/src/gtruth/vehicles.cpp)
只支持读取这些 schema 字段。该区间用于车辆标注与关联，`iframe` 只作关联 anchor。
本地协议把区间端点解释为 inclusive，并在该 annotation window 内聚合预测；这是本地
评测方法，不是传感器平均窗口。事件固定使用
`source=utfpr_inductive_loop` 与 `measurement_line=utfpr_annotation_window`。

官方 upstream 数据链接由代码仓库 README 分为
[Part 1](https://drive.google.com/drive/folders/1xXgMhjpMUT-S7_-3BGwfiD4G2MvR9tKO)、
[Part 2](https://drive.google.com/drive/folders/1wCEzHvO8D_bbxqxbr8U2KlK0VZZwW58P) 和
[Part 3](https://drive.google.com/drive/folders/1mhHoKTX2Z6RQYCGxaWRT_W_gf-qGwJOZ)。
`thesis_datasets.yaml` 当前 `source_url` 是私有 Drive mirror；其再托管许可尚未确认，
不得把源码仓库的软件许可解释为数据许可。

Set01 pilot 以车牌区域覆盖率冻结 `measurement_id -> tracker_id` 关联。检测固定在 macOS
Apple Silicon 的 MPS 后端；MPS 不可用时命令会在视频解码前失败。

```bash
PYTHONPATH=backend uv run python -m ops.evidence.prepare_utfpr \
  --config data/tests/utfpr_evidence.yaml \
  --data-root data/cache/evidence/raw \
  --model yolo11n.pt \
  --bundle-output-dir data/cache/evidence/utfpr/Set01/pilot-bundle \
  --set-id Set01
```

该命令一次生成并原子发布：

```text
pilot-bundle/
  observation_cache/
    observations.jsonl
    cache_manifest.json
  truth_events.csv
  associations.csv
  associations.csv.manifest.json
  associations.csv.complete.json
  audit/
    association_sample.csv
  bundle_manifest.json
```

association CSV、manifest 与 completion marker 是 write-once 工件。CSV 和 manifest 可从
完全相同的崩溃残片恢复，completion marker 最后发布并绑定前两者的 SHA256；任一不同内容、
符号链接或已完成工件都会拒绝，不能覆盖。审计 CSV 使用 seed 0 和 measurement identity 的
SHA256 排序，固定抽取最多 30 条关联，输入顺序不会改变样本。

Set01 当前标定模式是 `utfpr_pixel_proxy`。bundle 必须保持 `pilot_only=true`、
`metric_speed_admitted=false` 和 `metric_units=pixel_proxy_not_meters`；它可用于关联规则
开发与人工审计，不得进入正式速度 MAE/RMSE 或论文主结果。正式 benchmark 还会强制
cache 的 `model_hash`、`detector_config.model_name` 与 run 的模型哈希和文件名一致。

### UTFPR Set03 官方几何资产

Set03 的 `lanes.xml` 与 `matrix.txt` 来自官方 subset03 文件夹，manifest 将它们与私有
Drive mirror 分开纳管。分别执行：

```bash
PYTHONPATH=backend uv run python -m ops.evidence.fetch_drive_asset \
  --config data/tests/thesis_datasets.yaml \
  --dataset utfpr_official_set03_geometry \
  --asset Set03_lanes.xml \
  --output-root data/cache/evidence/raw

PYTHONPATH=backend uv run python -m ops.evidence.fetch_drive_asset \
  --config data/tests/thesis_datasets.yaml \
  --dataset utfpr_official_set03_geometry \
  --asset Set03_matrix.txt \
  --output-root data/cache/evidence/raw
```

边界：IPM 坐标单位是 `px`；`60 px/m` 目前只作为 candidate，不是 trusted calibration。
官方源码提交
[`7f1ac866`](https://github.com/dluvizon/vehicle-dsm/blob/7f1ac866d06c6b51dc55c16546d25f0e00c7b037/gst-plugin/src/speed/speed.cpp#L14-L20)
先用 `dpixel / 60` 把二维 IPM 位移换算为米，再在
[`metric_calc_velocity_ipm`](https://github.com/dluvizon/vehicle-dsm/blob/7f1ac866d06c6b51dc55c16546d25f0e00c7b037/gst-plugin/src/speed/speed.cpp#L136-L150)
中将 `0.972/0.933/0.901` 乘到标量速度。因此 schema v2 对 `x/y` 同时应用车道
speed correction，使欧氏距离严格等价于官方速度乘数；不得只缩放纵向坐标或改为除法。
这些资产仅限研究使用，再分发许可未确认，因此 not redistributable；不得提交原始文件。

Set03 度量候选缓存使用版本化参数 `data/tests/utfpr_set03_metric_candidate.yaml`：
现有 `metric_candidate_full` 是 schema v1 历史候选，不得原地覆盖或继续生成 validation bundle；
schema v2 必须写入新的 `metric_candidate_full_v2` 目录。

```bash
PYTHONPATH=backend uv run --locked --all-extras python \
  -m ops.evidence.prepare_utfpr_metric_candidate \
  --config data/tests/utfpr_evidence.yaml \
  --parameters data/tests/utfpr_set03_metric_candidate.yaml \
  --data-root data/cache/evidence/raw \
  --model yolo11n.pt \
  --lanes data/cache/evidence/raw/utfpr/Set03/lanes.xml \
  --matrix data/cache/evidence/raw/utfpr/Set03/matrix.txt \
  --output-dir data/cache/evidence/utfpr/Set03/metric_candidate_full_v2
```

官方哈希对应的视频按 1-based 顺序解码为 24,301 帧；最后一个 eligible truth 的
关联锚点是 24,294，但物理测量窗口结束于 24,334。缓存必须精确到达冻结 EOF，并记录
未完整覆盖窗口的数量和 measurement ID 哈希。后续关联保留该事件在固定 eligible truth
分母中，但以 `truth_window_outside_decoded_range` 排除；禁止用尾部的部分窗口计算速度。
候选缓存始终保持 `calibration_trusted=false`、`metric_speed_admitted=false`，验证后准入
合同完成前不得进入正式 runner 或论文主表。

候选 cache 完成后生成固定 truth/association bundle：

```bash
PYTHONPATH=backend uv run --locked --all-extras python \
  -m ops.evidence.prepare_utfpr_set03_validation \
  --config data/tests/utfpr_evidence.yaml \
  --parameters data/tests/utfpr_set03_metric_candidate.yaml \
  --cache-dir data/cache/evidence/utfpr/Set03/metric_candidate_full_v2 \
  --truth data/cache/evidence/raw/utfpr/Set03/Set03_video01.xml \
  --output-dir data/cache/evidence/utfpr/Set03/validation_candidate_bundle_v2
```

该 bundle 保留全部 eligible truth，只将超出解码范围的窗口改为固定 unmatched 关联。
输出文件名是 `validation_bundle_manifest.json`，不会伪装成正式 dataset runner 所需的
`bundle_manifest.json`；四个 profile 的候选验证直接复用其中相同的 truth、association
artifact 和 observation cache。

真实哈希写入 `data/tests/utfpr_set03_metric_admission.yaml` 后，promotion 只复制已验证
observations，并生成新的 trusted cache 和正式 `bundle_manifest.json`；candidate 不原地修改：

```bash
PYTHONPATH=backend uv run --locked --all-extras python \
  -m ops.evidence.promote_utfpr_set03_metric \
  --contract data/tests/utfpr_set03_metric_admission.yaml \
  --candidate-cache data/cache/evidence/utfpr/Set03/metric_candidate_full_v2 \
  --validation-bundle data/cache/evidence/utfpr/Set03/validation_candidate_bundle_v2 \
  --output-dir data/cache/evidence/utfpr/formal_validation_v1/Set03
```

正式 validation 必须在干净 worktree 上运行 schema v2 protocol；protocol、bundle、cache
和 run provenance 的 `metric_admission_contract_hash` 必须完全相同：

```bash
PYTHONPATH=backend uv run --locked --all-extras python \
  -m ops.evidence.run_dataset_benchmark \
  --config data/tests/utfpr_evidence.yaml \
  --bundle-root data/cache/evidence/utfpr/formal_validation_v1 \
  --split validation \
  --model yolo11n.pt \
  --output-root data/outputs/evidence/utfpr-set03-validation \
  --formal-protocol data/tests/utfpr_set03_formal_protocol.yaml \
  --statistical-protocol data/tests/utfpr_set03_statistical_protocol.yaml
```

### 历史 BrnoCompSpeed 适配器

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

检测与跟踪应只运行一次。`SupervisionVideoProcessor.evidence_observations()` 在接地点融合和标定投影完成后、`SpeedEstimator`、Kalman/IMM、轨迹重建和离线修复之前保存逐帧观测。不得从最终 `FrameReport` 的 `ground_x_m`、`ground_y_m` 或任何速度字段反向构造缓存。

每条观测的字段集合必须恰好为：

```text
frame_index,timestamp_s,tracker_id,class_id,class_name,bbox,
detection_confidence,ground_contact_point,world_point,calibration_quality
```

其中 `calibration_quality` 是 `[0, 1]` 数值：`excellent=1.0`、`usable=0.7`、`unstable=0.0`；可信人工标定使用该基础分，自动标定取基础分与 `auto_calibration_confidence` 的较小值，其他未可信来源保守记为 `0.0`，未知质量分类拒绝写入。缓存明确不包含 speed、interval、profile、Kalman/RTS/IMM、重关联或离线修复字段。

将 processor 返回的只读副本保存为 JSON 列表后，用独立命令写入缓存：

```bash
PYTHONPATH=backend uv run python -m ops.evidence.build_observation_cache \
  --observations /path/to/pre_speed_observations.json \
  --metadata /path/to/cache_metadata.json \
  --output-dir data/cache/evidence/<dataset>/<clip>/<observation_hash>
```

metadata JSON 至少包含以下字段；哈希字符串、命令和两个配置对象均不得为空，`frame_range` 为包含首尾帧的两个非负整数：

```json
{
  "model_hash": "sha256:...",
  "video_hash": "sha256:...",
  "calibration_config_hash": "sha256:...",
  "detector_config": {"model": "yolo11n", "confidence": 0.25},
  "tracker_config": {"tracker": "bytetrack"},
  "frame_range": [0, 8999],
  "command": "python -m ops.evidence.build_observation_cache ..."
}
```

观测按 `(frame_index, tracker_id)` 排序，重复键拒绝；metadata 与排序后的观测共同生成确定性 hash。输出目录为：

```text
data/cache/evidence/<dataset>/<clip>/<observation_hash>/
  observations.jsonl
  cache_manifest.json
```

四组消融必须引用同一个 `observation_cache_hash`，只在 replay 阶段选择不同 profile。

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

仓库不包含约 200 GB 的 BrnoCompSpeed 原始数据，历史 9 相机对比仍需向维护者申请数据。
该限制不改变现行角色：UTFPR 承担主基准，TUMTraf R2 提供 derived-reference 外部参考，
TUMTraf R0/R1 与 INFRA-3DRC 仅进入审计结果。
