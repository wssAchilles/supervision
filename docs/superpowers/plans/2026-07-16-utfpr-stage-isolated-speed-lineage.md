# UTFPR 阶段隔离速度研发执行记录

本分支按已批准的 UTFPR Set01/Set03 阶段隔离速度研发计划执行。

## 不可变边界

- 只读取 UTFPR Set01、Set03；Set02/04/05 只能在代码和配置中作为路径字符串出现，不得访问其文件。
- 不改变检测器、ByteTrack、FPS、官方几何、关联规则、lane affine 或实时 API。
- `uncertainty.py` 保持实时启发式职责；离线物理传播使用独立的 `uncertainty_propagation.py`。
- 阶段 1 lineage GREEN 前不得运行 19 个新候选。

## 阶段

1. 动态扫描并同步 Tier A/Tier B Set01/Set03 派生资产，生成本地 receipt。
2. 以 TDD 修复 raw/filtered/reconstructed/final 速度谱系和 speed window。
3. 在固定 72 事件共同队列运行 19 个 Set01 候选。
4. 实现独立的协方差传播、pre/post NIS 和 Set01 OOF 区间校准。
5. 冻结哈希后按变化规则执行或跳过一次 Set03 controlled revalidation。

## Raw position 定义

对同一 tracker 的前一个 source observation 和当前 observation：

`raw_position_speed_kmh = 3.6 * norm(p_t - p_prev) / (timestamp_t - timestamp_prev)`

该值不使用 Kalman、重建、插值、平滑、真值速度或 lane affine；速度门控不能改写它。

## 结果与验收

- 四候选共享 observation hash、association hash、truth window hash 和固定 72 事件分母。
- 所有阶段字段为 affine 前值；`uncalibrated_speed_kmh` 为选中值，`final_speed_kmh/speed_kmh` 为 affine 后值。
- 完成 pytest、Ruff、format、证据链 scoped Mypy 和 `uv lock --check`。
