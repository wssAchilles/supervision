# UTFPR Set01 Geometry-tail Corrective v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> `superpowers:subagent-driven-development` and `superpowers:test-driven-development`.

**Goal:** 在不提前读取 truth/effect 的条件下，证明冻结 covariance scale 真正进入 canonical
legacy Kalman，并完成一次可审计的 Set01 corrective 双臂实验。

**Architecture:** 继续复用 `geometry_tail_scale_run.py`，v1 路径原样保留；v2 只增加一个私有
corrective 分支。阶段 A 从冻结身份工件和 V2 cache 重建 queue/folds，运行 covariance-aware
control/treatment 并执行 engagement gate；阶段 B 通过后才复用现有 OOF evaluation。

**Tech Stack:** Python 3.11、pytest、uv、Ruff、Mypy、YAML、现有 evidence helpers。

---

### Task 1：冻结 v2 config、engagement 与 hash 纯函数合同

**Files:**
- Modify: `backend/tests/unit/ops/evidence/utfpr/test_geometry_tail_scale_run.py`
- Modify: `backend/ops/evidence/utfpr/geometry_tail_scale_run.py`
- Add: `data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml`

- [ ] 先写参数化 RED：三个 engagement count 分别为 0 时拒绝。
- [ ] 写 RED：control/treatment validation status/reason mask 不一致时拒绝。
- [ ] 写 RED：covariance/state/raw prediction/scale hash 对输入顺序稳定，对对应字段变化敏感。
- [ ] 写 RED：v2 config 冻结 opt-in、experiment ID、Set01-only access 和独立 output；v1 config
  继续按原 SHA 和默认关闭语义加载。
- [ ] 运行目标测试，确认失败仅因 v2 helper/config 尚不存在。
- [ ] 最小实现 `TreatmentNotEngagedError`、hash helpers、engagement validator 和双 protocol SHA
  映射，使目标测试转绿。

### Task 2：实现 GT-blind identity、queue 与 fold 重建

**Files:**
- Modify: `backend/tests/unit/ops/evidence/utfpr/test_geometry_tail_scale_run.py`
- Modify: `backend/ops/evidence/utfpr/geometry_tail_scale_run.py`

- [ ] 写 RED：旧 predictions 的速度、lane、status 等字段变化不改变投影身份和 queue hash；身份字段
  变化必须拒绝或改变 hash。
- [ ] 写 RED：只接受 72 个唯一 `kalman_q0.20_zero` measurement，且 IDs 精确等于 structure queue。
- [ ] 写 RED：fold membership 仅由 frame window 中点和 `build_nested_folds()` 决定。
- [ ] 最小实现 GT-blind source loader、身份投影、`FrozenAssociationWindows` queue 重建和 fold 重建。
- [ ] 验证 loader 不读取 truth、association、candidate/block metrics 或历史 comparator。

### Task 3：实现同 fold covariance-aware 双臂与 engagement audit

**Files:**
- Modify: `backend/tests/unit/ops/evidence/utfpr/test_geometry_tail_scale_run.py`
- Modify: `backend/ops/evidence/utfpr/geometry_tail_scale_run.py`

- [ ] 写 RED：control/treatment 均显式传
  `covariance_aware_legacy_kalman=True`，且 control observations 不变。
- [ ] 写 RED：count 和 hash 只覆盖 validation trackers/IDs，状态身份键严格一致。
- [ ] 写 RED：engagement 失败时 `_load_corrective_effect_inputs()` 从未调用。
- [ ] 写 RED：失败时原子发布仅 `engagement.json + manifest.json` 后抛错。
- [ ] 最小实现每 fold scale fit、双 replay、聚合、engagement comparison 和 invalid 发布。

### Task 4：engagement 后效果评估与成功工件

**Files:**
- Modify: `backend/tests/unit/ops/evidence/utfpr/test_geometry_tail_scale_run.py`
- Modify: `backend/ops/evidence/utfpr/geometry_tail_scale_run.py`

- [ ] 写 RED：effect loader 只能在 engagement 通过后调用，并重新验证完整 source hashes、truth、
  association 及 source folds。
- [ ] 写 RED：主比较为 covariance-aware treatment 对 covariance-aware control；历史 v1 只作参考。
- [ ] 写 RED：成功 manifest 含 opt-in、fold lineage/hashes、counts、cache/projection/config hashes，
  并永久保持 `selection_eligible=false`、`may_trigger_set03=false`。
- [ ] 最小复用 `evaluate_oof_candidate()`、`_combine_fold_evaluations()`、现有指标/NIS/stratified helpers，
  生成 control/treatment 独立预测与成功工件。

### Task 5：审查与静态/回归门禁

- [ ] 独立规格审查：GT-blind 顺序、双臂公平性、固定 72 分母、v1 不变、无 Set03/锁定测试访问。
- [ ] 独立代码质量审查：只阻塞 Critical/Important；Minor 记录延期。
- [ ] 运行目标测试和相关 replay/Kalman 回归。
- [ ] 运行 Ruff check、Ruff format check、证据链 scoped Mypy、`uv lock --check`。
- [ ] 运行全量 `PYTHONPATH=backend uv run --locked pytest -q`。
- [ ] 使用中文 Conventional Commit 提交实现。

### Task 6：一次真实 Set01 corrective run

- [ ] 先运行既有 synthetic covariance manipulation tests，必须全绿。
- [ ] 确认 v2 output 目录不存在、Git worktree clean、依赖锁未变。
- [ ] 仅执行一次：

```bash
PYTHONPATH=backend uv run --locked python -m \
  ops.evidence.utfpr.geometry_tail_scale_run \
  --config data/tests/utfpr_set01_geometry_tail_scale_corrective_v2.yaml \
  --repo-root .
```

- [ ] 验证 manifest/output hashes、每 fold engagement、固定 101/78/72、control/treatment
  status mask、NIS、pooled/block metrics 和 `selection_eligible=false`。
- [ ] 若 engagement 失败，保留 invalid 工件并停止效果解释；不得修改协议重跑。
- [ ] 若 engagement 通过，记录 corrective 结果与候选资格结论；仍不得运行 Set03 或
  Set02/04/05。
