# UTFPR H7 预注册边界勘误

## 生效结论

H7 阶段 `utfpr_h7_nonnegative_projection_oof_v1` 因预注册数据边界违规作废：

```text
stage_lifecycle_status = invalidated
promotion_status = not_admitted
retained_winner_candidate_id = interval_ols_stage_isolated
set03_authorization = false
rerun_authorized = false
```

原 `manifest.json` 和 `ledger.json` 中的 `promotion_status=admitted` 是运行器按 Set01
数值门禁产生的不可变机械记录，不再代表有效科研晋级结论。H7 不得成为 retained
winner，不得运行 Set03，也不得由 TUMTraf 或其他外部数据重新晋级。

## 边界事件

正式 H7 运行前执行的 repository-wide pytest 调用了
`backend/tests/unit/ops/evidence/utfpr/test_locked_interval_pipeline.py` 的仓库资产 fixture，
并对以下真实路径发起 `open`：

```text
data/cache/evidence/raw/utfpr/Set03/lanes.xml
```

该操作以 `ENOENT` 结束，没有读取 Set03 内容。H7 预注册仍明确规定：

- Set03 路径只能作为字符串引用；
- `open` 属于禁止操作；
- `any_set03_or_locked_set_access` 是停止条件。

因此，“文件不存在”和“未读取内容”不能消除已经发起的受禁操作。该事件发生在正式
运行之前，故后续 Set01 计算不能恢复本阶段的协议合规性。

版本化作废 receipt：

```text
docs/superpowers/evidence/utfpr_h7_nonnegative_projection_oof_v1/
  invalidation_erratum_receipt_v1.json
```

不含受限数据内容的版本化失败事件摘录：

```text
docs/superpowers/evidence/utfpr_h7_nonnegative_projection_oof_v1/
  forbidden_access_event_v1.txt
```

## 保留的历史计算

以下机器产物保持原字节，不覆盖、不删除、不重跑：

- Set01 的 10 个 H7 输出文件；
- `manifest.json` 与 `ledger.json`；
- 研究门禁 receipt；
- 双算确定性 receipt。

H7 结果文档尚未提交时加入了顶部勘误提示，因此不声称该 Markdown 保持勘误前字节；
其最终版本和本勘误会共同进入内容寻址归档。

这些记录仍可证明本次计算在固定 72 事件上得到 72/72 点与区间结果，且两次计算逐字节
一致；但只能作为 `protocol-invalidated diagnostic` 保存，不能进入论文正式主表、晋级
判断或外部验证授权。

投影审计仍为：

```text
projection_count = 72
negative_before_projection_count = 0
signed_vs_projected_changed_count = 0
```

所以即使忽略程序边界违规，H7 也没有提供非负投影被实际激活或改善误差的经验依据。

## 后续约束

- 不得修改原门槛、重新解释原 `admitted` 或重跑同一 H7 stage ID。
- retained winner 延续 H5/H6 已冻结的 `interval_ols_stage_isolated`，不是基于 H7
  结果重新选择。
- 后续若存在新的独立理论依据，必须建立新阶段，先完成只读文献与工程实践审查、
  `literature_review.md`、`idea_to_code_matrix.md` 和 `preregistration.yaml`。
- 后续开发测试必须显式排除会打开 Set03 或锁定测试真实路径的 repository-wide fixture。
