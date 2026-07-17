# UTFPR 阶段隔离速度研发完成证据

## 1. 结论

本阶段研究问题为：

> Kalman 的点误差改善，能否在速度来源可追溯、不确定性定义正确且固定分母覆盖率不下降的条件下，成为论文主方法？

当前结论是否定的。在 Set01 固定 72 事件共同队列上，最佳 Kalman 候选的点误差低于 baseline，但预测成功数由 72 降至 65，且未通过预注册 NIS P95 与 tail 门槛。因此本阶段保留 `baseline_regression`，没有放宽分母、覆盖率或 NIS 门槛。

Set03 冻结 baseline 的受控重验证实现 239/239 点预测成功，但 MAE/RMSE 相对 Set01 退化，P50/P90 区间覆盖率低于名义水平。现有结果支持“点预测可跨条件运行”，不支持“跨 split 不确定性已校准”的结论。

## 2. 执行边界

- 工作分支：`codex/utfpr-stage-isolated`
- 本记录生成时 HEAD：`1d81ddba108efe4a2d3680bd70fcc9e0e83b5a31`
- 分支基线：`main@ca30141ebfb2063cb3fd6cfa92c55579aebb2096`
- 允许的数据：UTFPR Set01、Set03
- 禁止的数据：UTFPR Set02/04/05 实体资产
- 本阶段未修改检测器、ByteTrack、FPS、官方几何、关联规则、逐车道 affine、生产 profile 或实时 API。
- 本阶段未运行锁定测试 runner，也未将 Set03 结果反向用于扩展 Set01 参数网格。

执行期间，Set02/04/05 只作为代码、测试或文档中的路径字符串出现。真实数据命令均显式指向 Set01 或已保存的 Set03 结果；symlink 边界测试只使用 `tmp_path` 合成目录。现有证据记录执行纪律，但不是操作系统级不可篡改访问日志。

## 3. 本地资产恢复

资产 receipt：

```text
data/cache/evidence/local_sync/main_1a31d7c_set01_set03_v1/manifest.json
```

实际扫描结果：

| 项目 | 值 |
|---|---:|
| 文件数 | 68 |
| 总字节数 | 62,491,074 |
| Tier A | 14 |
| Tier B | 54 |
| canonical receipt SHA256 | `02e60109e8407bc7f845b589e545376c1be90db9bd1936c24d4339909d762826` |
| receipt 文件 SHA256 | `076eb8104771670359850793a2cdf8024fe603ee1f849e3100d0fecdf1522637` |
| stable local asset-set hash | `027843eeeaaaadedfd1d31899ad000ac82070ac6d524f7fe0d94f7695eb5cec8` |

文件数、大小和哈希均来自实际 receipt/文件扫描，不是计划预填值。

## 4. Set01 固定协议

| 阶段 | 数量 |
|---|---:|
| eligible truth | 101 |
| frozen associated | 78 |
| structure/common cohort | 72 |

固定 measurement IDs hash：

```text
fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214
```

候选总数为 19：baseline 1 个、Kalman 6 个、full gap0 6 个、full gap3 6 个。所有候选共享同一 observation cache、关联、真值窗口、逐车道 affine 和 72 事件固定分母。

## 5. Set01 结果

### Baseline

| 指标 | 结果 |
|---|---:|
| 成功 / 固定分母 | 72 / 72 |
| 覆盖率 | 1.00000 |
| MAE | 1.05594 km/h |
| RMSE | 1.32604 km/h |
| Median AE | 0.87397 km/h |
| P95 AE | 2.45808 km/h |
| bias | 0.35117 km/h |

### 最佳 Kalman 点误差候选

候选：`kalman_filtered_velocity_q0.10_zero`

| 指标 | 结果 |
|---|---:|
| 成功 / 固定分母 | 65 / 72 |
| 覆盖率 | 0.90278 |
| MAE | 0.65821 km/h |
| RMSE | 0.83420 km/h |
| Median AE | 0.44742 km/h |
| P95 AE | 1.67752 km/h |
| bias | 0.05818 km/h |

在同一 65 事件配对 cohort 上，baseline MAE/RMSE 为 0.99531/1.22441 km/h，Kalman 为 0.65821/0.83420 km/h。该改善真实存在，但候选未晋级，原因固定为：

- `coverage_below_baseline`
- `nis_p95_above_5_99`
- `nis_tail_above_1_percent`

12 个 full-stage 候选均记录为 `reconstruction_dominant_non_identifiable`，没有证据支持宣称 q 或 velocity initialization 对 full 最终输出具有独立贡献。

Set01 ledger 的 `development_recommendation` 与 `existing_formal_selection` 均为 `baseline_regression`。

## 6. 逐轨速度谱系 sidecar

输出目录：

```text
data/outputs/evidence/utfpr/set01_stage_isolated_lineage_audit_v1/
  manifest.json
  lineage_records.jsonl
```

实现提交：

- `250409e279917734a65d0cb44a2db3455fe4a977`：独立 sidecar 导出
- `ee0851ea4a69a122e7e8ee152bb422722c9107ab`：必需字段与 no-follow 输出边界
- `1d81ddba108efe4a2d3680bd70fcc9e0e83b5a31`：显式补齐首帧 source lineage 状态

真实导出审计：

| 项目 | 值 |
|---|---:|
| 候选数 | 19 |
| 逐轨记录数 | 179,498 |
| 每候选最少记录数 | 9,308 |
| 每候选最多记录数 | 9,749 |
| JSONL 字节数 | 121,298,194 |
| JSONL SHA256 | `eb73596e244c7a4b03e9d37eb9f633b6c42a3dd782afbc6df82a4a2ee4408b1c` |
| sidecar manifest SHA256 | `99e86db4e23ae74f1a222f208a58ecc15b8f047de2c07575510351ffbad617ef` |
| source Set01 manifest SHA256 | `efdaa7a7295eaa7e1017d47b9a19f0e850e5cd31097f4f938210587f2f4aee2a` |

独立验证结果：

- 10 个冻结 Set01 标准输出哈希全部与 source manifest 一致。
- `source_outputs_reproduced=true`。
- sidecar 绑定 clean commit `1d81ddba108efe4a2d3680bd70fcc9e0e83b5a31`，`git_dirty=false`。
- 记录字段集合与白名单精确相等。
- 不含 `gt_*`、`truth_*`、`measurement_id` 或真值物理窗口字段。
- 四种来源均存在：`raw_position`、`filtered_velocity`、`reconstructed_position`、`reconstructed_gap_fill`。
- 每个候选的记录数与分组 SHA256 均重新计算并与 manifest 一致。
- 输出目录不可覆盖；final symlink、父链 symlink 和可信根外路径均 fail closed。

首次真实导出因早期 source track 缺少显式 `physics_valid`/`reconstructed` 键而失败，且未发布部分目录。修复只把既有隐式 `False` 语义显式化；随后 source 标准输出仍逐字节复现，因此没有改变冻结候选、点预测、校准或 Set03 结果合同。

## 7. Set03 受控重验证

保存的运行：

| 项目 | 值 |
|---|---|
| run ID | `utfpr-set03-stage-isolated-validation-v1` |
| Git commit | `f251c286d3dd2026398bdabb5d6c7d58542b392c` |
| git dirty | `false` |
| result contract hash | `9eeb0a7a5380dc9b70deb7c2aeeb47e1f9a13ed18866d3d2d8e260e6ef6ee052` |
| manifest SHA256 | `cdea039b1daca9db2d31ed06bb946f64775126a27bb23daf1d8e25f6b203cc74` |
| point calibration hash | `dcdb1f8aa4248c4d8149db8d075c027505d543cfc609a82f6d08f9f6bd749576` |
| uncertainty formula hash | `483f1033c4aed6dd80c226035286c5b377e91e5f4064ef83a0b5ef5b93b58de3` |

结果：

| 指标 | 结果 |
|---|---:|
| 成功 / 固定分母 | 239 / 239 |
| 覆盖率 | 1.00000 |
| MAE | 1.55625 km/h |
| RMSE | 2.25608 km/h |
| Median AE | 1.21042 km/h |
| P95 AE | 4.12310 km/h |
| bias | 0.30087 km/h |
| P50 interval coverage | 0.37238 |
| P90 interval coverage | 0.76987 |
| mean interval width | 4.24612 km/h |

Set03 相对 Set01 出现点误差退化，且 P50/P90 均欠覆盖。因此不能把当前不确定性模型表述为已完成跨 split 校准。

当前产物能证明保存目录包含一次标记为 controlled revalidation 的 clean baseline 运行，但 Git 和文件 manifest 不能事后证明历史上绝不存在未发布、失败或被移除的其他 Set03 尝试。论文和答辩材料不得把“历史上只执行过一次”写成可验证事实。

## 8. 审查与质量门禁

sidecar 规格审查：APPROVED，无 finding。

独立代码质量审查最初发现两项 Important：缺失必需字段会被投影为 `null`，以及 symlink alias 可绕过输出边界。两项均已修复；同一审查者复核为 `RESOLVED`，无剩余 Critical/Important。

最终验证：

| 命令/范围 | 结果 |
|---|---|
| `PYTHONPATH=backend uv run --locked pytest -q` | 通过，2176 项 |
| `PYTHONPATH=backend uv run --locked ruff check backend` | 通过 |
| 本阶段 20 个 Python 文件 `ruff format --check` | 通过 |
| 9 个新增/改动证据链模块 scoped Mypy | 通过 |
| `uv lock --check` | 通过，114 packages |
| `git diff --check` | 通过 |

全仓 `ruff format --check backend` 仍报告 122 个既有文件，在 main 与本分支数量相同；本阶段没有批量格式化无关代码。`backend/domain/speed/estimator.py` scoped Mypy 在 main 与本分支均为相同 48 个既有 `SpeedRecord(**dict)` 错误；其余本阶段证据链模块为零错误。

pytest 仅保留既有弃用警告：Starlette TestClient、Supervision ByteTrack 和 NumPy 二维向量接口。

## 9. 论文允许表述

允许：

- 在 UTFPR Set01 固定共同队列上，Kalman 降低了成功样本点误差，但未满足固定分母覆盖率与 NIS 准入门槛。
- 预注册选择规则保留 baseline，并在 Set03 上完成冻结 baseline 的受控重验证。
- 速度来源已细分为 raw、filtered、reconstructed 和 gap-fill，并具有逐轨、GT-blind、哈希绑定的审计记录。
- Set03 显示当前区间估计存在跨条件欠覆盖。

不允许：

- 声称 Kalman 已成为论文主方法。
- 只报告 65 个成功 Kalman 样本而隐藏 7 个失败事件。
- 声称 full 的 q 或 initialization 已被独立识别。
- 声称 Set03 P50/P90 已达到名义覆盖率。
- 声称历史上可证明只运行过一次 Set03。
- 将本阶段结论外推到 Set02/04/05 锁定测试集。

## 10. 延期项

- formal runner、Drive 门禁、frozen index、锁定测试 runner 和论文导出继续暂停。
- Set02/04/05 在算法、参数、关联规则与统计方法完成下一次正式冻结前保持关闭。
- 当前最有价值的后续研究不是扩大 MAE 网格，而是分析 Kalman 的 7 个固定分母失败事件、NIS tail 与 Set03 区间欠覆盖的共同原因；任何新方法先在 Set01 预注册，再最多进行一次新的 Set03 受控验证。
- 本阶段分支暂不合并 `main`。
