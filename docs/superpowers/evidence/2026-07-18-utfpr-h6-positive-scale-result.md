# UTFPR H6 物理正比例 OOF 校准结果

## 冻结结论

- 候选：`h6_physical_positive_scale_oof_v1`。
- namespace 映射：stage ID 与 candidate namespace 均为
  `utfpr_h6_physical_positive_scale_oof_v1`；primary hypothesis、candidate ID 与
  manifest candidate namespace 均为 `h6_physical_positive_scale_oof_v1`。
- 运行提交：`2861c063abae6b8be5c5dfb0659620d85384febf`，原 manifest 记录
  `git_dirty=false`。
- 配置 SHA256：`3462d5b0156a495b3588b6b45388eac21ceeaf985073971abf5f809750d8922b`。
- 固定队列：`eligible=101 -> associated=78 -> common=72`；measurement IDs hash 为
  `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214`。
- observation cache hash：
  `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a`。
- H6 不晋级；retained winner 仍为 `interval_ols_stage_isolated`；
  `may_trigger_set03=false`。

H6 只读取 UTFPR Set01 冻结输入。代码契约与 manifest 记录 Set03、Set02/04/05、
TUMTraf 和 INFRA-3DRC 为未访问；证据等级为
`code_contract_and_manifest_not_os_trace`，不是 OS trace。正比例校准解决了旧
signed-affine 路径的负速度与校准完整性问题，但没有改善固定队列点误差，因此冻结为
负结果。

## 研究门禁与冻结输入

三个预注册研究产物 SHA256：

- literature review：`602e5e2c07fa03c9610cd22a99020f1447c655f238e22bedf99a8762d53ed04e`；
- idea-to-code matrix：`9c3008c1e3f5cb246b9d349b46e32a690427bc77cdccebeb0fd04cd97aa8289e`；
- preregistration：`bcfd0232b41bf3ccd84334de7b0b028536dd2b2fbd3c7bafe0740fc2e467ac9f`。

全部冻结输入和环境 hash：

| binding | SHA256 / value |
| --- | --- |
| H6 config | `3462d5b0156a495b3588b6b45388eac21ceeaf985073971abf5f809750d8922b` |
| dependency lock | `8aff9917ce544314db7ba2223208968793fd32283b3327546dd79b6c64eb972d` |
| association | `30b86d13f900c8c8c5c40c8a499263d417523877dc6071dc8a3357c3253fc0eb` |
| observation cache | `052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a` |
| structure measurement IDs / queue | `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214` |
| truth window | `c451c1afb00d333bfcc8fb856fd70b0e5322608aaa5eb890d7056d126427d2a9` |
| point calibration | `dcdb1f8aa4248c4d8149db8d075c027505d543cfc609a82f6d08f9f6bd749576` |
| H5 candidate grid | `d99af01740d9cd127a2175689c9d59b8a4ba33febc06152acbe0614d697b07bf` |
| H5 OOF fold contract | `4d425213cbd95f968809aa65bf9a61989a8225a2afdbfd6cedfef75d1d91b01a` |
| H5 calibration | `0f0841f1ac3586a0940fcc1f78fd5f7bbed137e51e748fcc476d22327cd036c8` |
| H5 retained-winner contract | `6fac6d9cf7d076dbc974c458c553693a15d1dc2c0b9f8a1d979b98cab2a83710` |
| stage-boundary contract | `bd3255795e48487bc64bbeba23879789c94fff26a56f383afb15f192e1e96722` |
| H5 manifest | `cf3daf71b27c4bfadf30b970eb22290411196450be676e88c83ef767f204831e` |
| raw-prediction projection | `5cd613644be1747d8ae89dc864ba43363d5d09eb73820fff666f6b66e9cc9bff` |

## 点结果

| candidate | MAE (km/h) | RMSE (km/h) | success |
| --- | ---: | ---: | ---: |
| `interval_ols_stage_isolated` | 0.682315 | 0.924291 | 72/72 |
| `h6_physical_positive_scale_oof_v1` | 0.986268 | 1.388350 | 72/72 |

H6 相对 retained OLS 的 pooled MAE 增加 `44.547%`，RMSE 增加 `50.207%`。
所有预注册 scope 门禁如下：

| scope | retained OLS MAE / RMSE | H6 MAE / RMSE | gate |
| --- | ---: | ---: | --- |
| pooled | 0.682315 / 0.924291 | 0.986268 / 1.388350 | fail |
| D0 | 0.706043 / 0.882489 | 0.578356 / 0.734549 | pass |
| D1 | 0.751865 / 1.054446 | 1.114634 / 1.711878 | fail |
| D2 | 0.534227 / 0.764429 | 0.964958 / 1.169285 | fail |
| D3 | 0.789478 / 0.922521 | 1.216846 / 1.502117 | fail |
| lane 1 | 0.766679 / 1.105469 | 1.612460 / 2.181619 | fail |
| mature | 0.791564 / 1.192147 | 1.374952 / 1.982421 | fail |

lane 1 和 mature 的 MAE 相对 OLS 分别退化 `110.317%` 和 `73.701%`。
覆盖率保持 72/72，不能解释这些退化。

## 区间诊断

区间仅为描述性诊断，不参与 H6 晋级：

| interval | coverage | fixed denominator | mean width (km/h) |
| --- | ---: | ---: | ---: |
| P50 | 37/72 | 0.513889 | 1.398467 |
| P90 | 64/72 | 0.888889 | 7.771281 |

uncertainty failure 和 calibration failure 均为 0。按四个完整 60 秒 block 执行
10,000 次、seed 0 cluster bootstrap，10,000 次区间迭代均有效。这些结果只表明
正比例 OOF 路径能够生成完整区间，不能抵消预注册点误差门禁失败。

## 确定性复现

原输出目录：

```text
data/outputs/evidence/utfpr/set01_h6_physical_positive_scale_oof_v1/
```

纯复现仅在内存中通过 `dataclasses.replace` 将
`H6PositiveScaleConfig.output_path` 改为：

```text
/private/tmp/utfpr_h6_repro_2861c06_7539b826
```

逻辑入口、代码、提交、序列化配置、输入与 manifest command 未改变；实际复现由
未版本化调用包装层通过 `dataclasses.replace` 仅修改 `output_path`，不声称真实 shell
执行命令相同或可由该包装调用直接重放。两个目录文件集合均为 10 个，全部文件逐字节
和 SHA256 一致。版本化 receipt 位于
`docs/superpowers/evidence/utfpr_h6_physical_positive_scale_oof_v1/deterministic_rerun_receipt_v1.json`。
receipt SHA256 为
`550ae85928af2e6ae5f96bae9fefb78b38428e93b7f7d5994b296b0159090eb0`，且
`all_files_exact_match=true`。

关键输出 SHA256：

- manifest：`7539b826fb0e895d378140059f5e1be267852ab827842a0d9c4ee3f7395fd93d`；
- ledger：`8ea24fd32f8725209cad018c98ef28ed5d52940ed8ef1f0396999f42c12a3f0e`；
- predictions：`1abc30a80a73cf575f5889c71343646c5222cf3ebec700c78205b7836c3de2c3`。

## 停止决定

```text
promotion_status = not_admitted
retained_winner_candidate_id = interval_ols_stage_isolated
may_trigger_set03 = false
stop_reason = set01_gate_failed
```

不启动 H6 Set03，不以 HAC、H7 或相似校准变体补救，不修改门槛、分母或候选。
H6 只作为 Set01 负结果保留；外部数据不得使其重新晋级。

Drive 归档完成后，版本化云端凭据预期写入
`data/tests/utfpr_h6_set01_drive_archive_receipt_v1.json`。归档只新增派生证据，
不得修改原始视频、XML 或既有 H6 输出。
