# UTFPR Kalman 恒加速度 H4 结果冻结

## 冻结结论

- 数据边界：仅 UTFPR Set01；Set03 与 Set02/04/05 保持关闭。
- 结果提交：`b8923d4e2ff776eac2da8e40bfd8db2733bab021`，`git_dirty=false`。
- 固定主候选：`kalman_filtered_velocity_q0.20_zero`。
- H4 motion model：`constant_acceleration_existing_v1`，contract hash
  `5a6c3609801b9c99f47c016d525a5aafee935ff31f43f818790c2a3f739319dd`。
- 固定队列：`101 -> 78 -> 72`，主候选 72/72 成功，覆盖率为 1.0。
- 开发结论：H4 主候选不晋级，继续保留 `baseline_regression`。
- Set03 门禁：`may_trigger_set03=false`。
- 预注册规则触发：CA 方向在本阶段停止，不调整 q、初始化、Q、门槛、分母或候选网格。

## 主结果

| 指标 | baseline | H4 主候选 | 相对变化 |
|---|---:|---:|---:|
| MAE (km/h) | 1.055941 | 1.844757 | +74.70% |
| RMSE (km/h) | 1.326043 | 2.852299 | +115.10% |
| 覆盖率 | 1.000000 | 1.000000 | 0 |

主候选虽然保持固定分母 72/72，但 pooled 与 paired MAE/RMSE 均劣于
baseline。误差偏差由 `0.351167` 升至 `1.488839 km/h`。

## 预注册门禁

| 门禁 | baseline | H4 主候选 | 结论 |
|---|---:|---:|---|
| D0 MAE / RMSE | 1.075328 / 1.403140 | 1.409888 / 2.134234 | 失败 |
| D1 MAE / RMSE | 1.124656 / 1.410771 | 2.525785 / 3.582262 | 失败 |
| D2 MAE / RMSE | 0.915114 / 1.115895 | 1.184906 / 2.233236 | 失败 |
| D3 MAE / RMSE | 1.155028 / 1.409867 | 2.022982 / 2.652313 | 失败 |
| lane 1 MAE / RMSE | 0.984041 / 1.377534 | 3.845900 / 4.702572 | 失败 |
| mature MAE / RMSE | 0.842386 / 1.249802 | 4.255121 / 4.949452 | 失败 |

H4 pre-gate NIS（scale=1）为：

- `sample_count=2161`，`invalid_count=0`；
- mean `2.099957`，满足 `[1, 3]`；
- P95 `9.989153`，超过 `5.99`；
- `124/2161 = 5.738084%` 大于 `9.21`，超过 `<=1%`。

因此 H4 同时触发 pooled、paired、四个 block、lane 1、mature、NIS P95
和 NIS tail 失败原因。失败不是覆盖率下降造成的。

## H2 控制一致性

H2 oracle 固定为 `set01_kalman_covariance_floor_v1`。18 个 CV control 的
prediction signature、uncertainty signature 和 scale=1 pre-gate NIS
candidate-slice signature 均与 H2 相等；control mismatch 数为 0。

H2 primary prediction signature：

`58ec9f4efc0475739a391daba03a278843202197865dc7e9aa4ae48585f489c9`

H4 primary prediction signature：

`f01c15f117a20c578db94986352e7c2b6ad0daebef651f65edb4897228516dd0`

主候选确实发生了预注册的 CA 处理变化；control parity 通过不能抵消主候选的科学门禁失败。

## 可复算证据

输出目录：`data/outputs/evidence/utfpr/set01_kalman_constant_acceleration_v1/`

- manifest SHA256：`436097721de05f62424e4983583906e2ca8a1781f49b62700e10c036e1578a02`
- ledger SHA256：`0e234717821c794918e229c7265693fcaff443d3a445e47c6a8e336e0f7d6be3`
- predictions SHA256：`d09910bd2d0c4e087a814f36e69aee2152386fe55f87745a3556ea2d716eec80`
- candidate metrics SHA256：`7e18c0f7ea9e2cffc8cad0f67c76a230044cbc0cad20ef2cb7a7150480ba354e`
- block metrics SHA256：`ceeeb5f05bbdc10821a901ff732b31f8c11675a303354460e4547d9024b9ecd3`
- stratified metrics SHA256：`de4bd219abf58de7d96c48d645daacf5cdcbbb24fbbe0c3608322cf8aa7d1354`
- pre-gate NIS SHA256：`44ae8f14e61220c407b5ea25976b34f896b52d1f352f8ca8d06523608dfbb866`
- post-gate NIS SHA256：`62f6944094d0af29ea48776a92b379570f21905c9f70cb7ab3c772da41f226fe`
- lineage audit SHA256：`2ac21882c520381832a894566c9d7d77e3083b24e961a39d44ff2b7e0d90afe5`
- structure queue SHA256：`fe3bde2f3a1d3cbb8a425ee422901be8c20189b93151e655a825c17870be7dc8`
- uncertainty calibration SHA256：`7bc852ef6419ed7192b46b49f3183ba4095fa835aace681a7fcc197297cd1369`

输入与环境锚点：

- config SHA256：`5c560b15c55ec272450a0dad9576ba922c18e0438405a0a54d331d763a0ef97a`
- observation cache：`052a7d129531ce3d4d04c6e9a630f926021d69d8a1bfb7a13577349f03ff362a`
- local asset receipt：`3d49aa77c89ff1eae195b78c209997b5053b4eb688913b397f506cc401a69707`
- local asset set：`7f80b8d15126fe3e887ac6a88494832eb82e753ef78b964de8c46b13e4aeca7e`
- dependency lock：`8aff9917ce544314db7ba2223208968793fd32283b3327546dd79b6c64eb972d`
- model weights：`0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`
- H2 control artifact SHA256：`d7318d5293949e697987a1a98c218ad5cd31e3d96c06041a63512941afce23c8`
- H2 control artifact hash：`c8b6bf37a4c4cb5822afe93ee435778fd204615e0a08f0b2929f9656d2a38fb3`

本结果只支持“在 UTFPR Set01 的冻结协议下，已有恒加速度处理未优于
baseline”这一结论；不支持在 Set03 或锁定测试集上验证 CA，也不允许据此
扩展新的 CA 参数搜索。
