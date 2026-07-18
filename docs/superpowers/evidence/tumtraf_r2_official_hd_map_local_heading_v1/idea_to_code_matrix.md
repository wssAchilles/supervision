# 论文思想到现有代码矩阵

## 阶段边界

`tumtraf_r2_official_hd_map_local_heading_v1` 是一个独立的 TUMTraf 几何假设。它不修改 UTFPR 的 candidate grid、retained winner、Set03 规则或任何锁定测试集。下表在门禁阶段只做设计和测试映射，不表示代码已实现。

| 论文/官方思想 | 数学假设与本阶段定义 | 现有代码位置与复用边界 | 可证伪实验 | 预期风险 |
|---|---|---|---|---|
| Lanelet2 的 lane-level geometry / Hery 的 curvilinear coordinates | 对每个 source point 得到单一、唯一 road 的无向几何切线 `theta_i`，用 `u_i=(cos(theta_i), sin(theta_i), 0)`。首点按 lexicographic 规则固定符号，后续切线按非负点积连续定向，并以 `s_0=0; s_i=s_{i-1}+dot(normalize(u_{i-1}+u_i), p_i-p_{i-1})` 建立累积纵向坐标。速度是 `3.6*abs(slope(t_i,s_i))`；不将切线称为 travel heading。 | 复用 `backend/domain/speed/interval_estimation.py:317-451` 的冻结 interval OLS kernel，不改 `IntervalSpeedMethod` 的 UTFPR 语义。新适配器建议放在 `backend/ops/evidence/tumtraf_external_validation/` 内，不把坐标逻辑放入生产 profile。 | 合成曲线、直线、反向、空间间隔和多候选输入；验证累积 `s` 与已知曲线长度一致，反向仅改变中间坐标符号而不改速度。 | 地图切线是几何先验而非车辆真实行驶方向；曲线外插、地图与相机时间不同步、地面点投影错误都可让估计失效。 |
| 官方 `HeadingGridSet` 的多 road/multiple heading 语义 | 使用钉位官方 commit 的 map transform、`zero_plane=True`、0.1m grid、FOV 过滤和官方 heading overrides。对整个 source window 统计 road hits；只允许整个窗口的 road ID 集合大小为 1，且只有一个窗口 heading cluster。任何第二 road、平票、多 cluster、无 hit 或不能连续时拒绝。 | 对合成的 tie、intersection、empty map、degenerate triangle、one-sample polyline、missing point 运行 fail-closed 测试；测试重现 official override 的固定输出；单独锁定官方 `lookup()` 三对角格行为，不误称为 9-patch。 | `lookup_histogram` 按 road 分类但不保证 lane/route 身份；官方 `lookup()` 不做 +/-pi 环绕且用线性平均，可产生假分簇；默认 200m/FOV 角点门禁可产生漏检；不得把异常转成默认轴。 |
| 官方 `load_map_for_local_frame("s110_base")` | `p_map -> p_s110_base` 为唯一坐标变换；静态地图支持 `z=0` 地面平面。不许变更变换矩阵、不许从 reference 反推。 | 复用 `backend/ops/evidence/tumtraf_external_validation/preflight.py:163-333` 的配置、hash、密封和原始资产读取隔离框架；旧的 `_verify_phase_a_contract()` 仅支持全局 axis，新阶段须新的几何 contract，不覆盖旧证据。 | 只用静态 map/calibration 生成 geometry freeze receipt；不开动图像/reference。检查 map ZIP CRC、blob/SHA256 和 canonical transform hash。 | 官方 map 不一定覆盖相机视野；静态证据不能代替动态可行性审计。 |
| 冻结 provenance token 与边界 helper | 所有 ray-plane projection、local-heading resolver 和 Phase A runner 必须接受不可伪造的 approved geometry token；不接受 caller 自供全局 axis/calibration，不允许公开 dataclass 直接构造获得 token。 | 只复用 `preflight.py:336-435,438-711` 的读取隔离和 hash 模式；`backend/infrastructure/benchmarks/tumtraf.py:169-270` 、`:273-357` 仅作为内部算子，不作为无 gate 公开入口。 | 测试伪造 feasibility/global-axis receipt、任意 JPEG、直接 helper 调用、空 reference_sources 均在动态读取前失败；动态 image path 必须与 frozen inventory 的 path/size/SHA256 一致。 | 旧实现可被直接调用绕过 token；新 adapter 必须保持这个不可绕过的边界。 |
| 路侧测速的冻结时间与结构门槛 | `t_i` 只用真实图像纳秒时间；固定 `min_samples=8`、`min_span_s=0.4`、`min_frame_coverage=0.5`、`max_source_frame_gap=20`。不用 UTFPR FPS=30.15、truth speed 或 lane affine。 | 复用 `data/tests/tumtraf_r2_s1_external_validation_v1.yaml` 的隔离、时间和输出契约；新配置应使用独立 namespace。 | 单元测试包含非单调时间、重复 timestamp、gap=20 边界和过门槛失败。 | 图像文件名时间可能有跨相机时钟偏移；未冻结同步合同不能运行。 |
| 数据和参考隔离 | Phase A 只产生不含 reference 字段的 prediction seal；Phase B 在 seal hash 冻结后才读 reference。 | 复用 `backend/ops/evidence/tumtraf_external_validation/preflight.py:336-435` 的 Phase A/B gate、`contracts.py:198-213` 的原始资产读取与许可策略。 | 在临时合成路径中用监控观测测试 reference 字段读取会被拒绝；对真实禁用路径只允许文本字符串扫描。 | 封存过早、误读 reference、测试被过的动态输出都会使运行作废。 |
| 唯一非晋级敏感性控制 | 在相同 map/road 唯一性合同下，仅用测量窗口中点的单一几何切线做诊断；不改主方法、不参与任何晋级。 | 用合成曲线比较累积切线与中点切线；测试两者在直路上一致、曲线上不得用结果选择。 | 中点切线可掩盖曲率、地图切线与轨迹偏离；该控制不能替代主方法。 |

## 本轮不实现的边界

- 不新增全局 `CandidateKind`、不新增生产 profile、不修改 FastAPI/WebSocket/frontend。
- 不读取动态 TUMTraf 数据，不生成几何 freeze receipt，不运行 Phase A/B。
- 不使用 truth lane、reference speed、误差、人工调参或比较结果来选择 road/heading。
- 不将 `lane_samples.json` 的 XODR 文件来源声称为已独立验证；只记录 pinned bytes 的可复验性。
- 新 preflight 不能只接受可外部构造的 `TumtrafExternalValidationConfig`；必须从 strict loader 和完整 frozen-config hash 获得 provenance token，防止绕过数据访问门禁。

## 合成测试矩阵（不读动态资产）

- **静态资产完整性**：固定 commit/blob/SHA256、ZIP CRC、唯一成员和 lane sample 统计；8 个单样本 polyline、退化三角形和空可见集必须返回明确 rejection，不允许 assert 或默认轴透传。
- **官方 lookup golden**：固定三对角 advanced-index 行为、超过 +/-pi 的分簇、线性平均、重复 road 命中、同数命中平票和不得取排序首项。
- **几何数学**：直线/曲线/整体π 反向的累积 `s`；零和非有限 tangent、非递增 timestamp、重复 timestamp 和 OLS rank failure 必须 fail closed。
- **配置 provenance**：缺失/替换 receipt SHA、map blob、calibration hash、heading resolver hash、candidate handoff 任一项都在任何动态读取前失败；直接构造公开 dataclass 不能获得 provenance token；旧全局-axis receipt 必须被拒绝。
- **配置 provenance**：缺失/替换 receipt SHA、map blob、calibration hash、heading resolver hash、candidate handoff 任一项都在任何动态读取前失败；直接构造公开 dataclass 不能获得 provenance token；旧全局-axis receipt 必须被拒绝。还必须把 legacy feasibility stop receipt 的状态与哈希绑定，不得用任意自洽的全局轴替换。
- **阶段隔离**：Phase A 的监控器拒绝 reference speed/lane/UUID/track history 字段，输出的 cache/manifest/hash 不含 reference；Phase B 在 seal hash 不一致时不能打开 reference。
- **禁用路径监控**：对 Set02/03/04/05 和 TUMTraf 动态路径只允许合成 path string；监控 `stat/open/hash/extract/resolve/traverse` 调用均应使测试失败。
- **确定性**：同一静态输入两次运行的 heading rows、prediction seal、manifest 和 ledger 字节哈希必须相同；不得依赖 `set` 迭代顺序或文件系统遍历顺序。
