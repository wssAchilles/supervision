# TUMTraf R2 官方 HD Map 轴向插值 v2 研究门禁失效说明

## 结论

`tumtraf_r2_official_hd_map_axial_interpolation_v2` 在 geometry-only preflight
之前失效，状态固定为 `invalidated_before_geometry_preflight`。失效原因是一次
全量测试中，旧测试夹具尝试打开被预注册禁止访问的 UTFPR Set03 路径。

此次尝试没有返回任何 Set03 文件字节，路径不存在，也没有继续探测；但 v2
合同禁止的是对该路径发起 `open`，而不是只有成功读取才算访问。因此不能把
该事件降级为普通缺失资产测试失败，也不能继续沿用 v2 命名空间运行。

## 可复验事件

- `source_commit`: `3e46c066053eb10d3f9e192439c8e6f4033bd511`
- `command`: `UV_PYTHON=3.11 PYTHONPATH=backend rtk uv run --locked pytest -q`
- `test_node`: `backend/tests/unit/ops/evidence/utfpr/test_locked_interval_pipeline.py::test_prepare_locked_set_artifacts_round_trips_frozen_chain[Set02]`
- `helper`: `_fixture`（定义于第 98 行，读取尝试位于第 131--135 行）
- `path_string`: `data/cache/evidence/raw/utfpr/Set03/lanes.xml`
- `open_attempt`: `true`
- `path_existed`: `false`
- `bytes_read`: `0`
- `exception`: `FileNotFoundError`
- `continued_probe`: `false`

## 科研解释

轴向插值数学假设、官方地图几何和任何动态结果均为
`not_evaluated`。v2 没有生成 geometry inventory receipt，没有运行 static
candidate、Phase A、Phase B 或任何动态/reference 数据访问。UTFPR retained
winner 仍为 `interval_ols_stage_isolated`，外部数据不能改变该选择。

## 处置

该失效凭据明确取代 v2 research-gate receipt 和其预注册中原有的
`implementation_authorized=true`；新的有效授权集合全部为 `false`。机器可读凭据为
`data/tests/tumtraf_r2_official_hd_map_axial_interpolation_research_gate_invalidation_v2.json`。
不得修改 v2 的三项科研产物来掩盖事件，不得在同一 namespace 重跑，也不得生成
`tumtraf_r2_official_hd_map_axial_geometry_inventory_v2.json`。

后续若继续该方向，必须先修复测试夹具，使默认测试只使用合成或 `tmp_path` 数据，
然后建立新的版本化阶段并重新冻结 `literature_review.md`、
`idea_to_code_matrix.md` 和 `preregistration.yaml`。只有新阶段独立门禁通过后，
才可重新考虑 geometry-only preflight。
