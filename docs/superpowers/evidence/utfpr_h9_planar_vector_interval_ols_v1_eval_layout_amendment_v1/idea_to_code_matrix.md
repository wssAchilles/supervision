# UTFPR H9 Evaluation Layout Amendment v1: Idea-to-Code Matrix

## Gate identity

- Stage: `utfpr_h9_planar_vector_interval_ols_v1_eval_layout_amendment_v1`
- Base stage: `utfpr_h9_planar_vector_interval_ols_v1`
- Primary candidate: `h9_planar_vector_interval_ols_oof_affine_v1` (unchanged)
- Comparator: `interval_ols_stage_isolated` (frozen control)
- New algorithm, parameter grid and sensitivity candidate: none

## Matrix

| Evidence or protocol idea | Mathematical or systems assumption | Current code and reuse decision | Falsifiable experiment | Main risk and boundary |
| --- | --- | --- | --- | --- |
| Base H9 peer-reviewed evidence: planar metric speed is `3.6 * hypot(beta_x, beta_y)` | Candidate mathematics and OOF affine remain exactly those already frozen | Reuse `estimate_h9_raw()` and `evaluate_h9_oof()` unchanged; no new estimator | Existing synthetic 3-4-5 motion and OOF tests remain byte/metric stable | A storage repair must not silently alter candidate bytes or admission predicates |
| Base raw-seal contract plus amendment run manifests: each run is an immutable exact three-file checkpoint | A receipt is meaningful only while the exact file set, actual bytes and sizes remain unchanged | Reuse raw runner and receipts; add only canonical `{run_id, files}` manifest verification before unseal | Mutate a receipt byte, size, name or add a fourth file and require failure before input access | The aggregate raw seal stores receipt self-hashes, not actual receipt file-byte hashes; the amendment manifests close that gap |
| Mature engineering practice: create-new isolated evaluation and publication | Two complete runs can be compared only when partial writes and replacement are impossible | Reuse project no-replace publication and canonical JSON helpers; copy verified raw lineage files only into the new published root | Existing target, symlink, case/NFD alias, overlap or partial failure must publish nothing and leave raw manifests unchanged | Textually different macOS paths can alias; normalized canonical roots must be pairwise disjoint |
| Receipt provenance uses actual bytes, not self-declared hashes | Every state transition must bind the exact predecessor file and exact executable code | Extend the H9 receipt module minimally with unseal/evaluation/deterministic/publish receipts | Mutate one predecessor byte, path, allowlist, code hash or file manifest and require rejection | A self-hash alone cannot prove which file bytes were consumed |
| Narrow post-seal truth adapter | Only GT speed may influence affine/evaluation; truth lane and eligibility remain forbidden | Read the frozen Set01 CSV through an allowlisted adapter and synthesize window identity from the sealed structure | Change forbidden truth columns while allowed fields stay fixed; H9 evaluation inputs must be unchanged | A broad legacy loader could expose truth lane or rebuild the cohort |
| Scope comes from GT-blind V2 geometry and frozen folds | Lane, block, distance and age strata do not use truth values | Bind sealed structure, V2 cache content hash, H5 frozen thresholds and fold receipt into one canonical scope contract; no truth lane | Drift any expected or observed scope source hash and require failure before scope parsing | Recomputing association or eligibility would leak protocol decisions after raw results; allowlists alone are insufficient provenance |
| Frozen H5 comparator is a control, not a candidate | Comparator per-event raw/final values must follow the already frozen H5 contract | Verify H5 predictions/manifest/config hashes, select only `interval_ols_stage_isolated`, and reuse H5 OOF evaluation behavior | Wrong candidate, missing ID, hash drift or non-finite stage value must fail before output | Historical file may store raw rows only; final values must be reproduced only through frozen H5 OOF code, never a new fit rule |
| Deterministic double evaluation | Identical sealed inputs and code produce identical required artifact bytes | Write to `.staging/evaluation-v1/run-1` and `run-2`, each once; compare exact hashes before publish | Two runs must be byte-identical for predictions, affines, metrics, audits, manifest and ledger | Timestamps in deterministic artifacts would create false drift; keep issuance times only in receipts excluded from artifact comparison |
| Fixed H9 promotion truth table | Scientific failure cannot be repaired by storage or external data | Reuse all seven base admission keys and stop rules unchanged | Any false predicate freezes `not_admitted` and forbids H9 Set03 | A runtime might omit a failing predicate or relabel a negative result |

## Unchanged scientific contract

```text
beta_x = OLS_slope(t_i, world_x_i)
beta_y = OLS_slope(t_i, world_y_i)
raw_speed_kmh = 3.6 * hypot(beta_x, beta_y)
final_speed_kmh = a_lane * raw_speed_kmh + b_lane
```

The fixed 72-event cohort, D0-D3 membership, OOF purge, lane affine, comparator, scopes, MAE/RMSE
rules and `1e-9` tolerance are unchanged. No covariance weighting, robust loss, smoothing,
clipping, heading selection or parameter search is introduced.

## Implementation boundary

The smallest implementation surface is:

```text
backend/ops/evidence/utfpr/h9_planar_vector_ols/receipts.py
backend/ops/evidence/utfpr/h9_planar_vector_ols/evaluation_runtime.py
backend/ops/evidence/utfpr/h9_planar_vector_ols/__init__.py
```

Existing raw-run, estimator, fold and evaluation-kernel modules remain unchanged unless an
independent test proves a contract defect. The runtime must verify every gate before resolving
post-seal input paths, publish through create-new directories, and preserve the raw checkpoint
directory manifests byte-for-byte.
