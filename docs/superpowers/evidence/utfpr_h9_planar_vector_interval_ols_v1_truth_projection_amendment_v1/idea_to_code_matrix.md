# UTFPR H9 Truth Projection Amendment v1: Idea-to-Code Matrix

## Gate identity

- Stage: `utfpr_h9_planar_vector_interval_ols_v1_truth_projection_amendment_v1`
- Base candidate and comparator: unchanged
- New candidate, parameter grid and sensitivity control: none
- Scope: Set01 truth materialization and receipt provenance only

## Matrix

| Evidence or protocol idea | Mathematical or systems assumption | Current code and reuse decision | Falsifiable experiment | Main risk and boundary |
| --- | --- | --- | --- | --- |
| Immutable broad truth source | The source bytes and 101 eligible rows are fixed, but broad metadata is not an H9 estimator input | Reuse the existing source only as projection input after valid v2 unseal; never overwrite it | Wrong source hash, header, row count or duplicate ID must stop before publication | A permissive extractor could silently accept a different eligible universe |
| Exact narrow truth projection | H9 evaluation needs only `measurement_id` and `gt_speed_kmh` | Add one stage-specific generator; retain `_parse_truth_events()` unchanged | Output must have exact ordered header, 101 rows and no extra field | Copying the broad CSV or relaxing the parser leaks truth lane/window metadata |
| Canonical truth contract is computed from parsed 101-row logical projection | Source-byte identity and logical-contract identity are separate | Reuse `canonical_hash()` and the existing sorted projection rule | Independently recompute the projected CSV SHA and canonical contract; both must equal preregistered literals | Treating the incorrect v2 literal as authoritative would make evaluation impossible or unauditable |
| Create-new publication | Derived evidence must not replace or alias the original source | Reuse the H9 no-replace publication pattern; reject symlinks and existing target | Existing target, symlink or alias must fail and preserve source before/after hash | A normal rename can replace an existing file on POSIX |
| Actual-byte projection receipt | Derivation is reproducible only when source, code and output bytes are bound | Extend `receipts.py` with one exact-schema projection receipt | Drift any predecessor, path, code hash, source hash or output hash and require failure | A self-declared hash without actual-byte verification is insufficient provenance |
| v3 unseal supersedes v2 only for evaluation | v2 remains the authorization record for the first Set01 truth read; v3 binds the corrected derived source | Verify v2 first, then the amendment gate and projection receipt; downstream evaluation receipts bind v3 bytes only | Passing v2 directly, mutating v2, or changing any non-truth v2 input must fail before post-seal loading | Silently reissuing v2 would erase the disclosed incident |
| v2 and v3 runtime inputs are separate | The original v2 receipt and broad truth source cannot be replaced by values that v3 is meant to authorize | Keep existing runtime config fields v2-only; add independent v3 receipt and projected-truth fields; preflight returns verified v3 bytes | Substituting the projected path or corrected hash into v2 verification must fail before source access | Reusing one field set would let the new projection self-authorize |
| Fixed 101-to-72 relationship | Projection materialization cannot rebuild eligibility, association or cohort selection | Verify all frozen 72 structure IDs are a subset of the 101 projected IDs; reuse the existing queue hash | Add, remove or replace a common-cohort ID and require failure | Using the projection to choose a new cohort would be post-seal protocol drift |
| Unchanged H9 science | `3.6 * hypot(beta_x, beta_y)`, OOF affine and all admission predicates remain frozen | Do not modify estimator, evaluation kernel, folds, raw artifacts or comparator logic | Existing H9 tests and raw manifests remain unchanged | A data-contract fix must not become a hidden algorithm revision |

## Implementation boundary

The intended implementation surface is limited to:

```text
backend/ops/evidence/utfpr/h9_planar_vector_ols/truth_projection.py
backend/ops/evidence/utfpr/h9_planar_vector_ols/receipts.py
backend/ops/evidence/utfpr/h9_planar_vector_ols/evaluation_runtime.py
backend/ops/evidence/utfpr/h9_planar_vector_ols/__init__.py
```

and focused tests. Existing H9 estimation, folds, raw artifacts, OOF evaluation, H5 comparator,
dataset adapters and production interfaces remain unchanged. The unchanged `runner.py` read and
publication helpers are reused and therefore included in generator and evaluation artifact hashes.
