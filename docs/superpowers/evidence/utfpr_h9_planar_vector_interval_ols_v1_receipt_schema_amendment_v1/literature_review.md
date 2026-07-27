# UTFPR H9 Receipt Schema Amendment v1 Literature Review

## Gate identity

- Stage: `utfpr_h9_planar_vector_interval_ols_v1_receipt_schema_amendment_v1`.
- Base stage: `utfpr_h9_planar_vector_interval_ols_v1_eval_layout_amendment_v1`.
- Candidate namespace: `utfpr_h9_planar_vector_interval_ols_v1` (unchanged).
- Primary hypothesis: `h9_planar_vector_interval_ols_oof_affine_v1` (unchanged).
- Scope: exact schemas for already-required deterministic-result and publication receipts.
- Review date: 2026-07-27.

## Scientific scope

This amendment adds no estimator, parameter, statistic, threshold, candidate, data split,
cohort, truth field, or external validation rule. It only closes a provenance gap: the frozen
state machine names `set01_evaluated -> result_frozen` and `result_frozen -> published`, but the
two corresponding receipt schemas were not previously defined. No Set01 post-seal input is read
by this review.

## Evidence classification

The algorithm evidence is inherited from the preceding H9 evaluation-layout review
(`cacaa24536d4510dd8c80103fe1ea5d443ff2edcae8e285acb1c27764b51bf2c`). No new scientific claim
is made, so no paper parameter is transferred.

| Classification | Source | Year | Access and use | Compatibility / license |
| --- | --- | ---: | --- | --- |
| `peer_reviewed_paper` | Revaud and Humenberger, ICCV | 2021 | Full accepted text; inherited planar-speed context only | Same frozen metric estimand; no code copied |
| `peer_reviewed_paper` | Luvizon, Nassu and Minetto, IEEE T-ITS | 2017 | Author-hosted full text; inherited camera/FPS context | UTFPR context is compatible; no parameters copied |
| `peer_reviewed_paper` | Sochor et al., IEEE T-ITS | 2019 | Institution-hosted full text; inherited benchmark protocol | Benchmark evidence only |
| `official_implementation` | NAVER `cctv`, pinned commit `80b8bc4...` | 2021 | Pinned source and license reviewed; not copied | CC BY-NC-SA 3.0; no reuse in this amendment |
| `public_benchmark` | BrnoCompSpeed, pinned commit `3e142ef...` | 2019 | Protocol/layout reference; license not relied upon | No source copied |
| `mature_engineering_practice` | Python 3.11 standard library | 2026 | Official documentation; bytes, hashes and filesystem primitives | Runtime implementation only |

The preceding review records the source URLs, DOI/repository identifiers, access limitations and
license decisions. This amendment reuses that record rather than treating an abstract or blog as
evidence. The relevant engineering assumption is atomic create-new publication with byte-bound
receipts, not a scientific claim about speed.

## Repository audit

The existing H9 evaluation kernel and raw seal remain unchanged. The runtime already has an exact
post-unseal evaluation receipt contract and a no-replace directory publisher. The missing
capability is limited to two state-transition schemas and inclusion of all receipt destinations
in the same symlink, alias and ancestor-overlap guard as evaluation and publication roots.

## Gate conclusion

The amendment is eligible for implementation only after the three versioned artifacts, strict
configuration and research-gate receipt are frozen. It authorizes no post-seal input access by
itself. A valid H9 unseal v2 receipt remains mandatory before reading Set01 truth, scope cache,
H5 comparator or any result asset.
