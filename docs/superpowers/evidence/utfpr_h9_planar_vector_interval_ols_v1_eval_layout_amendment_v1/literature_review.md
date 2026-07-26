# UTFPR H9 Evaluation Layout Amendment v1 Literature Review

## Gate identity

- Stage: `utfpr_h9_planar_vector_interval_ols_v1_eval_layout_amendment_v1`.
- Base stage: `utfpr_h9_planar_vector_interval_ols_v1`.
- Sole primary candidate: `h9_planar_vector_interval_ols_oof_affine_v1`.
- Frozen comparator: `interval_ols_stage_isolated`; it remains a control, not a candidate.
- Sensitivity candidate and parameter grid: none.
- Review date: 2026-07-26.
- Scope: storage layout, receipt provenance and deterministic publication only.

This stage adds no algorithm, parameter, statistic, threshold or dataset access. It exists because
the base preregistration freezes each raw run directory as a three-file checkpoint and also names
the same directory as an evaluation destination. Appending evaluation files would invalidate the
raw seal. The correction therefore receives a new stage ID and a complete research gate before
any Set01 truth, scope or comparator artifact is opened.

## Inherited algorithm evidence

The algorithm review is inherited without modification from
`docs/superpowers/evidence/utfpr_h9_planar_vector_interval_ols_v1/literature_review.md`, SHA256
`cacaa24536d4510dd8c80103fe1ea5d443ff2edcae8e285acb1c27764b51bf2c`.
The full source records, access levels, compatibility analysis and license decisions remain
authoritative:

| Classification | Source | Year | Access | Amendment use |
| --- | --- | ---: | --- | --- |
| `peer_reviewed_paper` | Revaud and Humenberger, ICCV | 2021 | CVF accepted full text | inherited planar-speed estimand only |
| `peer_reviewed_paper` | Luvizon, Nassu and Minetto, IEEE T-ITS | 2017 | author-hosted full text | inherited UTFPR camera, 30.15 FPS and truth context |
| `peer_reviewed_paper` | Sochor et al., IEEE T-ITS | 2019 | institution-hosted full text | inherited benchmark evidence discipline |
| `official_implementation` | NAVER `cctv`, commit `80b8bc4...` | 2021 | pinned source and license | behavioral reference only; no source copied |
| `public_benchmark` | BrnoCompSpeed, commit `3e142ef...` | 2019 | protocol/source layout | protocol reference only; no code copied |
| `mature_engineering_practice` | Python 3.11 standard library | 2026 access | official documentation | canonical bytes, hashes and filesystem operations |

No paper parameter is transferred. Camera view, timestamps, calibrated inductive-loop speed
reference, frozen physical window and covariance semantics remain those of the base H9 stage.
No abstract-only claim is used. The NAVER code remains CC BY-NC-SA 3.0 and is not copied; the
BrnoCompSpeed root license remains unverified and its source is not reused.

## Read-only repository audit

The base H9 runner already creates and seals exactly three files in each raw checkpoint:

```text
raw_predictions.jsonl
raw_run_receipt.json
selection_audit.json
```

The aggregate seal at `data/tests/utfpr_h9_raw_seal_receipt_v1.json`, actual file SHA256
`bea9eebb4b1f0585c0f84605a649894de774150e86d5962290b0d32cafaad6ef`, binds the two
prediction and selection hashes plus each run receipt self-hash. It does not by itself bind each
run receipt's actual file bytes or file sizes. This amendment therefore freezes a reproducible
three-file manifest for each run, including actual byte SHA256 and size, and requires unseal v2 to
recompute both manifests before any post-seal input is opened.
The base evaluation kernel `evaluate_h9_oof()` already exists and remains unchanged. Missing
capabilities are limited to an evaluation-unseal verifier, narrow post-seal adapters, isolated
evaluation publication and downstream receipts.

The simplest compliant layout is a sibling subtree under the existing staging parent:

```text
.staging/run-1                 # immutable raw checkpoint
.staging/run-2                 # immutable raw checkpoint
.staging/evaluation-v1/run-1   # create-new evaluation run
.staging/evaluation-v1/run-2   # create-new evaluation run
```

Evaluation staging neither copies nor appends raw artifacts. The deterministic comparison
references the raw bytes by SHA256 and compares evaluation artifacts from the two new run
directories. Final publication creates a separate no-replace directory containing verified copies
of `raw_predictions.jsonl` and `selection_audit.json` plus the seven deterministic evaluation
artifacts; the sealed raw roots remain unchanged.

## Data-access boundary

Before a valid evaluation-unseal v2 receipt exists, the controller may verify only the already
sealed H9 research, implementation, fold and raw artifacts. It may read code and configured path
strings. It must not open, stat, hash, parse, traverse or resolve Set03, Set02/04/05, TUMTraf or
INFRA-3DRC assets. It must not open the Set01 truth, scope-source cache, H5 comparator predictions
or H5 comparator manifest.

After unseal, access is restricted to:

- truth: `measurement_id`, `gt_speed_kmh`;
- scope: `measurement_id`, `lane_id`, `block_id`, `distance_stratum`,
  `track_age_stratum`;
- comparator: `measurement_id`, `candidate_id`, `raw_speed_kmh`,
  `final_speed_kmh`.

The comparator and truth identities are frozen before opening through path strings, byte hashes,
contract hashes, count 72 and the measurement-ID hash. Scope is separately frozen by the sealed
structure queue, V2 cache content hash, fold receipt, H5 threshold config and a canonical scope
contract hash. Actual truth, scope and comparator hashes are checked only after unseal and before
parsing, then bound in each evaluation receipt. Unknown fields at the narrow adapter boundary fail
closed. Truth lane is never used.

## Gate conclusion

The inherited algorithm evidence remains sufficient because the mathematical candidate is
unchanged. The new stage is required solely to make the frozen experiment executable without
mutating sealed raw checkpoints. Implementation and synthetic tests may start only after this
review, the matrix, preregistration and strict config pass independent review and are bound by a
versioned research-gate receipt. Real post-seal Set01 inputs remain closed until the evaluation
implementation, tests, reviews and unseal v2 receipt are all frozen.
