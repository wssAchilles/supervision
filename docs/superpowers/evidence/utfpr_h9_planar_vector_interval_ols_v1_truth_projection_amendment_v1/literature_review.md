# UTFPR H9 Truth Projection Amendment v1 Literature Review

## Gate identity

- Stage: `utfpr_h9_planar_vector_interval_ols_v1_truth_projection_amendment_v1`.
- Base stage: `utfpr_h9_planar_vector_interval_ols_v1`.
- Predecessor amendment: `utfpr_h9_planar_vector_interval_ols_v1_eval_layout_amendment_v1`.
- Sole primary candidate: `h9_planar_vector_interval_ols_oof_affine_v1` (unchanged).
- Frozen comparator: `interval_ols_stage_isolated` (unchanged control).
- New algorithm, parameter, metric, threshold or dataset access: none.
- Review date: 2026-07-27.

This amendment repairs a Set01 input-materialization contract after a valid v2 evaluation unseal.
The v2 receipt authorized a truth source whose actual bytes are a 16-column eligible-truth table,
while the frozen runtime correctly accepts only the exact two-column projection
`measurement_id,gt_speed_kmh`. The first real evaluation stopped at that parser boundary. No
evaluation run directory, metric artifact, ledger, published output or downstream receipt was
created.

## Inherited research evidence

No new scientific claim is introduced, so the algorithm evidence remains the base review at
`docs/superpowers/evidence/utfpr_h9_planar_vector_interval_ols_v1/literature_review.md`.
Its peer-reviewed sources, official-code access records, camera/FPS/truth compatibility analysis
and license decisions remain authoritative. In particular:

| Classification | Source | Year | Amendment use |
| --- | --- | ---: | --- |
| `peer_reviewed_paper` | Revaud and Humenberger, ICCV | 2021 | inherited planar-speed estimand only |
| `peer_reviewed_paper` | Luvizon, Nassu and Minetto, IEEE T-ITS | 2017 | inherited UTFPR camera, FPS and truth context |
| `peer_reviewed_paper` | Sochor et al., IEEE T-ITS | 2019 | inherited benchmark evidence discipline |
| `official_implementation` | NAVER `cctv`, commit `80b8bc4...` | 2021 | behavioral reference only; no source copied |
| `public_benchmark` | BrnoCompSpeed, commit `3e142ef...` | 2019 | protocol reference only; no source copied |
| `mature_engineering_practice` | Python 3.11 `csv`, UTF-8 and SHA256 | 2026 access | deterministic narrow projection |

No paper parameter or external implementation is transferred. The NAVER license remains
CC BY-NC-SA 3.0 and its source is not copied. The BrnoCompSpeed root license remains unverified
and its source is not reused.

## Read-only incident audit

The valid predecessor receipt is
`data/tests/utfpr_h9_evaluation_unseal_receipt_v2.json`, actual byte SHA256
`47cc21b5b46bd543d4dd025523ac1a17de3fba5b6d38cc718c2abff0d4f4e733`.
After that unseal, the runtime observed the immutable Set01 source at
`data/cache/evidence/utfpr/Set01/pilot_bundle_protocol_v3_dev_v1/truth_events.csv`, SHA256
`56923c408f78493d130bf8cc6b2bf48c766b0bdbc1a4e17821378863a78d5ade`.
Its exact header is:

```text
dataset_id,clip,camera_id,measurement_id,measurement_line,gt_speed_kmh,source,confidence,timestamp_s,frame_index,lane_id,class_name,frame_start,frame_end,anchor_bbox_xyxy,eligible_group
```

No existing Set01 file with the exact two-column header was found. The original source contains
101 unique eligible truth rows. A read-only independent calculation using the runtime's canonical
projection rule produced truth contract SHA256
`c70960ddb03fd2de51c6271c4bfef05a3a21543177b81f008e5b03fb67baeba9`, not the v2 preregistered
value `5367f7ece208c4f0d02c22ca5084274d4b8ddee9668f19991f4c5209d749059c`.
Both discrepancies are disclosed as one truth-materialization contract incident. They do not
change the frozen 72-event cohort or expose any validation or locked-test data.

## Minimal engineering correction

The original CSV remains immutable. A deterministic generator will require its exact source hash,
row count and header, then write a create-new UTF-8 CSV containing only
`measurement_id,gt_speed_kmh`, sorted by `measurement_id` with `\n` line endings. It will verify:

- 101 unique non-empty measurement IDs;
- finite, non-negative speeds;
- projected source SHA256
  `4ada98a0ee4db6d7247699e6c9c0b1eaa1174294cd9b58f3512f357edc68e263`;
- canonical truth contract SHA256
  `c70960ddb03fd2de51c6271c4bfef05a3a21543177b81f008e5b03fb67baeba9`;
- original source SHA256 unchanged before and after publication.

The existing narrow parser remains unchanged and fail closed. A new projection receipt and v3
evaluation-unseal receipt must bind the actual amendment bytes, generator commit, source and
projection bytes. The v2 receipt is retained as an immutable predecessor and is never rewritten.

## Data boundary

This amendment may access only the explicit Set01 source and create-new derived projection after
the predecessor v2 receipt verifies. It must not stat, open, hash, parse, traverse or resolve any
Set03, Set02/04/05, TUMTraf or INFRA-3DRC asset. The 101-row source is only the eligible truth
universe; evaluation remains the already frozen 72 IDs from the structure queue. Truth lane,
window, eligibility, class, bbox and source metadata cannot enter the projection or evaluator.

## Gate conclusion

The inherited algorithm review is sufficient because candidate mathematics and evaluation rules
do not change. Implementation may begin only after this review, the matrix, preregistration and
strict config pass independent review and are bound by a versioned research-gate receipt.
