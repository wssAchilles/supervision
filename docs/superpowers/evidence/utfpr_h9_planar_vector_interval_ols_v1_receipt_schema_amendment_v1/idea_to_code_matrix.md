# UTFPR H9 Receipt Schema Amendment v1 Idea-to-Code Matrix

## Fixed identity

- Stage: `utfpr_h9_planar_vector_interval_ols_v1_receipt_schema_amendment_v1`
- Base stage: `utfpr_h9_planar_vector_interval_ols_v1_eval_layout_amendment_v1`
- Candidate and mathematics: unchanged
- Data access: unchanged; no post-seal input is opened by this amendment

## Matrix

| Evidence or protocol idea | Systems assumption | Current code / reuse decision | Falsifiable check | Main risk |
| --- | --- | --- | --- | --- |
| Every state transition binds actual predecessor bytes | A self-declared hash is insufficient provenance | Reuse `canonical_hash`, `_verify_self_hash` and H9 receipt validators; add exact deterministic/publish validators only | Flip one predecessor byte or nested hash and require fail-closed rejection | A receipt could bind the wrong run or wrong state |
| Deterministic result freeze is a separate state | Two complete evaluation runs must agree before publication | Reuse `evaluate_h9_oof` artifacts and existing manifest rules; bind both run manifests and the seven deterministic artifact hashes | Change one required artifact byte or run manifest and reject `result_frozen` | Timestamps or run IDs could create false byte drift |
| Publication is create-new and no-replace | A published directory must never overwrite an existing result | Reuse `publish_directory_noreplace`; bind exact nine-file mapping and source hashes | Existing target, partial target, or source drift leaves raw roots unchanged and fails | Partial publication could be mistaken for a valid result |
| Receipt destinations share the path safety contract | Receipt writes must not be descendants, aliases or symlinks of sealed raw roots | Extend `_reject_path_layout` to include all three receipt targets | Place any receipt target under a raw root or through an NFD/case alias and reject before reads | A later receipt write could mutate sealed raw evidence |
| Scientific contract remains immutable | Storage provenance cannot change the candidate or metrics | Reuse H9 `evaluate_h9_oof`, fixed 72 cohort, existing admission predicates and stop rules | Compare inherited hashes and candidate IDs before and after amendment | Operational repair could become an accidental method change |

## Compatibility and license decision

Camera view, 30.15 FPS, physical measurement windows, truth definition and covariance semantics
are unchanged. No external implementation is copied. The NAVER source remains CC BY-NC-SA 3.0;
BrnoCompSpeed licensing remains unverified and is not used. Python standard-library filesystem
operations are used only for the local immutable publication boundary.
