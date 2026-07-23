# UTFPR H9 Planar-Vector Interval OLS: Idea-to-Code Matrix

## Gate identity

- Stage: `utfpr_h9_planar_vector_interval_ols_v1`
- Primary candidate: `h9_planar_vector_interval_ols_oof_affine_v1`
- Comparator: `interval_ols_stage_isolated` (frozen control, not a candidate)
- Sensitivity candidate: none
- Candidate grid: none
- Initial state: research-artifact review only; effective state comes from validated receipts

## Matrix

| Source classification and idea | Mathematical assumption | Existing code and reuse decision | Falsifiable experiment | Main risk and boundary |
| --- | --- | --- | --- | --- |
| `peer_reviewed_paper`: Revaud and Humenberger, ICCV 2021; metric-plane speed is the norm of a planar motion derivative | For a metric road-plane trajectory `p(t)`, speed is `||dp/dt||_2` | Reuse `MetricObservationV2.world_point_m` and existing true timestamps. Add only an H9 offline adapter; do not copy NAVER code | Synthetic `p(t)=(3t,4t)` must yield `18 km/h`; translation and orthogonal-rotation invariance; compare against frozen axial OLS | Lateral projection jitter creates positive norm bias; the paper does not prove this whole-window estimator improves UTFPR |
| `peer_reviewed_paper`: Luvizon, Nassu and Minetto, IEEE T-ITS 2017; UTFPR uses fixed-camera metric road geometry and an Inmetro-calibrated inductive-loop speed reference | Each lane is approximately planar, motion is near straight and constant over the measurement region | Reuse only the frozen V2 projection output and frozen visual support windows. Keep 30.15 FPS and recorded `timestamp_s`; no detector, geometry or truth changes. The legacy XML field `radar` is not treated as a sensor description | GT-blind raw seal on the frozen 72-event queue; then one Set01 evaluation after authorization | The source paper's assumptions and inductive-loop reference are not a proof of H9; no paper parameters are transferred |
| `peer_reviewed_paper`: Sochor et al., IEEE T-ITS 2019; benchmark protocols must bind calibration and physical reference windows | A speed result is interpretable only under a fixed metric calibration and explicit evaluation protocol | Reuse H5/H7 hashes, queue, association and point-calibration contracts; do not import Brno thresholds or code | Alter any input hash in a synthetic receipt and require fail-closed rejection; verify denominator remains 72 | Dataset camera, FPS and truth instrumentation differ; benchmark evidence is protocol guidance only |
| Existing frozen UTFPR projection implementation; coordinate semantics are a project working assumption | The image-to-road mapping and equal-scale metric axes are fixed inputs, not newly validated calibration results | Bind `load_utfpr_geometry`, `_project_point`, V2 projection code blobs and frozen projection/asset hashes; H9 consumes only the frozen Set01 V2 derivative and never opens Set03 geometry assets | A synthetic numeric fixture verifies transform direction and `1/60` scaling; any code/blob/hash drift fails before raw seal | The fixture validates implementation semantics only; it cannot establish real-world calibration accuracy or metric-axis correctness |
| `official_implementation`: NAVER `cctv`, pinned commit `80b8bc4964eddfda32c40e6d1c8fe8b62f777f55` | A practical implementation projects tracks to a road plane and takes a 2-D motion norm | Behavioral evidence only. License is CC BY-NC-SA 3.0; no source is copied | Reproduce only the norm behavior on synthetic points; no dependency or source import | Implementation uses different cameras/tracker/benchmarks and is non-commercial; no parameter transfer |
| `public_benchmark`: `JakubSochor/BrnoCompSpeed`, pinned commit `3e142eff6469ef0fdbea7d1c4677b8d0448f11ac` | Frame-indexed planar trajectories and physical reference data must remain explicit | Protocol evidence only; repository has no verified root software license, so no code reuse | Verify H9 output schema retains frame windows and source IDs and does not read benchmark data | Different 50 FPS/LiDAR optical-gate setup; no cross-dataset metric pooling |
| `mature_engineering_practice`: Python 3.11 `math.hypot`, finite checks and canonical serialization | Numerical operations must be finite and repeatable | Reuse standard library and existing canonical hash helpers; no new dependency | Run the same synthetic input twice and require byte-identical raw, fold, final and ledger projections | Floating-point serialization or iteration-order drift can invalidate a run; canonical sorting is mandatory |
| Existing V2 observation contract | V2 is GT-blind but exposes fields outside H9, including lane, covariance, confidence, bbox and auxiliary velocity | Add immutable narrow `H9RawWindow/H9RawObservation` boundary DTOs; select once under the frozen structural contract and call existing `_linear_fit()` twice. Do not pass `MetricObservationV2` into the kernel and do not modify `interval_estimation.py` or production profiles | Excluded-field permutation leaves raw numeric bytes unchanged; mixed/missing/unknown `projection_chart_id` fails; x/y fits share one exact selection hash | A broad adapter could leak lane/profile/uncertainty into the point estimator; exact-key DTO parsing and a single selection are mandatory |
| Existing frozen OOF affine contract | Truth may fit lane affine only in outer training folds, after raw prediction seal | Before truth access, derive and seal every fold's train/validation/purged measurement IDs from the raw structure; a wrapper verifies expected hashes and zero overlap before invoking H7 `fit_signed_lane_affine` | Deliberately place one held-out ID in training and require fail-closed rejection; hash all memberships, parameters and application rows | H7's fit function alone cannot detect held-out leakage; the H9 wrapper and pre-truth fold receipt are required |
| Existing H5/H7 fixed queue and block protocol | The 101 -> 78 -> 72 cohort and D0-D3 blocks are immutable | Reuse hashes: cache `052a7d12...362a`, association `30b86d13...fc0e`, truth window `c451c1af...2a9`, point calibration `dcdb1f8a...9576` | Any queue/hash drift fails before truth; all metrics retain denominator 72 | H9 cannot rebuild association, eligibility, window, or stratification after seeing results |
| H8 negative feasibility result | HAC covariance changes inference, not the OLS point estimand; H9 must not be a disguised H8 repair | H8 remains permanently rejected; H9 uses no HAC, covariance weighting, smoothing or uncertainty claim | Static audit checks forbidden H8 mechanisms are absent from H9 config and code | A later uncertainty or covariance extension would require a new stage and new gate |

## H9 mathematical contract

For one frozen event, use one selection of narrow raw observations from one frozen projection chart
for both coordinates:

```text
beta_x = OLS_slope(t_i, world_x_i)
beta_y = OLS_slope(t_i, world_y_i)
raw_speed_kmh = 3.6 * hypot(beta_x, beta_y)
```

The fit includes an intercept and uses the recorded `timestamp_s`. No covariance, lane scale, lane
axis, heading, truth speed, smoothing, robust loss, gap interpolation or parameter search is used.
The equal-scale, orthogonal, metre-based meaning of `world_point_m` is a frozen working assumption
bound to the existing projection contract, not a new calibration-accuracy claim. H9 makes no formal
uncertainty or interval claim.

The only post-seal transformation is the pre-registered outer-fold lane affine:

```text
final_speed_kmh = a_lane * raw_speed_kmh + b_lane
```

Non-finite or negative final speed is a point failure. There is no projection, fallback, clipping,
or full-Set01 refit.

Raw rows are created from the frozen GT-blind H5 structure projection
`structure_queue.json` (SHA256 `d508086fb629e54c9b703a0b28faf671b9858b7765652d7bc1c07677333f99aa`)
and the V2 cache, written with create-new/no-replace semantics, and sealed before opening truth,
lane calibration inputs, or comparator predictions.

## Compatibility and reuse decisions

| Dimension | Frozen UTFPR contract | External evidence | Decision |
| --- | --- | --- | --- |
| Camera | Fixed roadside/overhead monocular camera | Papers and official code use other fixed CCTV cameras | Keep UTFPR camera and geometry; no parameter transfer |
| Time | Recorded `timestamp_s`, nominal 30.15 FPS | Sources use dataset-specific frame rates | Use true timestamps; FPS is a structural declaration only |
| Truth | Project-frozen visual window with speed truth from the calibrated inductive-loop reference; `radar` is only a legacy XML field name | Benchmarks use different optical-gate/LiDAR/GPS references | Truth enters only post-seal affine/evaluation |
| Window | Frozen `frame_start..frame_end`, min samples/span/coverage/gap | Literature often uses local finite differences or tracks | Use whole-window vector OLS, no window search |
| Coordinates | V2 `world_point_m` from frozen equal-scale IPM projection | External methods define their own road-plane calibration | Require coordinate contract; do not recalibrate |
| Covariance | V2 `world_covariance_m2` exists | H9 literature support does not justify weighting here | Ignore covariance; no uncertainty claim |

## Hard stops

Implementation and synthetic tests remain forbidden until the three artifacts and strict config
pass independent review and a hash-bound research-gate receipt exists. Set01 remains forbidden
until the implementation receipt verifies RED/GREEN, regression and review evidence.
Any coordinate-contract failure, input drift, lane-metadata leakage, raw/final failure, fold overlap,
or nondeterministic rerun freezes a negative result and forbids Set03. A future variant needs a new
stage ID, new sources and a new preregistration.
