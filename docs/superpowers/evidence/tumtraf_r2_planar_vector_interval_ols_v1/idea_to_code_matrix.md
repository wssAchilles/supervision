# TUMTraf R2 Planar-Vector Interval OLS v1: Idea-to-Code Matrix

> Gate status: `rejected_before_implementation_due_to_external_dataset_role_conflict`. All code,
> provenance, Phase A, Phase B and evaluation permissions remain false. The implementation notes
> below are preserved only as a review record and do not authorize work in this namespace.

## Candidate boundary

- Stage/candidate: `tumtraf_r2_planar_vector_interval_ols_v1`.
- Candidate count: one.
- Sensitivity control and parameter grid: none.
- Runtime boundary: offline evidence path only.
- Production profiles, FastAPI, WebSocket, frontend, detector, ByteTrack and UTFPR code are frozen.
- UTFPR retained winner remains `interval_ols_stage_isolated`; external evidence cannot change it.

## Evidence-to-code matrix

| Source idea | Mathematical assumption | Current code location | Reuse decision / minimal gap | Falsifiable experiment | Compatibility / license | Main risk |
|---|---|---|---|---|---|---|
| ICCV 2021 road-plane speed is a two-dimensional motion norm | `p(t)=alpha+beta*t+epsilon`; speed is `||beta||` | `MetricObservationV2.world_point_m` in `backend/domain/speed/interval_estimation.py` | Reuse strict 2-D metric observation; add an offline vector-OLS wrapper only | A synthetic 3-4-5 slope yields 18 km/h and is invariant under any rigid 2-D rotation/translation | Full paper accessible; NAVER code is CC BY-NC-SA and will not be copied | Calibration error enters both components; norm can amplify lateral jitter |
| Frozen ordinary interval OLS | x/y use identical timestamps, weights and sample mask | `_linear_fit()` and `estimate_interval_speed()` in `backend/domain/speed/interval_estimation.py` | Reuse two ordinary OLS calls with orthogonal axes and identity scale; do not change production enum or semantics | x/y exact slopes, irregular true timestamps, duplicate/non-monotonic timestamp and rank-failure tests | Project-owned code | Divergent masks or hidden lane scale would change the estimand |
| T-ITS 2017 planar displacement norm | metric displacement divided by real elapsed time | existing interval eligibility, true `timestamp_s`, `world_point_m` | Reuse structure checks; no paper FPS, feature tracker or license-plate parameter | Axis-aligned degeneration equals existing OLS; missing/span/coverage/gap exclusions match exactly | Full paper; no verified official code license | Straight/constant-speed assumption can fail in an intersection |
| ITSC 2023 exact timestamps and complex maneuvers | camera and reference clocks require an explicit frozen conversion | `tumtraf_external_validation/preflight.py` and frozen external protocol | Extend only a new stage contract; preserve Phase A seal and Phase B reference barrier | A seal cannot contain reference fields; invalid sync or association receipt fails before evaluation | Official paper/dev-kit; software MIT, data CC BY-NC-ND | Clock mismatch or reference-assisted window changes |
| Official camera-to-road metric geometry | project points onto the official road plane without selecting a road axis | existing external geometry preflight plus official `perspective.py` source identity | New provenance/static-geometry receipt; explicitly exclude HD-map axis/heading code | Calibration/source hash drift fails before images; synthetic projection failures are terminal | MIT software; static/data bytes parsed in place only | Inherited v4 transcription error or accidental asset redistribution |
| Camera-only no-replace seal | prediction inputs must be immutable before reference speed evaluation | `authorize_phase_a`, prediction seal and Phase B verifier in `preflight.py` | New stage-specific contract; do not weaken existing retained contract | Invalid/mutable seal never invokes reference loader; Phase B cannot rerun detector/tracker | Project-owned | Candidate could be tuned indirectly if Phase B replaces Phase A rows |
| Same-estimand reference | camera and LiDAR-derived reference each fit planar-vector OLS on the same frozen window | existing R2 reference loader is behind Phase B | Add only after Phase A seal and association/window freeze; reference speed is not direct truth | Reference speed cannot enter association, eligibility or camera estimator | TUMTraf annotations are CC BY-NC-ND and read-only | Curved-track chord speed differs from mean path speed |
| Descriptive curvature/residual audit | residual magnitude can reveal model mismatch but is not a gate or selector | no required new production module | Report component/2-D residuals and support range; no threshold or filtering | Changing diagnostics cannot alter predictions, denominators or candidate status | Project-owned | Post-hoc strata could become covert tuning |

## Existing capability audit

Directly reusable:

- `MetricObservationV2` validates finite `world_point_m`, covariance and timestamp lineage.
- `estimate_interval_speed()` already enforces inclusive windows, duplicate-frame/timestamp rejection,
  strictly increasing timestamps, sample count, span, coverage, maximum source-frame gap and
  mixed-lane failure.
- `_linear_fit()` provides deterministic ordinary least squares.
- Existing external preflight separates camera-only Phase A artifacts from Phase B reference data.
- Existing canonical hashing and no-replace output helpers provide provenance primitives.

Minimal missing capability:

- An offline `planar_vector_interval_ols.py` module that runs the frozen ordinary OLS kernel on x
  and y using exactly the same selected observations and combines signed slopes with `math.hypot`.
- A stage-specific strict config/authorization contract that does not require a longitudinal axis.
- Synthetic tests and later stage-specific provenance/Phase A/Phase B receipts.

Explicitly forbidden reuse or modification:

- Do not call or copy `local_heading.py`, `axial_heading.py`, the axial renderer/lookup or any v2-v4
  geometry receipt.
- Do not modify UTFPR `CandidateKind`, H5/H6/H7/H8 grids, retained-winner hashes or production
  `SpeedExperimentProfile`.
- Do not add robust regression, smoothing, covariance, Delta-method uncertainty, a curvature gate,
  a map-heading fallback or a parameter search.
- Do not read reference data during kernel implementation, synthetic tests, provenance preflight or
  Phase A.

## Planned RED tests

1. Exact 3-4-5 slopes recover `18.0 km/h` using irregular true timestamps.
2. Rigid 2-D translation and rotation leave speed unchanged and rotate the signed velocity vector.
3. Axis-aligned motion degenerates exactly to the corresponding existing one-dimensional OLS.
4. Constant x or y succeeds with a zero component; zero timestamp variance fails closed.
5. Duplicate frame, duplicate timestamp, non-monotonic timestamp, insufficient samples/span/
   coverage and gap over 20 preserve existing terminal reasons.
6. x and y must share the same sample count, timestamps, window, tracker/component and lane-scale
   identity; any mismatch fails closed.
7. Identity affine is applied exactly once; no UTFPR lane affine is available.
8. A result contains signed `velocity_mps`, scalar `speed_kmh`, support range, residual diagnostics
   and one terminal state; it contains no truth/reference field or formal uncertainty.
9. Candidate/config/kernel/source hash drift rejects authorization.
10. Existing H5 namespace/grid hash and retained-winner contract remain byte-identical.
11. A Phase A seal cannot contain LiDAR/reference/association/speed-error fields.
12. Invalid/no-replace seal verification must prevent the reference loader from being called.

## Phase ownership and access

```text
research gate
  -> public literature and repository text only
implementation
  -> new pure kernel and synthetic in-memory observations only
provenance/static preflight
  -> pinned official software and authorized static calibration only
Phase A
  -> R2_S1 camera images + filename nanosecond timestamps + official metric geometry
Phase A seal
  -> immutable observations/tracks/kernel hashes, no reference fields
Phase B1
  -> reference metadata for speed-blind association and window freeze
Phase B2
  -> sealed camera rows + stripped measurement/window table, then prediction seal
Phase B3
  -> same-window LiDAR-derived planar-vector reference and evaluation
```

This stage stops at the research gate. No transition shown above may receive a receipt. Any future
planar-vector implementation must use a new UTFPR Set01 namespace and complete a new gate before
code is written.
