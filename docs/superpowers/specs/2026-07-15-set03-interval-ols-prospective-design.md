# UTFPR Set03 interval OLS prospective candidate check

## Status and scientific disclosure

This protocol freezes one prospective Set03 check before the new candidate is
executed. It is not a fresh blind validation: a historical Set03 run of the four
original profiles already exists. The new candidate was nominated post hoc from
two exploratory Set01 interval candidates (`interval_ols` and
`interval_huber`) using the fixed rule "lowest OOF MAE, then lowest OOF RMSE".
No Set03 value may be used to change the method, calibration, denominator,
association, strata, or statistical procedure after this protocol is committed.

UTFPR Set02, Set04, and Set05 remain locked and must not be read by this work.

## Frozen Set01 evidence

- Development artifact: `data/outputs/evidence/utfpr/set01_metric_development_v3`
- Development manifest SHA256:
  `0497550834adef37ba8f544a2f977d32f5353699b564db3ad1aa4a1257988865`
- Predictions SHA256:
  `f22e72ed0bafd54b7c0f3389bda751f8eb26cae08b23b4b92f2a0ce1327461bb`
- Candidate metrics SHA256:
  `fcb83f5262ab621a73c127b08ecb845f60eb9a0f25674269ab8472820cb83c40`
- Fixed denominator: eligible truth 101, associated 78, common cohort 72.
- Common measurement IDs hash:
  `fccfcf7e8b89e84058336968d60e45e4d6e1ae13a37f208d216dd0592648b214`
- `interval_ols` OOF: MAE 0.6823151975083869 km/h, RMSE
  0.9242906302773573 km/h, coverage 72/72.
- `interval_huber` OOF: MAE 0.6858416613381285 km/h, RMSE
  0.9233490625917185 km/h, coverage 72/72.

The Huber candidate has a slightly lower RMSE but a higher primary MAE, so it
is retained only as an exploratory sensitivity result and is not run on Set03.

## Frozen estimator

- Method: ordinary least squares of longitudinal metric position against the
  real observation timestamp inside the inclusive physical truth window.
- Longitudinal axis: `(0.0, 1.0)`.
- Structural gates: `min_samples=8`, `min_span_s=0.4`,
  `min_frame_coverage=0.5`, `max_source_frame_gap=20`.
- Lane identity is derived only from V2 metric observations. Mixed, unknown, or
  unfrozen lanes are rejected.
- Detection, ByteTrack, FPS 30.15, associations, V2 world points, and metric
  projection remain frozen. Ground-truth speed and truth lane are forbidden
  eligibility inputs.
- Point speed is calibrated exactly once after interval estimation with the
  Set01 full-72 per-lane affine. Speed uncertainty is multiplied by the
  absolute affine slope.
- The uncalibrated OLS slope standard error is the only uncertainty proxy. It
  is computed from OLS residual variance and timestamp sum of squares, without
  a fitted floor or Set01-tuned multiplier.

## Frozen full-72 speed calibration

The calibration must be regenerated from `interval_ols` raw predictions and
Set01 truth through `fit_lane_speed_calibration(..., PER_LANE_AFFINE,
shrinkage_strength=0.0)`. Copying coefficients without verifying the inputs is
forbidden.

- Raw prediction payload hash:
  `54c200e39dab284ebde2e048faf09a175547f0478ad9d06e253bad861a68b659`
- Calibration input hash:
  `00cb02e903581482bf251a8bda0c18a0ae24640fd9429ad66a7159f2dd35d0b6`
- Calibration artifact hash:
  `fa45debe0eae69d1bb1d360690fc89814e666a52cf10402f680834f3263899a6`
- Lane 1, n=18: slope `0.9764172712496372`, offset
  `4.9005493122934`.
- Lane 2, n=24: slope `0.9517666669930583`, offset
  `4.014960675167451`.
- Lane 3, n=30: slope `0.9960635391599469`, offset
  `0.8242331558982343`.
- Affine fallback is forbidden.

## Controlled Set03 execution

The new runner must use a separate config, module, run ID, and immutable output
directory. It must never overwrite or invoke the historical baseline runner.
Before loading truth or observations it must reject a dirty Git worktree, an
incorrect frozen config hash, or an existing output path. It must verify all
Set03 truth, association, source observation, and V2 cache hashes already frozen
by the historical protocol.

The historical baseline is a pre-existing, immutable comparator. Its manifest,
structure queue, matches, and metrics are bound by SHA256. Comparisons are valid
only when the structure measurement IDs hash and denominator are identical.

The candidate emits exactly one row for every structure-eligible measurement.
A missing prediction remains a rejection or failure on the fixed denominator;
it never shrinks the cohort.

Report pooled and 60-second block metrics: MAE, RMSE, median AE, P95 AE, bias,
coverage, rejection rate, failure rate, and all counts. Also report the frozen
lane, distance, and track-age strata. Fit P50 and P90 interval calibration on
Set03 with 60-second blocks, 10,000 cluster bootstrap iterations, and seed 0;
label resulting coverage as same-split calibration and reserve the radii for
later locked-test use.

## Decision and stop rules

The candidate advances only if, on the identical Set03 denominator, it has
strictly lower MAE and RMSE than the frozen historical baseline without lower
coverage. Block and stratum results are diagnostic and must all be reported;
they are not grounds for changing the method after execution.

Any technical failure is recorded with its manifest and reason. There is no
retry after truth-derived output is observed. A scientific failure is retained
as the result, and no new interval grid, Huber delta, affine, threshold, or
denominator is introduced on Set03.
