# UTFPR H9 Planar-Vector Interval OLS v1 Literature Review

## Gate identity

- Stage: `utfpr_h9_planar_vector_interval_ols_v1`.
- Sole primary candidate: `h9_planar_vector_interval_ols_oof_affine_v1`.
- Frozen comparator: `interval_ols_stage_isolated`; it is not an H9 candidate.
- Sensitivity candidate and parameter grid: none.
- Review date: 2026-07-22.
- Initial state: public literature review, repository capability audit and research-artifact
  drafting only. Effective authorization is derived from the validated receipt chain.
- Before a research-gate receipt exists, algorithm implementation, synthetic tests and Set01
  execution remain closed. Set03, Set02/04/05, TUMTraf and INFRA-3DRC remain closed regardless.

H8 changed only the slope covariance and was rejected before implementation. H9 changes the point
estimand from a fixed-axis projection `3.6 * abs(u^T beta)` to the planar norm
`3.6 * hypot(beta_x, beta_y)`. It is therefore an independent, falsifiable theory rather than a
new HAC, covariance, affine or threshold variant.

## Search and access protocol

The review prioritized ICCV, IEEE T-ITS and CVPR, followed by author/institution implementations
and public benchmarks. Search terms covered monocular vehicle speed, road-plane motion norm,
fixed-camera metric projection, interval regression and robust traffic-speed evaluation. Every
implementation statement below is limited to accessible full text or pinned source. Abstract-only
material is not used to infer algorithms.

No new Set01 result was read to choose this method. No H9 reviewer may use Set03 results. Historical
Set03 execution already exists, so any future H9 Set03 run must be described as controlled
non-blind validation. During preliminary planning, one disqualified reviewer opened a repository
configuration containing historical Set03 result fields, stopped immediately and reported no
numeric value. Its scientific recommendation is excluded from this gate. A fresh reviewer with an
explicit allowlist is required before the artifacts can be frozen.

## Peer-reviewed papers

### Revaud and Humenberger, ICCV 2021

- Classification: `peer_reviewed_paper`.
- Jerome Revaud and Martin Humenberger, "Robust Automatic Monocular Vehicle Speed Estimation for
  Traffic Surveillance," ICCV 2021, pp. 4551-4561.
- DOI: <https://doi.org/10.1109/ICCV48922.2021.00451>.
- Full text: <https://openaccess.thecvf.com/content/ICCV2021/papers/Revaud_Robust_Automatic_Monocular_Vehicle_Speed_Estimation_for_Traffic_Surveillance_ICCV_2021_paper.pdf>.
- Access: accepted CVF full text was accessible.
- Supported idea: after projection to a metric road plane, physical speed is the Euclidean norm of
  a two-dimensional motion derivative. The norm is invariant to translations and orthogonal
  rotations of the road-plane coordinate system.
- Boundary: the paper does not define this project's frozen visual support window, component-wise
  whole-window OLS, OOF lane affine, fixed 72-event denominator or uncertainty contract. It
  supports the estimand, not a transferable parameter.

### Luvizon, Nassu and Minetto, IEEE T-ITS 2017

- Classification: `peer_reviewed_paper`.
- Diogo C. Luvizon, Bogdan T. Nassu and Rodrigo Minetto, "A Video-Based System for Vehicle Speed
  Measurement in Urban Roadways," IEEE T-ITS 18(6), 2017, pp. 1393-1404.
- DOI: <https://doi.org/10.1109/TITS.2016.2606369>.
- Author full text: <https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/vehicle-speed/Paper_ITS_final.pdf>.
- Access: author-uploaded full text was accessible. No verifiable official source-code repository
  and code license were found.
- Supported idea: homography-derived metric ground-plane displacement divided by elapsed time is a
  physical velocity vector; the reported UTFPR acquisition is fixed-camera 1920x1080 video at
  30.15 FPS with speed references produced by an Inmetro-calibrated inductive-loop detector.
- Compatibility: H9 keeps the project's frozen geometry, 30.15 FPS timestamps and project-frozen
  visual measurement windows; the speed truth comes from the calibrated inductive-loop reference.
  The legacy XML element named `radar` is only a historical field name and is not evidence that a
  radar sensor supplied the reference. H9 does not copy feature-tracker parameters or paper
  thresholds.
- Boundary: the paper assumes an approximately planar lane, straight motion and near-constant
  speed. It does not prove that vector OLS will outperform the frozen longitudinal OLS.

### Sochor et al., IEEE T-ITS 2019

- Classification: `peer_reviewed_paper`.
- Jakub Sochor et al., "Comprehensive Data Set for Automatic Single Camera Visual Speed
  Measurement," IEEE T-ITS 20(5), 2019, first published 2018, pp. 1633-1643.
- DOI: <https://doi.org/10.1109/TITS.2018.2825609>.
- Institution full text: <https://www.fit.vut.cz/research/result-file/c147193/279880/2016-ITS-BrnoCompSpeed.pdf>.
- Access: institution full text was accessible.
- Supported idea: monocular speed claims require fixed metric calibration, a physical reference
  window and explicit dataset protocol.
- Boundary: the benchmark does not establish component-wise OLS or authorize changing this
  project's camera, FPS, association, affine or denominator.

## Official implementation

### NAVER `cctv`

- Classification: `official_implementation`.
- Repository: <https://github.com/naver/cctv>.
- Reviewed commit: `80b8bc4964eddfda32c40e6d1c8fe8b62f777f55`.
- License: CC BY-NC-SA 3.0; non-commercial and share-alike restrictions apply.
- `LICENSE` SHA256:
  `f2b23d6a5a6c83e6e99a76b752f992f4d7db0aa46cbc500c35a7b5bea15f6ccd`.
- `tools/speed.py` SHA256:
  `ffd2345c9f976a6f6c024738819d3338c42cbb399a20fdf157c4cdd8e4f8cb49`.
- Access: the pinned implementation and license were read in full.
- Observed behavior: the implementation projects tracked image positions to the ground plane,
  calculates a local two-dimensional finite-difference velocity and takes its Euclidean norm. It
  does not implement the H9 whole-window OLS contract.
- Reuse decision: no NAVER source code is copied. H9 is independently implemented by composing
  project-owned OLS and interval-selection behavior.

## Public benchmark

### BrnoCompSpeed release

- Classification: `public_benchmark`.
- Official repository: <https://github.com/JakubSochor/BrnoCompSpeed>.
- Reviewed commit: `3e142eff6469ef0fdbea7d1c4677b8d0448f11ac`.
- Access: repository protocol and source layout were accessible.
- License: no root software license was found; source is treated as unavailable for reuse.
- Permitted use: benchmark-design evidence only. No code, threshold or result is copied.

## Mature engineering practice

- Classification: `mature_engineering_practice`.
- Maintainer/version: Python Software Foundation, Python 3.11, accessed 2026-07-22.
- Official documentation: <https://docs.python.org/3.11/library/math.html#math.hypot>.
- License: Python Software Foundation License Version 2.
- Use: `math.hypot`, finite-number checks, deterministic sorting and canonical JSON are sufficient;
  no new dependency is required.

## Compatibility summary

| Evidence | Camera and timing | Truth/window | Covariance | H9 use |
|---|---|---|---|---|
| ICCV 2021 planar motion norm | fixed CCTV; no transferable FPS | local trajectory motion | none | speed-norm estimand and rigid-coordinate invariance |
| T-ITS 2017 UTFPR method | fixed overhead camera; 30.15 FPS | calibrated inductive-loop physical speed; project-specific window | none | dataset compatibility and physical-vector rationale |
| T-ITS 2019 benchmark | fixed roadside cameras | physical reference protocol | none | evidence discipline only |
| NAVER official implementation | implementation-specific FPS | local finite differences | none | behavior audit; no source reuse |

H9 does not import paper parameters. It keeps the existing UTFPR camera view, 30.15 FPS, frozen
geometry working contract, project-frozen visual window, calibrated inductive-loop speed truth,
frozen association and V2 covariance semantics. The covariance is not used as a weight and H9
makes no formal speed-uncertainty or interval claim. The frozen projection contract establishes
the coordinates used by this experiment; it does not independently validate calibration accuracy.

## Existing-capability and raw-boundary decision

The repository already owns the OLS kernel `_linear_fit()`, frozen visual-window structural rules,
canonical hashing and H7 signed affine implementation. H9 therefore reuses those functions and
does not add a new production profile or alter `interval_estimation.py`.

The existing `MetricObservationV2` and `estimate_interval_speed()` interfaces are too broad for the
H9 raw kernel: they expose lane, profile, covariance, confidence, bounding-box and auxiliary-speed
fields that are outside the hypothesis. A boundary adapter must instead construct immutable
`H9RawWindow` and `H9RawObservation` values. The raw observation contains only source frame,
timestamp, tracker/component identity, metric x/y and an opaque `projection_chart_id`; the chart ID
is used only to require one frozen coordinate chart per event. Lane scale, lane axis, profile,
bbox, confidence, covariance and auxiliary velocity never enter the raw kernel. Selection is done
once, and the same selected timestamps and points feed two calls to `_linear_fit()`.

The controller may read the frozen V2 geometry lane only at the adapter boundary to derive the
opaque chart identity. It must not serialize that lane into raw predictions or use it for speed.
Changing any excluded V2 field while keeping the raw allowlist fixed must leave raw numeric output
bytes unchanged. Mixed, missing or unknown chart identity fails closed.

## Independent hypothesis and threats

For the common source observations in one frozen visual support window:

```text
x_i = alpha_x + beta_x * t_i + epsilon_xi
y_i = alpha_y + beta_y * t_i + epsilon_yi
raw_speed_kmh = 3.6 * hypot(beta_x, beta_y)
```

The fixed comparator estimates `3.6 * abs(u^T beta)` with `u=(0,1)`. The two are equal only when
the fitted velocity has no orthogonal component. H9 is falsified if the planar norm loses coverage,
degrades raw or final error in any preregistered scope, fails OOF calibration, or is nondeterministic.

Main risks:

- lateral ground-contact jitter can create positive norm bias;
- anisotropic metric-projection error can make x and y unequally reliable;
- on curved motion the estimate is a best-fit constant planar velocity magnitude, not mean path
  speed or instantaneous speed;
- candidate-specific OOF affine can hide a poor raw estimator unless raw and final gates are both
  enforced;
- the Set01 camera may be nearly axis-aligned, making the new component empirically negligible.

No curvature threshold, robust variant, covariance weighting, axis selection, smoothing, clipping
or parameter grid is allowed as a response to these risks.

## Draft gate conclusion

The public evidence is sufficient to draft one independent UTFPR Set01 point-estimation hypothesis.
The gate remains closed until `literature_review.md`, `idea_to_code_matrix.md`,
`preregistration.yaml` and the strict H9 candidate config pass independent review with zero
unresolved Critical findings and every Important finding resolved or explicitly accepted with a
rationale, then become hash-bound by a versioned receipt. That receipt permits only implementation
and synthetic tests; Set01 still requires a verified implementation receipt.
