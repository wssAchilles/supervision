# TUMTraf R2 Official HD Map Axial Interpolation v3 Literature and Practice Review

## 1. Gate and Scope

- Stage ID: `tumtraf_r2_official_hd_map_axial_interpolation_v3`
- Review date: 2026-07-22
- Status at review start: `research_gate_pending_spec_review`
- Sole treatment: `tumtraf_r2_official_hd_map_axial_interpolation_v3`
- Scope: static, geometry-only renderer and lookup feasibility for the pinned South1/South2 HD map.
- No image, video, OpenLABEL, LiDAR trajectory, reference speed, association, result, UTFPR locked-set asset, or INFRA-3DRC asset is read in this review.

Version v2 is not treated as an algorithmic result. Its research gate was invalidated before
geometry preflight because a legacy test helper attempted to open a forbidden UTFPR Set03 path
(`research_gate_invalidation_v2.json`, source commit `3e46c066...`). The v3 stage preserves the
same mathematical hypothesis only after creating a new namespace, repairing the synthetic test
harness, and re-freezing all three research artifacts.

## 2. Read-Only Search

Search date: 2026-07-22. Keywords: `axial circular statistics double angle`, `orientation tensor`,
`unoriented line interpolation`, `HD map matching ambiguity`, `Lanelet2 lane geometry`,
`TUMTraf dev kit heading raster`, `weighted resultant`. Sources were checked as full text,
repository, benchmark, or metadata as stated below. No parameter is copied from a paper.

## 3. Peer-Reviewed Sources

### Berens (2009), CircStat

- Category: `peer_reviewed_paper`
- Philipp Berens, "CircStat: A MATLAB Toolbox for Circular Statistics," Journal of Statistical
  Software 31(10), 2009. DOI: [10.18637/jss.v031.i10](https://doi.org/10.18637/jss.v031.i10).
- Access: full JSS article and source package available.
- Verified idea: for p-axial data, lift `theta` to `p*theta`, compute a weighted resultant,
  then map back. For p=2 this gives `0.5*arg(sum(w exp(2 i theta)))`.
- Boundary: does not establish HD-map triangle semantics, a positive resultant threshold, or
  a travel-direction interpretation. Formula only; no GPL source is copied.

### Landler, Ruxton and Malkemper (2018)

- Category: `peer_reviewed_paper`
- "Circular data in biology: advice for effectively implementing statistical procedures,"
  Behavioral Ecology and Sociobiology, 2018. DOI: [10.1007/s00265-018-2538-y](https://doi.org/10.1007/s00265-018-2538-y).
- Access: Springer full HTML available.
- Verified idea: a known axial symmetry can be handled by a double-angle transformation.
- Boundary: no road-map, camera, or threshold result; parameters are not transferred.

### Knutsson, Westin and Andersson (2011)

- Category: `peer_reviewed_paper`
- "Representing Local Structure Using Tensors II," SCIA 2011. DOI:
  [10.1007/978-3-642-21227-7_51](https://doi.org/10.1007/978-3-642-21227-7_51).
- Access: author manuscript available; publisher text not copied.
- Verified idea: `u u^T` is invariant under `u -> -u`; a nonnegative weighted tensor is a
  representation of an unoriented line field. In 2-D it is algebraically equivalent to the
  doubled-axis vector used here.
- Boundary: tensor coherence is not a position covariance, speed uncertainty, or map-match
  probability.

### Chessel, Fablet, Cao and Kervrann (2006)

- Category: `peer_reviewed_paper`
- "Orientation Interpolation and Applications," ICIP 2006. DOI:
  [10.1109/ICIP.2006.312605](https://doi.org/10.1109/ICIP.2006.312605); author copy:
  [HAL hal-02344272](https://hal.science/hal-02344272/document).
- Access: author full text available.
- Verified idea: ordinary scalar interpolation is invalid for circular orientation.
- Boundary: the paper treats directed `S1`, not modulo-pi `RP1`; it is an error-space boundary
  reference, not the v3 formula proof.

### Li, Bonnifait and Ibanez-Guzman (2017)

- Category: `peer_reviewed_paper`
- "Estimating localization uncertainty using multi-hypothesis map-matching on high-definition
  road maps," ITSC 2017. DOI: [10.1109/ITSC.2017.8317804](https://doi.org/10.1109/ITSC.2017.8317804).
- Access: author manuscript available through HAL.
- Verified idea: map ambiguity must remain explicit; a hit-count winner is not a proof of
  unique map identity.
- Boundary: no probability model is imported. v3 rejects multiple road or structural-cluster
  identities instead of using downstream data to disambiguate.

### Poggenhans et al. (2018), Lanelet2

- Category: `peer_reviewed_paper`
- "Lanelet2: A high-definition map framework for the future of automated driving," ITSC 2018.
  DOI: [10.1109/ITSC.2018.8569929](https://doi.org/10.1109/ITSC.2018.8569929).
- Access: metadata and official repository available.
- Verified idea: HD maps can encode lane-level geometry and topology.
- Boundary: lane-level geometry does not prove a unique camera match or a speed truth.

## 4. Official, Benchmark and Engineering Sources

### TUM Traffic dev-kit

- Category: `official_implementation`
- Repository: [tum-traffic-dataset-dev-kit](https://github.com/tum-traffic-dataset/tum-traffic-dataset-dev-kit),
  pinned commit `efa1963dd64277ac9de9251e449bdc1f47e765b1`.
- License: scripts are MIT; the dataset and map archive are treated conservatively as
  CC-BY-NC-ND-4.0 because a separate MIT license for the archive was not proven.
- Reused semantics: pinned transform to `s110_base`, zero plane, 0.1 m grid, 200 m/FOV
  section filter, official triangle traversal, heading overrides, and three paired-diagonal
  lookup stencil. The scalar `sum(w*theta)` interpolation and overwrite-based cell handling
  are not reused.
- Static hashes and counts are inherited from the v1 static audit without reopening its bytes:
  map code `41030479...25e7cc`, map archive `08a90aee...97db91`, lane samples
  `c0bcee6c...e3ecd`, South1 `39aff2b...8f1a`, South2 `2de9d5f...0bab5`;
  1,806 valid sections, 10,954 structural strip keys, and visible triangles 5,030/8,594.
- Frozen source identities are `src/map/hd_map.py`, `src/map/map.zip` (6,802,813 bytes;
  sole member `lane_samples.json`, 47,960,649 uncompressed bytes), and the South1/South2
  calibration JSON files (2,455/2,862 bytes). These are metadata copied from the prior receipt,
  not bytes reopened during this review.
- The parser execution closure is also frozen by path, Git blob, and byte size: `src/map/hd_map.py`
  (`6629a994...`, 16,747 bytes), `src/utils/detection.py` (`91d5ce04...`, 17,747 bytes),
  and `src/utils/perspective.py` (`134b6f86...`, 10,645 bytes). These are source identities
  required for a future static preflight, not newly opened dynamic or dataset assets.

### TUMTraf benchmark

- Category: `public_benchmark`
- Zimmer et al., "TUMTraf Intersection Dataset," ITSC 2023, DOI
  [10.1109/ITSC57777.2023.10422289](https://doi.org/10.1109/ITSC57777.2023.10422289).
- Access: peer-reviewed metadata and official dataset/dev-kit repository available.
- License: official repository identifies dataset assets as CC-BY-NC-ND-4.0; no bytes are
  copied or redistributed by v3.
- Boundary: the benchmark does not provide a v3 camera-specific threshold or authorize dynamic
  data use in this static stage.

### Lanelet2 repository

- Category: `official_implementation`
- Repository: [FZI Lanelet2](https://github.com/fzi-forschungszentrum-informatik/Lanelet2),
  pinned review commit `ae39c8d673264afac2339c4f0252df53a7ba82dd`.
- Access: repository source and documentation available.
- License: BSD-3-Clause; no dependency or source is copied.
- Boundary: used only to support the lane-level geometry boundary, not a unique route or speed
  truth claim.

### NumPy

- Category: `mature_engineering_practice`
- Project: [numpy/numpy](https://github.com/numpy/numpy); locked Python 3.11 environment uses
  2.4.6. Access: installed package, source and documentation available. License: BSD-3-Clause.
- Reuse: existing finite-array and tensor operations only; no new dependency or parameter.

### Python standard library

- Category: `mature_engineering_practice`
- Source: [Python 3.11 math documentation](https://docs.python.org/3.11/library/math.html),
  including `fsum` and `hypot`. Access: full documentation and installed runtime available.
- License: Python Software Foundation License. Reuse: existing deterministic arithmetic helpers.

### SciPy

- Category: `mature_engineering_practice`
- Project: [scipy/scipy](https://github.com/scipy/scipy); locked Python 3.11 environment uses
  1.17.1. Access: installed package, source and documentation available. License: BSD-3-Clause.
- Reuse: `circmean` may be a synthetic doubled-angle oracle only; it is not the weighted
  renderer and is never a zero-resultant fallback.

### Higham (2002)

- Category: `mature_engineering_practice`
- Nicholas J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM 2002,
  DOI [10.1137/1.9780898718027](https://doi.org/10.1137/1.9780898718027).
- Access: publisher metadata and limited preview available; full text was not used.
- License/reuse: copyrighted reference, no text or code copied. It supports the boundary that
  v3 cannot invent a positive runtime threshold without an operation-level error budget.

## 5. Idea-to-Project Compatibility Audit

| External idea | Camera perspective | FPS/time | Truth and physical measurement window | Covariance semantics | v3 decision |
|---|---|---|---|---|---|
| p-axial double-angle resultant | No camera model; compatible only as static axis algebra | N/A | N/A; no truth or measurement window enters | N/A | Reuse algebra, no paper parameters |
| orientation tensor | No roadside-camera guarantee | N/A | N/A | Coherence is not world covariance or speed sigma | Synthetic oracle only |
| multi-hypothesis map matching | General vehicle localization differs from fixed roadside view | N/A | N/A; no reference-based disambiguation | Probability model not transferred | Reject multiple road/cluster identities |
| official HD-map raster/lookup | Exact South1/South2 static FOV and calibration metadata | N/A | N/A; static geometry has no physical speed window | No covariance output | Reuse pinned semantics and hashes |
| SciPy/NumPy/Python | Numeric runtime only | N/A | N/A | No covariance model | Reuse existing dependencies only |

## 6. Existing-Code Audit and License Decision

The graph audit found the pure axial kernel in
`backend/ops/evidence/tumtraf_external_validation/axial_heading.py`, inventory and
provenance orchestration in `axial_heading_static_audit.py`, and synthetic tests in
`backend/tests/unit/ops/evidence/test_tumtraf_axial_heading.py`. No production caller performs
dynamic projection or speed estimation. The v3 implementation reuses these modules and only
changes the versioned gate/config bindings after approval. The UTFPR locked-test harness now
uses `_LANES`/`_MATRIX` synthetic bytes and never opens the forbidden Set03 path.

The project implementation baseline is commit
`4167d73eb577834a0950779915033d395678116b`; it is distinct from the official dev-kit commit
`efa1963dd64277ac9de9251e449bdc1f47e765b1`. A future geometry preflight must verify the
frozen static paths, sizes and hashes immediately before parsing and reverify them after parsing;
the parser may not substitute another path. This is a reproducibility check for a clean immutable
checkout, not a claim of an adversarially atomic filesystem snapshot.

No external source code is copied. TUMTraf map bytes are never committed, uploaded, or
redistributed; any future static receipt contains hashes/counts only.

## 7. Falsifiable Hypothesis and Risks

**Hypothesis:** on the pinned static inputs, doubled-axis barycentric interpolation and lookup
produce deterministic, representation-invariant unoriented axes or explicit terminal rejection,
with fixed 5,030/8,594 triangle denominators and no result-selected threshold.

Falsifiers are: any representation-invariance byte mismatch, scalar fallback, order-dependent
output, denominator drift, unknown terminal state, silent road/cluster choice, or a failed
provenance gate. A pass would establish only static renderer/lookup feasibility. It would not
establish camera accuracy, speed accuracy, LiDAR agreement, or cross-dataset generalization.

## 8. Gate Outcome Before Implementation

This document is a pending review artifact until the independent specification, statistical,
source/license, and data-boundary/provenance reviews pass. It must be frozen with its SHA256 in the v3 preregistration and
approval receipt. Any failure freezes v3 as a negative protocol result and requires a new stage;
it cannot expand the method or open dynamic data.
