# TUMTraf R2 Official HD Map Axial Interpolation v4 Literature Review

## Gate identity and scope

- Stage and sole candidate: `tumtraf_r2_official_hd_map_axial_interpolation_v4`.
- Review date: 2026-07-22.
- Status: pending four independent reviews; implementation, provenance preflight, static candidate,
  Phase A/B and dynamic/reference access are all unauthorized.
- Scope: static renderer/lookup feasibility for the pinned South1/South2 map geometry only.
- v4 keeps the v3 mathematical idea, corrects its source attribution, and adds no candidate,
  sensitivity control, tunable parameter or parameter grid.

The predecessor invalidation receipt is
`data/tests/tumtraf_r2_official_hd_map_axial_interpolation_research_gate_invalidation_v3.json`,
SHA256 `040d1591f85668bdc94f0a2507deac506c557d73f165235ba8f509b95d7af9c0`.
It records that v3 was invalidated before a static candidate run. Its geometry receipt is
historical evidence only and grants v4 no authorization.

This review used repository text, versioned receipts, public papers/pages and read-only pinned
official software Git blobs for `LICENSE`, `hd_map.py`, `detection.py` and `perspective.py`.
It did not open map.zip, lane-sample or calibration bytes; their expected identities come from
versioned historical evidence and must be recomputed by an authorized provenance preflight.
This v4 research-gate task did not access TUMTraf dynamic/reference assets, UTFPR Set03 assets,
UTFPR Set02/04/05 locked assets, or INFRA-3DRC assets. No candidate or preflight was run.

The access statement is stage-specific: UTFPR Set03 was previously used in controlled non-blind
runs, and v2 made a real forbidden-path open attempt that read zero bytes. Those historical events
remain part of the access record.

## Search record

Search date: 2026-07-22. Queries covered `p-axial double angle`, `RP1 orientation
interpolation`, `u u^T sign invariance`, `HD map ambiguity`, `Lanelet2 geometry`, `TUMTraf
Intersection`, and the pinned dev-kit commit and licenses. Peer-reviewed papers and official
repositories were preferred. Parameters and implementation details were not inferred from
abstracts, and no paper parameter is transferred to this project.

## Peer-reviewed papers

### Berens (2009)

- Classification: `peer_reviewed_paper`.
- Philipp Berens, "CircStat: A MATLAB Toolbox for Circular Statistics," *Journal of Statistical
  Software* 31(10), 2009. DOI: [10.18637/jss.v031.i10](https://doi.org/10.18637/jss.v031.i10).
- Access: full JSS article and software page were accessible.
- Applicable claim: p-axial data can be represented by multiplying angles by p; v4 uses only
  the p=2 axial-doubling algebra.
- Boundary/license: the article does not define HD-map vertices, weights, ambiguity states or a
  positive resultant threshold. No CircStat/GPL code is copied.

### Chessel, Fablet and Cao (2006)

- Classification: `peer_reviewed_paper`.
- Anatole Chessel, Ronan Fablet and Frederic Cao, "Interpolating Orientation Fields: An
  Axiomatic Approach," ECCV 2006, pp. 241-254. DOI:
  [10.1007/11744085_19](https://doi.org/10.1007/11744085_19); author record/full text:
  [HAL hal-02344280](https://hal.science/hal-02344280).
- Access: author record and full text were accessible.
- Applicable claim: orientation interpolation must respect orientation topology rather than
  ordinary scalar-angle topology.
- Boundary/license: this is a topology reference, not a road parameter, triangle contract or
  source of copied code. v4's exact binary64 rules remain project rules.

### Knutsson, Westin and Andersson (2011)

- Classification: `peer_reviewed_paper`.
- Hans Knutsson, Carl-Fredrik Westin and Mats Andersson, "Representing Local Structure Using
  Tensors II," SCIA 2011. DOI:
  [10.1007/978-3-642-21227-7_51](https://doi.org/10.1007/978-3-642-21227-7_51);
  [Linkoping University postprint](http://urn.kb.se/resolve?urn=urn:nbn:se:liu:diva-78924).
- Access: author manuscript was accessible; publisher text is not reproduced.
- Applicable claim: `u u^T` is unchanged by `u -> -u`; in 2-D this supplies an independent
  synthetic oracle for the doubled-axis representation.
- Boundary/license: the tensor is not a runtime metric, map probability, speed uncertainty or
  world covariance. No code or text is copied.

### Li, Bonnifait and Ibanez-Guzman (2017)

- Classification: `peer_reviewed_paper`.
- Franck Li, Philippe Bonnifait and Javier Ibanez-Guzman, "Estimating localization uncertainty
  using multi-hypothesis map-matching on high-definition road maps," ITSC 2017. DOI:
  [10.1109/ITSC.2017.8317804](https://doi.org/10.1109/ITSC.2017.8317804).
- Access: bibliographic record and author manuscript were accessible.
- Applicable claim: map ambiguity should remain explicit rather than being silently collapsed.
- Boundary/license: no probability model, uncertainty parameter or dynamic disambiguation rule
  is transferred. v4 rejects multiple road or structural-cluster identities.

### Poggenhans et al. (2018)

- Classification: `peer_reviewed_paper`.
- Fabian Poggenhans et al., "Lanelet2: A High-Definition Map Framework for the Future of
  Automated Driving," ITSC 2018. DOI:
  [10.1109/ITSC.2018.8569929](https://doi.org/10.1109/ITSC.2018.8569929).
- Access: IEEE record, author PDF and official repository were accessible.
- Applicable claim: HD maps carry lane-level geometry and topology.
- Boundary/license: geometry alone is not a unique route, travel direction or speed truth.
  No Lanelet2 parameter or implementation is transferred.

## Public benchmark

### TUMTraf Intersection (2023)

- Classification: `public_benchmark`.
- Walter Zimmer et al., "TUMTraf Intersection Dataset: All You Need for Urban 3D Camera-LiDAR
  Roadside Perception," ITSC 2023. DOI:
  [10.1109/ITSC57777.2023.10422289](https://doi.org/10.1109/ITSC57777.2023.10422289).
- Access: peer-reviewed record and official dataset/dev-kit pages were accessible.
- License/applicability: dataset assets are CC-BY-NC-ND-4.0. No dynamic data was used; the
  benchmark supplies neither a v4 threshold nor authorization for speed/reference evaluation.

## Official implementations

### TUM Traffic dataset dev-kit

- Classification: `official_implementation`.
- Repository: [tum-traffic-dataset-dev-kit](https://github.com/tum-traffic-dataset/tum-traffic-dataset-dev-kit),
  pinned commit `efa1963dd64277ac9de9251e449bdc1f47e765b1`.
- Access: the four pinned software Git blobs listed above were verified read-only by byte length,
  Git blob ID and SHA256. `map.zip`, lane-sample and calibration bytes were not opened during this
  gate task.
- License: repository software is MIT. `src/map/hd_map.py` notes adoption from an unnamed drawing
  library, so that portion's complete provenance cannot be independently resolved. No separate
  MIT license for `src/map/map.zip` is proven; map/lane-sample bytes are conservatively treated as
  dataset CC-BY-NC-ND-4.0 and may only be parsed in place after authorization. They may not be
  copied, committed, uploaded or redistributed. Future outputs contain hashes/counts only.

Verified software identities and historical expected static-asset identity for a future reviewed
provenance preflight:

| Path | Git blob | Bytes | SHA256 |
|---|---|---:|---|
| `LICENSE` | `be589228aaeefc03c864cb568f344b94f54e2a6c` | 1091 | `77283d276e69261d43b7d9620088cdc0f04623ec9eee30c782a956f3af27144c` |
| `src/map/hd_map.py` | `6629a994a67efe01b911aa7ea05ccca579d545e3` | 16747 | `41030479d4199de3487fee15b7235098e561a8e20be3500e53cbf47a4225e7cc` |
| `src/utils/detection.py` | `91d5ce04d5278ee68394c437b363d9f838a84c93` | 17747 | `7863060917c4aabe3214436ccb66d52f35113948ad9154c676b670ed20cf6ed0` |
| `src/utils/perspective.py` | `134b6f8619623d8fcb67dc32bce1cd491c55e50f` | 10645 | `63fb7c72f2087690e681abd9ef86be661167d0c486f6be81809d987ce8a81e32` |
| `src/map/map.zip` | `ac87c3c67d99b7c24e9194b2d884e6501e401cc7` | 6802813 | `08a90aee654aadcdca6b60e3876aaa55b1130d0502d92c1517ccec6b1497db91` |

The first four rows were verified during v4 preparation. The `map.zip` row and the existing
South1/South2 calibration expectations are historical expected values only until the authorized
preflight recomputes them. The unopened `lane_samples.json` member likewise retains only its
historical expected SHA256 `c0bcee6c52a5e8256d89ac27fe30a03c8680c9e05752d7dd1e25a6995cce3ecd`
and uncompressed size 47,960,649 bytes until that preflight.

The official code constructs directed S1 headings. Its three `HEADING_OVERRIDES` are keyed by
`(road_id, int(lane_section_s), lane_index)`; other headings use adjacent-point `atan2`, with
vertex zero copying the first segment. v4 excludes every official heading, override, scalar-angle
interpolation, overwrite-based cell rule and directed-histogram clustering.

The only reused official semantics are the `s110_base` transform, zero plane, lane/source
traversal order, 0.1 m grid, 200 m/FOV section filter, snap-to-grid, paired-lane two-triangle
vertex order, exact non-tolerant barycentric inside test, and clamped diagonal coordinates
`(x-1,y-1)`, `(x,y)`, `(x+1,y+1)`. Those three coordinates are not described as a Cartesian
3x3 stencil.

All RP1 choices are project rules: axes come from transformed local-frame lane-point differences;
binary64 `lane_section_s` identity, first-finite-segment handling, coordinate deduplication,
ambiguity rejection, attachment provenance and doubled-axis interpolation are not official claims.

## Targeted frozen contract

- `lane_section_s` identity is exactly `struct.pack(">d", value).hex()`: lowercase 16 hex
  characters and the only identity that preserves signed zero. Every other derived float maps
  `-0.0` to `+0.0` before bit serialization or hashing.
- An unresolved attachment has status `missing_finite_nonzero_segment`; source indices, resolved
  indices and q bits are null. A defined attachment has all three payloads populated.
- Pairing covers each raw denominator row having a finite barycentric triple, inside or outside
  and with defined or missing attachments, times three slots. `pairable_raw_count +
  unpairable_raw_count = raw_denominator` and `pairing_count = 3*pairable_raw_count`; exhaustive
  unpairable reason counts prevent silent skips.
- The representation probe freezes weights `[1.0,2.0,4.0]`, all 8 sign variants including the
  baseline, and fields `eligible_triangle_count`, `skipped_missing_axis_count`, `variant_count`,
  `mismatch_count`. It compares canonical bits for slot-ordered vertex q, C, S, `R_raw`,
  `R_diagnostic` and output q; eligible plus skipped equals the triangle denominator, variants are
  eight times eligible, and mismatches are zero.
- Exact terminal order is triangle `nonfinite > degenerate > empty_grid_intersection > rendered`;
  raw `degenerate_triangle > outside_triangle > nonfinite > R_computed_zero > defined`; lookup
  `no_coverage > multiple_roads > multiple_structural_clusters > overlap_collision >
  R_computed_zero > nonfinite > valid`.
- Lookup identity intentionally excludes road ID. Equal camera/center/deduplicated-stencil rows
  merge across roads to expose `multiple_roads`; this is a v4 project rule, not the v3
  road-specific denominator. The preflight recomputes and freezes exact numeric denominators;
  a static run only consumes them.
- Row hashes sort lexicographically by identity and hash existing canonical JSON bytes followed by
  one LF per row, including the final row. Triangle payloads are null; only raw `defined` and
  lookup `valid` carry values; `R_computed_zero` carries canonical-zero C/S/R and null q; all other
  state payloads are null. Exactly two independent per-camera and pooled runs must byte-match.
- Road/cluster histograms use distinct IDs from full-provenance deduplicated defined
  contributions. Road cardinality zero is `no_coverage`; cluster cardinality is evaluated only
  for road cardinality one and otherwise is `not_evaluated`. Sorted cardinality/count entries use
  nonnegative integers and fail closed on unknown or fractional values.

Before any `dev_kit_root` operation, the loader must use repository Git blobs only and verify in
order the v3 invalidation, the four v4 artifact hashes/reviewed commit, then the exact review
receipt and its access audit. The receipt binds exact argv, cwd, reviewed commit, sandbox-profile
hash, allowed roots, denied subpaths, subprocess coverage, combined-log hash and zero forbidden
attempts. A live kernel/sandboxd collector must first observe an attributed deny from a
non-scientific `/etc/hosts` probe; an empty or unhealthy collector fails closed. Formal deny counts
are then attributed by the four `/bin/cat` subject PIDs, and every earlier inadmissible audit attempt
is disclosed but excluded from evidence. On phase-one failure, external path-operation and
subprocess-call counts are both zero.
Only then may the guarded `stat/lstat/open/hash/resolve/readlink/scandir/listdir/glob/walk/extract/
parse/subprocess` surface reach the dev kit; an injected sentinel is the fixed RED test.

### Lanelet2 repository

- Classification: `official_implementation`.
- Repository: [FZI Lanelet2](https://github.com/fzi-forschungszentrum-informatik/Lanelet2),
  reviewed commit `ae39c8d673264afac2339c4f0252df53a7ba82dd`.
- Access/license: public source/documentation, BSD-3-Clause.
- Reuse: semantic boundary only. No dependency or code is copied; a structural strip is not
  promoted to unique route or speed truth.

## Mature engineering practice

- Classification: `mature_engineering_practice`.
- Installed Python 3.11.6, NumPy 2.3.5 and SQLite 3.51.0 provide finite binary64 arithmetic,
  bounded set/uniqueness handling and deterministic local aggregation. Python's `json`,
  `struct`, `math`, `hashlib.sha256` and canonical JSON-lines conventions cover serialization
  and hashing. Official references are the [Python 3.11 library](https://docs.python.org/3.11/library/),
  [NumPy documentation and BSD-3-Clause license](https://numpy.org/doc/stable/license), and
  [SQLite copyright/license page](https://sqlite.org/copyright.html). Documentation/source are
  publicly accessible under PSF, BSD-3-Clause and public-domain/blessing licenses as applicable.
- Reuse decision: use only already-installed runtime and standard-library facilities. No new
  dependency, tensor/eigenvector runtime computation, numeric tolerance or positive R threshold.

## Compatibility and limits

| Source idea | Camera/FPS | Truth/window | Covariance | v4 use |
|---|---|---|---|---|
| p=2 axial doubling | no camera or time model | not applicable | none | algebra only |
| orientation topology/tensor | no roadside guarantee | not applicable | tensor is not covariance | synthetic oracle only |
| map ambiguity | moving-vehicle context differs | no reference disambiguation | probability model excluded | fail-closed states |
| official raster geometry | fixed South1/South2 static view; FPS not applicable | no speed/reference window | none | exact listed geometry semantics |
| Lanelet2 | no v4 camera parameter | no truth transfer | none | semantic boundary only |

## Falsifiable claim and gate outcome

The sole hypothesis is that the frozen static geometry can produce deterministic,
representation-invariant RP1 renderer/lookup rows or explicit terminal rejection using exact
attachment-slot barycentric pairing. Any denominator drift, attachment/weight mismatch,
sign-flip mismatch, row-hash mismatch, histogram non-conservation, silent ambiguity resolution,
forbidden access or unknown state falsifies the stage and freezes a negative result.

A pass establishes static renderer/lookup feasibility only. It cannot authorize Phase A/B,
dynamic/reference access, speed or covariance validation, or any UTFPR change. The retained
UTFPR Set01 winner remains `interval_ols_stage_isolated`, and TUMTraf cannot feed back into
UTFPR. This artifact is not frozen until specification/contract, statistical/mathematical,
source/license and data-boundary/provenance reviews each have zero Critical and zero Important
findings and a separate receipt binds the four v4 files by hash. Minor findings are recorded but
do not block the gate.
