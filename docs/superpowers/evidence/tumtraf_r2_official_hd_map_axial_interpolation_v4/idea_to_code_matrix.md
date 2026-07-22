# TUMTraf R2 Axial Interpolation v4 Idea-to-Code Matrix

## Stage boundary

`tumtraf_r2_official_hd_map_axial_interpolation_v4` is the sole primary treatment. It preserves
the v3 mathematical idea but replaces v3's conflicting provenance claims. There is no sensitivity
control, parameter grid or new method. The v3 invalidation receipt (SHA256
`040d1591f85668bdc94f0a2507deac506c557d73f165235ba8f509b95d7af9c0`) revokes all v3
authorization; the v3 geometry receipt is historical evidence only.

## Traceability matrix

| Source class | Paper/engineering idea | Mathematical assumption | Current code location | Reuse decision/minimal gap | Falsifiable experiment | Compatibility/license | Main risk |
|---|---|---|---|---|---|---|---|
| `peer_reviewed_paper` | Berens 2009 p=2 axial doubling | `u ~ -u`; `q=(ux^2-uy^2,2uxuy)` and nonnegative finite weights | `backend/ops/evidence/tumtraf_external_validation/axial_heading.py`: `doubled_axis`, `weighted_axial_mean` | Reuse pure kernel only; no CircStat code or parameter | Every eligible triangle, all 8 independent sign flips, zero canonical mismatch | Static algebra; GPL code not copied | R could be overclaimed as confidence |
| `peer_reviewed_paper` | Chessel/Fablet/Cao ECCV 2006 orientation topology | scalar angles do not preserve orientation topology | Official scalar S1 path is an excluded boundary; project RP1 kernel above | No external implementation copied | Synthetic scalar-angle counterexample remains rejected | No camera/FPS/road parameter transferred | S1 and RP1 could be conflated |
| `peer_reviewed_paper` | Knutsson/Westin/Andersson `u u^T` invariance | `u u^T=(-u)(-u)^T`; 2-D tensor agrees with doubled-axis result | synthetic tests in `backend/tests/unit/ops/evidence/test_tumtraf_axial_heading.py` | Independent preimplementation oracle only; no runtime tensor metric | Independent tensor equivalence for non-symmetric weights and joint permutation | Not covariance or uncertainty; no code copied | Oracle could accidentally enter runtime |
| `peer_reviewed_paper` | Li et al. preserve map ambiguity | road/cluster alternatives cannot be selected without evidence | `axial_heading.resolve_lookup`; grouping in `axial_heading_static_audit.py` | Reuse fail-closed grouping; no probability model | `multiple_roads`, `multiple_structural_clusters` and `overlap_collision` are exact terminal IDs | No dynamic/reference disambiguation | Hit count or R could silently pick a winner |
| `peer_reviewed_paper` | Poggenhans et al. lane geometry is not route truth | structural geometry does not establish travel direction, route or speed | structural identities in axial renderer/audit | Reuse boundary only; no Lanelet2 dependency | Output schema forbids route/travel-direction/speed claims | BSD-3-Clause; no code copy | Structural key mislabelled as semantic lane |
| `official_implementation` | TUM dev-kit transform/traversal/raster geometry | pinned software blobs and exact official geometry semantics; map/calibration identities remain historical expectations until preflight | `_load_official_scene`, `_stream_geometry_inventory` in `axial_heading_static_audit.py` | Reuse only `s110_base`, zero plane, traversal, 0.1 m grid, 200 m/FOV, snap, triangle order, exact inside test and three clamped diagonal coordinates | Recompute 1806 sections, 10954 strips, 186929 segments, 5030/8594 triangles and all v4 hashes | Software MIT; `hd_map.py` adoption limitation; map bytes treated CC-BY-NC-ND-4.0 | Accidental source/map redistribution or inherited v3 hash |
| `official_implementation` | Official headings are directed S1 | override key uses `(road_id,int(lane_section_s),lane_index)`; ordinary path uses adjacent-point `atan2` | official `src/map/hd_map.py`; project axis attachment is not implemented for v4 | Exclude every official heading/override/scalar interpolation; implement only after gate using transformed point differences | Provenance receipt binds every attachment source/resolved segment/status/doubled-axis bits | Pinned software blob verified read-only; no code copied | Repeating v3's conflicting attribution |
| `mature_engineering_practice` | Exact binary64 identity and canonical hashing | `lane_section_s=struct.pack(">d",value).hex()` preserves signed zero; other derived floats canonicalize zero | canonical serializers/hashers in `axial_heading.py` and `_InventoryRowHasher` in static audit | Reuse primitives; add lowercase 16-hex lane identity, state payload schema and LF-delimited row hashes | Exactly two independent per-camera/pooled byte hashes match; payload mutation changes digest | Python/NumPy/SQLite installed; no dependency | Decimal coercion, signed-zero drift or ambiguous framing |
| `mature_engineering_practice` | Provenance-first attachment/weight pairing | an attachment and its exact barycentric slot are one joint record | missing from v3 production path | Freeze every finite-barycentric raw row x3 slots, including outside and missing attachments, plus pairable/unpairable partitions | `[1.0,2.0,4.0]` probe; joint permutation conserves; axes-only/weights-only fail; partition equations conserve | Project-owned logic | Correct axes paired with wrong slots or silently skipped rows |
| `public_benchmark` | TUMTraf external role is downstream of frozen UTFPR | static map feasibility cannot alter UTFPR or establish accuracy | no authorized dynamic caller | Keep all implementation/preflight/static/dynamic flags false pending reviews and separate receipt | Manifest retains `interval_ols_stage_isolated`; no feedback | Dataset CC-BY-NC-ND-4.0 | Static success overstated as speed validation |

## Exact project contract

For point sample `i>0`, the only source segment is transformed
`point[i]-point[i-1]`. For sample 0, adjacent segments are scanned by increasing end index and
the first finite nonzero segment is copied. If none exists, the attachment is missing and the
triangle follows the nonfinite terminal path; there is no fallback.

`lane_section_s` identity is exactly `struct.pack(">d", value).hex()`, lowercase 16 hex characters.
It alone preserves signed zero; all other derived floats normalize `-0.0` to `+0.0` before bits or
hashes. It is never integer-coerced, decimal-reparsed or signed-zero-merged. Triangle decoding is fixed:
`sample_index=floor(triangle_index/2)+1`; `half=triangle_index mod 2`. Half 0 slots are
`(strip+1,i-1),(strip+1,i),(strip,i-1)` and half 1 slots are
`(strip,i-1),(strip+1,i),(strip,i)`.

Attachment identity contains source indices, resolved segment, status and sign-invariant
doubled-axis binary64 bits. Status `missing_finite_nonzero_segment` fixes all source/resolved
indices and q bits to null; `defined` fixes them to values. Raw pairing identity is
`(raw_row_id, vertex_slot, attachment_id, barycentric_weight_bits)`. Runtime must use the exact
`weight[slot]` with that slot's attachment, without clipping, tolerance or reordering.

Pairing population is every raw denominator row with a finite barycentric triple, inside or
outside and with defined or missing attachments, times three slots. The preflight records
`pairable_raw_count`, `unpairable_raw_count`, exhaustive unpairable reason counts and enforces
their sum equals the raw denominator and pairing count equals three times pairable rows.

The clamped lookup reads only `(x-1,y-1)`, `(x,y)`, `(x+1,y+1)` after coordinate
deduplication. Lookup identity deliberately excludes road ID so equal camera/center/deduplicated
stencils merge across roads and expose `multiple_roads`. This is a v4 project rule, not reused v3
road-specific denominator behavior. The preflight recomputes and freezes exact numeric
per-camera/pooled denominators; a static run only consumes them.

Histograms derive distinct road/cluster IDs from full-provenance deduplicated defined
contributions. Road cardinality zero maps to `no_coverage`; cluster cardinality is evaluated only
when road cardinality equals 1 and otherwise is `not_evaluated`. Sorted cardinality/count entry
lists use nonnegative integers; unknown or fractional values fail closed.

## Existing capability audit

- Direct reuse: doubled-axis kernel, exact computed-zero guard, canonical JSON hashing,
  non-overwrite lookup grouping, geometry traversal/inventory scaffolding and synthetic sign-flip
  tests.
- Minimal extension after authorization: exact lane-section identity, point-segment attachment
  resolver, triangle-slot decoder, attachment/raw-pair provenance inventory, v4 state precedence,
  row-level JSON-lines output hashes, histogram conservation and sample-segment admission.
- Missing authorization: no implementation, preflight, static candidate, dynamic/reference,
  Phase A/B or speed/covariance work may begin from these files alone.
- Forbidden boundary: no unrelated production refactor; no official heading values or overrides;
  no scalar fallback, overwrite cell handling, angular clustering, positive R threshold, runtime
  tensor/eigenvector metric, dynamic metric or result-selected parameter.

## Fixed falsifiers and conservation

Fixed RED tests cover finite/zero/nonfinite segments, sample-0 first-finite resolution, exact
binary64 and both zero signs, both triangle halves and all six slot mappings, missing propagation,
terminal precedence, hash mutation, histogram conservation, sample count, pairing partitions,
and injected file/path/subprocess sentinels. Tensor equivalence remains synthetic-only.

The representation probe freezes weights `[1.0,2.0,4.0]` and all 8 independent sign variants,
including baseline. It reports exact fields `eligible_triangle_count`,
`skipped_missing_axis_count`, `variant_count`, `mismatch_count` and compares the canonical-bit
tuple of slot-ordered vertex q, C, S, `R_raw`, `R_diagnostic` and output q. Eligible plus skipped
equals the triangle denominator, variants equal `8*eligible_triangle_count`, and mismatches are 0.

Terminal precedence is fixed:

- triangle: `nonfinite > degenerate > empty_grid_intersection > rendered`;
- raw: `degenerate_triangle > outside_triangle > nonfinite > R_computed_zero > defined`;
- lookup: `no_coverage > multiple_roads > multiple_structural_clusters > overlap_collision > R_computed_zero > nonfinite > valid`.

Every triangle/raw/lookup row has exactly one terminal state. Rows sort lexicographically and use
existing canonical JSON bytes plus one LF, including the final line, before SHA256. Triangle
C/S/R/q is always null; only raw `defined` and lookup `valid` carry values;
`R_computed_zero` carries canonical-zero C/S/R and null q; other payloads are null. Exactly two
independent per-camera and pooled runs byte-match. Terminal sums, cross-layer counts,
road/cluster histograms and pooled binwise addition must conserve. The sample-segment count is
`sum(len(second_lane)-1)` for every loaded adjacent-lane strip and must equal 186929.

The loader first uses repository Git blobs only: v3 invalidation, then four v4 hashes/reviewed
commit, then exact receipt authorization and access audit. Any failure leaves external path and
subprocess counts at zero; only success permits dev-kit operations. The receipt binds exact
argv/cwd/commit, sandbox profile hash, allowed roots, denied subpaths, subprocess coverage,
combined log hash and zero forbidden attempts. The live kernel/sandboxd collector must first
attribute a deny to a non-scientific `/etc/hosts` probe, while the formal count is attributed only
to the four reviewed-file subject PIDs; empty collection fails closed and prior inadmissible audit
attempts are disclosed but never used as evidence. Data-boundary booleans alone are not proof.

Source history is explicit: the pinned `LICENSE`, `hd_map.py`, `detection.py` and
`perspective.py` Git blobs were verified read-only; map.zip/lane/calibration bytes were not opened
and their historical expected hashes must be recomputed by the preflight. UTFPR Set03 had prior
controlled non-blind runs and v2 made a real forbidden-path open attempt with zero bytes read;
only this v4 research gate records no Set03 access. Set02/04/05 remain locked.

## Candidate and authorization

The sole promotion-eligible candidate is
`tumtraf_r2_official_hd_map_axial_interpolation_v4`; sensitivity control is null, candidate count
is 1 and tunable parameters are empty. A pass is limited to static renderer/lookup feasibility.
Any failure freezes a negative result and stops v4 without changing method, thresholds, metrics,
parameters or candidates.

The retained UTFPR Set01 winner remains `interval_ols_stage_isolated`. TUMTraf cannot feed back
into UTFPR. Four independent reviews and a separate receipt are required before implementation or
provenance preflight; all later static, dynamic/reference, Phase A/B and UTFPR permissions remain
false until their own explicit gates. Approval requires zero Critical and zero Important findings;
Minor findings are recorded but non-blocking.
