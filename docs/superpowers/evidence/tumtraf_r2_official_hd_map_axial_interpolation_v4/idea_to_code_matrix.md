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
| `peer_reviewed_paper` | Li et al. preserve map ambiguity | road/cluster alternatives cannot be selected without evidence | `axial_heading.resolve_lookup`; grouping in `axial_heading_static_audit.py` | Reuse fail-closed grouping; no probability model | Multiple roads/clusters and collision receive exact terminal states | No dynamic/reference disambiguation | Hit count or R could silently pick a winner |
| `peer_reviewed_paper` | Poggenhans et al. lane geometry is not route truth | structural geometry does not establish travel direction, route or speed | structural identities in axial renderer/audit | Reuse boundary only; no Lanelet2 dependency | Output schema forbids route/travel-direction/speed claims | BSD-3-Clause; no code copy | Structural key mislabelled as semantic lane |
| `official_implementation` | TUM dev-kit transform/traversal/raster geometry | pinned bytes and exact official geometry semantics | `_load_official_scene`, `_stream_geometry_inventory` in `axial_heading_static_audit.py` | Reuse only `s110_base`, zero plane, traversal, 0.1 m grid, 200 m/FOV, snap, triangle order, exact inside test and three clamped diagonal coordinates | Recompute 1806 sections, 10954 strips, 186929 segments, 5030/8594 triangles and all v4 hashes | Software MIT; `hd_map.py` adoption limitation; map bytes treated CC-BY-NC-ND-4.0 | Accidental source/map redistribution or inherited v3 hash |
| `official_implementation` | Official headings are directed S1 | override key uses `(road_id,int(lane_section_s),lane_index)`; ordinary path uses adjacent-point `atan2` | official `src/map/hd_map.py`; project axis attachment is not implemented for v4 | Exclude every official heading/override/scalar interpolation; implement only after gate using transformed point differences | Provenance receipt binds every attachment source/resolved segment/status/doubled-axis bits | Official code metadata only; no code copied | Repeating v3's conflicting attribution |
| `mature_engineering_practice` | Exact binary64 identity and canonical hashing | preserve original `lane_section_s` bytes; ordered JSON-lines and SHA256 are deterministic within bound runtime | canonical serializers/hashers in `axial_heading.py` and `_InventoryRowHasher` in static audit | Reuse serializer/hash primitives; add exact big-endian lane-section hex and v4 row schemas | Independent runs match per-camera and pooled row hashes | Python/NumPy/SQLite already installed; no dependency | Decimal/integer coercion or signed-zero merge |
| `mature_engineering_practice` | Provenance-first attachment/weight pairing | an attachment and its exact barycentric slot are one joint record | missing from v3 production path | Minimal extension after approval: freeze attachment and `(raw_row_id,vertex_slot,attachment_id,weight_bits)` rows before renderer | Non-symmetric weights; joint permutation conserves; axes-only and weights-only permutations fail | Project-owned logic | Correct axes paired with wrong slots |
| `public_benchmark` | TUMTraf external role is downstream of frozen UTFPR | static map feasibility cannot alter UTFPR or establish accuracy | no authorized dynamic caller | Keep all implementation/preflight/static/dynamic flags false pending reviews and separate receipt | Manifest retains `interval_ols_stage_isolated`; no feedback | Dataset CC-BY-NC-ND-4.0 | Static success overstated as speed validation |

## Exact project contract

For point sample `i>0`, the only source segment is transformed
`point[i]-point[i-1]`. For sample 0, adjacent segments are scanned by increasing end index and
the first finite nonzero segment is copied. If none exists, the attachment is missing and the
triangle follows the nonfinite terminal path; there is no fallback.

`lane_section_s` identity is the original IEEE754 binary64 value serialized as big-endian hex.
It is never integer-coerced, decimal-reparsed or signed-zero-merged. Triangle decoding is fixed:
`sample_index=floor(triangle_index/2)+1`; `half=triangle_index mod 2`. Half 0 slots are
`(strip+1,i-1),(strip+1,i),(strip,i-1)` and half 1 slots are
`(strip,i-1),(strip+1,i),(strip,i)`.

Attachment identity contains source indices, resolved segment, status and sign-invariant
doubled-axis binary64 bits. Raw pairing identity is
`(raw_row_id, vertex_slot, attachment_id, barycentric_weight_bits)`. Runtime must use the exact
`weight[slot]` with that slot's attachment, without clipping, tolerance or reordering.

The clamped lookup reads only `(x-1,y-1)`, `(x,y)`, `(x+1,y+1)` after coordinate
deduplication. Road cardinality is evaluated for every lookup row. Cluster cardinality is
evaluated only when road cardinality equals 1; otherwise its histogram bin is `not_evaluated`.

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

Synthetic preimplementation tests cover non-symmetric weights, joint axis/weight permutation,
axes-only mismatch, weights-only mismatch and an independent tensor equivalent. The static
representation check covers every eligible defined-axis triangle and all 8 sign variants, reports
`eligible`, `skipped_missing`, `variant_count=8*eligible`, and `mismatch_count`, and requires zero
mismatch.

Terminal precedence is fixed:

- triangle: `nonfinite > degenerate > empty > rendered`;
- raw: `degenerate > outside > nonfinite > R_zero > defined`;
- lookup: `no_coverage > multiple_roads > multiple_clusters > collision > R_zero > nonfinite > valid`.

Every triangle/raw/lookup row has exactly one terminal state and canonical JSON-lines `C/S/R/q`
binary64 bits or null. Repeated per-camera and pooled hashes, terminal sums, cross-layer counts,
road/cluster histograms and pooled binwise addition must conserve. The sample-segment count is
`sum(len(second_lane)-1)` for every loaded adjacent-lane strip and must equal 186929.

## Candidate and authorization

The sole promotion-eligible candidate is
`tumtraf_r2_official_hd_map_axial_interpolation_v4`; sensitivity control is null, candidate count
is 1 and tunable parameters are empty. A pass is limited to static renderer/lookup feasibility.
Any failure freezes a negative result and stops v4 without changing method, thresholds, metrics,
parameters or candidates.

The retained UTFPR Set01 winner remains `interval_ols_stage_isolated`. TUMTraf cannot feed back
into UTFPR. Four independent reviews and a separate receipt are required before implementation or
provenance preflight; all later static, dynamic/reference, Phase A/B and UTFPR permissions remain
false until their own explicit gates.
