# TUMTraf R2 Axial Interpolation v3: Idea-to-Code Matrix

## Stage Boundary

`tumtraf_r2_official_hd_map_axial_interpolation_v3` is a new research-gate namespace after
v2 was invalidated by a forbidden-path open attempt before geometry preflight. The v2 event did
not evaluate the mathematical hypothesis. v3 may reuse audited code only after this matrix,
the literature review and preregistration are independently approved and hash-frozen.

| Source class | Paper or engineering idea | Mathematical assumption | Existing code location | Reuse decision | Falsifiable experiment | Data compatibility | License conclusion | Main risk |
|---|---|---|---|---|---|---|---|---|
| `peer_reviewed_paper` | Berens 2009 p-axial weighted resultant | `theta == theta+pi`; nonnegative finite weights with positive sum; `q=(ux^2-uy^2,2uxuy)` | `axial_heading.weighted_axial_mean()` and `axis_from_segment()` | Reuse current pure kernel; no external code or parameter | All 8 independent vertex-axis sign flips must produce canonical byte-identical q/output/R; zero resultant rejects | Static; independent of camera FPS, truth and covariance | Formula cited; GPL CircStat source not copied | Exact zero cannot detect semantic near-ambiguity |
| `peer_reviewed_paper` | Knutsson et al. orientation tensor | Weighted `sum(w u u^T)` is sign invariant; 2-D doubled vector is equivalent | `axial_heading.py`; tensor oracle in synthetic tests | Reuse only as independent test oracle | Doubled-axis result agrees with tensor principal axis on nondegenerate synthetic inputs | Tensor coherence is not `world_covariance_m2` or speed sigma | Formula only | Could be overclaimed as uncertainty |
| `peer_reviewed_paper` | Chessel et al. reject scalar orientation interpolation | Ordinary scalar angle interpolation does not preserve circular topology | Pinned official implementation uses scalar `sum(w theta)`; v1 counterexample is frozen | Keep as negative boundary, not v3 implementation | Frozen South1 counterexample must return axis-equivalent -2.1601831 deg, never 70.3145785 deg | Directed S1 paper is not an RP1 proof | Author text cited, not copied | Directed and unoriented spaces may be conflated |
| `peer_reviewed_paper` | Li et al. retain map-match hypotheses | Multiple road/structure identities cannot be chosen by hit count without evidence | `axial_heading_static_audit` lookup grouping | Reuse fail-closed grouping; no probabilistic model | Second road, second structural cluster, overlap collision and empty coverage each get explicit terminal states | No dynamic or reference data used to disambiguate | Idea citation only | High R could be misused as map-match probability |
| `official_implementation` | Pinned TUM dev-kit transform/FOV/triangle/override/lookup | Exact pinned bytes, source order, 0.1 m grid, 200 m/FOV and three paired diagonals | `_verify_dev_kit`, `_load_official_scene`, `_stream_geometry_inventory` | Reuse adapter and fixed hashes; replace scalar/overwrite semantics | 1,806 sections, 10,954 adjacent lane pairs, 186,929 sample segments, 5,030/8,594 triangles; identity hashes deterministic | Static map/calibration only; no image, label or reference | Scripts MIT; map treated as CC-BY-NC-ND, no redistribution | Wrong denominator semantics or accidental map-byte publication |
| `official_implementation` | Lanelet2 lane-level geometry (FZI commit `ae39c8d673264afac2339c4f0252df53a7ba82dd`) | Structural geometry is not a unique semantic route | No Lanelet2 dependency; structural keys are plain tuples | Do not add dependency; retain semantics boundary | Manifest must forbid lane/route/travel-direction claims | No parameters transferred; no camera/FPS/truth/window/covariance transfer | BSD-3-Clause; no source copied | Structural pair ID could be mislabelled as lane truth |
| `mature_engineering_practice` | NumPy/stdlib deterministic finite arithmetic | Finite binary64 inputs; no unregistered positive R threshold | `axial_heading.py` canonical serializers and static audit hashers | Reuse existing dependencies and deterministic ordering | Permutation and repeat-run hashes; nonfinite, negative weight and zero sum fail closed | Static numeric kernel only | BSD-3-Clause/Python | libm/platform bytes may differ and must be recorded |
| `mature_engineering_practice` | Strict provenance and immutable inputs | Config, implementation HEAD, official dev-kit commit, receipt and static bytes are separately bound; static hashes are checked before and after parse | `_load_research_gate`, `_verify_dev_kit`, `_load_official_scene`, v2 invalidation receipt | Minimal v3 binding and post-parse revalidation; no new framework | Unknown fields, duplicate keys, source/hash drift, symlink components, parser path substitution and v2 token all reject | Forbidden paths are strings only; no `stat/open/hash/resolve/traverse` | Project code | A generic test suite may touch a forbidden asset, or static bytes may drift between verification and parse |
| `public_benchmark` | TUMTraf external role follows frozen UTFPR winner | Static map feasibility is not speed validation | No Phase A/B caller from v3 | Do not add dynamic runner in v3 | All dynamic authorization fields remain false | TUMTraf/INFRA cannot tune UTFPR | Dataset CC-BY-NC-ND | Static success could be overstated as external accuracy |

## Explicit Compatibility Declaration

- **Camera perspective:** the only permitted static perspective is the pinned roadside South1/South2
  FOV and calibration metadata. No paper parameter is assumed to transfer from a moving vehicle,
  overhead camera, or image-based orientation task.
- **FPS and time:** the renderer has no timestamp or FPS input; FPS is therefore explicitly
  `not_applicable`, not an inferred constant.
- **Truth and physical measurement window:** no truth event, reference trajectory, physical speed,
  or measurement window is read. These fields are `not_applicable` to the static hypothesis and
  cannot be used to select a heading or rejection.
- **Covariance:** `R`/orientation coherence is a static diagnostic only. It is not
  `world_covariance_m2`, speed uncertainty, NIS, or a confidence threshold.

## Candidate Entries

### `tumtraf_r2_official_hd_map_axial_interpolation_v3`

- Role: sole primary treatment; promotion is limited to static renderer/lookup feasibility.
- Parameters: none. `positive_resultant_threshold=null` and cannot be selected from output.
- Reused code: current `axial_heading.py` and `axial_heading_static_audit.py` at
  `4167d73eb577834a0950779915033d395678116b`.
- Minimal implementation delta after gate approval: rebind strict loader constants and token
  identity to v3, then revalidate the same static files after parsing; no mathematical or traversal
  change.
- Non-promotion sensitivity control: none.

The parser execution closure is frozen by path, Git blob, and byte size: `src/map/hd_map.py`
(`6629a994a67efe01b911aa7ea05ccca579d545e3`, 16,747 bytes), `src/utils/detection.py`
(`91d5ce04d5278ee68394c437b363d9f838a84c93`, 17,747 bytes), and `src/utils/perspective.py`
(`134b6f8619623d8fcb67dc32bce1cd491c55e50f`, 10,645 bytes). The same triples are frozen in
the v3 YAML and preregistration; no parser source is copied into this project.

## RED/GREEN Contract

1. RED: v2 receipt and preregistration no longer authorize any implementation or geometry run.
2. GREEN: v3 loader rejects v2 config, preregistration, receipt, token and geometry receipt.
3. GREEN: v3 research gate can authorize implementation and geometry-only preflight, while
   static candidate, Phase A/B and dynamic/reference access stay false.
4. GREEN: all axial synthetic tests and adjacent-lane-pair/triangle identity golden tests pass.
5. GREEN: the locked-test fixture uses only `_LANES`, `_MATRIX` and `tmp_path`; a real Set03
   path is never opened.
6. GREEN: geometry preflight is impossible until the v3 approval receipt is committed and all
   source/config hashes match a clean HEAD.

## Fixed Stop Rules

- Any forbidden path access attempt invalidates v3 even when zero bytes are returned.
- Any denominator, representation-invariance, provenance or terminal-state failure freezes a
  negative result; no threshold, method or parameter grid is added.
- No v3 outcome may open TUMTraf dynamic data, UTFPR Set03/02/04/05, or INFRA-3DRC.
- The UTFPR retained winner remains `interval_ols_stage_isolated` regardless of the static result.
