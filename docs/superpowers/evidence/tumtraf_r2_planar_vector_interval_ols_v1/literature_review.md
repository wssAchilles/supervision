# TUMTraf R2 Planar-Vector Interval OLS v1 Literature Review

> Research-gate disposition: rejected before implementation. The mathematical idea is independently
> reviewable, but a TUMTraf-only candidate would use the external dataset to develop a method that is
> not the frozen UTFPR retained winner. That violates the repository data-role policy. No code or
> dataset-bearing phase is authorized by this document.

## Gate identity and scope

- Stage and sole candidate: `tumtraf_r2_planar_vector_interval_ols_v1`.
- Review date: 2026-07-22.
- Candidate role: new external-only hypothesis; it is not the UTFPR retained winner and is not
  a renamed axial-heading candidate.
- Sensitivity candidate: none.
- Tunable parameter grid: none.
- Current authorization: literature review, repository audit, research-gate drafting and synthetic
  test design only.
- Not authorized: implementation, official static-asset preflight, TUMTraf images, dynamic
  OpenLABEL, LiDAR/reference data, Phase A, Phase B or speed evaluation.

This review read public papers, official source repositories and existing versioned project text.
It did not open, stat, hash, resolve or traverse TUMTraf images, dynamic/reference assets or
experiment results. It did not access UTFPR Set03 or Set02/04/05 and did not access INFRA-3DRC.
The failed v4 source-identity constant is historical evidence only and is not inherited by this
stage.

## Search protocol

The search prioritized ICCV, IEEE T-ITS and ITSC, then author/institution implementations and
public benchmarks. Queries covered monocular vehicle speed, road-plane motion norm, fixed-camera
speed measurement, interval regression, TUMTraf synchronization and official projection code.
Claims below are restricted to content verified in accessible full text or source. Abstract-only
material was not used to infer implementation details.

## Peer-reviewed papers

### Revaud and Humenberger (ICCV 2021)

- Classification: `peer_reviewed_paper`.
- Jerome Revaud and Martin Humenberger, "Robust Automatic Monocular Vehicle Speed Estimation for
  Traffic Surveillance," ICCV 2021, pp. 4551-4561.
- Full text: <https://openaccess.thecvf.com/content/ICCV2021/papers/Revaud_Robust_Automatic_Monocular_Vehicle_Speed_Estimation_for_Traffic_Surveillance_ICCV_2021_paper.pdf>
- DOI: <https://doi.org/10.1109/ICCV48922.2021.00451>
- Access: accepted CVF full text was accessible.
- Applicable claim: after metric road-plane projection, physical speed is the Euclidean norm of
  the two-dimensional motion derivative. Length is invariant to translations and rotations of
  the road-plane coordinate system, and the method is intended to handle non-straight roads.
- Boundary: the paper does not define the present whole-window component-wise OLS estimator, the
  frozen TUMTraf window contract or a speed covariance model. It supplies the planar-vector speed
  estimand, not project parameters.

### Luvizon, Nassu and Minetto (IEEE T-ITS 2017)

- Classification: `peer_reviewed_paper`.
- Diogo C. Luvizon, Bogdan T. Nassu and Rodrigo Minetto, "A Video-Based System for Vehicle Speed
  Measurement in Urban Roadways," IEEE Transactions on Intelligent Transportation Systems,
  18(6), 2017, pp. 1393-1404.
- DOI: <https://doi.org/10.1109/TITS.2016.2606369>
- Author full text: <https://pessoal.dainf.ct.utfpr.edu.br/rminetto/projects/vehicle-speed/Paper_ITS_final.pdf>
- Access: author-uploaded full text was accessible; no verifiable official source-code repository
  and code license were found.
- Applicable claim: a homography maps image motion to a ground-plane displacement vector, and
  instantaneous speed is the Euclidean displacement norm divided by elapsed time.
- Compatibility limit: the reported setup is fixed overhead monocular video at 30.15 FPS and
  assumes a planar lane, a straight trajectory, constant speed and equally spaced frames. TUMTraf
  records complex turning movements and uses timestamp synchronization. Therefore no threshold,
  FPS or temporal window is transferred. The paper does not establish whole-window OLS.

### Sochor et al. (IEEE T-ITS 2018)

- Classification: `peer_reviewed_paper`.
- Jakub Sochor et al., "Comprehensive Data Set for Automatic Single Camera Visual Speed
  Measurement," IEEE Transactions on Intelligent Transportation Systems, 20(5), 2019;
  first published 2018, pp. 1633-1643.
- DOI: <https://doi.org/10.1109/TITS.2018.2825609>
- Institution full text: <https://www.fit.vut.cz/research/result-file/c147193/279880/2016-ITS-BrnoCompSpeed.pdf>
- Access: institution full text and benchmark record were accessible.
- Applicable claim: metric calibration and a reliable fixed physical speed reference are central
  to reproducible monocular speed evaluation. The benchmark uses optical-gate LiDAR measurements
  verified with GPS tracks.
- Boundary: this is a measurement/benchmark source. It does not prove the present vector OLS
  formula, nor does its straight-road setup justify a TUMTraf turning threshold.

### Zimmer et al. (ITSC 2023)

- Classification: `peer_reviewed_paper`.
- Walter Zimmer et al., "TUMTraf Intersection Dataset: All You Need for Urban 3D Camera-LiDAR
  Roadside Perception," ITSC 2023.
- DOI: <https://doi.org/10.1109/ITSC57777.2023.10422289>
- Official full text: <https://mediatum.ub.tum.de/doc/1713265/document.pdf>
- Access: official author manuscript was accessible.
- Applicable facts: two fixed roadside cameras record at 25 Hz and LiDAR at 10 Hz; frames are
  synchronized using timestamps, with a reported mean sensor synchronization error of 18.54 ms.
  The intersection data include left turns, right turns and U-turns.
- Boundary: the LiDAR annotations are 3-D boxes and tracks, not direct speed truth and not a speed
  covariance model. This stage must call the result "reference speed derived from TUMTraf R2
  LiDAR-annotated 3-D trajectories."

## Public benchmark records

### BrnoCompSpeed release

- Classification: `public_benchmark`.
- Official repository: <https://github.com/JakubSochor/BrnoCompSpeed>.
- Reviewed commit: `3e142eff6469ef0fdbea7d1c4677b8d0448f11ac`.
- Access: repository protocol and source layout were accessible; no root software license was
  found, so its source is treated as unavailable for reuse.
- Permitted use: benchmark-design evidence only. No code, thresholds, camera settings or result
  values are copied into this project.

### TUMTraf Intersection release

- Classification: `public_benchmark`.
- Official record: <https://mediatum.ub.tum.de/doc/1713265/document.pdf> and the pinned TUM dev-kit
  repository recorded below.
- Access: the public paper and software identity were accessible; no dataset bytes were opened by
  this gate.
- License: dataset and static assets are conservatively treated as CC BY-NC-ND 4.0.
- Permitted use: dataset-role, sensor-timing and reference-wording evidence only. It does not
  authorize dataset access or establish the new estimator.

## Official implementations

### NAVER `cctv`

- Classification: `official_implementation`.
- Repository: <https://github.com/naver/cctv>
- Reviewed commit: `80b8bc4964eddfda32c40e6d1c8fe8b62f777f55`.
- `LICENSE` SHA256:
  `f2b23d6a5a6c83e6e99a76b752f992f4d7db0aa46cbc500c35a7b5bea15f6ccd`.
- `tools/speed.py` SHA256:
  `ffd2345c9f976a6f6c024738819d3338c42cbb399a20fdf157c4cdd8e4f8cb49`.
- Access: the pinned source and license were read in full.
- Behavior: `compute_speed()` projects track centers to the ground plane, calculates a local
  two-dimensional interpolated finite-difference motion, applies `np.linalg.norm`, then converts
  to km/h. It does not use whole-window OLS.
- License: CC BY-NC-SA 3.0, non-commercial and share-alike restricted. No code is copied. This
  project uses only the peer-reviewed mathematical idea and implements it independently with its
  existing OLS primitive.

### TUM Traffic dataset dev-kit

- Classification: `official_implementation`.
- Repository: <https://github.com/tum-traffic-dataset/tum-traffic-dataset-dev-kit>
- Reviewed commit: `efa1963dd64277ac9de9251e449bdc1f47e765b1`.
- Access during this gate: public software identities and existing versioned evidence only; no
  map, lane-sample, calibration or dataset asset was opened.
- Software license: MIT. Dataset and static data assets are conservatively treated as
  CC BY-NC-ND 4.0; they may be parsed in place only after a separate authorization and may not be
  copied into the repository or a derived archive.
- Relevant pinned software identities:

| Path | Git blob | Bytes | SHA256 |
|---|---|---:|---|
| `LICENSE` | `be589228aaeefc03c864cb568f344b94f54e2a6c` | 1091 | `77283d276e69261d43b7d9620088cdc0f04623ec9eee30c782a956f3af27144c` |
| `src/utils/detection.py` | `91d5ce04d5278ee68394c437b363d9f838a84c93` | 17747 | `7863060917c4aabe3214436ccb66d52f35113948ad9154c676b670ed20cf6ed0` |
| `src/utils/perspective.py` | `134b6f8619623d8fcb67dc32bce1cd491c55e50f` | 10645 | `63fb7c72f2087690e681abd9ef86be661167d0c486f6be81809d987ce8a81e32` |

The candidate needs official camera-to-road metric projection but does not need `map.zip`, a road
axis, local heading, axial interpolation or lane topology. A later provenance preflight must
recompute all source and calibration identities; historical receipts grant no authorization.

## Mature engineering practice

- Classification: `mature_engineering_practice`.
- Maintainer and version: Python Software Foundation, Python 3.11, accessed 2026-07-22.
- Official documentation: <https://docs.python.org/3.11/library/math.html#math.hypot>.
- License: Python Software Foundation License Version 2.
- Access: the official `math.hypot` documentation was accessible. Finite IEEE-754 arithmetic,
  deterministic sorting and canonical JSON hashing are sufficient. Existing project code already
  provides the one-dimensional OLS primitive and strict metric-observation validation.
- No new dependency is justified. Source-code reuse is limited to this repository's own modules.

## Compatibility matrix

| Evidence | Camera/FPS | Truth/window | Covariance | Permitted use |
|---|---|---|---|---|
| ICCV 2021 planar motion norm | fixed CCTV; no transferable FPS | local motion, not project interval | none | estimand and invariance only |
| T-ITS 2017 ground-plane displacement | overhead 30.15 FPS | straight, constant-speed traffic | none | physical-vector rationale only |
| T-ITS 2018 benchmark | fixed roadside, mostly 50 FPS | optical-gate physical speed | none | benchmark discipline only |
| ITSC 2023 TUMTraf | roadside 25 Hz, LiDAR 10 Hz | 3-D annotated tracks, complex turns | no speed covariance | dataset and timing facts only |
| NAVER official code | project-specific local delta/FPS | finite-difference motion | none | behavior audit; no code copy |

## Independent mathematical hypothesis

For one frozen physical window with a common sample mask and true timestamps, fit

```text
x_i = alpha_x + beta_x * t_i + epsilon_xi
y_i = alpha_y + beta_y * t_i + epsilon_yi
speed_kmh = 3.6 * hypot(beta_x, beta_y)
```

The previous axial family estimates `3.6 * abs(u^T beta)` for a selected road direction `u`.
The new estimator uses `3.6 * ||beta||_2`; the two are equal only when the velocity has no
component orthogonal to `u`. The vector norm is invariant under ground-plane translations and
orthogonal rotations and needs no map heading. This is a new falsifiable hypothesis, not a source
identity repair of v4.

The hypothesis assumes that a constant two-dimensional velocity vector is an adequate summary of
the measurement window. On a curved path it estimates the magnitude of a best-fit chord velocity,
not mean path speed. Curvature and two-dimensional residuals may be reported only as GT-blind
descriptive diagnostics. They cannot filter events, tune a threshold or select a variant.

## Gate conclusion

The literature supports planar-vector OLS as an independent mathematical hypothesis, but not as a
new method developed and promoted on TUMTraf. Independent review found a governing data-role
conflict and unresolved external-denominator, association and short-sequence statistical
contracts. Therefore this namespace is permanently rejected before implementation. It cannot
receive a research-gate receipt, open TUMTraf assets, run Phase A or Phase B, or change the UTFPR
retained winner. The same mathematical hypothesis may be considered only under a new UTFPR Set01
development stage with new research artifacts and a new preregistration.
