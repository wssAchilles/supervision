# H3 Directional Process Noise v1 Result Supersession

## Status

`set01_kalman_directional_process_noise_v1` is superseded for gate provenance by the v2 rerun configuration. The v1 directory is preserved unchanged.

The v1 point predictions remain valid Set01 experiment artifacts. They are not invalidated or deleted, but they must not authorize Set03 access.

## v1 Evidence

- Manifest path: `data/outputs/evidence/utfpr/set01_kalman_directional_process_noise_v1/manifest.json`
- Manifest SHA256: `aea6b078f2adaee7700a39b48d9b02f81fdaed0f88e30b7c68ff76f0d6a62a48`
- Ledger SHA256: `0de0e1849acc24fc37fd193abf303ecba6d8b84d0ccc97f288abe4bd1c934efd`
- Result commit: `88816fe37f8a83cc8a00e9972e311e80e1aec603`
- Frozen primary: `kalman_filtered_velocity_q0.20_zero`
- Development recommendation: `baseline_regression`
- Primary admission: `false`
- Primary rejection reasons: `mature_track_age_degraded`, `nis_tail_above_1_percent`
- Incorrect v1 provenance: ledger and manifest both recorded `may_trigger_set03: true`

## Replacement

- Config: `data/tests/utfpr_set01_kalman_directional_process_noise_v2.yaml`
- Config SHA256: `f971b3a786b228f134a6108168df7cd877550aa6d923d2eb2a8fa9bec15b7cc0`
- Output: `data/outputs/evidence/utfpr/set01_kalman_directional_process_noise_v2`

The v2 config changes only `output_path`. Algorithms, candidate grid, multiplier, receipt, source hashes, fixed cohort, thresholds, and primary candidate are identical to v1.

The v2 experiment was subsequently run from clean commit
`ca3c9b772b1a09595affc48e6ef27999d8b3bb8c`. Its manifest and ledger record
`may_trigger_set03: false`; the frozen result is documented in
`docs/superpowers/evidence/2026-07-18-utfpr-kalman-directional-process-noise-result.md`.
