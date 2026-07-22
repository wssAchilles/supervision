# TUMTraf v4 provenance preflight report

- status: `DONE`
- baseline: `e6722a1ea03bbed7da6bec417a8a43299f21185f`
- commit: current task commit (the final hash is reported after commit; a commit cannot embed its own hash)

## RED

Command:

```bash
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/test_tumtraf_axial_provenance_preflight.py
```

Expected failure: collection stopped with `ImportError` because
`axial_heading_provenance_preflight` did not exist. No dev-kit path, real preflight, candidate,
cache, output, model, dynamic/reference asset or dataset asset was accessed.

## Implementation

- Added a v4-only four-step gate loader backed solely by validated loose Git commit/tree/blob
  objects. It keeps `e6722a1`, `376b02f` and `3f68ad7` in their distinct frozen roles and rejects
  packed/missing objects, alternates, unsupported tree modes, duplicate fields, type drift,
  review/authorization drift and access-audit drift.
- Delayed all v3 geometry/parser imports until phase 1 succeeds. Phase 2 verifies a clean pinned
  dev-kit and exact software/map/lane/calibration identities with nofollow descriptor reads before
  parsing and in `finally` after parsing or failure.
- Added v4 axis attachment, exact binary64 identities, raw-row/weight pairing, cross-road lookup
  deduplication, six complete per-camera/pooled count-hash groups, and a canonical atomic
  no-replace receipt writer. Static/dynamic/Phase A/Phase B/speed/UTFPR permissions remain false.
- Added a required `--dev-kit-root` CLI argument; repository root is the exact current working
  directory and receipt/config paths remain frozen constants.

## Verification

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/test_tumtraf_axial_provenance_preflight.py
28 passed

PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/test_tumtraf_axial_heading.py
32 passed

PYTHONPATH=backend uv run --locked ruff check backend/ops/evidence/tumtraf_external_validation/axial_heading_provenance_preflight.py backend/tests/unit/ops/evidence/test_tumtraf_axial_provenance_preflight.py
All checks passed

PYTHONPATH=backend uv run --locked ruff format --check backend/ops/evidence/tumtraf_external_validation/axial_heading_provenance_preflight.py backend/tests/unit/ops/evidence/test_tumtraf_axial_provenance_preflight.py
2 files already formatted

PYTHONPATH=backend uv run --locked mypy backend/ops/evidence/tumtraf_external_validation/axial_heading_provenance_preflight.py
Success: no issues found in 1 source file

uv lock --check
Resolved 114 packages
```

Read-only repository phase-1 smoke check also passed and returned reviewed commit `376b02f`,
`provenance_preflight_authorized=True`, and `static_candidate_run_authorized=False`.

## Files changed

- `backend/ops/evidence/tumtraf_external_validation/axial_heading_provenance_preflight.py`
- `backend/tests/unit/ops/evidence/test_tumtraf_axial_provenance_preflight.py`
- `.superpowers/sdd/v4-provenance-preflight-report.md`

## Concerns and residual risks

- The real dev-kit preflight and static candidate were intentionally not run. The first real
  dev-kit integration remains subject to separate authorization and may expose environment-specific
  checkout or filesystem behavior not represented by synthetic fixtures.
- The loose-object reader deliberately rejects repositories whose required objects have been
  packed by GC; the documented upgrade path is a mature Git object library if GC becomes a
  supported runtime condition.
