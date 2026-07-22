# TUMTraf v4 provenance preflight review-remediation report

- status: `DONE_WITH_CONCERNS`
- implementation baseline: `ca3af80167e2a3b99fbb5c241e8c13a564675b90`
- research-gate receipt commit / implementation starting point:
  `e6722a1ea03bbed7da6bec417a8a43299f21185f`
- reviewed-artifact commit: `376b02f95f92c4e4153dacf230cbf46c15c05aa2`
- access-audit commit and receipt `implementation_base_commit`:
  `3f68ad742439ce3b6cccd346ce924de688610089`
- remediation commit: recorded by the Git commit containing this report

## RED

Command:

```bash
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/test_tumtraf_axial_provenance_preflight.py
```

Result against the unchanged implementation baseline: `17 failed, 28 passed`.

The failures independently exposed the seven reviewed blockers: path-based loose-Git reads and
permissive object parsing; ineffective phase-one operation guards; parser rereads after source
verification; signed-zero population collapse; a named SQLite scratch database; incorrect receipt
directory-fsync ordering; and missing regression coverage for those contracts. Only synthetic
`tmp_path` fixtures were used. No real dev-kit, preflight, candidate, cache, output, model,
dynamic/reference asset, dataset asset, or locked UTFPR split was accessed.

The final receipt-contract review added a second RED round: `3 failed` across the missing
eight-input SHA256 golden, absent inventory conservation checks, and persistent post-link `.part`
unlink failure. The first unlink-failure cleanup path already passed. These tests also used only
synthetic `tmp_path` state.

A third RED round added two focused cleanup/contract regressions: `2 failed`. The receipt validator
accepted `outside_triangle`, which the raw producer cannot emit, and a first final-link rollback
unlink failure left both the final receipt and `.part` present. The failures used only synthetic
fixtures and did not access any real asset or validation result.

The corresponding third GREEN completed with `51 passed`. A fourth review round then added two
focused regressions and produced `2 failed`: a producer-impossible zero unpairable-reason count was
accepted, and an entropy-source exception after the directory open leaked its descriptor. The
focused fourth GREEN completed with `2 passed`; the complete suite result is recorded below.

## Implementation

- Replaced the loose-object reader with descriptor-anchored, `O_NOFOLLOW` traversal for the
  repository root, `.git`, linked-worktree `gitdir`/`commondir`/backlink, common object directory,
  fanout directories, and object files. It validates linked-worktree containment, rejects
  alternates and symlink nodes, bounds compressed/inflated bytes, and enforces canonical object,
  commit, and tree encodings. Packed objects remain deliberately unsupported.
- Added v4-owned immutable verified inputs. The official detection, perspective, and HD-map
  modules compile from the first verification's bytes; the HD-map ZIP factory and perspective
  `open` adapter accept only frozen paths and serve the captured archive/calibration bytes. The v3
  path-rereading parser entry points are no longer called. Source identities are still reverified
  in `finally` after parser success or failure.
- Replaced the placeholder phase-one test with working prefix-aware sentinels for all 13 guarded
  operations and failures at all four ordered checkpoints. Receipt writing is also proven
  unreachable on every phase-one failure.
- Changed triangle attachment population keys to canonical identities containing the lane-section
  big-endian binary64 hex, preserving distinct `+0.0` and `-0.0` rows without changing coordinate
  or weight normalization semantics.
- Changed the disk-backed SQLite sorter to `journal_mode=OFF`, `temp_store=MEMORY`, and immediate
  unlink after connect, so detailed row data has no named database path after unlink.
- Changed successful receipt publication to `fsync(temp) -> link(final) -> unlink(.part) ->
  fsync(directory)`. A failed first `.part` unlink is retried. If both `.part` unlink attempts fail,
  final-link rollback is attempted twice deterministically, including one retry after its first
  unlink failure. The original post-link exception is preserved and the directory descriptor is
  closed on every path. The temporary name is generated before opening the directory, so entropy
  failure opens no directory descriptor and creates no file.
- Bound the formal payload to all eight frozen official input SHA256 values and added fail-closed
  validation for inventory keys/counts, raw partition conservation, three-weight pairing, and
  the exact producer-backed unpairable reason allowlist: `degenerate_triangle` and `nonfinite`.
  Every present reason count must be an exact `int` greater than zero. An exact successful payload
  golden locks gate roles, fixed counts, all six per-camera/pooled groups, and authorization
  semantics.
- Kept the v4 mathematics, candidate identity, frozen contract and hashes, commit roles, and all
  static/dynamic/Phase A/Phase B/speed/UTFPR authorization values unchanged.

## Verification

```text
PYTHONPATH=backend uv run --locked pytest -q backend/tests/unit/ops/evidence/test_tumtraf_axial_provenance_preflight.py
53 passed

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

git diff --check
Passed
```

## Files changed

- `backend/ops/evidence/tumtraf_external_validation/axial_heading_provenance_preflight.py`
- `backend/tests/unit/ops/evidence/test_tumtraf_axial_provenance_preflight.py`
- `.superpowers/sdd/v4-provenance-preflight-report.md`

## Concerns and residual risks

- The real dev-kit preflight and static candidate were intentionally not run. The first separately
  authorized integration may expose official-module or filesystem behavior absent from synthetic
  fixtures.
- The loose-object reader intentionally fails closed after repository GC packs a required object;
  supporting packed/delta objects still requires a mature Git object library.
- Final-link rollback is deliberately bounded. If the OS denies every rollback unlink attempt,
  physical removal of the final receipt cannot be guaranteed; the original post-link exception is
  still preserved and the directory descriptor is still closed.
- Final-link rollback is name-based and assumes a single writer with no same-permission process
  replacing that name between publication and cleanup. A concurrent ABA replacement could be
  unlinked, so this implementation does not claim absolute concurrency safety.
- The research-gate audit's two semantic Minor findings remain deferred and unchanged. This
  remediation does not broaden the audit claim or any execution/data authorization.
