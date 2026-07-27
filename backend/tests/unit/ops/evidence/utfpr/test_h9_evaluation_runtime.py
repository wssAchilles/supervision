from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from ops.evidence.core import canonical_hash
from ops.evidence.utfpr.h9_planar_vector_ols import (
    H9_STRUCTURAL_CONDITIONS_HASH,
    H9PostSealEvaluationConfig,
    H9RawArtifacts,
    H9RawPrediction,
    H9ReceiptError,
    H9Scope,
    H9SelectionMetadataV1,
    build_h9_fold_membership_receipt,
    build_h9_fold_records,
    build_h9_raw_artifacts,
    build_h9_raw_run_receipt,
    build_h9_raw_seal_receipt,
    evaluation_runtime,
    parse_h9_structure_windows,
    run_h9_post_seal_evaluation,
    verify_h9_evaluation_unseal_receipt_v2,
    verify_h9_raw_artifacts,
)


def _sha256(source: bytes) -> str:
    return hashlib.sha256(source).hexdigest()


def _receipt_bytes(payload: dict[str, object]) -> bytes:
    sealed = {**payload, "receipt_sha256": canonical_hash(payload)}
    return json.dumps(
        sealed,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _receipt_payload(source: bytes) -> dict[str, object]:
    payload = json.loads(source)
    assert isinstance(payload, dict)
    payload.pop("receipt_sha256")
    return payload


def _unseal_case() -> tuple[bytes, dict[str, object]]:
    sources = {
        "base_preregistration_source": b"synthetic base preregistration\n",
        "base_strict_config_source": b"synthetic base strict config\n",
        "amendment_literature_review_source": b"synthetic amendment literature review\n",
        "amendment_idea_to_code_matrix_source": b"synthetic amendment matrix\n",
        "protocol_amendment_source": b"synthetic protocol amendment\n",
        "amendment_strict_config_source": b"synthetic amendment strict config\n",
        "base_research_gate_receipt_source": b"synthetic base gate receipt\n",
        "raw_seal_receipt_source": b"synthetic raw seal receipt\n",
        "fold_membership_receipt_source": b"synthetic fold receipt\n",
    }
    amendment_gate = _receipt_bytes(
        {
            "schema_version": 1,
            "receipt_kind": "utfpr_h9_eval_layout_research_gate_receipt_v1",
            "stage_id": "utfpr_h9_planar_vector_interval_ols_v1_eval_layout_amendment_v1",
            "base_stage_id": "utfpr_h9_planar_vector_interval_ols_v1",
            "from_state": "research_draft",
            "to_state": "amendment_preregistered",
            "candidate_namespace": "utfpr_h9_planar_vector_interval_ols_v1",
            "primary_hypothesis": "h9_planar_vector_interval_ols_oof_affine_v1",
            "source_commit": "1" * 40,
            "literature_review_sha256": _sha256(sources["amendment_literature_review_source"]),
            "idea_to_code_matrix_sha256": _sha256(sources["amendment_idea_to_code_matrix_source"]),
            "preregistration_sha256": _sha256(sources["protocol_amendment_source"]),
            "strict_config_sha256": _sha256(sources["amendment_strict_config_source"]),
            "base_research_gate_receipt_sha256": _sha256(
                sources["base_research_gate_receipt_source"]
            ),
            "review_ids": [
                "h9_eval_layout_gate_spec_review",
                "h9_eval_layout_gate_state_machine_contract_check",
            ],
            "review_outcomes": [
                {
                    "review_id": "h9_eval_layout_gate_spec_review",
                    "scope": "full_gate_and_data_boundary",
                    "outcome": "resolved_zero_remaining_critical_or_important",
                },
                {
                    "review_id": "h9_eval_layout_gate_state_machine_contract_check",
                    "scope": "final_state_transition_and_canonical_hash_reproduction",
                    "outcome": "passed_zero_critical_zero_important",
                },
            ],
            "implementation_and_synthetic_tests_allowed": True,
            "post_seal_inputs_authorized": False,
            "issued_at": "2026-07-26T08:44:26-07:00",
        }
    )
    sources["amendment_research_gate_receipt_source"] = amendment_gate

    expected_raw_run_manifests = {"run-1": "2" * 64, "run-2": "3" * 64}
    required_evaluation_artifact_hashes = {
        "receipts.py": "4" * 64,
        "evaluation_runtime.py": "5" * 64,
        "__init__.py": "6" * 64,
    }
    required_test_ids = {
        "red_test_ids": ["red::unseal"],
        "green_test_ids": ["green::unseal"],
        "relevant_regression_ids": ["regression::h9"],
    }
    required_review_ids = ["review::runtime"]
    input_paths = {
        "raw_run_1": "/synthetic/raw/run-1",
        "raw_run_2": "/synthetic/raw/run-2",
        "evaluation_run_1": "/synthetic/evaluation-v1/run-1",
        "evaluation_run_2": "/synthetic/evaluation-v1/run-2",
        "truth": "/synthetic/post-seal/truth.csv",
        "structure_queue": "/synthetic/post-seal/structure.json",
        "metric_cache": "/synthetic/post-seal/cache",
        "h5_config": "/synthetic/post-seal/h5.yaml",
        "comparator_predictions": "/synthetic/post-seal/comparator.jsonl",
        "comparator_manifest": "/synthetic/post-seal/manifest.json",
        "published_output": "/synthetic/published",
    }
    expected_truth_contract_hashes = {
        "truth_source_sha256": "8" * 64,
        "measurement_ids_hash": "9" * 64,
    }
    expected_scope_hashes = {
        "structure_queue_sha256": "a" * 64,
        "observation_cache_hash": "b" * 64,
        "fold_membership_receipt_sha256": _sha256(sources["fold_membership_receipt_source"]),
        "h5_config_sha256": "c" * 64,
    }
    expected_comparator_hashes = {
        "predictions_sha256": "d" * 64,
        "manifest_sha256": "e" * 64,
        "h5_config_sha256": "c" * 64,
        "measurement_ids_hash": "9" * 64,
    }
    expected_layout_sha256 = "7" * 64
    expected_truth_contract_sha256 = "f" * 64
    expected_scope_contract_sha256 = "0" * 64
    expected_comparator_contract_sha256 = "1" * 64
    required_evaluation_code_commit = "2" * 40

    unseal = _receipt_bytes(
        {
            "schema_version": 2,
            "receipt_kind": "utfpr_h9_evaluation_unseal_receipt_v2",
            "stage_id": "utfpr_h9_planar_vector_interval_ols_v1_eval_layout_amendment_v1",
            "base_stage_id": "utfpr_h9_planar_vector_interval_ols_v1",
            "from_state": "set01_gt_blind_sealed",
            "to_state": "evaluation_unsealed",
            "base_preregistration_sha256": _sha256(sources["base_preregistration_source"]),
            "base_strict_config_sha256": _sha256(sources["base_strict_config_source"]),
            "protocol_amendment_sha256": _sha256(sources["protocol_amendment_source"]),
            "amendment_strict_config_sha256": _sha256(sources["amendment_strict_config_source"]),
            "amendment_research_gate_receipt_sha256": _sha256(amendment_gate),
            "evaluation_layout_sha256": expected_layout_sha256,
            "raw_seal_receipt_sha256": _sha256(sources["raw_seal_receipt_source"]),
            "fold_membership_receipt_sha256": _sha256(sources["fold_membership_receipt_source"]),
            "raw_run_manifests": expected_raw_run_manifests,
            "evaluation_code_commit": required_evaluation_code_commit,
            "evaluation_artifact_hashes": required_evaluation_artifact_hashes,
            **required_test_ids,
            "review_ids": required_review_ids,
            "review_outcomes": [
                {
                    "review_id": "review::runtime",
                    "scope": "evaluation_runtime",
                    "outcome": "passed_zero_critical_zero_important",
                }
            ],
            "input_paths": input_paths,
            "allowed_truth_fields": ["measurement_id", "gt_speed_kmh"],
            "allowed_scope_fields": [
                "measurement_id",
                "lane_id",
                "block_id",
                "distance_stratum",
                "track_age_stratum",
            ],
            "allowed_comparator_fields": [
                "measurement_id",
                "candidate_id",
                "raw_speed_kmh",
                "final_speed_kmh",
            ],
            "expected_truth_contract_hashes": expected_truth_contract_hashes,
            "expected_truth_contract_sha256": expected_truth_contract_sha256,
            "expected_scope_hashes": expected_scope_hashes,
            "expected_scope_contract_sha256": expected_scope_contract_sha256,
            "post_unseal_observed_scope_hashes_required": True,
            "expected_comparator_hashes": expected_comparator_hashes,
            "expected_comparator_contract_sha256": expected_comparator_contract_sha256,
            "measurement_ids_hash": "9" * 64,
            "verification_outcomes": {
                "base_gate_chain_verified": True,
                "amendment_gate_verified": True,
                "evaluation_code_verified": True,
                "raw_seal_verified": True,
                "fold_membership_verified": True,
                "raw_run_manifests_verified": True,
                "canonical_paths_verified": True,
                "evaluation_roots_absent": True,
                "expected_input_contracts_frozen": True,
                "post_seal_inputs_unopened": True,
                "forbidden_dataset_access_absent": True,
            },
            "issued_at": "2026-07-26T09:00:00-07:00",
        }
    )
    kwargs: dict[str, object] = {
        **sources,
        "expected_evaluation_layout_sha256": expected_layout_sha256,
        "expected_raw_run_manifests": expected_raw_run_manifests,
        "required_evaluation_code_commit": required_evaluation_code_commit,
        "required_evaluation_artifact_hashes": required_evaluation_artifact_hashes,
        "required_test_ids": required_test_ids,
        "required_review_ids": required_review_ids,
        "expected_input_paths": input_paths,
        "expected_truth_contract_hashes": expected_truth_contract_hashes,
        "expected_truth_contract_sha256": expected_truth_contract_sha256,
        "expected_scope_hashes": expected_scope_hashes,
        "expected_scope_contract_sha256": expected_scope_contract_sha256,
        "expected_comparator_hashes": expected_comparator_hashes,
        "expected_comparator_contract_sha256": expected_comparator_contract_sha256,
        "expected_measurement_ids_hash": "9" * 64,
    }
    return unseal, kwargs


def test_evaluation_unseal_v2_accepts_exact_actual_byte_bound_receipt() -> None:
    source, kwargs = _unseal_case()

    verified = verify_h9_evaluation_unseal_receipt_v2(source, **kwargs)

    assert verified["receipt_kind"] == "utfpr_h9_evaluation_unseal_receipt_v2"
    assert verified["verification_outcomes"]["post_seal_inputs_unopened"] is True


@pytest.mark.parametrize("field", ("evaluation_layout_sha256", "verification_outcomes"))
def test_evaluation_unseal_v2_rejects_missing_or_extra_fields(field: str) -> None:
    source, kwargs = _unseal_case()
    payload = _receipt_payload(source)
    payload.pop(field)

    with pytest.raises(H9ReceiptError, match="missing or extra"):
        verify_h9_evaluation_unseal_receipt_v2(_receipt_bytes(payload), **kwargs)

    payload = _receipt_payload(source)
    payload["unexpected"] = True
    with pytest.raises(H9ReceiptError, match="missing or extra"):
        verify_h9_evaluation_unseal_receipt_v2(_receipt_bytes(payload), **kwargs)


def test_evaluation_unseal_v2_rejects_actual_predecessor_byte_drift() -> None:
    source, kwargs = _unseal_case()
    kwargs["protocol_amendment_source"] = b"drifted amendment bytes\n"

    with pytest.raises(H9ReceiptError, match="actual-byte hash drifted"):
        verify_h9_evaluation_unseal_receipt_v2(source, **kwargs)


@pytest.mark.parametrize(
    ("field", "expected_error"),
    (
        ("raw_run_manifests", "raw_run_manifests.run-1 drifted"),
        ("expected_scope_contract_sha256", "expected_scope_contract_sha256 drifted"),
        ("input_paths", "input_paths.truth drifted"),
        ("review_ids", "review_outcomes must exactly align"),
        ("review_outcomes", "unresolved Critical/Important"),
    ),
)
def test_evaluation_unseal_v2_rejects_frozen_contract_drift(
    field: str,
    expected_error: str,
) -> None:
    source, kwargs = _unseal_case()
    payload = _receipt_payload(source)
    if field == "raw_run_manifests":
        raw_manifests = dict(cast(dict[str, str], payload[field]))
        raw_manifests["run-1"] = "f" * 64
        payload[field] = raw_manifests
    elif field == "expected_scope_contract_sha256":
        payload[field] = "f" * 64
    elif field == "input_paths":
        paths = dict(cast(dict[str, str], payload[field]))
        paths["truth"] = "/synthetic/post-seal/drifted.csv"
        payload[field] = paths
    elif field == "review_ids":
        payload[field] = ["different-review"]
    else:
        payload[field] = [
            {
                "review_id": "review::runtime",
                "scope": "evaluation_runtime",
                "outcome": "important_finding_open",
            }
        ]

    with pytest.raises(H9ReceiptError, match=expected_error):
        verify_h9_evaluation_unseal_receipt_v2(_receipt_bytes(payload), **kwargs)


def test_post_seal_runner_requires_exact_config() -> None:
    with pytest.raises(TypeError, match="exact H9PostSealEvaluationConfig"):
        run_h9_post_seal_evaluation(object())

    assert H9PostSealEvaluationConfig.__name__ == "H9PostSealEvaluationConfig"


def test_post_seal_truth_parser_reads_only_the_two_allowed_fields() -> None:
    rows = evaluation_runtime._parse_truth_events(
        b"measurement_id,gt_speed_kmh\nmeasurement-001,42.5\n"
    )

    assert [(row.measurement_id, row.gt_speed_kmh) for row in rows] == [("measurement-001", 42.5)]


@pytest.mark.parametrize(
    "source",
    (
        b"gt_speed_kmh,measurement_id\n42.5,measurement-001\n",
        b"measurement_id,gt_speed_kmh,lane_id\nmeasurement-001,42.5,1\n",
        b"measurement_id,gt_speed_kmh\nmeasurement-001,42.5,unexpected\n",
    ),
)
def test_post_seal_truth_parser_rejects_non_allowlisted_columns(source: bytes) -> None:
    with pytest.raises(ValueError, match="narrow allowlist|truth row"):
        evaluation_runtime._parse_truth_events(source)


def test_post_seal_comparator_parser_accepts_only_the_four_frozen_fields() -> None:
    source = (
        b'{"candidate_id":"interval_ols_stage_isolated",'
        b'"final_speed_kmh":41.0,"measurement_id":"measurement-001",'
        b'"raw_speed_kmh":40.0}\n'
    )

    rows, projection = evaluation_runtime._parse_comparator_predictions(
        source,
        ("measurement-001",),
    )

    assert rows[0].final_speed_kmh == 41.0
    assert projection == [
        {
            "measurement_id": "measurement-001",
            "candidate_id": "interval_ols_stage_isolated",
            "raw_speed_kmh": 40.0,
            "final_speed_kmh": 41.0,
        }
    ]


@pytest.mark.parametrize(
    "source",
    (
        b'{"candidate_id":"interval_ols_stage_isolated",'
        b'"final_speed_kmh":null,"measurement_id":"measurement-001",'
        b'"raw_speed_kmh":40.0}\n',
        b'{"candidate_id":"interval_ols_stage_isolated",'
        b'"final_speed_kmh":41.0,"lane_id":"1",'
        b'"measurement_id":"measurement-001","raw_speed_kmh":40.0}\n',
    ),
)
def test_post_seal_comparator_parser_rejects_null_final_or_extra_fields(
    source: bytes,
) -> None:
    with pytest.raises(ValueError, match="final speed|narrow allowlist"):
        evaluation_runtime._parse_comparator_predictions(
            source,
            ("measurement-001",),
        )


def _empty_runtime_config(root: Path) -> H9PostSealEvaluationConfig:
    artifacts = {"backend/synthetic.py": "3" * 64}
    test_ids = {
        "red_test_ids": ("red",),
        "green_test_ids": ("green",),
        "relevant_regression_ids": ("regression",),
    }
    return H9PostSealEvaluationConfig(
        base_literature_review_path=root / "base/literature.md",
        base_idea_to_code_matrix_path=root / "base/matrix.md",
        base_preregistration_path=root / "base/preregistration.yaml",
        base_strict_config_path=root / "base/config.yaml",
        base_research_gate_receipt_path=root / "base/research.json",
        base_implementation_receipt_path=root / "base/implementation.json",
        amendment_literature_review_path=root / "amendment/literature.md",
        amendment_idea_to_code_matrix_path=root / "amendment/matrix.md",
        protocol_amendment_path=root / "amendment/preregistration.yaml",
        amendment_strict_config_path=root / "amendment/config.yaml",
        amendment_research_gate_receipt_path=root / "amendment/research.json",
        evaluation_unseal_receipt_path=root / "receipts/unseal.json",
        fold_membership_receipt_path=root / "receipts/folds.json",
        raw_seal_receipt_path=root / "receipts/raw-seal.json",
        raw_run_1_path=root / "raw/run-1",
        raw_run_2_path=root / "raw/run-2",
        evaluation_run_1_path=root / "raw/evaluation-v1/run-1",
        evaluation_run_2_path=root / "raw/evaluation-v1/run-2",
        truth_path=root / "post-seal/truth.csv",
        structure_queue_path=root / "post-seal/structure.json",
        metric_cache_path=root / "post-seal/cache",
        h5_config_path=root / "post-seal/h5.yaml",
        comparator_predictions_path=root / "post-seal/comparator.jsonl",
        comparator_manifest_path=root / "post-seal/manifest.json",
        published_output_path=root / "published",
        set01_evaluation_receipt_path=root / "receipts/evaluation.json",
        deterministic_result_receipt_path=root / "receipts/deterministic.json",
        publish_receipt_path=root / "receipts/publish.json",
        required_raw_code_commit="1" * 40,
        required_implementation_artifact_hashes=artifacts,
        required_implementation_test_ids=test_ids,
        required_implementation_review_ids=("base-review",),
        required_evaluation_code_commit="2" * 40,
        required_evaluation_artifact_hashes={
            "receipts.py": "4" * 64,
            "evaluation_runtime.py": "5" * 64,
            "__init__.py": "6" * 64,
        },
        required_evaluation_test_ids=test_ids,
        required_evaluation_review_ids=("evaluation-review",),
        expected_evaluation_layout_sha256="7" * 64,
        expected_raw_run_manifests={"run-1": "8" * 64, "run-2": "9" * 64},
        expected_truth_contract_hashes={
            "truth_source_sha256": "a" * 64,
            "measurement_ids_hash": "b" * 64,
        },
        expected_truth_contract_sha256="c" * 64,
        expected_scope_hashes={
            "structure_queue_sha256": "d" * 64,
            "observation_cache_hash": "e" * 64,
            "fold_membership_receipt_sha256": "f" * 64,
            "h5_config_sha256": "0" * 64,
        },
        expected_scope_contract_sha256="1" * 64,
        expected_comparator_hashes={
            "predictions_sha256": "2" * 64,
            "manifest_sha256": "3" * 64,
            "h5_config_sha256": "0" * 64,
            "measurement_ids_hash": "b" * 64,
        },
        expected_comparator_contract_sha256="4" * 64,
        expected_measurement_ids_hash="b" * 64,
        issued_at="2026-07-26T09:00:00-07:00",
    )


def test_existing_evaluation_target_fails_before_any_input_read(tmp_path: Path) -> None:
    config = _empty_runtime_config(tmp_path)
    config.evaluation_run_1_path.mkdir(parents=True)

    with pytest.raises(FileExistsError, match="evaluation target already exists"):
        run_h9_post_seal_evaluation(config)


def test_raw_root_symlink_fails_before_any_input_read(tmp_path: Path) -> None:
    config = _empty_runtime_config(tmp_path)
    actual_raw = tmp_path / "actual-raw"
    actual_raw.mkdir()
    raw_alias = tmp_path / "raw-alias"
    raw_alias.symlink_to(actual_raw, target_is_directory=True)
    config = replace(config, raw_run_1_path=raw_alias)

    with pytest.raises(ValueError, match="symlink"):
        run_h9_post_seal_evaluation(config)


@pytest.mark.parametrize(
    "receipt_field",
    (
        "set01_evaluation_receipt_path",
        "deterministic_result_receipt_path",
        "publish_receipt_path",
    ),
)
@pytest.mark.parametrize("collision", ("alias", "ancestor", "symlink"))
def test_receipt_targets_reject_alias_ancestor_and_symlink_paths(
    tmp_path: Path,
    receipt_field: str,
    collision: str,
) -> None:
    config = _empty_runtime_config(tmp_path)
    if collision == "alias":
        target = config.raw_run_1_path
        expected_error = "overlap or alias"
    elif collision == "ancestor":
        target = config.raw_run_1_path.parent
        expected_error = "overlap or alias"
    else:
        actual_parent = tmp_path / "actual-receipts"
        actual_parent.mkdir()
        symlink_parent = tmp_path / "receipt-alias"
        symlink_parent.symlink_to(actual_parent, target_is_directory=True)
        target = symlink_parent / "receipt.json"
        expected_error = "symlink"
    config = replace(config, **{receipt_field: target})

    with pytest.raises(ValueError, match=expected_error):
        run_h9_post_seal_evaluation(config)


def test_evaluation_checkout_provenance_binds_commit_and_actual_artifact_bytes(
    tmp_path: Path,
) -> None:
    def git(*args: str) -> str:
        return subprocess.run(
            ("git", *args),
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    relative_root = Path("backend/ops/evidence/utfpr/h9_planar_vector_ols")
    sources = {
        "receipts.py": b"receipts\n",
        "evaluation_runtime.py": b"runtime\n",
        "__init__.py": b"init\n",
    }
    for name, source in sources.items():
        path = tmp_path / relative_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source)
    dependency_path = tmp_path / relative_root / "evaluation.py"
    dependency_path.write_bytes(b"evaluation\n")
    ignored_relative = relative_root / "ignored_dependency.py"
    (tmp_path / ".gitignore").write_text(f"/{ignored_relative.as_posix()}\n")
    git("init", "-q")
    git("config", "user.email", "h9@example.invalid")
    git("config", "user.name", "H9 Test")
    git("add", ".gitignore", "backend")
    git("commit", "-q", "-m", "synthetic H9 runtime")
    commit = git("rev-parse", "HEAD")
    hashes = {name: _sha256(source) for name, source in sources.items()}

    evaluation_runtime._verify_evaluation_checkout_provenance(tmp_path, commit, hashes)

    with pytest.raises(ValueError, match="artifact hash drifted"):
        evaluation_runtime._verify_evaluation_checkout_provenance(
            tmp_path,
            commit,
            {**hashes, "receipts.py": "0" * 64},
        )
    with pytest.raises(ValueError, match="repository root drifted"):
        evaluation_runtime._verify_evaluation_checkout_provenance(
            tmp_path / "backend",
            commit,
            hashes,
        )
    unrelated_commit = git("commit-tree", f"{commit}^{{tree}}", "-m", "unrelated")
    with pytest.raises(ValueError, match="not an ancestor"):
        evaluation_runtime._verify_evaluation_checkout_provenance(
            tmp_path,
            unrelated_commit,
            hashes,
        )
    dependency_path.write_bytes(b"drifted dependency\n")
    with pytest.raises(ValueError, match="checkout source drifted"):
        evaluation_runtime._verify_evaluation_checkout_provenance(tmp_path, commit, hashes)
    dependency_path.write_bytes(b"evaluation\n")
    dependency_relative = (relative_root / "evaluation.py").as_posix()
    for flag in ("assume-unchanged", "skip-worktree"):
        git("update-index", f"--{flag}", dependency_relative)
        dependency_path.write_bytes(f"{flag} drift\n".encode())
        with pytest.raises(ValueError, match="nonstandard backend index flags"):
            evaluation_runtime._verify_evaluation_checkout_provenance(tmp_path, commit, hashes)
        git("update-index", f"--no-{flag}", dependency_relative)
        dependency_path.write_bytes(b"evaluation\n")
    (tmp_path / relative_root / "receipts.py").write_bytes(b"drifted\n")
    with pytest.raises(ValueError, match="checkout source drifted"):
        evaluation_runtime._verify_evaluation_checkout_provenance(tmp_path, commit, hashes)
    (tmp_path / relative_root / "receipts.py").write_bytes(sources["receipts.py"])

    ignored_path = tmp_path / ignored_relative
    ignored_path.write_bytes(b"ignored executable source\n")
    with pytest.raises(ValueError, match="ignored executable source"):
        evaluation_runtime._verify_evaluation_checkout_provenance(tmp_path, commit, hashes)
    ignored_path.unlink()

    lowercase = (relative_root / "receipts.py").as_posix()
    temporary = (relative_root / "receipts.tmp").as_posix()
    uppercase = (relative_root / "Receipts.py").as_posix()
    git("mv", "-f", lowercase, temporary)
    git("mv", "-f", temporary, uppercase)
    git("commit", "-q", "-m", "change source path case")
    case_commit = git("rev-parse", "HEAD")
    with pytest.raises(ValueError, match="not tracked exactly"):
        evaluation_runtime._verify_evaluation_checkout_provenance(tmp_path, case_commit, hashes)
    git("mv", "-f", uppercase, temporary)
    git("mv", "-f", temporary, lowercase)
    git("commit", "-q", "-m", "restore source path case")

    git("rm", "--cached", "-q", (relative_root / "__init__.py").as_posix())
    git("commit", "-q", "-m", "leave source untracked")
    untracked_commit = git("rev-parse", "HEAD")
    with pytest.raises(ValueError, match="not tracked exactly"):
        evaluation_runtime._verify_evaluation_checkout_provenance(
            tmp_path,
            untracked_commit,
            hashes,
        )


def _raw_manifest(run_id: str, root: Path) -> str:
    files = [
        {
            "name": path.name,
            "size_bytes": len(path.read_bytes()),
            "sha256": _sha256(path.read_bytes()),
        }
        for path in sorted(root.iterdir(), key=lambda value: value.name)
    ]
    return canonical_hash({"run_id": run_id, "files": files})


def _sealed_raw_case(root: Path) -> H9PostSealEvaluationConfig:
    config = _empty_runtime_config(root)
    base = root / "base"
    amendment = root / "amendment"
    receipts = root / "receipts"
    for directory in (base, amendment, receipts):
        directory.mkdir(parents=True, exist_ok=True)

    base_sources = {
        config.base_literature_review_path: b"base literature\n",
        config.base_idea_to_code_matrix_path: b"base matrix\n",
        config.base_preregistration_path: b"base preregistration\n",
        config.base_strict_config_path: b"base strict config\n",
    }
    for path, source in base_sources.items():
        path.write_bytes(source)
    base_hashes = {
        "literature_review_sha256": _sha256(base_sources[config.base_literature_review_path]),
        "idea_to_code_matrix_sha256": _sha256(base_sources[config.base_idea_to_code_matrix_path]),
        "preregistration_sha256": _sha256(base_sources[config.base_preregistration_path]),
        "strict_config_sha256": _sha256(base_sources[config.base_strict_config_path]),
    }
    base_research = _receipt_bytes(
        {
            "schema_version": 1,
            "receipt_kind": "utfpr_h9_research_gate_receipt_v1",
            "stage_id": "utfpr_h9_planar_vector_interval_ols_v1",
            "from_state": "research_draft",
            "to_state": "preregistration_frozen",
            "candidate_namespace": "utfpr_h9_planar_vector_interval_ols_v1",
            "primary_hypothesis": "h9_planar_vector_interval_ols_oof_affine_v1",
            "source_commit": "0" * 40,
            **base_hashes,
            "review_ids": ["base-gate-review"],
            "review_outcomes": [
                {
                    "review_id": "base-gate-review",
                    "scope": "synthetic",
                    "outcome": "passed_zero_critical_zero_important",
                }
            ],
            "implementation_and_synthetic_tests_allowed": True,
            "issued_at": config.issued_at,
        }
    )
    config.base_research_gate_receipt_path.write_bytes(base_research)
    implementation = _receipt_bytes(
        {
            "schema_version": 1,
            "receipt_kind": "utfpr_h9_implementation_receipt_v1",
            "stage_id": "utfpr_h9_planar_vector_interval_ols_v1",
            "from_state": "preregistration_frozen",
            "to_state": "implementation_verified",
            "research_gate_receipt_sha256": _sha256(base_research),
            "code_commit": config.required_raw_code_commit,
            **{
                field: list(values)
                for field, values in config.required_implementation_test_ids.items()
            },
            "review_ids": list(config.required_implementation_review_ids),
            "review_outcomes": [
                {
                    "review_id": review_id,
                    "scope": "synthetic",
                    "outcome": "passed_zero_critical_zero_important",
                }
                for review_id in config.required_implementation_review_ids
            ],
            "artifact_hashes": dict(config.required_implementation_artifact_hashes),
            "set01_gt_blind_execution_allowed": True,
            "issued_at": config.issued_at,
        }
    )
    config.base_implementation_receipt_path.write_bytes(implementation)

    seconds = [
        *(10.0 + index * 2.0 for index in range(18)),
        *(70.0 + index * 2.0 for index in range(18)),
        *(130.0 + index * 2.0 for index in range(18)),
        *(190.0 + index * 2.0 for index in range(18)),
    ]
    structure_rows = [
        {
            "dataset_id": "utfpr",
            "clip": "synthetic-set01",
            "camera_id": "synthetic-camera",
            "measurement_id": f"measurement-{index:03d}",
            "frame_start": round(timestamp * 30.15),
            "frame_end": round(timestamp * 30.15) + 7,
            "tracker_id": index,
            "component_id": index,
        }
        for index, timestamp in enumerate(seconds)
    ]
    measurement_ids = tuple(str(row["measurement_id"]) for row in structure_rows)
    measurement_ids_hash = canonical_hash(list(measurement_ids))
    structure_payload_hash = canonical_hash(structure_rows)
    windows = parse_h9_structure_windows(
        structure_rows,
        expected_measurement_ids_hash=measurement_ids_hash,
        expected_structure_payload_hash=structure_payload_hash,
    )
    folds = build_h9_fold_records(
        windows,
        expected_measurement_ids_hash=measurement_ids_hash,
        expected_structure_payload_hash=structure_payload_hash,
    )
    structure_source = json.dumps(
        {
            "eligible_truth_count": 101,
            "frozen_associated_count": 78,
            "common_cohort_count": 72,
            "measurement_ids_hash": measurement_ids_hash,
            "windows": structure_rows,
            "exclusions": [],
            "fixed_conditions": {
                "min_samples": 8,
                "min_span_s": 0.4,
                "min_frame_coverage": 0.5,
                "max_source_frame_gap": 20,
            },
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    structure_sha256 = _sha256(structure_source)

    fold_receipt = build_h9_fold_membership_receipt(
        implementation_receipt_sha256=_sha256(implementation),
        structure_queue_sha256=structure_sha256,
        windows=windows,
        folds=folds,
        expected_measurement_ids_hash=measurement_ids_hash,
        expected_structure_payload_hash=structure_payload_hash,
        created_at=config.issued_at,
    )
    config.fold_membership_receipt_path.write_bytes(fold_receipt)
    predictions = []
    for index, measurement_id in enumerate(measurement_ids):
        timestamps = tuple(frame / 10.0 for frame in range(8))
        selection = H9SelectionMetadataV1(
            measurement_id=measurement_id,
            tracker_id=index,
            component_id=index,
            frame_start=0,
            frame_end=7,
            selected_frame_indices=tuple(range(8)),
            selected_timestamps_s=timestamps,
            selected_observation_count=8,
            selected_span_s=0.7,
            maximum_source_frame_gap=0,
            projection_chart_id=f"utfpr_v2_chart_{index % 3 + 1}",
            selected_observations_hash=canonical_hash(
                {"measurement_id": measurement_id, "index": index}
            ),
            structural_conditions_hash=H9_STRUCTURAL_CONDITIONS_HASH,
        )
        beta_x = 5.0 + index / 100.0
        predictions.append(
            H9RawPrediction(
                measurement_id=measurement_id,
                tracker_id=index,
                component_id=index,
                frame_start=0,
                frame_end=7,
                beta_x_mps=beta_x,
                beta_y_mps=0.0,
                raw_speed_kmh=3.6 * beta_x,
                selection_hash=canonical_hash(selection.to_mapping()),
                selection=selection,
            )
        )
    artifacts = build_h9_raw_artifacts(
        predictions,
        measurement_ids,
        expected_measurement_ids_hash=measurement_ids_hash,
    )
    run_receipts: dict[str, bytes] = {}
    for run_id, run_path in (
        ("run-1", config.raw_run_1_path),
        ("run-2", config.raw_run_2_path),
    ):
        run_receipt = build_h9_raw_run_receipt(
            run_id=run_id,
            code_commit=config.required_raw_code_commit,
            config_sha256=base_hashes["strict_config_sha256"],
            research_gate_receipt_sha256=_sha256(base_research),
            implementation_receipt_sha256=_sha256(implementation),
            structure_queue_sha256=structure_sha256,
            observation_cache_hash=config.expected_scope_hashes["observation_cache_hash"],
            fold_membership_receipt_sha256=_sha256(fold_receipt),
            raw_artifacts=artifacts,
            frozen_measurement_ids=measurement_ids,
            expected_measurement_ids_hash=measurement_ids_hash,
            created_at=config.issued_at,
        )
        run_receipts[run_id] = run_receipt
        run_path.mkdir(parents=True)
        (run_path / "raw_predictions.jsonl").write_bytes(artifacts.raw_predictions_bytes)
        (run_path / "selection_audit.json").write_bytes(artifacts.selection_audit_bytes)
        (run_path / "raw_run_receipt.json").write_bytes(run_receipt)
    raw_seal = build_h9_raw_seal_receipt(
        expected_code_commit=config.required_raw_code_commit,
        expected_config_sha256=base_hashes["strict_config_sha256"],
        expected_research_gate_receipt_sha256=_sha256(base_research),
        implementation_receipt_sha256=_sha256(implementation),
        expected_structure_queue_sha256=structure_sha256,
        expected_observation_cache_hash=config.expected_scope_hashes["observation_cache_hash"],
        fold_membership_receipt_sha256=_sha256(fold_receipt),
        run_1_receipt_source=run_receipts["run-1"],
        run_2_receipt_source=run_receipts["run-2"],
        run_1_raw_artifacts=artifacts,
        run_2_raw_artifacts=artifacts,
        frozen_measurement_ids=measurement_ids,
        expected_measurement_ids_hash=measurement_ids_hash,
        created_at=config.issued_at,
    )
    config.raw_seal_receipt_path.write_bytes(raw_seal)

    amendment_sources = {
        config.amendment_literature_review_path: b"amendment literature\n",
        config.amendment_idea_to_code_matrix_path: b"amendment matrix\n",
        config.protocol_amendment_path: b"amendment preregistration\n",
        config.amendment_strict_config_path: b"amendment strict config\n",
    }
    for path, source in amendment_sources.items():
        path.write_bytes(source)
    amendment_gate = _receipt_bytes(
        {
            "schema_version": 1,
            "receipt_kind": "utfpr_h9_eval_layout_research_gate_receipt_v1",
            "stage_id": "utfpr_h9_planar_vector_interval_ols_v1_eval_layout_amendment_v1",
            "base_stage_id": "utfpr_h9_planar_vector_interval_ols_v1",
            "from_state": "research_draft",
            "to_state": "amendment_preregistered",
            "candidate_namespace": "utfpr_h9_planar_vector_interval_ols_v1",
            "primary_hypothesis": "h9_planar_vector_interval_ols_oof_affine_v1",
            "source_commit": "1" * 40,
            "literature_review_sha256": _sha256(
                amendment_sources[config.amendment_literature_review_path]
            ),
            "idea_to_code_matrix_sha256": _sha256(
                amendment_sources[config.amendment_idea_to_code_matrix_path]
            ),
            "preregistration_sha256": _sha256(amendment_sources[config.protocol_amendment_path]),
            "strict_config_sha256": _sha256(amendment_sources[config.amendment_strict_config_path]),
            "base_research_gate_receipt_sha256": _sha256(base_research),
            "review_ids": [
                "h9_eval_layout_gate_spec_review",
                "h9_eval_layout_gate_state_machine_contract_check",
            ],
            "review_outcomes": [
                {
                    "review_id": "h9_eval_layout_gate_spec_review",
                    "scope": "full_gate_and_data_boundary",
                    "outcome": "resolved_zero_remaining_critical_or_important",
                },
                {
                    "review_id": "h9_eval_layout_gate_state_machine_contract_check",
                    "scope": "final_state_transition_and_canonical_hash_reproduction",
                    "outcome": "passed_zero_critical_zero_important",
                },
            ],
            "implementation_and_synthetic_tests_allowed": True,
            "post_seal_inputs_authorized": False,
            "issued_at": config.issued_at,
        }
    )
    config.amendment_research_gate_receipt_path.write_bytes(amendment_gate)
    config.evaluation_unseal_receipt_path.parent.mkdir(parents=True, exist_ok=True)
    config.evaluation_unseal_receipt_path.write_bytes(b"{}")
    return replace(
        config,
        expected_raw_run_manifests={
            "run-1": _raw_manifest("run-1", config.raw_run_1_path),
            "run-2": _raw_manifest("run-2", config.raw_run_2_path),
        },
        expected_truth_contract_hashes={
            **config.expected_truth_contract_hashes,
            "measurement_ids_hash": measurement_ids_hash,
        },
        expected_scope_hashes={
            **config.expected_scope_hashes,
            "structure_queue_sha256": structure_sha256,
            "fold_membership_receipt_sha256": _sha256(fold_receipt),
        },
        expected_comparator_hashes={
            **config.expected_comparator_hashes,
            "measurement_ids_hash": measurement_ids_hash,
        },
        expected_measurement_ids_hash=measurement_ids_hash,
    )


def test_post_seal_runtime_publishes_deterministic_synthetic_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _sealed_raw_case(tmp_path)
    measurement_ids = tuple(f"measurement-{index:03d}" for index in range(72))
    seconds = [
        *(10.0 + index * 2.0 for index in range(18)),
        *(70.0 + index * 2.0 for index in range(18)),
        *(130.0 + index * 2.0 for index in range(18)),
        *(190.0 + index * 2.0 for index in range(18)),
    ]
    structure_rows = [
        {
            "dataset_id": "utfpr",
            "clip": "synthetic-set01",
            "camera_id": "synthetic-camera",
            "measurement_id": measurement_id,
            "frame_start": round(seconds[index] * 30.15),
            "frame_end": round(seconds[index] * 30.15) + 7,
            "tracker_id": index,
            "component_id": index,
        }
        for index, measurement_id in enumerate(measurement_ids)
    ]
    structure_payload_hash = canonical_hash(structure_rows)
    windows = parse_h9_structure_windows(
        structure_rows,
        expected_measurement_ids_hash=config.expected_measurement_ids_hash,
        expected_structure_payload_hash=structure_payload_hash,
    )
    folds = build_h9_fold_records(
        windows,
        expected_measurement_ids_hash=config.expected_measurement_ids_hash,
        expected_structure_payload_hash=structure_payload_hash,
    )

    raw_snapshots = {
        run_id: {
            path.name: path.read_bytes()
            for path in sorted(root.iterdir(), key=lambda value: value.name)
        }
        for run_id, root in (
            ("run-1", config.raw_run_1_path),
            ("run-2", config.raw_run_2_path),
        )
    }
    raw_artifacts = tuple(
        H9RawArtifacts(
            raw_predictions_bytes=snapshot["raw_predictions.jsonl"],
            selection_audit_bytes=snapshot["selection_audit.json"],
            raw_predictions_sha256=_sha256(snapshot["raw_predictions.jsonl"]),
            selection_audit_sha256=_sha256(snapshot["selection_audit.json"]),
        )
        for snapshot in raw_snapshots.values()
    )
    assert len(raw_artifacts) == 2
    run_1_raw = verify_h9_raw_artifacts(
        raw_artifacts[0].raw_predictions_bytes,
        raw_artifacts[0].selection_audit_bytes,
        measurement_ids,
        expected_measurement_ids_hash=config.expected_measurement_ids_hash,
    )
    run_2_raw = verify_h9_raw_artifacts(
        raw_artifacts[1].raw_predictions_bytes,
        raw_artifacts[1].selection_audit_bytes,
        measurement_ids,
        expected_measurement_ids_hash=config.expected_measurement_ids_hash,
    )
    assert run_1_raw == run_2_raw

    scopes = tuple(
        H9Scope(
            measurement_id=row.measurement_id,
            lane_id=("1", "2", "3")[index % 3],
            block_id=("D0", "D1", "D2", "D3")[index // 18],
            distance_stratum="near" if index % 2 == 0 else "far",
            track_age_stratum="mature" if index % 2 == 0 else "young",
        )
        for index, row in enumerate(run_1_raw)
    )
    lane_affines = {"1": (1.05, 1.0), "2": (0.95, 2.0), "3": (1.10, 0.5)}
    truth_values = tuple(
        lane_affines[scope.lane_id][0] * raw.raw_speed_kmh + lane_affines[scope.lane_id][1]
        for raw, scope in zip(run_1_raw, scopes, strict=True)
    )
    truth_source = (
        "measurement_id,gt_speed_kmh\n"
        + "".join(
            f"{measurement_id},{truth_speed:.12f}\n"
            for measurement_id, truth_speed in zip(
                measurement_ids,
                truth_values,
                strict=True,
            )
        )
    ).encode("utf-8")
    truths = evaluation_runtime._parse_truth_events(truth_source)
    truth_projection = [
        {"measurement_id": row.measurement_id, "gt_speed_kmh": row.gt_speed_kmh} for row in truths
    ]
    assert set(truth_projection[0]) == {"measurement_id", "gt_speed_kmh"}

    comparator_source = b"".join(
        json.dumps(
            {
                "measurement_id": measurement_id,
                "candidate_id": "interval_ols_stage_isolated",
                "raw_speed_kmh": truth_speed + 20.0,
                "final_speed_kmh": truth_speed + 10.0,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
        for measurement_id, truth_speed in zip(
            measurement_ids,
            truth_values,
            strict=True,
        )
    )
    comparator, comparator_projection = evaluation_runtime._parse_comparator_predictions(
        comparator_source,
        measurement_ids,
    )
    assert set(comparator_projection[0]) == {
        "measurement_id",
        "candidate_id",
        "raw_speed_kmh",
        "final_speed_kmh",
    }

    observed_scope_hashes = dict(config.expected_scope_hashes)
    observed_scope_contract_sha256 = canonical_hash(
        [
            {
                "measurement_id": scope.measurement_id,
                "lane_id": scope.lane_id,
                "block_id": scope.block_id,
                "distance_stratum": scope.distance_stratum,
                "track_age_stratum": scope.track_age_stratum,
            }
            for scope in scopes
        ]
    )
    post = evaluation_runtime._PostSealInputs(
        raw_predictions=tuple(run_1_raw),
        truths=truths,
        scopes=scopes,
        comparator_predictions=comparator,
        structure_windows=windows,
        folds=folds,
        observed_scope_hashes=observed_scope_hashes,
        observed_scope_contract_sha256=observed_scope_contract_sha256,
        truth_contract_sha256=canonical_hash(truth_projection),
        comparator_contract_sha256=canonical_hash(comparator_projection),
        comparator_source_sha256=_sha256(comparator_source),
        comparator_manifest_sha256=_sha256(b"synthetic comparator manifest\n"),
        h5_config_sha256=config.expected_scope_hashes["h5_config_sha256"],
        structure_payload_hash=structure_payload_hash,
        fold_receipt_sha256=_sha256(config.fold_membership_receipt_path.read_bytes()),
    )
    unseal_source = b"synthetic verified evaluation unseal\n"
    monkeypatch.setattr(
        evaluation_runtime,
        "_preflight_and_unseal",
        lambda received: (
            unseal_source,
            cast(tuple[H9RawArtifacts, H9RawArtifacts], raw_artifacts),
        ),
    )
    monkeypatch.setattr(evaluation_runtime, "_load_post_seal_inputs", lambda received: post)

    result = run_h9_post_seal_evaluation(config)

    evaluation_names = {
        "predictions.jsonl",
        "fold_affines.json",
        "candidate_metrics.json",
        "stratified_metrics.json",
        "lineage_audit.json",
        "manifest.json",
        "ledger.json",
        "evaluation_receipt.json",
    }
    published_names = {
        "raw_predictions.jsonl",
        "selection_audit.json",
        "predictions.jsonl",
        "fold_affines.json",
        "candidate_metrics.json",
        "stratified_metrics.json",
        "lineage_audit.json",
        "manifest.json",
        "ledger.json",
    }
    assert result.state == "published"
    assert {path.name for path in config.evaluation_run_1_path.iterdir()} == evaluation_names
    assert {path.name for path in config.evaluation_run_2_path.iterdir()} == evaluation_names
    assert {path.name for path in config.published_output_path.iterdir()} == published_names
    core_names = evaluation_names - {"evaluation_receipt.json"}
    assert all(
        (config.evaluation_run_1_path / name).read_bytes()
        == (config.evaluation_run_2_path / name).read_bytes()
        for name in core_names
    )

    ledger = json.loads((config.published_output_path / "ledger.json").read_bytes())
    assert set(ledger["numerical_admission_predicates"]) == {
        "raw_success_72_of_72",
        "final_success_72_of_72",
        "all_28_scope_mae_rmse_non_degraded",
        "pooled_raw_mae_or_rmse_strict_improvement",
        "pooled_final_mae_or_rmse_strict_improvement",
        "required_artifacts_byte_identical",
        "complete_hash_and_receipt_lineage",
    }
    receipt_kinds = {
        json.loads(path.read_bytes())["receipt_kind"]
        for path in (
            config.set01_evaluation_receipt_path,
            config.deterministic_result_receipt_path,
            config.publish_receipt_path,
        )
    }
    assert receipt_kinds == {
        "utfpr_h9_set01_evaluation_receipt_v1",
        "utfpr_h9_deterministic_result_receipt_v1",
        "utfpr_h9_publish_receipt_v1",
    }
    for run_id, root in (
        ("run-1", config.raw_run_1_path),
        ("run-2", config.raw_run_2_path),
    ):
        assert {
            path.name: path.read_bytes()
            for path in sorted(root.iterdir(), key=lambda value: value.name)
        } == raw_snapshots[run_id]


def test_raw_mutation_after_memory_evaluation_stops_before_any_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _sealed_raw_case(tmp_path)
    raw_artifacts = tuple(
        H9RawArtifacts(
            raw_predictions_bytes=(root / "raw_predictions.jsonl").read_bytes(),
            selection_audit_bytes=(root / "selection_audit.json").read_bytes(),
            raw_predictions_sha256=_sha256((root / "raw_predictions.jsonl").read_bytes()),
            selection_audit_sha256=_sha256((root / "selection_audit.json").read_bytes()),
        )
        for root in (config.raw_run_1_path, config.raw_run_2_path)
    )
    core_files = {
        name: b"{}\n"
        for name in (
            "predictions.jsonl",
            "fold_affines.json",
            "candidate_metrics.json",
            "stratified_metrics.json",
            "lineage_audit.json",
            "manifest.json",
            "ledger.json",
        )
    }
    calls = 0

    def evaluate_once(
        *args: object, **kwargs: object
    ) -> tuple[dict[str, object], dict[str, bytes], bytes]:
        nonlocal calls
        calls += 1
        if calls == 2:
            (config.raw_run_1_path / "raw_predictions.jsonl").write_bytes(b"mutated\n")
        return (
            {
                "promotion_status": "not_admitted",
                "admission_inputs_hash": "0" * 64,
            },
            core_files,
            b"{}\n",
        )

    monkeypatch.setattr(
        evaluation_runtime,
        "_preflight_and_unseal",
        lambda received: (
            b"verified unseal\n",
            cast(tuple[H9RawArtifacts, H9RawArtifacts], raw_artifacts),
        ),
    )
    monkeypatch.setattr(evaluation_runtime, "_load_post_seal_inputs", lambda received: object())
    monkeypatch.setattr(evaluation_runtime, "_evaluate_once", evaluate_once)

    with pytest.raises(ValueError, match="raw run-1 root mutated"):
        run_h9_post_seal_evaluation(config)

    assert not config.evaluation_run_1_path.exists()
    assert not config.evaluation_run_2_path.exists()
    assert not config.published_output_path.exists()


def test_invalid_unseal_stops_before_post_seal_inputs(tmp_path: Path) -> None:
    config = _sealed_raw_case(tmp_path)

    with pytest.raises(H9ReceiptError, match="missing or extra"):
        run_h9_post_seal_evaluation(config)


def test_checkout_provenance_failure_stops_before_post_seal_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _sealed_raw_case(tmp_path)
    post_seal_loaded = False

    monkeypatch.setattr(
        evaluation_runtime,
        "verify_h9_evaluation_unseal_receipt_v2",
        lambda *args, **kwargs: {},
    )

    def reject_checkout(*args: object, **kwargs: object) -> None:
        raise ValueError("synthetic evaluation checkout provenance failure")

    def load_post_seal(*args: object, **kwargs: object) -> object:
        nonlocal post_seal_loaded
        post_seal_loaded = True
        return object()

    monkeypatch.setattr(
        evaluation_runtime,
        "_verify_evaluation_checkout_provenance",
        reject_checkout,
    )
    monkeypatch.setattr(evaluation_runtime, "_load_post_seal_inputs", load_post_seal)

    with pytest.raises(ValueError, match="checkout provenance failure"):
        run_h9_post_seal_evaluation(config)

    assert post_seal_loaded is False


@pytest.mark.parametrize("suffix", (".pyc", ".pyo"))
def test_ignored_backend_bytecode_fails_before_post_seal_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
) -> None:
    config = _sealed_raw_case(tmp_path)
    relative_root = Path("backend/ops/evidence/utfpr/h9_planar_vector_ols")
    sources = {
        "receipts.py": b"receipts\n",
        "evaluation_runtime.py": b"runtime\n",
        "__init__.py": b"init\n",
    }
    for name, source in sources.items():
        path = tmp_path / relative_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source)
    ignored_relative = relative_root / "__pycache__" / f"ignored_cache{suffix}"
    (tmp_path / ".gitignore").write_text(f"/{ignored_relative.as_posix()}\n")

    def git(*args: str) -> str:
        return subprocess.run(
            ("git", *args),
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    git("init", "-q")
    git("config", "user.email", "h9@example.invalid")
    git("config", "user.name", "H9 Test")
    git("add", ".gitignore", "backend")
    git("commit", "-q", "-m", "synthetic H9 runtime")
    commit = git("rev-parse", "HEAD")
    config = replace(
        config,
        required_evaluation_code_commit=commit,
        required_evaluation_artifact_hashes={
            name: _sha256(source) for name, source in sources.items()
        },
    )
    ignored_path = tmp_path / ignored_relative
    ignored_path.parent.mkdir(parents=True)
    ignored_path.write_bytes(b"synthetic ignored bytecode\n")
    post_seal_loaded = False

    monkeypatch.setattr(
        evaluation_runtime,
        "verify_h9_evaluation_unseal_receipt_v2",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(evaluation_runtime, "_REPOSITORY_ROOT", tmp_path)

    def load_post_seal(*args: object, **kwargs: object) -> object:
        nonlocal post_seal_loaded
        post_seal_loaded = True
        raise AssertionError("post-seal loader must not run")

    monkeypatch.setattr(evaluation_runtime, "_load_post_seal_inputs", load_post_seal)

    with pytest.raises(ValueError, match="ignored executable source"):
        run_h9_post_seal_evaluation(config)

    assert post_seal_loaded is False
