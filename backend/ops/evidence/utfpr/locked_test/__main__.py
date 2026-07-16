from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from ops.evidence.core import repository_provenance
from ops.evidence.utfpr.locked_test.readiness import evaluate_locked_test_readiness


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(
        description="Verify UTFPR locked interval-test pre-access readiness",
    )
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-source-hash", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--receipt-source-hash", required=True)
    parser.add_argument("--candidate-config", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--attempt-marker", type=Path, required=True)
    parser.add_argument("--association-rules", type=Path, required=True)
    parser.add_argument("--statistical-protocol", type=Path, required=True)
    parser.add_argument("--geometry-manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    repository_state = repository_provenance(
        args.repo_root,
        config={},
        model_path=args.model,
    )
    report = evaluate_locked_test_readiness(
        protocol_path=args.protocol,
        protocol_source_hash=args.protocol_source_hash,
        receipt_path=args.receipt,
        receipt_source_hash=args.receipt_source_hash,
        candidate_config_path=args.candidate_config,
        result_dir=args.result_dir,
        marker_path=args.attempt_marker,
        association_rules_path=args.association_rules,
        statistical_protocol_path=args.statistical_protocol,
        geometry_manifest_path=args.geometry_manifest,
        repository_state=repository_state,
    )
    terminal_repository_state = repository_provenance(
        args.repo_root,
        config={},
        model_path=args.model,
    )
    frozen_repository_fields = (
        "git_dirty",
        "git_commit",
        "dependency_lock_hash",
        "model_weights_hash",
    )
    if any(
        terminal_repository_state.get(field_name) != repository_state.get(field_name)
        for field_name in frozen_repository_fields
    ):
        raise ValueError("repository changed during readiness")
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n").encode(
        "ascii"
    )
    descriptor = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(payload)
        destination.flush()
        os.fsync(destination.fileno())
    return output


if __name__ == "__main__":
    main()
