from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ops.evidence.core import repository_provenance, sha256_file
from ops.evidence.utfpr.locked_test.contracts import (
    LockedTestReadinessProtocol,
    write_locked_test_readiness_receipt,
)
from ops.evidence.utfpr.locked_test.readiness import verify_locked_geometry_metadata


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(
        description="Freeze UTFPR locked interval-test pre-access anchors",
    )
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-source-hash", required=True)
    parser.add_argument("--geometry-manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    protocol = LockedTestReadinessProtocol.from_yaml(
        args.protocol,
        expected_source_hash=args.protocol_source_hash,
    )
    if sha256_file(args.geometry_manifest) != protocol.geometry_manifest_sha256:
        raise ValueError("locked geometry manifest hash mismatch")
    geometry_bindings = verify_locked_geometry_metadata(args.geometry_manifest)
    if sha256_file(args.geometry_manifest) != protocol.geometry_manifest_sha256:
        raise ValueError("locked geometry manifest changed during freeze")
    repository_state = repository_provenance(
        args.repo_root,
        config={},
        model_path=args.model,
    )
    terminal_repository_state = repository_provenance(
        args.repo_root,
        config={},
        model_path=args.model,
    )
    if sha256_file(args.geometry_manifest) != protocol.geometry_manifest_sha256:
        raise ValueError("locked geometry manifest changed during freeze")
    if any(
        repository_state.get(field) != terminal_repository_state.get(field)
        for field in (
            "git_dirty",
            "git_commit",
            "dependency_lock_hash",
            "model_weights_hash",
        )
    ):
        raise ValueError("locked repository changed during freeze")
    write_locked_test_readiness_receipt(
        protocol,
        repository_state=repository_state,
        geometry_bindings=geometry_bindings,
        output_path=args.output,
    )
    return args.output


if __name__ == "__main__":
    main()
