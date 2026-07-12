from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from ops.evidence.core import association_artifact_hash, sha256_file, verify_run
from ops.evidence.formal import (
    FormalRunProtocol,
    requires_final_acceptance,
    validate_formal_provenance,
)

_FORMAL_ANCHOR_ERROR = (
    "formal run verification requires --formal-protocol, "
    "--association-file and --statistical-protocol"
)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verify evidence hashes and final-run policy")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--require-final", action="store_true")
    parser.add_argument("--formal-protocol", type=Path)
    parser.add_argument("--association-file", type=Path)
    parser.add_argument("--statistical-protocol", type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeError):
        manifest = {}
    if not isinstance(manifest, dict):
        manifest = {}
    formal = manifest.get("formal") is True
    anchor_paths = (
        args.formal_protocol,
        args.association_file,
        args.statistical_protocol,
    )
    if (formal or any(path is not None for path in anchor_paths)) and any(
        path is None for path in anchor_paths
    ):
        raise SystemExit(_FORMAL_ANCHOR_ERROR)
    protocol = (
        FormalRunProtocol.from_yaml(args.formal_protocol)
        if args.formal_protocol is not None
        else None
    )
    errors = verify_run(
        args.run_dir,
        require_clean=args.require_clean,
        require_final=args.require_final
        or (protocol is not None and requires_final_acceptance(protocol)),
        expected_policy=protocol.acceptance_policy if protocol is not None else None,
    )
    if formal:
        if manifest.get("formal_finalized") is not True:
            errors.append("formal run is not finalized")
        if manifest.get("formal_status") != "verified":
            errors.append("formal run status is not verified")
        if manifest.get("formal_verification_errors") != []:
            errors.append("formal run has verification errors")
    if protocol is not None:
        errors.extend(validate_formal_provenance(manifest, protocol))
        if not args.association_file.is_file():
            errors.append("formal run requires an existing association file")
        elif association_artifact_hash(args.association_file) != protocol.association_hash:
            errors.append("formal association_hash differs from frozen protocol")
        if not args.statistical_protocol.is_file():
            errors.append("formal run requires an existing statistical protocol file")
        elif sha256_file(args.statistical_protocol) != protocol.statistical_protocol_hash:
            errors.append("formal statistical_protocol_hash differs from frozen protocol")
    if errors:
        raise SystemExit("\n".join(errors))
    print("evidence run verified")


if __name__ == "__main__":
    main()
