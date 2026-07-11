from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from ops.evidence.core import verify_run
from ops.evidence.formal import FormalRunProtocol, validate_formal_provenance


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify evidence hashes and final-run policy")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--require-final", action="store_true")
    parser.add_argument("--formal-protocol", type=Path)
    args = parser.parse_args(argv)
    protocol = (
        FormalRunProtocol.from_yaml(args.formal_protocol)
        if args.formal_protocol is not None
        else None
    )
    errors = verify_run(
        args.run_dir,
        require_clean=args.require_clean,
        require_final=args.require_final,
        expected_policy=protocol.acceptance_policy if protocol is not None else None,
    )
    if protocol is not None:
        manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
        errors.extend(validate_formal_provenance(manifest, protocol))
    if errors:
        raise SystemExit("\n".join(errors))
    print("evidence run verified")
    return 0


if __name__ == "__main__":
    main()
