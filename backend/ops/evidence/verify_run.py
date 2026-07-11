from __future__ import annotations

import argparse
from pathlib import Path

from ops.evidence.core import verify_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify evidence hashes and final-run policy")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--require-final", action="store_true")
    args = parser.parse_args()
    errors = verify_run(
        args.run_dir,
        require_clean=args.require_clean,
        require_final=args.require_final,
    )
    if errors:
        raise SystemExit("\n".join(errors))
    print("evidence run verified")


if __name__ == "__main__":
    main()
