from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ops.evidence.utfpr.metric_development.lineage_audit import export_set01_lineage_audit
from ops.evidence.utfpr.metric_development.runner import run_set01_metric_development


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run UTFPR Set01 metric development")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[5],
    )
    parser.add_argument("--lineage-audit-output", type=Path)
    args = parser.parse_args(argv)
    output = (
        export_set01_lineage_audit(args.config, args.repo_root, args.lineage_audit_output)
        if args.lineage_audit_output is not None
        else run_set01_metric_development(args.config, args.repo_root)
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
