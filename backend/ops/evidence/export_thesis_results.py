from __future__ import annotations

import argparse
from pathlib import Path

from ops.evidence.core import aggregate_ablation_runs, export_thesis_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate thesis artifacts from metrics.json")
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if len(args.run_dir) == 1:
        export_thesis_results(args.run_dir[0])
        return
    if args.output_dir is None:
        parser.error("multiple --run-dir values require --output-dir")
    aggregate_ablation_runs(args.run_dir, args.output_dir)


if __name__ == "__main__":
    main()
