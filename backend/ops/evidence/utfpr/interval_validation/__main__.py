from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from ops.evidence.utfpr.interval_validation.runner import (
    load_interval_validation_config,
    run_frozen_set03_interval_validation,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=_repository_root())
    parser.add_argument("--config", type=Path)
    arguments = parser.parse_args(argv)
    repo_root = arguments.repo_root.resolve()
    config_path = (
        arguments.config.resolve()
        if arguments.config is not None
        else repo_root / "data/tests/utfpr_set03_interval_ols_candidate_v1.yaml"
    )
    config = load_interval_validation_config(config_path, repo_root)
    run_frozen_set03_interval_validation(config, started_at=_started_at())
    return 0


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[5]


def _started_at() -> str:
    return datetime.now(UTC).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
