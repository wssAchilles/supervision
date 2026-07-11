from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from domain.speed.evidence import (
    SpeedExperimentProfile,
    SpeedGroundTruthMatcher,
    build_matching_sensitivity,
)

from ops.evidence.core import (
    export_thesis_results,
    load_observation_cache,
    load_prediction_events_csv,
    load_truth_events_csv,
    repository_provenance,
    verify_run,
    write_evidence_run,
)
from ops.evidence.formal import (
    FormalRunProtocol,
    finalize_evidence_run,
    validate_formal_provenance,
)
from ops.evidence.replay import replay_observations


def main(argv: Sequence[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Match speed events and build an auditable run")
    parser.add_argument("--truth-events", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--predictions", type=Path)
    source.add_argument("--observation-cache", type=Path)
    parser.add_argument(
        "--profile",
        choices=("baseline_regression", "kalman", "adaptive_fusion", "full"),
        required=True,
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--observation-cache-manifest", type=Path)
    parser.add_argument("--clip")
    parser.add_argument("--camera-id")
    parser.add_argument("--line-id", default="exit")
    parser.add_argument("--measurement-line", type=float, nargs=4)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--max-time-diff", type=float, default=0.5)
    parser.add_argument("--ambiguity-margin", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--formal", action="store_true")
    parser.add_argument("--formal-protocol", type=Path)
    args = parser.parse_args(argv)
    if args.formal != (args.formal_protocol is not None):
        parser.error("--formal and --formal-protocol must be provided together")

    repo_root = Path(__file__).resolve().parents[3]
    profile = SpeedExperimentProfile.named(args.profile)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{profile.name}"
    cache_hash = None
    predictions = None
    dataset_paths = [args.truth_events]
    if args.observation_cache:
        if not args.clip or not args.camera_id or not args.measurement_line:
            parser.error("--observation-cache requires --clip, --camera-id and --measurement-line")
        observations, cache_hash = load_observation_cache(args.observation_cache)
        x1, y1, x2, y2 = args.measurement_line
        predictions, _ = replay_observations(
            observations,
            profile=profile,
            clip=args.clip,
            camera_id=args.camera_id,
            measurement_line=(args.line_id, (x1, y1), (x2, y2)),
        )
        dataset_paths.extend(
            [
                args.observation_cache / "cache_manifest.json",
                args.observation_cache / "observations.jsonl",
            ]
        )
    elif args.observation_cache_manifest:
        cache_hash = json.loads(args.observation_cache_manifest.read_text(encoding="utf-8"))[
            "observation_cache_hash"
        ]
        dataset_paths.append(args.observation_cache_manifest)
    if predictions is None:
        predictions = load_prediction_events_csv(args.predictions)
        dataset_paths.append(args.predictions)
    matcher = SpeedGroundTruthMatcher(args.max_time_diff, args.ambiguity_margin)
    truths = load_truth_events_csv(args.truth_events)
    matches = matcher.match(truths, predictions, run_id=run_id)
    config = {
        "profile": profile.name,
        "max_time_diff_s": args.max_time_diff,
        "ambiguity_margin_s": args.ambiguity_margin,
    }
    command_values = (
        sys.argv if argv is None else ["python", "-m", "ops.evidence.run_speed_benchmark", *argv]
    )
    command = " ".join(shlex.quote(value) for value in command_values)
    provenance = repository_provenance(
        repo_root,
        config=config,
        dataset_paths=dataset_paths,
        model_path=args.model,
        observation_cache_hash=cache_hash,
        command=command,
        random_seed=args.seed,
    )
    provenance["run_id"] = run_id
    formal_protocol = None
    if args.formal_protocol is not None:
        formal_protocol = FormalRunProtocol.from_yaml(args.formal_protocol)
        provenance.update(formal_protocol.provenance_fields(args.formal_protocol))
        formal_errors = validate_formal_provenance(provenance, formal_protocol)
        if formal_errors:
            raise SystemExit("\n".join(formal_errors))
    run_dir = args.output_root / run_id
    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=profile,
        provenance=provenance,
        matching_sensitivity=build_matching_sensitivity(
            truths,
            predictions,
            run_id=run_id,
            ambiguity_margin_s=args.ambiguity_margin,
        ),
        acceptance_policy=(
            formal_protocol.acceptance_policy if formal_protocol is not None else None
        ),
    )
    export_thesis_results(run_dir)
    if formal_protocol is not None:
        verification_errors = verify_run(
            run_dir,
            require_clean=True,
            require_final=formal_protocol.dataset_split in {"test", "external_test"},
            expected_policy=formal_protocol.acceptance_policy,
        )
        finalize_evidence_run(run_dir, verification_errors=verification_errors)
        if verification_errors:
            raise SystemExit("\n".join(verification_errors))
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
