from __future__ import annotations

import argparse
import json
import shlex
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
    write_evidence_run,
)
from ops.evidence.replay import replay_observations


def main() -> None:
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
    args = parser.parse_args()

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
    command = " ".join(shlex.quote(value) for value in __import__("sys").argv)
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
    )
    export_thesis_results(run_dir)
    print(run_dir)


if __name__ == "__main__":
    main()
