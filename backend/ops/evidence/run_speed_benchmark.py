from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from domain.speed.evidence import (
    SpeedExperimentProfile,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatcher,
    build_matching_sensitivity,
)

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    export_thesis_results,
    ground_truth_association_manifest_path,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_observation_cache,
    load_observation_cache_manifest,
    load_prediction_events_csv,
    load_truth_events_csv,
    repository_provenance,
    sha256_file,
    verify_run,
    write_evidence_run,
)
from ops.evidence.formal import (
    FormalRunProtocol,
    finalize_evidence_run,
    requires_final_acceptance,
    validate_formal_observation_cache_manifest,
    validate_formal_preflight,
    validate_formal_provenance,
)
from ops.evidence.replay import (
    build_interval_matches,
    replay_observations,
    validate_interval_association_coverage,
)


def main(argv: Sequence[str] | None = None) -> None:
    print(_run(argv))


def _run(argv: Sequence[str] | None = None) -> Path:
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
    parser.add_argument("--association-file", type=Path)
    parser.add_argument("--statistical-protocol", type=Path)
    args = parser.parse_args(argv)
    if args.formal != (args.formal_protocol is not None):
        parser.error("--formal and --formal-protocol must be provided together")
    if args.formal and (args.association_file is None or args.statistical_protocol is None):
        parser.error("--formal requires --association-file and --statistical-protocol")
    interval_requested = _interval_mode_requested(args)
    if not args.formal and args.statistical_protocol is not None:
        parser.error("--statistical-protocol is only valid with --formal")
    if not args.formal and args.association_file is not None and not interval_requested:
        parser.error("--association-file without --formal requires interval observation replay")
    if (
        args.observation_cache
        and not interval_requested
        and (not args.clip or not args.camera_id or not args.measurement_line)
    ):
        parser.error("--observation-cache requires --clip, --camera-id and --measurement-line")

    formal_protocol = (
        FormalRunProtocol.from_yaml(args.formal_protocol)
        if args.formal_protocol is not None
        else None
    )

    repo_root = Path(__file__).resolve().parents[3]
    profile = SpeedExperimentProfile.named(args.profile)
    config = _configuration_payload(args, profile)
    repository_state = None
    if formal_protocol is not None:
        repository_state = repository_provenance(
            repo_root,
            config=config,
            include_asset_hashes=False,
        )
        preflight_errors = validate_formal_preflight(
            repository_state,
            formal_protocol,
            configuration_hash=canonical_hash(config),
        )
        if preflight_errors:
            raise SystemExit("\n".join(preflight_errors))
        formal_fields = formal_protocol.provenance_fields(args.formal_protocol)
        if not args.association_file.is_file():
            raise SystemExit("formal run requires an existing association file")
        if not args.statistical_protocol.is_file():
            raise SystemExit("formal run requires an existing statistical protocol file")
    else:
        formal_fields = {}

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{profile.name}"
    cache_hash = None
    association_hash = None
    dataset_paths = [args.truth_events]
    if args.observation_cache:
        cache_manifest = args.observation_cache / "cache_manifest.json"
        cache_hash = _load_observation_cache_hash(
            cache_manifest,
            formal=formal_protocol is not None,
        )
        dataset_paths.extend(
            [
                cache_manifest,
                args.observation_cache / "observations.jsonl",
            ]
        )
    elif args.observation_cache_manifest:
        cache_hash = _load_observation_cache_hash(
            args.observation_cache_manifest,
            formal=formal_protocol is not None,
        )
        dataset_paths.append(args.observation_cache_manifest)
    if args.predictions is not None:
        dataset_paths.append(args.predictions)
    if args.association_file is not None:
        dataset_paths.append(args.association_file)
        if interval_requested:
            dataset_paths.append(ground_truth_association_manifest_path(args.association_file))
    if args.statistical_protocol is not None:
        dataset_paths.append(args.statistical_protocol)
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
        repository_state=repository_state,
    )
    provenance["run_id"] = run_id
    provenance["configuration"] = config
    if formal_protocol is not None:
        provenance.update(formal_fields)
    if args.association_file is not None:
        association_hash = association_artifact_hash(args.association_file)
        provenance["association_hash"] = association_hash
    if formal_protocol is not None:
        provenance["statistical_protocol_hash"] = sha256_file(args.statistical_protocol)
        formal_errors = validate_formal_provenance(provenance, formal_protocol)
        if formal_errors:
            raise SystemExit("\n".join(formal_errors))

    truths = load_truth_events_csv(args.truth_events)
    interval_truth = _has_interval_truth(truths)
    if interval_truth != interval_requested:
        if interval_truth:
            raise SystemExit(
                "interval truth requires --observation-cache and --association-file "
                "without --measurement-line"
            )
        raise SystemExit("interval association mode requires interval truth")

    matching_sensitivity = None
    if interval_truth:
        dataset_id, clip, camera_id = _interval_identity(truths, args.clip, args.camera_id)
        association_manifest = load_ground_truth_association_manifest(args.association_file)
        cache_manifest = load_observation_cache_manifest(args.observation_cache)
        _validate_interval_source_context(
            dataset_id=dataset_id,
            clip=clip,
            camera_id=camera_id,
            association_manifest=association_manifest,
            cache_manifest=cache_manifest,
        )
        associations = load_ground_truth_associations_csv(args.association_file)
        validate_interval_association_coverage(truths, associations)
        observations, actual_cache_hash = load_observation_cache(args.observation_cache)
        if actual_cache_hash != cache_hash:
            raise ValueError("observation cache hash changed after preflight")
        if association_manifest["observation_cache_hash"] != actual_cache_hash:
            raise ValueError("association observation cache hash mismatch")
        if association_artifact_hash(args.association_file) != association_hash:
            raise ValueError("association artifact changed after preflight")
        _, reports = replay_observations(
            observations,
            profile=profile,
            clip=clip,
            camera_id=camera_id,
            measurement_line=None,
        )
        matches = build_interval_matches(
            truths,
            associations,
            reports,
            run_id=run_id,
        )
    else:
        predictions = None
        if args.observation_cache:
            observations, actual_cache_hash = load_observation_cache(args.observation_cache)
            if actual_cache_hash != cache_hash:
                raise ValueError("observation cache hash changed after preflight")
            x1, y1, x2, y2 = args.measurement_line
            predictions, _ = replay_observations(
                observations,
                profile=profile,
                clip=args.clip,
                camera_id=args.camera_id,
                measurement_line=(args.line_id, (x1, y1), (x2, y2)),
            )
        if predictions is None:
            predictions = load_prediction_events_csv(args.predictions)
        matcher = SpeedGroundTruthMatcher(args.max_time_diff, args.ambiguity_margin)
        matches = matcher.match(truths, predictions, run_id=run_id)
        matching_sensitivity = build_matching_sensitivity(
            truths,
            predictions,
            run_id=run_id,
            ambiguity_margin_s=args.ambiguity_margin,
        )
    run_dir = args.output_root / run_id
    write_evidence_run(
        run_dir,
        truth_events=truths,
        matches=matches,
        profile=profile,
        provenance=provenance,
        matching_sensitivity=matching_sensitivity,
        acceptance_policy=(
            formal_protocol.acceptance_policy if formal_protocol is not None else None
        ),
    )
    export_thesis_results(run_dir)
    if formal_protocol is not None:
        verification_errors = verify_run(
            run_dir,
            require_clean=True,
            require_final=requires_final_acceptance(formal_protocol),
            expected_policy=formal_protocol.acceptance_policy,
        )
        finalize_evidence_run(run_dir, verification_errors=verification_errors)
        if verification_errors:
            raise SystemExit("\n".join(verification_errors))
    return run_dir


def _load_observation_cache_hash(path: Path, *, formal: bool = False) -> str:
    manifest: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ValueError("observation cache manifest must be a JSON object")
    cache_hash = manifest.get("observation_cache_hash")
    if (
        not isinstance(cache_hash, str)
        or len(cache_hash) != 64
        or any(character not in "0123456789abcdef" for character in cache_hash.lower())
    ):
        raise ValueError("observation_cache_hash must be a SHA256 hex digest")
    if formal:
        errors = validate_formal_observation_cache_manifest(manifest)
        if errors:
            raise SystemExit("\n".join(errors))
    return cache_hash


def _configuration_payload(
    args: argparse.Namespace,
    profile: SpeedExperimentProfile,
) -> dict[str, object]:
    interval_mode = _interval_mode_requested(args)
    payload: dict[str, object] = {
        "profile": profile.name,
        "max_time_diff_s": None if interval_mode else args.max_time_diff,
        "ambiguity_margin_s": None if interval_mode else args.ambiguity_margin,
        "input_mode": (
            "interval_association"
            if interval_mode
            else "observation_cache"
            if args.observation_cache
            else "predictions"
        ),
        "clip": args.clip,
        "camera_id": args.camera_id,
        "line_id": None if interval_mode else args.line_id,
        "measurement_line": args.measurement_line,
        "random_seed": args.seed,
    }
    if interval_mode:
        payload["interval_aggregation"] = {
            "window": "inclusive_frame_start_frame_end",
            "validity": "physics_valid",
            "per_frame_statistic": "median_speed_kmh",
            "window_statistic": "median_of_frame_medians",
            "tracklet_scope": "tracklet_parent_connected_component",
        }
    return payload


def _interval_mode_requested(args: argparse.Namespace) -> bool:
    return bool(
        args.observation_cache is not None
        and args.association_file is not None
        and args.measurement_line is None
    )


def _has_interval_truth(truths: Sequence[SpeedGroundTruthEvent]) -> bool:
    flags = [truth.frame_start is not None for truth in truths]
    if any(flags) and not all(flags):
        raise ValueError("truth file cannot mix interval and point events")
    return bool(flags and all(flags))


def _interval_identity(
    truths: Sequence[SpeedGroundTruthEvent],
    requested_clip: str | None,
    requested_camera_id: str | None,
) -> tuple[str, str, str]:
    identities = {(truth.dataset_id, truth.clip, truth.camera_id) for truth in truths}
    if len(identities) != 1:
        raise ValueError("interval run requires exactly one dataset, clip and camera")
    dataset_id, clip, camera_id = next(iter(identities))
    if requested_clip is not None and requested_clip != clip:
        raise ValueError("--clip differs from interval truth")
    if requested_camera_id is not None and requested_camera_id != camera_id:
        raise ValueError("--camera-id differs from interval truth")
    return dataset_id, clip, camera_id


def _validate_interval_source_context(
    *,
    dataset_id: str,
    clip: str,
    camera_id: str,
    association_manifest: Mapping[str, object],
    cache_manifest: Mapping[str, object],
) -> None:
    expected = {
        "dataset_id": dataset_id,
        "clip": clip,
        "camera_id": camera_id,
    }
    if any(association_manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("association identity differs from interval truth")
    if any(cache_manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("observation cache identity differs from interval truth")
    if association_manifest.get("observation_cache_hash") != cache_manifest.get(
        "observation_cache_hash"
    ):
        raise ValueError("association observation cache hash mismatch")


if __name__ == "__main__":
    main()
