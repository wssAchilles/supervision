from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    MatchStatus,
    SpeedGroundTruthEvent,
    SpeedGroundTruthMatch,
)

from ops.evidence.core import (
    ExpectedIntervalCalibration,
    association_artifact_hash,
    canonical_hash,
    ground_truth_association_manifest_path,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_match_results_csv,
    load_truth_events_csv,
    manifest_has_formal_state,
    sha256_file,
    verify_run,
)
from ops.evidence.formal import (
    FormalRunProtocol,
    requires_final_acceptance,
    validate_formal_provenance,
)
from ops.evidence.frozen_run_index import FrozenRunIndex
from ops.evidence.replay import validate_interval_association_coverage

_FORMAL_ANCHOR_ERROR = (
    "formal run verification requires --formal-protocol, "
    "--association-file and --statistical-protocol"
)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verify evidence hashes and final-run policy")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--require-clean", action="store_true")
    parser.add_argument("--require-final", action="store_true")
    parser.add_argument("--require-formal", action="store_true")
    parser.add_argument("--formal-protocol", type=Path)
    parser.add_argument("--association-file", type=Path)
    parser.add_argument("--statistical-protocol", type=Path)
    parser.add_argument("--frozen-run-index", type=Path)
    parser.add_argument("--profile")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeError):
        manifest = {}
    if not isinstance(manifest, dict):
        manifest = {}
    formal_state = manifest_has_formal_state(manifest)
    frozen_anchor_requested = args.frozen_run_index is not None or args.profile is not None
    anchor_paths = (
        args.formal_protocol,
        args.association_file,
        args.statistical_protocol,
        args.frozen_run_index,
    )
    requires_formal_anchors = args.require_formal or formal_state or any(
        path is not None for path in anchor_paths
    )
    if requires_formal_anchors and (
        args.formal_protocol is None or args.association_file is None
    ):
        raise SystemExit(_FORMAL_ANCHOR_ERROR)
    if frozen_anchor_requested:
        if args.frozen_run_index is None or args.profile is None:
            raise SystemExit(
                "frozen interval verification requires --frozen-run-index and --profile"
            )
        if args.statistical_protocol is not None:
            raise SystemExit(
                "frozen interval verification cannot use --statistical-protocol"
            )
    elif requires_formal_anchors and args.statistical_protocol is None:
        raise SystemExit(_FORMAL_ANCHOR_ERROR)
    protocol = (
        FormalRunProtocol.from_yaml(args.formal_protocol)
        if args.formal_protocol is not None
        else None
    )
    expected_interval_calibration = None
    if args.frozen_run_index is not None:
        assert args.profile is not None
        assert protocol is not None
        frozen_index = FrozenRunIndex.from_yaml(args.frozen_run_index)
        if frozen_index.contract_sha256 != protocol.statistical_protocol_hash:
            raise SystemExit("frozen run index differs from formal statistical protocol")
        try:
            frozen_profile = frozen_index.profiles[args.profile]
        except KeyError as exc:
            raise SystemExit(f"frozen run index has no profile: {args.profile}") from exc
        expected_interval_calibration = ExpectedIntervalCalibration(
            profile=args.profile,
            frozen_contract_sha256=frozen_index.contract_sha256,
            frozen_source_hash=frozen_index.source_hash,
            frozen_profile=frozen_profile,
        )
    errors = verify_run(
        args.run_dir,
        require_clean=args.require_clean,
        require_final=args.require_final
        or (protocol is not None and requires_final_acceptance(protocol)),
        require_formal=requires_formal_anchors,
        expected_policy=protocol.acceptance_policy if protocol is not None else None,
        expected_interval_calibration=expected_interval_calibration,
    )
    interval_association = False
    valid_formal_configuration = False
    if protocol is not None:
        configuration = manifest.get("configuration")
        if not isinstance(configuration, Mapping):
            errors.append("formal run requires configuration mapping")
        elif manifest.get("configuration_hash") != canonical_hash(configuration):
            errors.append("formal configuration_hash differs from configuration body")
        else:
            valid_formal_configuration = True
            interval_association = configuration.get("input_mode") == "interval_association"
    if formal_state:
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
        elif valid_formal_configuration and interval_association:
            errors.extend(
                _verify_interval_association(
                    args.run_dir,
                    manifest,
                    args.association_file,
                    protocol.association_hash,
                )
            )
        elif valid_formal_configuration:
            try:
                load_ground_truth_association_manifest(args.association_file)
                actual_association_hash = association_artifact_hash(args.association_file)
            except (OSError, UnicodeError, ValueError) as exc:
                errors.append(f"formal association artifact invalid: {exc}")
            else:
                if actual_association_hash != protocol.association_hash:
                    errors.append("formal association_hash differs from frozen protocol")
        if args.statistical_protocol is not None:
            if not args.statistical_protocol.is_file():
                errors.append("formal run requires an existing statistical protocol file")
            elif sha256_file(args.statistical_protocol) != protocol.statistical_protocol_hash:
                errors.append("formal statistical_protocol_hash differs from frozen protocol")
    if errors:
        raise SystemExit("\n".join(errors))
    print("evidence run verified")


def _verify_interval_association(
    run_dir: Path,
    run_manifest: Mapping[str, object],
    association_path: Path,
    expected_association_hash: str | None,
) -> list[str]:
    sidecar_path = ground_truth_association_manifest_path(association_path)
    if not sidecar_path.is_file():
        return ["formal interval run requires association manifest"]
    try:
        sidecar = load_ground_truth_association_manifest(association_path)
        truths = load_truth_events_csv(run_dir / "truth_events.csv")
        associations = load_ground_truth_associations_csv(association_path)
        matches = load_match_results_csv(run_dir / "match_results.csv")
        actual_association_hash = association_artifact_hash(association_path)
    except (KeyError, OSError, UnicodeError, ValueError) as exc:
        return [f"formal interval association validation failed: {exc}"]

    errors: list[str] = []
    if actual_association_hash != expected_association_hash:
        errors.append("formal association_hash differs from frozen protocol")
    if sidecar["observation_cache_hash"] != run_manifest.get("observation_cache_hash"):
        errors.append("formal interval association cache hash differs from run")
    identities = {(truth.dataset_id, truth.clip, truth.camera_id) for truth in truths}
    if len(identities) != 1:
        errors.append("formal interval truth requires exactly one dataset, clip and camera")
    elif next(iter(identities)) != (
        sidecar["dataset_id"],
        sidecar["clip"],
        sidecar["camera_id"],
    ):
        errors.append("formal interval association identity differs from truth")
    try:
        association_by_key = validate_interval_association_coverage(truths, associations)
    except ValueError as exc:
        errors.append(f"formal interval association validation failed: {exc}")
    else:
        errors.extend(
            _verify_interval_match_associations(
                truths,
                association_by_key,
                matches,
            )
        )
    return errors


def _verify_interval_match_associations(
    truths: Sequence[SpeedGroundTruthEvent],
    association_by_key: Mapping[tuple[str, str, str, str], GroundTruthAssociation],
    matches: Sequence[SpeedGroundTruthMatch],
) -> list[str]:
    truth_keys = {(truth.clip, truth.camera_id, truth.measurement_id) for truth in truths}
    match_keys = [(match.clip, match.camera_id, match.measurement_id) for match in matches]
    match_counts = Counter(match_keys)
    expected_status = {
        AssociationStatus.ASSOCIATED: MatchStatus.MATCHED,
        AssociationStatus.AMBIGUOUS: MatchStatus.AMBIGUOUS,
        AssociationStatus.UNMATCHED: MatchStatus.UNMATCHED_TRUTH,
    }
    errors: list[str] = []
    if any(count > 1 for count in match_counts.values()):
        errors.append("formal interval match_results.csv has duplicate match measurement_id")
    if truth_keys - set(match_keys):
        errors.append("formal interval match_results.csv is missing truth rows")
    if set(match_keys) - truth_keys:
        errors.append("formal interval match_results.csv has unknown truth rows")
    match_by_key = {
        key: match
        for key, match in zip(match_keys, matches, strict=True)
        if match_counts[key] == 1 and key in truth_keys
    }
    for truth in truths:
        match = match_by_key.get((truth.clip, truth.camera_id, truth.measurement_id))
        if match is None:
            continue
        association = association_by_key[
            (truth.dataset_id, truth.clip, truth.camera_id, truth.measurement_id)
        ]
        if match.status is not expected_status[association.status]:
            errors.append("formal interval match status differs from frozen association")
        if match.tracker_id != association.tracker_id:
            errors.append("formal interval match tracker differs from frozen association")
    return errors


if __name__ == "__main__":
    main()
