from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    ground_truth_association_manifest_path,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_truth_events_csv,
    sha256_file,
    verify_run,
)
from ops.evidence.formal import (
    FormalRunProtocol,
    requires_final_acceptance,
    validate_formal_provenance,
)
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
        elif valid_formal_configuration and interval_association:
            errors.extend(
                _verify_interval_association(
                    args.run_dir,
                    manifest,
                    args.association_file,
                    protocol.association_hash,
                )
            )
        elif (
            valid_formal_configuration
            and association_artifact_hash(args.association_file) != protocol.association_hash
        ):
            errors.append("formal association_hash differs from frozen protocol")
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
        actual_association_hash = association_artifact_hash(association_path)
        truths = load_truth_events_csv(run_dir / "truth_events.csv")
        associations = load_ground_truth_associations_csv(association_path)
        with (run_dir / "match_results.csv").open(newline="", encoding="utf-8") as handle:
            match_rows = list(csv.DictReader(handle))
    except (csv.Error, KeyError, OSError, UnicodeError, ValueError) as exc:
        return [f"formal interval association validation failed: {exc}"]

    errors: list[str] = []
    if actual_association_hash != expected_association_hash:
        errors.append("formal association_hash differs from frozen protocol")
    if sidecar["observation_cache_hash"] != run_manifest.get("observation_cache_hash"):
        errors.append("formal interval association cache hash differs from run")
    invalid_truths = [
        truth.measurement_id
        for truth in truths
        if truth.frame_start is None
        or truth.frame_end is None
        or truth.frame_end <= truth.frame_start
        or truth.anchor_bbox_xyxy is None
    ]
    if invalid_truths:
        errors.append(
            "formal interval truth requires a valid window anchor: "
            + ", ".join(invalid_truths)
        )
    crossing_fields = (
        "truth_crossing_time_s",
        "predicted_crossing_time_s",
        "time_delta_s",
    )
    if any(
        str(row.get(field_name) or "").strip()
        for row in match_rows
        for field_name in crossing_fields
    ):
        errors.append("formal interval matches cannot contain crossing times")
    if any(str(row.get("predicted_frame_index") or "").strip() for row in match_rows):
        errors.append("formal interval matches cannot contain predicted frames")
    if any(row.get("status") == "unmatched_prediction" for row in match_rows):
        errors.append("formal interval matches cannot contain unmatched predictions")
    if (run_dir / "matching_sensitivity.json").exists():
        errors.append("formal interval run cannot contain matching_sensitivity.json")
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
        validate_interval_association_coverage(truths, associations)
    except ValueError as exc:
        errors.append(f"formal interval association validation failed: {exc}")
    return errors


if __name__ == "__main__":
    main()
