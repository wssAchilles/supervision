from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType

from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from domain.speed.interval_estimation import (
    IntervalSpeedMethod,
    IntervalSpeedMethodConfig,
    MetricObservationV2,
    estimate_interval_speed,
)
from infrastructure.benchmarks.utfpr_geometry import (
    UTFPRLaneGeometry,
    load_utfpr_geometry,
)
from infrastructure.benchmarks.utfpr_metric_observations import (
    ContactPointMode,
    MetricObservationProjectionConfig,
    project_utfpr_metric_observations_v2,
)

from ops.evidence.core import (
    association_artifact_hash,
    canonical_hash,
    load_ground_truth_association_manifest,
    load_ground_truth_associations_csv,
    load_observation_cache,
    load_observation_cache_manifest,
    load_truth_events_csv,
    sha256_file,
)
from ops.evidence.publish import rename_directory_noreplace
from ops.evidence.replay import validate_interval_association_coverage

_ALLOWED_MAX_FRAME_GAPS = frozenset({15, 20})
_RECORD_SCHEMA_VERSION = 1
_ARTIFACT_SCHEMA_VERSION = 1
_RECORD_FIELDS = frozenset(
    {
        "schema_version",
        "dataset_id",
        "clip",
        "camera_id",
        "measurement_id",
        "measurement_line",
        "eligible_group",
        "class_name",
        "frame_start",
        "frame_end",
        "tracker_id",
        "association_status",
        "association_exclusion_reason",
        "observed_lane_id",
        "predicted_speed_kmh",
        "sample_count",
        "span_s",
        "frame_coverage",
        "missing_frame_count",
        "maximum_frame_gap",
        "residual_rms_m",
        "estimation_exclusion_reason",
    }
)
_MANIFEST_FIELDS = frozenset(
    {
        "schema_version",
        "dataset_id",
        "set_id",
        "split",
        "configuration_hash",
        "scalar_config",
        "source_hashes",
        "eligible_truth_count",
        "record_count",
        "projected_observation_count",
        "outside_lane_observation_count",
        "ambiguous_lane_observation_count",
        "records_sha256",
        "records_hash",
        "artifact_hash",
    }
)


class UTFPRGroundContactMode(StrEnum):
    CACHED = "cached"
    BBOX_BOTTOM = "bbox_bottom"


@dataclass(frozen=True)
class UTFPRBaseTrialConfig:
    contact_point_mode: UTFPRGroundContactMode
    method: IntervalSpeedMethod
    max_frame_gap: int

    def __post_init__(self) -> None:
        if not isinstance(self.contact_point_mode, UTFPRGroundContactMode):
            raise ValueError("contact_point_mode must be a UTFPRGroundContactMode")
        if not isinstance(self.method, IntervalSpeedMethod):
            raise ValueError("method must be an IntervalSpeedMethod")
        if self.max_frame_gap not in _ALLOWED_MAX_FRAME_GAPS:
            raise ValueError("max_frame_gap must be one of 15 or 20")

    @property
    def scalar_config(self) -> dict[str, object]:
        return {
            "contact_point_mode": self.contact_point_mode.value,
            "max_frame_gap": self.max_frame_gap,
            "method": self.method.value,
        }

    @property
    def configuration_hash(self) -> str:
        return canonical_hash(self.scalar_config)

    def projection_config(self) -> MetricObservationProjectionConfig:
        contact_mode = (
            ContactPointMode.CACHED
            if self.contact_point_mode is UTFPRGroundContactMode.CACHED
            else ContactPointMode.BBOX_INSET
        )
        return MetricObservationProjectionConfig(
            contact_point_mode=contact_mode,
            vertical_inset_ratio=0.0,
        )

    def estimation_config(self) -> IntervalSpeedMethodConfig:
        return IntervalSpeedMethodConfig(
            method=self.method,
            longitudinal_axis=(0.0, 1.0),
            min_samples=8,
            min_span_s=0.4,
            min_frame_coverage=0.5,
            max_frame_gap=self.max_frame_gap,
            huber_delta_m=0.2,
            lane_speed_scales=(),
        )


@dataclass(frozen=True)
class UTFPRTrialSourceHashes:
    bundle_manifest_sha256: str
    truth_events_sha256: str
    association_artifact_hash: str
    observation_cache_hash: str
    lanes_sha256: str
    matrix_sha256: str

    def __post_init__(self) -> None:
        for field_name in self.__dataclass_fields__:
            _require_sha256(getattr(self, field_name), field_name)

    def to_mapping(self) -> dict[str, str]:
        return {field_name: getattr(self, field_name) for field_name in self.__dataclass_fields__}

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> UTFPRTrialSourceHashes:
        expected = frozenset(cls.__dataclass_fields__)
        if set(payload) != expected:
            raise ValueError("trial source hash fields differ from schema")
        return cls(
            bundle_manifest_sha256=_required_string(
                payload,
                "bundle_manifest_sha256",
            ),
            truth_events_sha256=_required_string(payload, "truth_events_sha256"),
            association_artifact_hash=_required_string(
                payload,
                "association_artifact_hash",
            ),
            observation_cache_hash=_required_string(
                payload,
                "observation_cache_hash",
            ),
            lanes_sha256=_required_string(payload, "lanes_sha256"),
            matrix_sha256=_required_string(payload, "matrix_sha256"),
        )


@dataclass(frozen=True)
class UTFPRSet01TrialSourceSpec:
    bundle_dir: Path
    lanes_path: Path
    matrix_path: Path
    bundle_manifest_sha256: str
    lanes_sha256: str
    matrix_sha256: str

    def __post_init__(self) -> None:
        for field_name in (
            "bundle_manifest_sha256",
            "lanes_sha256",
            "matrix_sha256",
        ):
            _require_sha256(getattr(self, field_name), field_name)


@dataclass(frozen=True)
class UTFPRSet01TrialInputs:
    truths: tuple[SpeedGroundTruthEvent, ...]
    associations: tuple[GroundTruthAssociation, ...]
    observation_rows: tuple[Mapping[str, object], ...]
    lanes: tuple[UTFPRLaneGeometry, ...]
    source_hashes: UTFPRTrialSourceHashes

    def __post_init__(self) -> None:
        object.__setattr__(self, "truths", tuple(self.truths))
        object.__setattr__(self, "associations", tuple(self.associations))
        object.__setattr__(self, "observation_rows", tuple(self.observation_rows))
        object.__setattr__(self, "lanes", tuple(self.lanes))
        if not isinstance(self.source_hashes, UTFPRTrialSourceHashes):
            raise ValueError("source_hashes must be UTFPRTrialSourceHashes")


@dataclass(frozen=True)
class UTFPRBaseTrialRecord:
    dataset_id: str
    clip: str
    camera_id: str
    measurement_id: str
    measurement_line: str
    eligible_group: str
    class_name: str
    frame_start: int
    frame_end: int
    tracker_id: int | None
    association_status: AssociationStatus
    association_exclusion_reason: str | None
    observed_lane_id: str | None
    predicted_speed_kmh: float | None
    sample_count: int
    span_s: float
    frame_coverage: float
    missing_frame_count: int
    maximum_frame_gap: int
    residual_rms_m: float | None
    estimation_exclusion_reason: str | None

    def __post_init__(self) -> None:
        for field_name in (
            "dataset_id",
            "clip",
            "camera_id",
            "measurement_id",
            "measurement_line",
            "eligible_group",
            "class_name",
        ):
            if (
                not isinstance(getattr(self, field_name), str)
                or not getattr(self, field_name).strip()
            ):
                raise ValueError(f"{field_name} must be a non-empty string")
        if self.frame_start < 0 or self.frame_end < self.frame_start:
            raise ValueError("record frame interval is invalid")
        if not isinstance(self.association_status, AssociationStatus):
            raise ValueError("association_status must be an AssociationStatus")
        for field_name in (
            "sample_count",
            "missing_frame_count",
            "maximum_frame_gap",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")
        _finite_non_negative(self.span_s, "span_s")
        if not math.isfinite(self.frame_coverage) or not 0.0 <= self.frame_coverage <= 1.0:
            raise ValueError("frame_coverage must be in [0, 1]")
        for field_name in ("predicted_speed_kmh", "residual_rms_m"):
            value = getattr(self, field_name)
            if value is not None:
                _finite_non_negative(value, field_name)
        if self.association_status is AssociationStatus.ASSOCIATED:
            if self.tracker_id is None:
                raise ValueError("associated trial record requires tracker_id")
            if self.association_exclusion_reason is not None:
                raise ValueError("associated trial record must not set association exclusion")
        else:
            if self.tracker_id is not None or self.predicted_speed_kmh is not None:
                raise ValueError("non-associated trial record cannot contain a prediction")
            if not self.association_exclusion_reason:
                raise ValueError("non-associated trial record requires exclusion reason")
        if (self.predicted_speed_kmh is None) == (self.estimation_exclusion_reason is None):
            if self.association_status is AssociationStatus.ASSOCIATED:
                raise ValueError(
                    "associated trial record requires exactly one prediction "
                    "or estimation exclusion"
                )
        if self.association_status is not AssociationStatus.ASSOCIATED:
            if self.estimation_exclusion_reason is not None:
                raise ValueError("non-associated trial record cannot set estimation exclusion")

    def to_mapping(self) -> dict[str, object]:
        return {
            "schema_version": _RECORD_SCHEMA_VERSION,
            "dataset_id": self.dataset_id,
            "clip": self.clip,
            "camera_id": self.camera_id,
            "measurement_id": self.measurement_id,
            "measurement_line": self.measurement_line,
            "eligible_group": self.eligible_group,
            "class_name": self.class_name,
            "frame_start": self.frame_start,
            "frame_end": self.frame_end,
            "tracker_id": self.tracker_id,
            "association_status": self.association_status.value,
            "association_exclusion_reason": self.association_exclusion_reason,
            "observed_lane_id": self.observed_lane_id,
            "predicted_speed_kmh": self.predicted_speed_kmh,
            "sample_count": self.sample_count,
            "span_s": self.span_s,
            "frame_coverage": self.frame_coverage,
            "missing_frame_count": self.missing_frame_count,
            "maximum_frame_gap": self.maximum_frame_gap,
            "residual_rms_m": self.residual_rms_m,
            "estimation_exclusion_reason": self.estimation_exclusion_reason,
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, object]) -> UTFPRBaseTrialRecord:
        if set(payload) != _RECORD_FIELDS:
            raise ValueError("base trial record fields differ from schema version 1")
        if payload.get("schema_version") != _RECORD_SCHEMA_VERSION:
            raise ValueError("unsupported base trial record schema_version")
        return cls(
            dataset_id=_required_string(payload, "dataset_id"),
            clip=_required_string(payload, "clip"),
            camera_id=_required_string(payload, "camera_id"),
            measurement_id=_required_string(payload, "measurement_id"),
            measurement_line=_required_string(payload, "measurement_line"),
            eligible_group=_required_string(payload, "eligible_group"),
            class_name=_required_string(payload, "class_name"),
            frame_start=_required_non_negative_int(payload, "frame_start"),
            frame_end=_required_non_negative_int(payload, "frame_end"),
            tracker_id=_optional_non_negative_int(payload, "tracker_id"),
            association_status=AssociationStatus(_required_string(payload, "association_status")),
            association_exclusion_reason=_optional_string(
                payload,
                "association_exclusion_reason",
            ),
            observed_lane_id=_optional_string(payload, "observed_lane_id"),
            predicted_speed_kmh=_optional_non_negative_float(
                payload,
                "predicted_speed_kmh",
            ),
            sample_count=_required_non_negative_int(payload, "sample_count"),
            span_s=_required_non_negative_float(payload, "span_s"),
            frame_coverage=_required_non_negative_float(payload, "frame_coverage"),
            missing_frame_count=_required_non_negative_int(
                payload,
                "missing_frame_count",
            ),
            maximum_frame_gap=_required_non_negative_int(
                payload,
                "maximum_frame_gap",
            ),
            residual_rms_m=_optional_non_negative_float(payload, "residual_rms_m"),
            estimation_exclusion_reason=_optional_string(
                payload,
                "estimation_exclusion_reason",
            ),
        )


@dataclass(frozen=True)
class UTFPRBaseTrialBuild:
    config: UTFPRBaseTrialConfig
    source_hashes: UTFPRTrialSourceHashes
    records: tuple[UTFPRBaseTrialRecord, ...]
    projected_observation_count: int
    outside_lane_observation_count: int
    ambiguous_lane_observation_count: int

    @property
    def records_hash(self) -> str:
        return canonical_hash([record.to_mapping() for record in self.records])


@dataclass(frozen=True)
class UTFPRBaseTrialArtifact:
    records: tuple[UTFPRBaseTrialRecord, ...]
    manifest: Mapping[str, object]


def load_set01_trial_inputs(spec: UTFPRSet01TrialSourceSpec) -> UTFPRSet01TrialInputs:
    if not isinstance(spec, UTFPRSet01TrialSourceSpec):
        raise TypeError("spec must be UTFPRSet01TrialSourceSpec")
    if spec.bundle_dir.is_symlink() or not spec.bundle_dir.is_dir():
        raise ValueError("Set01 trial bundle must be a regular directory")
    manifest_path = spec.bundle_dir / "bundle_manifest.json"
    _require_regular_file(manifest_path, "bundle manifest")
    if sha256_file(manifest_path) != spec.bundle_manifest_sha256:
        raise ValueError("bundle manifest SHA256 differs from source specification")
    manifest = _read_json_object(manifest_path)
    for field_name, expected in (
        ("schema_version", 1),
        ("dataset_id", "utfpr"),
        ("set_id", "Set01"),
        ("split", "dev"),
        ("metric_speed_admitted", False),
        ("pilot_only", True),
    ):
        if manifest.get(field_name) != expected:
            raise ValueError(f"Set01 bundle {field_name} differs from trial contract")
    for field_name, expected in (
        ("truth_events_path", "truth_events.csv"),
        ("association_path", "associations.csv"),
        ("observation_cache_path", "observation_cache"),
    ):
        if manifest.get(field_name) != expected:
            raise ValueError(f"Set01 bundle {field_name} differs from canonical path")

    truth_path = spec.bundle_dir / "truth_events.csv"
    association_path = spec.bundle_dir / "associations.csv"
    cache_dir = spec.bundle_dir / "observation_cache"
    _require_regular_file(truth_path, "truth events")
    if cache_dir.is_symlink() or not cache_dir.is_dir():
        raise ValueError("observation cache must be a regular directory")
    _require_regular_file(
        cache_dir / "cache_manifest.json",
        "observation cache manifest",
    )
    _require_regular_file(
        cache_dir / "observations.jsonl",
        "observation cache rows",
    )
    truth_hash = sha256_file(truth_path)
    if truth_hash != _require_manifest_hash(manifest, "truth_events_sha256"):
        raise ValueError("truth events SHA256 differs from bundle manifest")
    actual_association_hash = association_artifact_hash(association_path)
    if actual_association_hash != _require_manifest_hash(
        manifest,
        "association_artifact_hash",
    ):
        raise ValueError("association artifact hash differs from bundle manifest")
    observation_rows, observation_hash = load_observation_cache(cache_dir)
    if observation_hash != _require_manifest_hash(manifest, "observation_cache_hash"):
        raise ValueError("observation cache hash differs from bundle manifest")

    truths = tuple(load_truth_events_csv(truth_path))
    associations = tuple(load_ground_truth_associations_csv(association_path))
    expected_truth_count = manifest.get("eligible_truth_count")
    if isinstance(expected_truth_count, bool) or not isinstance(expected_truth_count, int):
        raise ValueError("eligible truth count must be an integer")
    if len(truths) != expected_truth_count:
        raise ValueError("eligible truth count differs from bundle manifest")
    validate_interval_association_coverage(truths, associations)

    association_manifest = load_ground_truth_association_manifest(association_path)
    cache_manifest = load_observation_cache_manifest(cache_dir)
    identity: dict[str, object] = {
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "camera_id": manifest.get("camera_id"),
        "clip": manifest.get("clip"),
    }
    for field_name, identity_value in identity.items():
        if cache_manifest.get(field_name) != identity_value:
            raise ValueError(f"observation cache {field_name} differs from bundle")
    for field_name in ("dataset_id", "camera_id", "clip"):
        if association_manifest.get(field_name) != identity[field_name]:
            raise ValueError(f"association manifest {field_name} differs from bundle")
    if association_manifest.get("observation_cache_hash") != observation_hash:
        raise ValueError("association manifest is not bound to observation cache")

    _require_regular_file(spec.lanes_path, "UTFPR lanes geometry")
    _require_regular_file(spec.matrix_path, "UTFPR matrix geometry")
    if sha256_file(spec.lanes_path) != spec.lanes_sha256:
        raise ValueError("lanes SHA256 differs from source specification")
    if sha256_file(spec.matrix_path) != spec.matrix_sha256:
        raise ValueError("matrix SHA256 differs from source specification")
    lanes = load_utfpr_geometry(spec.lanes_path, spec.matrix_path)
    source_hashes = UTFPRTrialSourceHashes(
        bundle_manifest_sha256=spec.bundle_manifest_sha256,
        truth_events_sha256=truth_hash,
        association_artifact_hash=actual_association_hash,
        observation_cache_hash=observation_hash,
        lanes_sha256=spec.lanes_sha256,
        matrix_sha256=spec.matrix_sha256,
    )
    return UTFPRSet01TrialInputs(
        truths=truths,
        associations=associations,
        observation_rows=tuple(observation_rows),
        lanes=lanes,
        source_hashes=source_hashes,
    )


def build_set01_base_trial(
    inputs: UTFPRSet01TrialInputs,
    config: UTFPRBaseTrialConfig,
) -> UTFPRBaseTrialBuild:
    if not isinstance(inputs, UTFPRSet01TrialInputs):
        raise TypeError("inputs must be UTFPRSet01TrialInputs")
    if not isinstance(config, UTFPRBaseTrialConfig):
        raise TypeError("config must be UTFPRBaseTrialConfig")
    truths = tuple(sorted(inputs.truths, key=_truth_key))
    _validate_set01_truths(truths)
    associations = validate_interval_association_coverage(truths, inputs.associations)
    projection = project_utfpr_metric_observations_v2(
        inputs.observation_rows,
        inputs.lanes,
        config.projection_config(),
    )
    by_tracker: dict[int, list[MetricObservationV2]] = defaultdict(list)
    for observation in projection.observations:
        by_tracker[observation.tracker_id].append(observation)

    records: list[UTFPRBaseTrialRecord] = []
    estimation_config = config.estimation_config()
    for truth in truths:
        frame_start, frame_end, eligible_group = _truth_window(truth)
        association = associations[_truth_key(truth)]
        if association.status is not AssociationStatus.ASSOCIATED:
            records.append(_association_excluded_record(truth, association))
            continue
        tracker_id = association.tracker_id
        if tracker_id is None:
            raise ValueError("associated truth is missing tracker_id")
        tracker_observations = by_tracker.get(tracker_id, [])
        window_observations = tuple(
            observation
            for observation in tracker_observations
            if frame_start <= observation.frame_index <= frame_end
        )
        lane_ids = {
            observation.lane_id
            for observation in window_observations
            if observation.lane_id is not None
        }
        observed_lane_id = next(iter(lane_ids)) if len(lane_ids) == 1 else None
        estimate = estimate_interval_speed(
            tracker_observations,
            frame_start=frame_start,
            frame_end=frame_end,
            tracker_ids=(tracker_id,),
            component_id=tracker_id,
            config=estimation_config,
        )
        records.append(
            UTFPRBaseTrialRecord(
                dataset_id=truth.dataset_id,
                clip=truth.clip,
                camera_id=truth.camera_id,
                measurement_id=truth.measurement_id,
                measurement_line=truth.measurement_line,
                eligible_group=eligible_group,
                class_name=truth.class_name,
                frame_start=frame_start,
                frame_end=frame_end,
                tracker_id=tracker_id,
                association_status=association.status,
                association_exclusion_reason=None,
                observed_lane_id=observed_lane_id,
                predicted_speed_kmh=estimate.predicted_speed_kmh,
                sample_count=estimate.sample_count,
                span_s=estimate.span_s,
                frame_coverage=estimate.frame_coverage,
                missing_frame_count=estimate.missing_frame_count,
                maximum_frame_gap=estimate.maximum_frame_gap,
                residual_rms_m=estimate.residual_rms_m,
                estimation_exclusion_reason=(
                    estimate.exclusion_reason.value
                    if estimate.exclusion_reason is not None
                    else None
                ),
            )
        )
    return UTFPRBaseTrialBuild(
        config=config,
        source_hashes=inputs.source_hashes,
        records=tuple(records),
        projected_observation_count=projection.projected_count,
        outside_lane_observation_count=projection.outside_lane_count,
        ambiguous_lane_observation_count=projection.ambiguous_lane_count,
    )


def write_base_trial_artifact(output_dir: Path, build: UTFPRBaseTrialBuild) -> str:
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.",
            dir=output_dir.parent,
        )
    )
    try:
        record_mappings = [record.to_mapping() for record in build.records]
        record_bytes = b"".join(
            (
                json.dumps(
                    row,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=True,
                )
                + "\n"
            ).encode("utf-8")
            for row in record_mappings
        )
        records_sha256 = hashlib.sha256(record_bytes).hexdigest()
        (temporary / "records.jsonl").write_bytes(record_bytes)
        manifest_without_hash = _manifest_without_artifact_hash(
            build,
            records_sha256=records_sha256,
        )
        artifact_hash = canonical_hash(manifest_without_hash)
        _write_json(
            temporary / "manifest.json",
            {**manifest_without_hash, "artifact_hash": artifact_hash},
        )
        rename_directory_noreplace(temporary, output_dir)
        return artifact_hash
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def load_base_trial_artifact(output_dir: Path) -> UTFPRBaseTrialArtifact:
    if output_dir.is_symlink() or not output_dir.is_dir():
        raise ValueError("base trial artifact must be a regular directory")
    manifest_path = output_dir / "manifest.json"
    records_path = output_dir / "records.jsonl"
    _require_regular_file(manifest_path, "base trial manifest")
    _require_regular_file(records_path, "base trial records")
    manifest = _read_json_object(manifest_path)
    if set(manifest) != _MANIFEST_FIELDS:
        raise ValueError("base trial manifest fields differ from schema version 1")
    if manifest.get("schema_version") != _ARTIFACT_SCHEMA_VERSION:
        raise ValueError("unsupported base trial artifact schema_version")
    records_bytes = records_path.read_bytes()
    if hashlib.sha256(records_bytes).hexdigest() != _require_manifest_hash(
        manifest,
        "records_sha256",
    ):
        raise ValueError("base trial records SHA256 mismatch")
    records = tuple(
        UTFPRBaseTrialRecord.from_mapping(_json_object(line, "base trial record"))
        for line in records_bytes.decode("utf-8").splitlines()
        if line.strip()
    )
    if len(records) != manifest.get("record_count"):
        raise ValueError("base trial record count mismatch")
    records_hash = canonical_hash([record.to_mapping() for record in records])
    if records_hash != _require_manifest_hash(manifest, "records_hash"):
        raise ValueError("base trial records hash mismatch")
    source_payload = manifest.get("source_hashes")
    scalar_payload = manifest.get("scalar_config")
    if not isinstance(source_payload, Mapping) or not isinstance(scalar_payload, Mapping):
        raise ValueError("base trial manifest mappings are invalid")
    UTFPRTrialSourceHashes.from_mapping(source_payload)
    config = _config_from_scalar_mapping(scalar_payload)
    if config.configuration_hash != _require_manifest_hash(manifest, "configuration_hash"):
        raise ValueError("base trial configuration hash mismatch")
    artifact_hash = _require_manifest_hash(manifest, "artifact_hash")
    without_hash = dict(manifest)
    without_hash.pop("artifact_hash")
    if canonical_hash(without_hash) != artifact_hash:
        raise ValueError("base trial artifact hash mismatch")
    return UTFPRBaseTrialArtifact(
        records=records,
        manifest=MappingProxyType(dict(manifest)),
    )


def _association_excluded_record(
    truth: SpeedGroundTruthEvent,
    association: GroundTruthAssociation,
) -> UTFPRBaseTrialRecord:
    frame_start, frame_end, eligible_group = _truth_window(truth)
    expected_frames = frame_end - frame_start + 1
    return UTFPRBaseTrialRecord(
        dataset_id=truth.dataset_id,
        clip=truth.clip,
        camera_id=truth.camera_id,
        measurement_id=truth.measurement_id,
        measurement_line=truth.measurement_line,
        eligible_group=eligible_group,
        class_name=truth.class_name,
        frame_start=frame_start,
        frame_end=frame_end,
        tracker_id=None,
        association_status=association.status,
        association_exclusion_reason=association.exclusion_reason,
        observed_lane_id=None,
        predicted_speed_kmh=None,
        sample_count=0,
        span_s=0.0,
        frame_coverage=0.0,
        missing_frame_count=expected_frames,
        maximum_frame_gap=expected_frames,
        residual_rms_m=None,
        estimation_exclusion_reason=None,
    )


def _validate_set01_truths(truths: tuple[SpeedGroundTruthEvent, ...]) -> None:
    if not truths:
        raise ValueError("Set01 trial requires eligible truth events")
    for truth in truths:
        if (
            truth.dataset_id != "utfpr"
            or truth.eligible_group != "Set01"
            or truth.measurement_line != "utfpr_annotation_window"
            or truth.source != "utfpr_inductive_loop"
        ):
            raise ValueError("truth event differs from the UTFPR Set01 eligible contract")
        if truth.frame_start is None or truth.frame_end is None:
            raise ValueError("UTFPR Set01 truth requires a physical frame interval")


def _truth_key(truth: SpeedGroundTruthEvent) -> tuple[str, str, str, str]:
    return (truth.dataset_id, truth.clip, truth.camera_id, truth.measurement_id)


def _truth_window(truth: SpeedGroundTruthEvent) -> tuple[int, int, str]:
    frame_start = truth.frame_start
    frame_end = truth.frame_end
    eligible_group = truth.eligible_group
    if frame_start is None or frame_end is None or eligible_group is None:
        raise ValueError("UTFPR Set01 truth requires interval and eligible_group")
    return frame_start, frame_end, eligible_group


def _manifest_without_artifact_hash(
    build: UTFPRBaseTrialBuild,
    *,
    records_sha256: str,
) -> dict[str, object]:
    return {
        "schema_version": _ARTIFACT_SCHEMA_VERSION,
        "dataset_id": "utfpr",
        "set_id": "Set01",
        "split": "dev",
        "configuration_hash": build.config.configuration_hash,
        "scalar_config": build.config.scalar_config,
        "source_hashes": build.source_hashes.to_mapping(),
        "eligible_truth_count": len(build.records),
        "record_count": len(build.records),
        "projected_observation_count": build.projected_observation_count,
        "outside_lane_observation_count": build.outside_lane_observation_count,
        "ambiguous_lane_observation_count": build.ambiguous_lane_observation_count,
        "records_sha256": records_sha256,
        "records_hash": build.records_hash,
    }


def _config_from_scalar_mapping(payload: Mapping[str, object]) -> UTFPRBaseTrialConfig:
    expected = {"contact_point_mode", "max_frame_gap", "method"}
    if set(payload) != expected:
        raise ValueError("base trial scalar config fields differ from schema")
    return UTFPRBaseTrialConfig(
        contact_point_mode=UTFPRGroundContactMode(_required_string(payload, "contact_point_mode")),
        method=IntervalSpeedMethod(_required_string(payload, "method")),
        max_frame_gap=_required_non_negative_int(payload, "max_frame_gap"),
    )


def _read_json_object(path: Path) -> dict[str, object]:
    return _json_object(path.read_text(encoding="utf-8"), path.name)


def _json_object(source: str, label: str) -> dict[str, object]:
    try:
        payload = json.loads(source)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _require_regular_file(path: Path, label: str) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} must be a regular file")


def _require_manifest_hash(payload: Mapping[str, object], field_name: str) -> str:
    value = _required_string(payload, field_name)
    _require_sha256(value, field_name)
    return value


def _require_sha256(value: object, field_name: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field_name} must be a lowercase SHA256 digest")


def _required_string(payload: Mapping[str, object], field_name: str) -> str:
    value = payload.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _optional_string(payload: Mapping[str, object], field_name: str) -> str | None:
    value = payload.get(field_name)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be null or a non-empty string")
    return value


def _required_non_negative_int(payload: Mapping[str, object], field_name: str) -> int:
    value = payload.get(field_name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _optional_non_negative_int(
    payload: Mapping[str, object],
    field_name: str,
) -> int | None:
    value = payload.get(field_name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be null or a non-negative integer")
    return value


def _required_non_negative_float(
    payload: Mapping[str, object],
    field_name: str,
) -> float:
    return _finite_non_negative(payload.get(field_name), field_name)


def _optional_non_negative_float(
    payload: Mapping[str, object],
    field_name: str,
) -> float | None:
    value = payload.get(field_name)
    if value is None:
        return None
    return _finite_non_negative(value, field_name)


def _finite_non_negative(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(f"{field_name} must be finite and non-negative")
    return float(value)
