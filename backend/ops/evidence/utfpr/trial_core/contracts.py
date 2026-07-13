from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum, StrEnum
from pathlib import Path
from types import MappingProxyType

import numpy as np
from domain.speed.evidence import (
    AssociationStatus,
    GroundTruthAssociation,
    SpeedGroundTruthEvent,
)
from domain.speed.interval_estimation import IntervalSpeedMethod, IntervalSpeedMethodConfig
from infrastructure.benchmarks.utfpr_geometry import UTFPRLaneGeometry
from infrastructure.benchmarks.utfpr_metric_observations import (
    ContactPointMode,
    MetricObservationProjectionConfig,
)

from ops.evidence.core import canonical_hash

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
_INPUT_TOKEN = object()


class _FrozenList(list[object]):
    def _immutable(self, *_args: object, **_kwargs: object) -> None:
        raise TypeError("loaded observation values are immutable")

    __setitem__ = _immutable  # type: ignore[assignment]
    __delitem__ = _immutable  # type: ignore[assignment]
    __iadd__ = _immutable  # type: ignore[assignment]
    __imul__ = _immutable  # type: ignore[assignment]
    append = _immutable  # type: ignore[assignment]
    clear = _immutable  # type: ignore[assignment]
    extend = _immutable  # type: ignore[assignment]
    insert = _immutable  # type: ignore[assignment]
    pop = _immutable  # type: ignore[assignment]
    remove = _immutable  # type: ignore[assignment]
    reverse = _immutable  # type: ignore[assignment]
    sort = _immutable  # type: ignore[assignment]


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
        projection = self.projection_config()
        estimation = self.estimation_config()
        return {
            "base_sigma_ratio": projection.base_sigma_ratio,
            "contact_point_mode": self.contact_point_mode.value,
            "huber_delta_m": estimation.huber_delta_m,
            "lane_speed_scales": [list(item) for item in estimation.lane_speed_scales],
            "longitudinal_axis": list(estimation.longitudinal_axis),
            "max_frame_gap": estimation.max_frame_gap,
            "method": estimation.method.value,
            "min_frame_coverage": estimation.min_frame_coverage,
            "min_samples": estimation.min_samples,
            "min_span_s": estimation.min_span_s,
            "minimum_sigma_px": projection.minimum_sigma_px,
            "projection_contact_point_mode": projection.contact_point_mode.value,
            "vertical_inset_ratio": projection.vertical_inset_ratio,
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
            base_sigma_ratio=0.025,
            minimum_sigma_px=1.0,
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
            bundle_manifest_sha256=_required_string(payload, "bundle_manifest_sha256"),
            truth_events_sha256=_required_string(payload, "truth_events_sha256"),
            association_artifact_hash=_required_string(
                payload,
                "association_artifact_hash",
            ),
            observation_cache_hash=_required_string(payload, "observation_cache_hash"),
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
        for field_name in ("bundle_dir", "lanes_path", "matrix_path"):
            if not isinstance(getattr(self, field_name), Path):
                raise ValueError(f"{field_name} must be a Path")
        for field_name in (
            "bundle_manifest_sha256",
            "lanes_sha256",
            "matrix_sha256",
        ):
            _require_sha256(getattr(self, field_name), field_name)


@dataclass(frozen=True, init=False)
class UTFPRSet01TrialInputs:
    truths: tuple[SpeedGroundTruthEvent, ...]
    associations: tuple[GroundTruthAssociation, ...]
    observation_rows: tuple[Mapping[str, object], ...]
    lanes: tuple[UTFPRLaneGeometry, ...]
    source_hashes: UTFPRTrialSourceHashes
    _provenance_hash: str

    def __init__(self, token: object | None = None) -> None:
        if token is not _INPUT_TOKEN:
            raise TypeError("UTFPRSet01TrialInputs can only be created by load_set01_trial_inputs")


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
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        frame_start = _non_negative_int_value(self.frame_start, "frame_start")
        frame_end = _non_negative_int_value(self.frame_end, "frame_end")
        if frame_end < frame_start:
            raise ValueError("frame_end must be greater than or equal to frame_start")
        _optional_non_negative_int_value(self.tracker_id, "tracker_id")
        if not isinstance(self.association_status, AssociationStatus):
            raise ValueError("association_status must be an AssociationStatus")
        for field_name in ("sample_count", "missing_frame_count", "maximum_frame_gap"):
            _non_negative_int_value(getattr(self, field_name), field_name)
        _finite_non_negative(self.span_s, "span_s")
        frame_coverage = _finite_non_negative(self.frame_coverage, "frame_coverage")
        if frame_coverage > 1.0:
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
        if (
            self.association_status is not AssociationStatus.ASSOCIATED
            and self.estimation_exclusion_reason is not None
        ):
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
            missing_frame_count=_required_non_negative_int(payload, "missing_frame_count"),
            maximum_frame_gap=_required_non_negative_int(payload, "maximum_frame_gap"),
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

    def __post_init__(self) -> None:
        if not isinstance(self.config, UTFPRBaseTrialConfig):
            raise ValueError("config must be UTFPRBaseTrialConfig")
        if not isinstance(self.source_hashes, UTFPRTrialSourceHashes):
            raise ValueError("source_hashes must be UTFPRTrialSourceHashes")
        object.__setattr__(self, "records", tuple(self.records))
        _validate_trial_records(self.records)
        for field_name in (
            "projected_observation_count",
            "outside_lane_observation_count",
            "ambiguous_lane_observation_count",
        ):
            _non_negative_int_value(getattr(self, field_name), field_name)

    @property
    def records_hash(self) -> str:
        return canonical_hash([record.to_mapping() for record in self.records])


@dataclass(frozen=True)
class UTFPRBaseTrialArtifact:
    records: tuple[UTFPRBaseTrialRecord, ...]
    manifest: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "records", tuple(self.records))
        object.__setattr__(self, "manifest", _freeze_mapping(self.manifest))


def _create_loaded_inputs(
    *,
    truths: tuple[SpeedGroundTruthEvent, ...],
    associations: tuple[GroundTruthAssociation, ...],
    observation_rows: tuple[Mapping[str, object], ...],
    lanes: tuple[UTFPRLaneGeometry, ...],
    source_hashes: UTFPRTrialSourceHashes,
) -> UTFPRSet01TrialInputs:
    inputs = UTFPRSet01TrialInputs(_INPUT_TOKEN)
    object.__setattr__(inputs, "truths", tuple(truths))
    object.__setattr__(inputs, "associations", tuple(associations))
    object.__setattr__(
        inputs,
        "observation_rows",
        tuple(_freeze_mapping(row) for row in observation_rows),
    )
    object.__setattr__(inputs, "lanes", tuple(_freeze_lane(lane) for lane in lanes))
    object.__setattr__(inputs, "source_hashes", source_hashes)
    object.__setattr__(inputs, "_provenance_hash", _input_provenance_hash(inputs))
    return inputs


def _validate_input_provenance(inputs: UTFPRSet01TrialInputs) -> None:
    try:
        actual = _input_provenance_hash(inputs)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("Set01 trial input provenance is invalid") from exc
    if actual != inputs._provenance_hash:
        raise ValueError("Set01 trial input provenance mismatch")


def _input_provenance_hash(inputs: UTFPRSet01TrialInputs) -> str:
    return canonical_hash(
        {
            "associations": [_association_mapping(item) for item in inputs.associations],
            "lanes": [_lane_mapping(item) for item in inputs.lanes],
            "observation_rows": [_json_value(item) for item in inputs.observation_rows],
            "source_hashes": inputs.source_hashes.to_mapping(),
            "truths": [_truth_mapping(item) for item in inputs.truths],
        }
    )


def _truth_mapping(truth: SpeedGroundTruthEvent) -> dict[str, object]:
    if not isinstance(truth, SpeedGroundTruthEvent):
        raise ValueError("truths must contain SpeedGroundTruthEvent values")
    return {field.name: _json_value(getattr(truth, field.name)) for field in fields(truth)}


def _association_mapping(association: GroundTruthAssociation) -> dict[str, object]:
    if not isinstance(association, GroundTruthAssociation):
        raise ValueError("associations must contain GroundTruthAssociation values")
    return {
        field.name: _json_value(getattr(association, field.name)) for field in fields(association)
    }


def _lane_mapping(lane: UTFPRLaneGeometry) -> dict[str, object]:
    if not isinstance(lane, UTFPRLaneGeometry):
        raise ValueError("lanes must contain UTFPRLaneGeometry values")
    return {
        "image_to_ipm_metric": lane.image_to_ipm_metric.tolist(),
        "image_to_ipm_px": lane.image_to_ipm_px.tolist(),
        "lane_id": lane.lane_id,
        "lane_polygon_px": _json_value(lane.lane_polygon_px),
        "measure_polygon_px": _json_value(lane.measure_polygon_px),
    }


def _freeze_lane(lane: UTFPRLaneGeometry) -> UTFPRLaneGeometry:
    if not isinstance(lane, UTFPRLaneGeometry):
        raise ValueError("lanes must contain UTFPRLaneGeometry values")
    return UTFPRLaneGeometry(
        lane_id=lane.lane_id,
        lane_polygon_px=tuple(tuple(point) for point in lane.lane_polygon_px),
        measure_polygon_px=tuple(tuple(point) for point in lane.measure_polygon_px),
        image_to_ipm_px=_immutable_array(lane.image_to_ipm_px),
        image_to_ipm_metric=_immutable_array(lane.image_to_ipm_metric),
    )


def _immutable_array(value: np.ndarray[tuple[int, ...], np.dtype[np.float64]]) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    return np.frombuffer(array.tobytes(order="C"), dtype=np.float64).reshape(array.shape)


def _freeze_mapping(value: Mapping[str, object]) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ValueError("mapping keys must be strings")
    return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})


def _freeze_json(value: object) -> object:
    if isinstance(value, Mapping):
        return _freeze_mapping(value)
    if isinstance(value, (list, tuple)):
        return _FrozenList(_freeze_json(item) for item in value)
    return value


def _json_value(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"unsupported provenance value: {type(value).__name__}")


def _config_from_scalar_mapping(payload: Mapping[str, object]) -> UTFPRBaseTrialConfig:
    expected = frozenset(
        UTFPRBaseTrialConfig(
            contact_point_mode=UTFPRGroundContactMode.CACHED,
            method=IntervalSpeedMethod.OLS,
            max_frame_gap=15,
        ).scalar_config
    )
    if set(payload) != expected:
        raise ValueError("base trial scalar config fields differ from schema")
    config = UTFPRBaseTrialConfig(
        contact_point_mode=UTFPRGroundContactMode(_required_string(payload, "contact_point_mode")),
        method=IntervalSpeedMethod(_required_string(payload, "method")),
        max_frame_gap=_required_non_negative_int(payload, "max_frame_gap"),
    )
    if canonical_hash(payload) != config.configuration_hash:
        raise ValueError("base trial fixed configuration differs from trial contract")
    return config


def _validate_set01_truths(truths: tuple[SpeedGroundTruthEvent, ...]) -> None:
    if not truths:
        raise ValueError("Set01 trial requires eligible truth events")
    keys = [_truth_key(truth) for truth in truths]
    if keys != sorted(keys):
        raise ValueError("Set01 truth events must be in canonical order")
    if len(keys) != len(set(keys)):
        raise ValueError("Set01 truth events contain duplicate measurement keys")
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


def _validate_trial_records(records: tuple[UTFPRBaseTrialRecord, ...]) -> None:
    keys: list[tuple[str, str, str, str]] = []
    for record in records:
        if not isinstance(record, UTFPRBaseTrialRecord):
            raise ValueError("base trial records must contain UTFPRBaseTrialRecord values")
        if record.dataset_id != "utfpr":
            raise ValueError("base trial record dataset_id must be utfpr")
        if record.eligible_group != "Set01":
            raise ValueError("base trial record eligible_group must be Set01")
        keys.append(_record_key(record))
    if keys != sorted(keys):
        raise ValueError("base trial records must be in canonical order")
    if len(keys) != len(set(keys)):
        raise ValueError("base trial records contain duplicate measurement keys")


def _truth_key(truth: SpeedGroundTruthEvent) -> tuple[str, str, str, str]:
    return (truth.dataset_id, truth.clip, truth.camera_id, truth.measurement_id)


def _record_key(record: UTFPRBaseTrialRecord) -> tuple[str, str, str, str]:
    return (record.dataset_id, record.clip, record.camera_id, record.measurement_id)


def _truth_window(truth: SpeedGroundTruthEvent) -> tuple[int, int, str]:
    frame_start = truth.frame_start
    frame_end = truth.frame_end
    eligible_group = truth.eligible_group
    if frame_start is None or frame_end is None or eligible_group is None:
        raise ValueError("UTFPR Set01 truth requires interval and eligible_group")
    return frame_start, frame_end, eligible_group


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
    return _non_negative_int_value(payload.get(field_name), field_name)


def _optional_non_negative_int(
    payload: Mapping[str, object],
    field_name: str,
) -> int | None:
    return _optional_non_negative_int_value(payload.get(field_name), field_name)


def _non_negative_int_value(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _optional_non_negative_int_value(value: object, field_name: str) -> int | None:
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
