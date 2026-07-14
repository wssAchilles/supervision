from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from domain.speed.interval_estimation import MetricObservationV2
from infrastructure.benchmarks.utfpr_metric_observations import (
    ContactPointMode,
    MetricObservationProjectionConfig,
)

PROJECTION_ALGORITHM = "utfpr_metric_observation_v2_homography_jacobian"
PROJECTION_FIELDS = frozenset(
    {
        "schema_version",
        "algorithm",
        "contact_point_mode",
        "vertical_inset_ratio",
        "base_sigma_ratio",
        "minimum_sigma_px",
    }
)


@dataclass(frozen=True)
class MetricObservationCacheBuild:
    dataset_id: str
    set_id: str
    split: str
    source_observation_cache_hash: str
    source_observation_manifest_sha256: str
    projection_config: MetricObservationProjectionConfig
    geometry_asset_group: str
    lanes_sha256: str
    matrix_sha256: str
    total_observation_count: int
    outside_lane_observation_count: int
    ambiguous_lane_observation_count: int
    observations: tuple[MetricObservationV2, ...]

    def __post_init__(self) -> None:
        if self.dataset_id != "utfpr":
            raise ValueError("metric observation cache dataset_id must be utfpr")
        require_text(self.set_id, "set_id")
        require_text(self.split, "split")
        require_sha256(
            self.source_observation_cache_hash,
            "source_observation_cache_hash",
        )
        require_sha256(
            self.source_observation_manifest_sha256,
            "source_observation_manifest_sha256",
        )
        if not isinstance(self.projection_config, MetricObservationProjectionConfig):
            raise TypeError("projection_config must be MetricObservationProjectionConfig")
        object.__setattr__(
            self,
            "geometry_asset_group",
            require_text(self.geometry_asset_group, "geometry_asset_group"),
        )
        require_sha256(self.lanes_sha256, "lanes_sha256")
        require_sha256(self.matrix_sha256, "matrix_sha256")
        total = non_negative_integer(
            self.total_observation_count,
            "total_observation_count",
        )
        outside = non_negative_integer(
            self.outside_lane_observation_count,
            "outside_lane_observation_count",
        )
        ambiguous = non_negative_integer(
            self.ambiguous_lane_observation_count,
            "ambiguous_lane_observation_count",
        )
        if not isinstance(self.observations, tuple) or not all(
            isinstance(row, MetricObservationV2) for row in self.observations
        ):
            raise TypeError("observations must be a tuple of MetricObservationV2")
        reject_auxiliary_velocity(self.observations)
        if total != len(self.observations) + outside + ambiguous:
            raise ValueError("metric observation cache counts do not sum to total")


@dataclass(frozen=True)
class MetricObservationCacheArtifact:
    observations: tuple[MetricObservationV2, ...]
    manifest: Mapping[str, object]


def projection_contract(
    config: MetricObservationProjectionConfig,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "algorithm": PROJECTION_ALGORITHM,
        "contact_point_mode": config.contact_point_mode.value,
        "vertical_inset_ratio": float(config.vertical_inset_ratio),
        "base_sigma_ratio": float(config.base_sigma_ratio),
        "minimum_sigma_px": float(config.minimum_sigma_px),
    }


def projection_config(
    contract: Mapping[str, object],
) -> MetricObservationProjectionConfig:
    schema_version = contract.get("schema_version")
    if type(schema_version) is not int or schema_version != 1:
        raise ValueError("unsupported metric observation projection schema_version")
    if contract.get("algorithm") != PROJECTION_ALGORITHM:
        raise ValueError("metric observation projection algorithm differs from contract")
    raw_mode = contract.get("contact_point_mode")
    if not isinstance(raw_mode, str):
        raise ValueError("metric observation projection contact_point_mode is invalid")
    try:
        contact_point_mode = ContactPointMode(raw_mode)
    except ValueError as exc:
        raise ValueError("metric observation projection contact_point_mode is invalid") from exc
    return MetricObservationProjectionConfig(
        contact_point_mode=contact_point_mode,
        vertical_inset_ratio=finite_number(
            contract.get("vertical_inset_ratio"),
            "vertical_inset_ratio",
        ),
        base_sigma_ratio=finite_number(
            contract.get("base_sigma_ratio"),
            "base_sigma_ratio",
        ),
        minimum_sigma_px=finite_number(
            contract.get("minimum_sigma_px"),
            "minimum_sigma_px",
        ),
    )


def observation_identity(
    observation: MetricObservationV2,
) -> tuple[int, float, int, int, int]:
    return (
        observation.frame_index,
        observation.timestamp_s,
        observation.tracker_id,
        observation.component_id,
        observation.class_id,
    )


def reject_duplicate_identities(
    observations: tuple[MetricObservationV2, ...],
) -> None:
    identities = [observation_identity(row) for row in observations]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate metric observation identity")


def reject_auxiliary_velocity(
    observations: tuple[MetricObservationV2, ...],
) -> None:
    if any(
        observation.auxiliary_velocity_mps is not None
        or observation.auxiliary_velocity_covariance_m2ps2 is not None
        or observation.auxiliary_velocity_confidence is not None
        for observation in observations
    ):
        raise ValueError("metric observation cache must not contain auxiliary velocity")


def require_canonical_order(observations: tuple[MetricObservationV2, ...]) -> None:
    identities = [observation_identity(row) for row in observations]
    if identities != sorted(identities):
        raise ValueError("metric observation rows are not in canonical order")
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate metric observation identity")


def sha256_field(
    payload: Mapping[str, object],
    field_name: str,
    label: str,
) -> str:
    value = payload.get(field_name)
    require_sha256(value, f"{label} {field_name}")
    assert isinstance(value, str)
    return value


def require_sha256(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA256 digest")


def require_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def non_negative_integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def finite_number(value: object, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{label} must be a finite number")
    return float(value)
