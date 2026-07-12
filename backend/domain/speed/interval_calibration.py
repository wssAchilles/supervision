from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class IntervalCalibration:
    """P50/P90 radii of absolute normalized speed residuals."""

    p50_radius: float
    p90_radius: float

    def __post_init__(self) -> None:
        p50_radius = _validated_radius(self.p50_radius, "p50_radius")
        p90_radius = _validated_radius(self.p90_radius, "p90_radius")
        if p50_radius > p90_radius:
            raise ValueError("p50_radius must not exceed p90_radius")
        object.__setattr__(self, "p50_radius", p50_radius)
        object.__setattr__(self, "p90_radius", p90_radius)


def _validated_radius(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    try:
        radius = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field_name} must be a finite number") from exc
    if not math.isfinite(radius):
        raise ValueError(f"{field_name} must be a finite number")
    if radius < 0.0:
        raise ValueError(f"{field_name} must be non-negative")
    return radius
