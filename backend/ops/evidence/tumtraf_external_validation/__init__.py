"""Frozen TUMTraf R2 external-validation contracts."""

from .contracts import (
    TumtrafExternalValidationConfig,
    VerifiedH5Handoff,
    load_tumtraf_external_validation_config,
    verify_h5_retained_winner_handoff,
)

__all__ = [
    "TumtrafExternalValidationConfig",
    "VerifiedH5Handoff",
    "load_tumtraf_external_validation_config",
    "verify_h5_retained_winner_handoff",
]
