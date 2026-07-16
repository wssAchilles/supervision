from __future__ import annotations

import numpy as np
from domain.speed.estimator import SpeedEstimator
from domain.speed.evidence import SpeedExperimentProfile
from domain.speed.view_transformer import ViewTransformer


def test_filtered_kalman_state_is_a_read_only_snapshot() -> None:
    estimator = SpeedEstimator(
        ViewTransformer(np.eye(3, dtype=np.float64)),
        experiment_profile=SpeedExperimentProfile.named("kalman"),
    )
    estimator.update(7, (0.0, 0.0), 0.0, process_noise="low")
    estimator.update(7, (1.0, 0.0), 1.0, process_noise="low")

    first = estimator.get_filtered_kalman_state(7)
    assert first is not None
    assert first.covariance.shape == (4, 4)
    first.covariance[2, 2] = 999.0

    second = estimator.get_filtered_kalman_state(7)
    assert second is not None
    assert second.covariance[2, 2] != 999.0
    assert estimator.get_filtered_kalman_state(7, timestamp_sec=1.0) is not None
    assert estimator.get_filtered_kalman_state(7, timestamp_sec=2.0) is None
    assert estimator.get_filtered_kalman_state(999) is None
