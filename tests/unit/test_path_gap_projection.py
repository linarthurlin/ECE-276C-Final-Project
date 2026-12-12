"""Round3 stopped leader setback cannot inflate available following gap."""

from math import pi
import numpy as np
import pytest
from leader_following.control.baseline import (
    BaselineController,
    BaselineConfig,
    SplineSegment,
)


def test_stopped_leader_heading_noise_never_inflates_gap():
    gaps = []
    for yaw in (0.0, pi / 2, pi):
        controller = BaselineController(
            BaselineConfig(ego_front_offset_m=1.85, leader_rear_offset_m=2.46)
        )
        result = controller.step(
            ego_position=(0.0, 0.0),
            ego_yaw=0.0,
            ego_speed=0.0,
            ego_yaw_rate=0.0,
            ego_acceleration=0.0,
            ego_steering=0.0,
            leader_position=(10.0, 0.0),
            leader_speed=0.0,
            leader_yaw=yaw,
            measured=False,
            dt=0.05,
            reference_segments=(
                SplineSegment(
                    0.0,
                    20.0,
                    np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
                ),
            ),
        )
        gaps.append(result.longitudinal.along_path_gap_m)
    assert gaps == pytest.approx([gaps[0]] * 3)
