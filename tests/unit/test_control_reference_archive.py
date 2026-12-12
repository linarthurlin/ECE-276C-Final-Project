"""Archive the polynomial actually consumed by control, without refitting it."""

from pathlib import Path

import numpy as np
import pytest

from leader_following.config import load_benchmark
from leader_following.control.baseline import BaselineConfig, BaselineController, SplineSegment
from leader_following.control.following import FollowingController
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement
from leader_following.sim import qualification


def _step(controller, **overrides):
    values = dict(
        ego_position=(0.0, 0.0), ego_yaw=0.0, ego_speed=2.0,
        ego_yaw_rate=0.0, ego_acceleration=0.0, ego_steering=0.0,
        leader_position=(13.0, 0.0), leader_speed=2.0, leader_yaw=0.0,
        measured=True, dt=0.05,
    )
    return controller.step(**(values | overrides))


def _observation(frame, xy):
    time = frame * 0.05
    return ObjectRuntimeObservation(
        EgoTelemetry(frame, time, 2.0, 0.02, 0.0, yaw_rate_interval_s=0.05, steering_is_actual=True),
        ObjectMeasurement(time, time, 1, xy, xy is not None, capture_frame=frame),
    )


def test_trace_is_opt_in_and_preserves_every_control_command():
    plain = BaselineController(BaselineConfig())
    traced = BaselineController(BaselineConfig(), capture_reference=True)
    for i in range(30):
        values = dict(ego_position=(i * 0.1, 0.02), leader_position=(13 + i * 0.1, i * 0.02))
        assert _step(plain, **values) == _step(traced, **values)
        assert plain.last_reference is None
        assert traced.last_reference is not None
    traced.reset()
    assert traced.last_reference is None


def test_trace_keeps_exact_external_restricted_polynomial_without_refit():
    controller = BaselineController(BaselineConfig(), capture_reference=True)
    full = SplineSegment(0.0, 30.0, np.array([[0., 0.], [30., 0.], [0., 1.], [0., 0.]]))
    restricted = full.restrict(20.0)
    segments = (restricted,)
    _step(controller, measured=False, reference_segments=segments)
    trace = controller.last_reference
    assert trace.segments is segments
    assert trace.ego_station == controller._ego_station
    assert trace.preview_station == controller._preview_station
    np.testing.assert_allclose(trace.preview_point, restricted.sample(trace.preview_station))
    assert restricted.parameter_span == 30.0


@pytest.mark.parametrize('method', ['baseline', 'classical_rts'])
def test_archive_is_json_polynomial_and_clears_on_observe_and_dropout(method, monkeypatch):
    import json

    controller = FollowingController(load_benchmark(Path('configs/benchmark.toml')), method)
    controller.baseline.capture_reference = True
    result = None
    for i in range(180):
        result = controller.step(_observation(i, (13., 0.)))
    assert not result.used_fallback
    trace = controller.baseline.last_reference

    # The archive boundary must never ask a path to fit fresh geometry.
    monkeypatch.setattr(SplineSegment, 'fit', lambda *a, **k: pytest.fail('archive refit'))
    archive = qualification._archive_control_reference(controller, result)
    archive = json.loads(json.dumps(archive, allow_nan=False))
    assert archive['coordinate_frame'] == 'ego_odometry_forward_left'
    assert archive['ego_pose'] == list(controller.last_estimate.ego_odometry)
    assert archive['capture_frame'] == 179
    assert archive['segment_key'] == list(controller.segment)
    assert archive['raw_observation_xy_m'] == list(controller.last_estimate.raw.position_xy_m)
    assert archive['mutable_history'] is None
    for actual, segment in zip(archive['segments'], trace.segments, strict=True):
        assert actual['start'] == segment.start
        assert actual['stop'] == segment.stop
        assert actual['parameter_stop'] == segment.start + segment.parameter_span
        np.testing.assert_array_equal(actual['coefficients'], segment.coefficients)
        station = (segment.start + segment.stop) / 2
        u = (station - actual['start']) / (actual['parameter_stop'] - actual['start'])
        np.testing.assert_allclose(
            np.polynomial.polynomial.polyval(u, actual['coefficients']), segment.sample(station)
        )
    np.testing.assert_allclose(archive['preview']['point_xy_m'], trace.preview_point)
    monkeypatch.undo()
    controller.observe(_observation(180, (13., 0.)))
    assert controller.baseline.last_reference is None
    assert qualification._archive_control_reference(controller, None) is None
    controller.decide_prepared()
    result = controller.step(_observation(181, None))
    assert result.used_fallback
    assert controller.baseline.last_reference is None
    assert qualification._archive_control_reference(controller, result) is None


@pytest.mark.parametrize('labels', [[], ['--round-label', 'Round 1', '--system-version', 'abc123']])
def test_cli_reference_labels_are_optional_and_forwarded_unchanged(labels, monkeypatch):
    import inspect
    import sys

    signature = inspect.signature(qualification.run)
    assert signature.parameters['round_label'].default is None
    assert signature.parameters['system_version'].default is None
    calls = []

    def run(*args, **kwargs):
        calls.append(kwargs)
        return dict.fromkeys(('method', 'group', 'frames', 'scoring_frames', 'outcome', 'acquisition', 'server'))

    monkeypatch.setattr(qualification, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['qualification', '--output', 'unused', *labels])
    qualification.main()
    assert calls[0]['round_label'] == ('Round 1' if labels else None)
    assert calls[0]['system_version'] == ('abc123' if labels else None)
