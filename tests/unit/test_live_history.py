"""Live history adapter and prepared-control lifecycle contracts."""

from dataclasses import replace
from pathlib import Path

import pytest

from leader_following.config import load_benchmark
from leader_following.control.following import FollowingController
from leader_following.control.live_history import LiveHistoryAdapter
from leader_following.models.kinematic_bicycle import BicycleControl
from leader_following.runtime import EgoTelemetry, ObjectRuntimeObservation
from leader_following.sensors.virtual_mobileye import ObjectMeasurement


def config():
    result = load_benchmark(Path("configs/benchmark.toml"))
    result["history"] = {
        "lag_seconds": 1.0,
        "max_samples": 256,
        "max_path_samples": 1024,
        "max_segments": 1024,
        "association_distance_m": 1.0,
        "minimum_distinct_points": 3,
        "acquisition_timeout_s": 15.0,
        "pre_roll_s": 12.0,
    }
    return result


def test_learned_history_cannot_start_without_a_qualified_smoother():
    controller = FollowingController(config())
    with pytest.raises(ValueError, match="qualified smoother"):
        LiveHistoryAdapter(
            "rtsnet_history",
            config(),
            history_config=controller.baseline.config.history,
            preview_time_s=controller.baseline.config.lateral.preview_time_s,
            projection_radius_m=controller.baseline.config.path.station_search_m,
        )


def observation(frame, xy=(0.0, 0.0), *, track=1, speed=2.0):
    t = frame * 0.1
    return ObjectRuntimeObservation(
        EgoTelemetry(frame, t, speed, 0.0, 0.0, yaw_rate_interval_s=0.1, steering_is_actual=True),
        ObjectMeasurement(
            t,
            t,
            track,
            xy,
            xy is not None,
            capture_frame=frame,
        ),
    )


def acquisition_observation(frame, *, track=1):
    return observation(frame, (frame * 0.05, 0.0), track=track)


def test_default_method_a_step_matches_one_observe_and_one_decision():
    source = tuple(observation(i) for i in range(4))
    stepped = FollowingController(config())
    prepared = FollowingController(config())

    for row in source:
        expected = stepped.step(row)
        prepared.observe(row)
        actual = prepared.decide_prepared()
        assert actual.command == expected.command
        assert actual.history == expected.history
        assert actual.baseline_longitudinal == expected.baseline_longitudinal


def test_observe_does_not_advance_pi_and_prepared_state_is_consumed_once():
    controller = FollowingController(config())
    before_path = controller.baseline.path.history.points

    controller.observe(observation(0))
    controller.baseline.longitudinal._integral = 0.375
    controller.observe(observation(1))

    assert controller.baseline.longitudinal._integral == 0.375
    assert controller.baseline.path.history.points == before_path
    controller.decide_prepared()
    with pytest.raises(RuntimeError, match="fresh observation"):
        controller.decide_prepared()


def test_history_methods_use_their_intended_nominal_lag():
    raw = FollowingController(config(), "raw_matched")
    kf = FollowingController(config(), "classical_kf")
    rts = FollowingController(config(), "classical_rts")

    assert raw.history_adapter.nominal_lag_s == 1.0
    assert kf.history_adapter.nominal_lag_s == 0.0
    assert rts.history_adapter.nominal_lag_s == 1.0


@pytest.mark.parametrize("method", ["raw_matched", "classical_kf", "classical_rts"])
def test_history_methods_process_eviction_and_emit_commits(method):
    controller = FollowingController(config(), method, enforce_support=True)

    for i in range(35):
        controller.observe(acquisition_observation(i))

    diagnostics = controller.history_adapter.diagnostics
    assert diagnostics.strict_commits + diagnostics.guard_commits > 0


def test_common_handoff_preserves_history_and_limits_first_command_slew():
    controller = FollowingController(config(), "classical_rts")
    readiness = None
    for i in range(31):
        readiness = controller.observe(acquisition_observation(i))
    assert readiness.ready

    adapter = controller.history_adapter
    segment = adapter.segment
    watermark = adapter.commitment_watermark_s
    latest = controller.last_estimate
    previous = BicycleControl(1.5, 0.1)
    controller.handoff(previous)

    assert adapter.segment == segment
    assert adapter.commitment_watermark_s == watermark
    assert controller.last_estimate is latest
    assert controller.previous == previous
    decision = controller.decide_prepared()
    assert abs(decision.command.acceleration - previous.acceleration) <= (
        controller.acceleration_slew + 1e-12
    )


def test_enforced_history_brakes_until_guard_has_observed_support():
    controller = FollowingController(config(), "classical_rts", enforce_support=True)
    readiness = controller.observe(observation(0))

    assert not readiness.ready
    assert readiness.reason
    decision = controller.decide_prepared()
    assert decision.used_fallback
    assert decision.command.acceleration < 0.0
    assert decision.history_diagnostics.invalid_reason


def test_missing_observation_never_extends_support_and_target_change_resets_segment():
    controller = FollowingController(config(), "classical_rts", enforce_support=True)
    for i in range(31):
        controller.observe(acquisition_observation(i))
    previous_segment = controller.history_adapter.segment

    invalid = controller.observe(observation(31, None))
    assert not invalid.ready
    decision = controller.decide_prepared()
    assert decision.used_fallback

    changed = controller.observe(acquisition_observation(32, track=2))
    assert controller.history_adapter.segment != previous_segment
    assert changed.latest_status != "ready"


def test_transient_loss_after_long_ready_period_does_not_poison_reacquisition():
    controller = FollowingController(config(), "classical_rts", enforce_support=True)
    readiness = None
    for i in range(171):
        readiness = controller.observe(acquisition_observation(i))
    assert readiness.ready
    assert controller.history_adapter._segment_started_s < 1.0

    dropout = controller.observe(observation(171, None))
    assert not dropout.ready
    recovered = controller.observe(acquisition_observation(172))

    assert recovered.ready
    assert recovered.reason == ""
    assert recovered.latest_status == "ready"


def test_continuous_unsupported_period_still_times_out():
    controller = FollowingController(config(), "classical_rts", enforce_support=True)
    for i in range(31):
        controller.observe(acquisition_observation(i))
    assert controller.history_adapter.readiness.ready

    readiness = None
    for i in range(31, 205):
        readiness = controller.observe(observation(i, None))

    assert not readiness.ready
    assert readiness.reason == "acquisition_timeout"


def test_decision_diagnostics_report_lag_commit_provenance_and_revisions():
    controller = FollowingController(config(), "classical_rts", enforce_support=True)
    rows = [controller.observe(acquisition_observation(i)) for i in range(31)]
    decision = controller.decide_prepared()
    diagnostics = decision.history_diagnostics

    assert rows[-1].distinct_points >= 3
    assert diagnostics.nominal_lag_s == 1.0
    assert diagnostics.latest_status
    assert diagnostics.strict_commits >= 0
    assert diagnostics.guard_commits >= 0
    assert diagnostics.capacity_commits >= 0
    assert diagnostics.reference_revision_m >= 0.0


def test_new_observations_cannot_revise_a_published_prefix():
    controller = FollowingController(config(), "classical_rts", enforce_support=True)
    for i in range(31):
        controller.observe(acquisition_observation(i))
    published = controller.history_adapter.path.published
    frozen = tuple(
        (segment.start, segment.stop, segment.coefficients.copy())
        for segment in published
    )
    assert frozen

    for i in range(31, 45):
        controller.observe(acquisition_observation(i))

    for segment, (start, stop, coefficients) in zip(
        controller.history_adapter.path.published[: len(frozen)], frozen, strict=True
    ):
        assert segment.start == start
        assert segment.stop == stop
        assert (segment.coefficients == coefficients).all()


def test_handoff_rejects_out_of_bounds_common_command():
    controller = FollowingController(config())
    with pytest.raises(ValueError, match="handoff control"):
        controller.handoff(replace(BicycleControl(100.0, 0.0)))


@pytest.mark.parametrize("method", ["raw_matched", "classical_kf", "classical_rts"])
def test_long_run_prunes_behind_ego_and_retains_configured_projection_support(method):
    from leader_following.control.path_distance import path_distance

    settings = config()
    settings["path"] = {"backward_retention_m": 50.0}
    controller = FollowingController(settings, method, enforce_support=True)
    adapter = controller.history_adapter
    previous_station = None
    previous_published = {}
    ready_count = 0
    for frame in range(1101):
        readiness = controller.observe(observation(frame, (15.0 + 0.01 * (frame % 2), 0.0), speed=5.0))
        if not readiness.ready:
            continue
        ready_count += 1
        station = adapter._near_station
        assert previous_station is None or station >= previous_station
        previous_station = station
        segments = adapter.path.segments
        if station > 60.0:
            assert path_distance(segments, segments[0].start, station) >= 50.0 - 1e-6
        assert len(adapter.path.published) < 150
        for segment in adapter.path.published:
            prior = previous_published.get(segment.start)
            if prior is not None:
                assert segment is prior
        previous_published = {s.start: s for s in adapter.path.published}
    assert ready_count > 1024
    assert previous_station > 500.0
    assert adapter.path.segments[0].start > 450.0
    assert not adapter._failed_reason


def test_unsupported_projection_does_not_prune_published_history():
    settings = config()
    settings["path"] = {"backward_retention_m": 1.0}
    controller = FollowingController(settings, "raw_matched", enforce_support=True)
    for frame in range(160):
        readiness = controller.observe(observation(frame, (15.0 + 0.01 * (frame % 2), 0.0), speed=5.0))
    assert readiness.ready
    adapter = controller.history_adapter
    before = adapter.path.published
    assert adapter.backward_retention_m == 20.0
    readiness = controller.observe(observation(160, None, speed=5.0))
    assert not readiness.ready
    assert adapter.path.published == before


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_backward_retention_rejects_invalid_distances(value):
    settings = config()
    settings["path"] = {"backward_retention_m": value}
    with pytest.raises(ValueError, match="positive and finite"):
        FollowingController(settings, "raw_matched")


@pytest.mark.parametrize("value", [True, -1.0, float("inf"), float("nan")])
def test_spatial_seal_advance_rejects_invalid_distances(value):
    settings = config()
    settings["history"]["min_seal_advance_m"] = value
    with pytest.raises(ValueError, match="finite and nonnegative"):
        FollowingController(settings, "raw_matched")


@pytest.mark.parametrize("value", [True, 3, 4.0])
def test_spatial_seal_requires_at_least_four_integer_knots(value):
    settings = config()
    settings["history"]["min_seal_knots"] = value
    with pytest.raises(ValueError, match="integer of at least four"):
        FollowingController(settings, "raw_matched")
