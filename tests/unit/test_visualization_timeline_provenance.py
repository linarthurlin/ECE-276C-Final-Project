"""Timeline markers must have recorded timing, not inferred collision times."""

from types import SimpleNamespace

from leader_following.visualization.synchronization import build_timeline_events


def episode(fallback_time, collisions=0):
    return SimpleNamespace(
        duration_s=25.0,
        evaluation={"collision_count": collisions},
        manifest={},
        frames=(
            SimpleNamespace(
                elapsed_s=fallback_time,
                used_fallback=True,
                controller_mode="fallback",
                frame=100,
                timestamp=50.0 + fallback_time,
            ),
        ),
    )


def test_collision_count_alone_never_creates_a_collision_at_episode_end():
    events = build_timeline_events({"baseline": episode(5.0, collisions=1)})
    assert not any("Collision" in e.label for e in events)


def test_close_events_from_different_methods_are_both_retained():
    events = build_timeline_events(
        {"baseline": episode(5.0), "rtsnet_history": episode(5.1)}
    )
    fallback = [e for e in events if "Fallback" in e.label]
    assert len(fallback) == 2
    assert {e.method for e in fallback} == {"baseline", "rtsnet_history"}
