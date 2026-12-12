"""Temporal synchronization across Baseline / Proposed Method episodes on common elapsed sim time."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from leader_following.visualization.data_loader import FrameRecord, LoadedEpisode
from leader_following.visualization.methods import METHOD_LABELS


TIMESTAMP_TOLERANCE_S = 0.005

MethodSyncState = Literal["active", "terminated", "unavailable", "not_started"]


@dataclass(frozen=True)
class SyncedSlot:
    method: str
    state: MethodSyncState
    episode: LoadedEpisode | None
    record: FrameRecord | None


@dataclass(frozen=True)
class TimelineEvent:
    elapsed_s: float
    label: str
    kind: Literal["info", "warning", "failure"]
    method: str | None = None


@dataclass(frozen=True)
class SyncedFrame:
    step_index: int
    elapsed_s: float
    slots: dict[str, SyncedSlot]


def _nearest_record(
    frames: tuple[FrameRecord, ...], target_elapsed_s: float
) -> tuple[FrameRecord | None, MethodSyncState]:
    if not frames:
        return None, "unavailable"
    max_t = frames[-1].elapsed_s
    if target_elapsed_s > max_t + TIMESTAMP_TOLERANCE_S:
        return frames[-1], "terminated"
    # Binary search nearest elapsed_s
    lo, hi = 0, len(frames) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if frames[mid].elapsed_s < target_elapsed_s:
            lo = mid + 1
        else:
            hi = mid
    best = frames[lo]
    if lo > 0 and abs(frames[lo - 1].elapsed_s - target_elapsed_s) < abs(
        best.elapsed_s - target_elapsed_s
    ):
        best = frames[lo - 1]
    if abs(best.elapsed_s - target_elapsed_s) > TIMESTAMP_TOLERANCE_S and target_elapsed_s > max_t:
        return frames[-1], "terminated"
    return best, "active"


def build_timeline_events(
    episodes: dict[str, LoadedEpisode],
) -> tuple[TimelineEvent, ...]:
    """Extract factual timeline events (speed steps, collisions, early termination)."""
    events: list[TimelineEvent] = [TimelineEvent(0.0, "Start", "info")]
    max_dur = max((ep.duration_s for ep in episodes.values()), default=0.0)

    for method, ep in episodes.items():
        if ep is None or not ep.frames:
            continue
        label = getattr(ep, "method_label", METHOD_LABELS.get(method, method))
        if ep.duration_s + 0.5 < max_dur:
            events.append(
                TimelineEvent(ep.duration_s, f"{label} Ended", "warning", method)
            )
        # A total collision count does not identify when a collision happened.
        for event in ep.evaluation.get("events", ()):
            if not isinstance(event, dict):
                continue
            elapsed = event.get("elapsed_s")
            if (event.get("kind") == "collision" and type(elapsed) in (int, float)
                    and math.isfinite(elapsed) and 0 <= elapsed <= ep.duration_s):
                events.append(TimelineEvent(elapsed, f"{label} Collision", "failure", method))
        previous_fallback = False
        for f in ep.frames:
            fallback = f.used_fallback or (f.controller_mode or "").lower() in ("fallback", "lost")
            if fallback and not previous_fallback:
                events.append(
                    TimelineEvent(f.elapsed_s, f"{label} Fallback", "warning", method)
                )
            elif previous_fallback and not fallback:
                events.append(TimelineEvent(f.elapsed_s, f"{label} Tracking resumed", "info", method))
            previous_fallback = fallback
    events.sort(key=lambda e: e.elapsed_s)
    # Spatial label overlap is a presentation concern, not grounds to lose events.
    return tuple(dict.fromkeys(events))


def iter_synchronized_timeline(
    episodes: dict[str, LoadedEpisode],
    *,
    dt_s: float = 0.1,
    methods: tuple[str, ...] | None = None,
) -> list[SyncedFrame]:
    """Build synchronized timeline steps across methods without extrapolating past termination."""
    if not episodes:
        return []
    if methods is None:
        methods = tuple(episodes)
    max_duration = max(ep.duration_s for ep in episodes.values())
    endpoint_tolerance = min(TIMESTAMP_TOLERANCE_S, dt_s / 2)
    n_steps = max(1, int(math.floor((max_duration + endpoint_tolerance) / dt_s)) + 1)
    timeline: list[SyncedFrame] = []
    for idx in range(n_steps):
        t = idx * dt_s
        slots: dict[str, SyncedSlot] = {}
        for m in methods:
            ep = episodes.get(m)
            if ep is None:
                slots[m] = SyncedSlot(m, "unavailable", None, None)
            else:
                rec, state = _nearest_record(ep.frames, t)
                slots[m] = SyncedSlot(m, state, ep, rec)
        timeline.append(SyncedFrame(step_index=idx, elapsed_s=t, slots=slots))
    return timeline
