"""Unified offline artifact generation CLI and orchestrator."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import skia

from leader_following.visualization.methods import METHODS
from leader_following.visualization.data_loader import (
    decode_camera_rgb,
    decode_third_person_rgb,
    discover_group_episodes,
    load_static_map_cache,
    select_episode_phase,
)
from leader_following.visualization.skia_canvas import (
    FontBank,
    save_surface_png,
    surface_to_rgba_bytes,
)
from leader_following.visualization.skia_dashboard import (
    render_bev_comparison,
    render_comparison_dashboard,
    render_quad_dashboard,
    render_single_method_dashboard,
)
from leader_following.visualization.synchronization import (
    SyncedFrame,
    build_timeline_events,
    iter_synchronized_timeline,
)
from leader_following.visualization.themes import (
    APPEARANCES,
    DEFAULT_APPEARANCE,
    DEFAULT_FAMILY,
    THEME_FAMILIES,
    ThemeConfig,
    ThemeRegistry,
)
from leader_following.visualization.video_encoder import StreamingVideoWriter
from leader_following.visualization.vis_config import (
    VisConfig,
    load_vis_config,
    parse_resolution,
)


@dataclass(frozen=True)
class RenderInputs:
    episodes: dict
    timeline: list[SyncedFrame]
    map_cache: object
    duration_s: float


def _find_group_dirs(results_dir: Path, group_filter: str | None) -> list[Path]:
    if group_filter:
        target = results_dir / group_filter
        return [target] if target.is_dir() else []
    if any((results_dir / m / "snapshots.jsonl").exists() for m in METHODS):
        return [results_dir]
    return sorted(
        p
        for p in results_dir.iterdir()
        if p.is_dir() and any((p / m / "snapshots.jsonl").exists() for m in METHODS)
    )


def _select_keyframe_indices(
    timeline: list[SyncedFrame], times: tuple[float, ...], duration_s: float
) -> list[tuple[str, int]]:
    if not timeline:
        return []
    if times:
        indices = {}
        for elapsed in times:
            if not math.isfinite(elapsed) or not 0 <= elapsed <= duration_s + 1e-6:
                raise ValueError(
                    f"Keyframe time {elapsed} is outside the run (0 to {duration_s:.3f}s)"
                )
            index = min(
                range(len(timeline)), key=lambda i: abs(timeline[i].elapsed_s - elapsed)
            )
            indices[index] = f"frame-{index:06d}"
        return [(name, index) for index, name in indices.items()]
    timeline_len = len(timeline)
    picks = [
        ("t00_start", 0),
        ("t25_early", min(timeline_len - 1, int(timeline_len * 0.25))),
        ("t50_speed_step", min(timeline_len - 1, int(timeline_len * 0.50))),
        ("t75_late", min(timeline_len - 1, int(timeline_len * 0.75))),
        ("t99_end", timeline_len - 1),
    ]
    seen: set[int] = set()
    unique: list[tuple[str, int]] = []
    for name, idx in picks:
        if idx not in seen:
            seen.add(idx)
            unique.append((name, idx))
    return unique


def _theme_info(theme: ThemeConfig) -> dict[str, str]:
    return {
        "family": theme.family,
        "appearance": theme.appearance,
        "display_name": theme.display_name,
    }


def render_group_artifacts(
    group_dir: Path,
    *,
    results_root: Path,
    artifacts: set[str],
    layout: str = "comparison",
    method: str | None = None,
    resolution: str | None = None,
    fps: int | None = None,
    speed: float = 1.0,
    cfg: VisConfig | None = None,
    output_dir: Path | None = None,
    keyframe_times: tuple[float, ...] = (),
    phase: str = "all",
    prepared: RenderInputs | None = None,
    preview: tuple[str, float] | None = None,
) -> dict[str, Any]:
    """Generate Skia videos, keyframes, publication plots, and manifest for one group."""
    t_start = time.perf_counter()
    vis_cfg = cfg or load_vis_config()
    w, h = parse_resolution(resolution or vis_cfg.video.default_resolution)
    out_fps = vis_cfg.video.default_fps if fps is None else fps
    fonts = FontBank(vis_cfg.fonts.sans, vis_cfg.fonts.mono)

    episodes = prepared.episodes if prepared else {
        name: select_episode_phase(episode, phase)
        for name, episode in discover_group_episodes(group_dir).items()
    }
    if not episodes:
        raise FileNotFoundError(
            f"No Baseline / Proposed Method episodes found in {group_dir}"
        )

    ref_ep = next(iter(episodes.values()))
    map_cache = load_static_map_cache(
        ref_ep.map_name, [group_dir, results_root, group_dir.parent]
    )
    if prepared:
        map_cache = prepared.map_cache
    if out_fps <= 0 or not math.isfinite(speed) or speed <= 0:
        raise ValueError("Playback FPS and speed must be positive")
    dt_s = speed / out_fps
    timeline = prepared.timeline if prepared else iter_synchronized_timeline(episodes, dt_s=dt_s)
    events = build_timeline_events(episodes)
    max_dur = prepared.duration_s if prepared else max(e.duration_s for e in episodes.values())

    destination = output_dir if output_dir is not None else group_dir
    keyframe_picks = (
        _select_keyframe_indices(timeline, keyframe_times, max_dur)
        if artifacts & {"keyframes", "all"}
        else []
    )
    if preview:
        keyframe_picks = [(f"preview-{preview[0]}", 0)]
        if preview[0] == "dashboard":
            if layout not in ("single", "quad", "comparison"):
                layout = "comparison"
        else:
            layout = preview[0]
    destination.mkdir(parents=True, exist_ok=True)
    generated_files: list[str] = []
    keyframes = []
    surface = skia.Surface(w, h)

    def _render_step(sf, target_layout: str, single_m: str | None = None) -> None:
        if target_layout == "bev":
            render_bev_comparison(
                surface,
                synced=sf,
                episodes=episodes,
                events=events,
                max_duration_s=max_dur,
                cfg=vis_cfg,
                fonts=fonts,
                map_cache=map_cache,
            )
            return
        if target_layout == "single":
            target_m = single_m or next(iter(sf.slots))
            slot = sf.slots[target_m]
            f_rgb = (
                decode_camera_rgb(slot.episode, slot.record)
                if slot.episode and slot.record
                else None
            )
            tp_rgb = (
                decode_third_person_rgb(slot.episode, slot.record)
                if slot.episode and slot.record
                else None
            )
            render_single_method_dashboard(
                surface,
                method=target_m,
                synced=sf,
                episodes=episodes,
                front_rgb=f_rgb,
                third_person_rgb=tp_rgb,
                events=events,
                max_duration_s=max_dur,
                cfg=vis_cfg,
                fonts=fonts,
                map_cache=map_cache,
            )
            return
        front_rgbs = {
            m: (
                decode_camera_rgb(slot.episode, slot.record)
                if target_layout != "third_person" and slot.episode and slot.record
                else None
            )
            for m, slot in sf.slots.items()
        }
        tp_rgbs = {
            m: (
                decode_third_person_rgb(slot.episode, slot.record)
                if target_layout != "camera" and slot.episode and slot.record
                else None
            )
            for m, slot in sf.slots.items()
        }
        if target_layout == "quad":
            render_quad_dashboard(
                surface,
                synced=sf,
                episodes=episodes,
                front_rgbs=front_rgbs,
                third_person_rgbs=tp_rgbs,
                events=events,
                max_duration_s=max_dur,
                cfg=vis_cfg,
                fonts=fonts,
                map_cache=map_cache,
            )
            return
        render_comparison_dashboard(
            surface,
            synced=sf,
            episodes=episodes,
            front_rgbs=front_rgbs,
            third_person_rgbs=tp_rgbs,
            events=events,
            max_duration_s=max_dur,
            cfg=vis_cfg,
            fonts=fonts,
            map_cache=map_cache,
            camera_only=target_layout == "camera",
            third_person_only=target_layout == "third_person",
        )

    for name, idx in keyframe_picks:
        frame = timeline[idx]
        _render_step(frame, layout, method)
        out_png = destination / "keyframes" / f"{name}.png"
        save_surface_png(surface, out_png)
        artifact = out_png.relative_to(destination).as_posix()
        generated_files.append(artifact)
        keyframes.append(
            {
                "artifact": artifact,
                "elapsed_s": round(frame.elapsed_s, 9),
                "methods": {
                    name: {
                        "state": slot.state,
                        "record_frame": slot.record.frame if slot.record else None,
                        "record_timestamp_s": slot.record.timestamp
                        if slot.record
                        else None,
                        "record_elapsed_s": slot.record.elapsed_s
                        if slot.record
                        else None,
                    }
                    for name, slot in frame.slots.items()
                },
            }
        )

    if "dashboard" in artifacts or "all" in artifacts:
        out_mp4 = destination / "dashboard-comparison.mp4"
        with StreamingVideoWriter(
            out_mp4,
            w,
            h,
            fps=out_fps,
            crf=vis_cfg.video.crf,
            preset=vis_cfg.video.preset,
            pixel_format=vis_cfg.video.pixel_format,
        ) as writer:
            for sf in timeline:
                _render_step(sf, layout, method)
                writer.write_rgba(surface_to_rgba_bytes(surface))
        generated_files.append(out_mp4.name)

    for view, filename in (
        ("camera", "camera-comparison.mp4"),
        ("bev", "bev-following.mp4"),
        ("third_person", "third-person-comparison.mp4"),
    ):
        if view == "third_person" and not any(
            ep.has_third_person for ep in episodes.values()
        ):
            if view in artifacts:
                raise ValueError(
                    "Third-person export requires chase RGB in the archive"
                )
            continue
        if view not in artifacts and "all" not in artifacts:
            continue
        out_bev = destination / filename
        with StreamingVideoWriter(
            out_bev,
            w,
            h,
            fps=out_fps,
            crf=vis_cfg.video.crf,
            preset=vis_cfg.video.preset,
            pixel_format=vis_cfg.video.pixel_format,
        ) as writer:
            for sf in timeline:
                _render_step(sf, view)
                writer.write_rgba(surface_to_rgba_bytes(surface))
        generated_files.append(out_bev.name)

    if "single" in artifacts:
        target_methods = [method] if method else list(episodes.keys())
        for m in target_methods:
            if m not in episodes:
                continue
            out_single = destination / f"method-{m.lower()}-detail.mp4"
            with StreamingVideoWriter(
                out_single,
                w,
                h,
                fps=out_fps,
                crf=vis_cfg.video.crf,
                preset=vis_cfg.video.preset,
                pixel_format=vis_cfg.video.pixel_format,
            ) as writer:
                for sf in timeline:
                    _render_step(sf, "single", m)
                    writer.write_rgba(surface_to_rgba_bytes(surface))
            generated_files.append(out_single.name)

    if "plots" in artifacts or "all" in artifacts:
        from leader_following.visualization.plots_pub import (
            save_performance_summary,
            save_publication_routes,
            save_publication_states,
        )

        save_publication_routes(episodes, destination / "pub_routes.png", vis_cfg)
        save_publication_states(episodes, destination / "pub_states.png", vis_cfg)
        save_performance_summary(
            episodes, destination / "performance_summary.png", vis_cfg
        )
        generated_files.extend(
            ["pub_routes.png", "pub_states.png", "performance_summary.png"]
        )

    elapsed_render_s = time.perf_counter() - t_start
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "group": group_dir.name,
        "methods_present": list(episodes.keys()),
        "methods_missing": [m for m in METHODS if m not in episodes],
        "has_third_person": {m: ep.has_third_person for m, ep in episodes.items()},
        "has_map_cache": map_cache is not None,
        "resolution": f"{w}x{h}",
        "fps": out_fps,
        "phase": phase,
        "layout": layout,
        "theme": _theme_info(vis_cfg.theme),
        "keyframes": keyframes,
        "render_seconds": round(elapsed_render_s, 3),
        "artifacts": generated_files,
        "provenance": {
            m: {
                "method_label": ep.method_label,
                "configuration_hash": ep.manifest.get("configuration_hash"),
                "parity_hash": ep.manifest.get("parity_hash"),
                "snapshots_sha256": ep.manifest.get("snapshots_sha256"),
            }
            for m, ep in episodes.items()
        },
    }
    manifest_path = destination / "artifact-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    import sys
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in {"inspect", "preview", "render", "verify", "themes"}:
        from leader_following.visualization.cli import main as command_main
        return command_main(arguments)
    parser = argparse.ArgumentParser(
        description="Offline Skia-Python Visualization Artifact Generator"
    )
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--theme", choices=THEME_FAMILIES, default=DEFAULT_FAMILY)
    parser.add_argument("--appearance", choices=APPEARANCES, default=DEFAULT_APPEARANCE)
    parser.add_argument(
        "--list-themes",
        action="store_true",
        help="Print available themes as JSON and exit",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Write artifacts outside the input group"
    )
    parser.add_argument(
        "--keyframe-time",
        type=float,
        action="append",
        default=[],
        help="Elapsed simulation seconds for a keyframe, snapped to the nearest render frame. Repeat as needed.",
    )
    parser.add_argument("--group", type=str, default=None)
    parser.add_argument(
        "--artifacts",
        type=str,
        default="all",
        help="Comma-separated: all,dashboard,camera,bev,third_person,keyframes,plots,single",
    )
    parser.add_argument(
        "--layout",
        choices=["comparison", "bev", "single"],
        default="comparison",
    )
    parser.add_argument("--method", choices=METHODS, default=None)
    parser.add_argument("--resolution", type=str, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--phase", choices=("all", "scoring"), default="all")
    args = parser.parse_args(arguments)

    if args.list_themes:
        print(
            json.dumps(
                [
                    {
                        **_theme_info(theme),
                        "default": (theme.family, theme.appearance)
                        == (DEFAULT_FAMILY, DEFAULT_APPEARANCE),
                    }
                    for theme in ThemeRegistry().list_themes()
                ],
                indent=2,
            )
        )
        return 0
    if args.results_dir is None:
        parser.error("--results-dir is required for rendering")

    artifacts = {a.strip().lower() for a in args.artifacts.split(",") if a.strip()}
    group_dirs = _find_group_dirs(args.results_dir, args.group)
    if not group_dirs:
        raise FileNotFoundError(f"No scenario groups found in {args.results_dir}")

    if args.keyframe_time and not artifacts & {"all", "keyframes"}:
        parser.error("--keyframe-time requires the keyframes or all artifact selection")
    cfg = load_vis_config(family=args.theme, appearance=args.appearance)
    results = [
        render_group_artifacts(
            gdir,
            results_root=args.results_dir,
            artifacts=artifacts,
            layout=args.layout,
            method=args.method,
            resolution=args.resolution,
            fps=args.fps,
            speed=args.speed,
            cfg=cfg,
            output_dir=(
                args.output_dir / gdir.name
                if args.output_dir is not None and len(group_dirs) > 1
                else args.output_dir
            ),
            keyframe_times=tuple(args.keyframe_time),
            phase=args.phase,
        )
        for gdir in group_dirs
    ]
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
