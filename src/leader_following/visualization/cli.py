"""Inspect, preview, publish and verify offline Skia visualization jobs."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from statistics import median
import sys

import cv2
import tomli

from leader_following.visualization.data_loader import (
    decode_camera_rgb,
    decode_third_person_rgb,
    load_episode_streaming,
    load_static_map_cache,
    select_episode_phase,
)
from leader_following.visualization.methods import (
    ALL_METHODS,
    METHODS,
    ROUND3_METHODS,
    is_round3_group,
    is_round5_group,
)
from leader_following.visualization.render import RenderInputs, render_group_artifacts
from leader_following.visualization.result_store import (
    create_job,
    confined_path,
    file_sha256,
    json_sha256,
    validate_destination,
)
from leader_following.visualization.skia_telemetry import (
    DEFAULT_PLOT_METRICS,
    PLOT_METRICS,
)
from leader_following.visualization.synchronization import SyncedFrame, SyncedSlot
from leader_following.visualization.themes import ThemeRegistry
from leader_following.visualization.vis_config import (
    DEFAULT_CONFIG_PATH,
    load_vis_config,
    parse_resolution,
)
from leader_following.visualization.skia_canvas import FontBank

PROJECT = Path(__file__).resolve().parents[3]
LAYERS = {
    "front-detection",
    "front-centroid",
    "virtual-reference",
    "controller-reference",
    "chase-labels",
    "chase-distance",
    "bev-raw",
    "bev-selected",
    "bev-refined",
    "observer-gt",
    "map-context",
    "debug-meta",
}
KINDS = {"dashboard", "camera", "bev", "third_person", "keyframes", "plots", "single"}
ALIASES_ROUND2 = {"A": "baseline", "B": "rtsnet_history", **{m: m for m in ALL_METHODS}}
ALIASES_ROUND3 = {"A": "baseline", "B": "classical_rts", "C": "rtsnet_history", "D": "rtsnet_ltv_mpc", **{m: m for m in ALL_METHODS}}
ALIASES_ROUND5 = {
    "A": "baseline",
    "B": "classical_rts",
    "C": "rtsnet_history",
    "D": "raw_ltv_mpc",
    "E": "classical_rts_ltv_mpc",
    "F": "rtsnet_ltv_mpc",
    **{m: m for m in ALL_METHODS},
}
ALIASES = ALIASES_ROUND3


class InputParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parser():
    root = InputParser(
        description="Offline Skia visualization: inspect -> preview -> render -> verify"
    )
    commands = root.add_subparsers(
        dest="command", required=True, parser_class=InputParser
    )
    for command in ("inspect", "preview", "render"):
        p = commands.add_parser(command)
        p.add_argument("--results-dir", type=Path, required=True)
        p.add_argument("--group", action="append")
        p.add_argument("--methods", nargs="+")
        p.add_argument("--method")
        p.add_argument("--method-dir", action="append", default=[], help="Override episode directory as METHOD=PATH")
        p.add_argument("--label-scheme", choices=("auto", "round2", "round3", "round5"), default="auto")
        p.add_argument("--mode", choices=("auto", "single", "pair", "quad"), default="auto")
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
        p.add_argument("--theme", choices=("solar",))
        p.add_argument("--appearance", choices=("light", "dark"))
        p.add_argument("--profile", choices=("presentation", "research"))
        p.add_argument("--phase", choices=("all", "scoring"), default="all")
        p.add_argument("--camera-views", nargs="+", default=["auto"])
        p.add_argument("--show-layer", action="append", default=[])
        p.add_argument("--hide-layer", action="append", default=[])
        p.add_argument("--plot", action="append", default=[])
        p.add_argument("--resolution")
        p.add_argument("--fps", type=int)
        p.add_argument("--speed", type=float, default=1.0)
        p.add_argument("--time", type=float, nargs=2)
        p.add_argument("--missing-data", choices=("error", "annotate"), default="error")
        p.add_argument(
            "--output-dir",
            type=Path,
            default=PROJECT / "results",
            help="Managed results root; visualization/group/job is appended",
        )
        p.add_argument("--json", action="store_true")
        if command == "inspect":
            p.add_argument("--deep", action="store_true")
        if command == "preview":
            p.add_argument(
                "--view",
                choices=("dashboard", "camera", "bev", "single", "third_person"),
                default="dashboard",
            )
            p.add_argument("--at", type=float, required=True)
        if command == "render":
            p.add_argument(
                "--artifacts",
                nargs="+",
                default=["dashboard", "camera", "bev", "keyframes", "plots"],
            )
            p.add_argument("--dry-run", action="store_true")
    p = commands.add_parser("verify")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--results-dir", type=Path)
    p.add_argument("--method-dir", action="append", default=[], help="Override episode directory as METHOD=PATH")
    p.add_argument("--deep", action="store_true")
    p.add_argument("--json", action="store_true")
    p = commands.add_parser("themes")
    p.add_argument("--theme", choices=("solar",))
    p.add_argument("--appearance", choices=("light", "dark"))
    p.add_argument("--json", action="store_true")
    return root


def _methods(values, *, round3: bool = False, round5: bool = False, label_scheme: str = "auto"):
    if label_scheme == "round5":
        alias_map = ALIASES_ROUND5
    elif label_scheme == "round3":
        alias_map = ALIASES_ROUND3
    elif label_scheme == "round2":
        alias_map = ALIASES_ROUND2
    else:
        alias_map = ALIASES_ROUND5 if round5 else (ALIASES_ROUND3 if round3 else ALIASES_ROUND2)
    result = []
    for value in values or METHODS:
        if value not in alias_map:
            raise ValueError(f"Unknown method {value}; use A/B/C/D/E/F or native archive IDs")
        method = alias_map[value]
        if method in result:
            raise ValueError(f"Duplicate method {value}")
        result.append(method)
    return tuple(result)


def _parse_method_dirs(raw_overrides: list[str], *, alias_map: dict[str, str]) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    for item in raw_overrides:
        if "=" not in item:
            raise ValueError(f"Invalid --method-dir {item!r}; expected METHOD=PATH")
        raw_method, raw_path = item.split("=", 1)
        method = alias_map.get(raw_method, ALIASES_ROUND5.get(raw_method))
        if method is None:
            raise ValueError(f"Unknown method in --method-dir: {raw_method!r}")
        if method in resolved:
            raise ValueError(f"Duplicate --method-dir for {method}")
        path = Path(raw_path).resolve()
        resolved[method] = path
    return resolved


def _resolve_mode(requested_mode: str, methods: tuple[str, ...]) -> str:
    count = len(methods)
    if requested_mode == "auto":
        if count == 1:
            return "single"
        if count == 2:
            return "pair"
        if count == 4:
            return "quad"
        raise ValueError(
            f"Unsupported method count ({count}); expected 1, 2, or 4 methods"
        )
    expected = {"single": 1, "pair": 2, "quad": 4}[requested_mode]
    if count != expected:
        raise ValueError(
            f"--mode {requested_mode} requires {expected} method(s), got {count}"
        )
    return requested_mode


def _groups(root, names):
    if not root.is_dir():
        raise ValueError(f"Archive directory not found: {root}")

    def is_group(p):
        return any((p / m / "snapshots.jsonl").is_file() for m in ALL_METHODS)

    if names:
        result = [confined_path(root, n) for n in names]
        if not all(is_group(p) for p in result):
            raise ValueError("A requested scenario group has no known archived method")
        return result
    if is_group(root):
        return [root]
    result = [p for p in sorted(root.iterdir()) if p.is_dir() and is_group(p)]
    if not result:
        raise ValueError(
            "No scenario groups found; point --results-dir at a paired archive"
        )
    return result


def _source(episodes):
    result = {}
    for name, ep in episodes.items():
        files = {}
        for path in (
            ep.snapshots_path,
            ep.episode_dir / "manifest.json",
            ep.episode_dir / "config.toml",
            ep.episode_dir / "evaluation.json",
        ):
            if path.is_file():
                files[path.name] = file_sha256(path)
        expected = ep.manifest.get("snapshots_sha256")
        if expected and files["snapshots.jsonl"] != expected:
            raise ValueError(
                f"{name}: source snapshots hash differs from archive manifest"
            )
        result[name] = {
            "directory": str(ep.episode_dir.resolve()),
            "files_sha256": files,
            "method_label": ep.method_label,
            "schema_version": ep.manifest.get("schema_version"),
        }
    return result


def _prepare(args, group):
    if not args.config.is_file():
        raise ValueError(f"Visualization config not found: {args.config}")
    raw = tomli.loads(args.config.read_text(encoding="utf-8"))
    display = raw.get("visualization", {})
    theme = args.theme or display.get("theme", "solar")
    appearance = args.appearance or display.get("appearance", "light")
    profile = args.profile or display.get("profile", "presentation")
    if profile not in ("presentation", "research"):
        raise ValueError(f"Unknown profile {profile}")
    cfg = load_vis_config(args.config, family=theme, appearance=appearance)
    fps = cfg.video.default_fps if args.fps is None else args.fps
    resolution = args.resolution or cfg.video.default_resolution
    width, height = parse_resolution(resolution)
    if width % 2 or height % 2 or width * 9 != height * 16:
        raise ValueError("Comparison resolution must be positive, even and 16:9")
    if fps <= 0 or not math.isfinite(args.speed) or args.speed <= 0:
        raise ValueError("FPS and playback speed must be finite and positive")
    shown, hidden = set(args.show_layer), set(args.hide_layer)
    if (shown | hidden) - LAYERS or shown & hidden:
        raise ValueError("Unknown or conflicting show/hide layer")
    if len(args.plot) > 3 or set(args.plot) - PLOT_METRICS.keys():
        raise ValueError("Choose at most three known plot metric IDs")
    round3 = is_round3_group(group)
    round5 = is_round5_group(group)
    label_scheme = getattr(args, "label_scheme", "auto")
    raw_method_dirs = getattr(args, "method_dir", [])
    has_r5_hint = (
        round5
        or any(
            v in ("E", "F", "raw_ltv_mpc", "classical_rts_ltv_mpc")
            for v in (args.methods or ())
        )
        or any(
            item.split("=", 1)[0] in ("E", "F", "raw_ltv_mpc", "classical_rts_ltv_mpc")
            for item in raw_method_dirs
            if "=" in item
        )
    )
    effective_round5 = label_scheme == "round5" or (label_scheme == "auto" and has_r5_hint)
    effective_round3 = label_scheme == "round3" or (
        label_scheme == "auto" and round3 and not effective_round5
    )
    alias_map = (
        ALIASES_ROUND5
        if effective_round5
        else (ALIASES_ROUND3 if effective_round3 else ALIASES_ROUND2)
    )
    method_dirs = _parse_method_dirs(raw_method_dirs, alias_map=alias_map)
    raw_methods = args.methods
    if raw_methods is None and args.method and (
        getattr(args, "mode", "auto") == "single"
        or getattr(args, "view", None) == "single"
        or getattr(args, "artifacts", None) == ["single"]
    ):
        raw_methods = [args.method]
    elif raw_methods is None and getattr(args, "mode", "auto") == "quad":
        raw_methods = list(ROUND3_METHODS)
    methods = _methods(
        raw_methods,
        round3=effective_round3,
        round5=effective_round5,
        label_scheme=label_scheme,
    )
    mode = _resolve_mode(getattr(args, "mode", "auto"), methods)
    single = (
        _methods(
            [args.method],
            round3=effective_round3,
            round5=effective_round5,
            label_scheme=label_scheme,
        )[0]
        if args.method
        else (methods[0] if mode == "single" else None)
    )
    if single and single not in methods:
        raise ValueError("--method must be included in --methods")
    if (
        getattr(args, "view", None) == "single"
        or "single" in getattr(args, "artifacts", [])
    ) and not single:
        raise ValueError("Single view requires --method")
    episodes = {}
    for method in methods:
        ep_dir = method_dirs.get(method, group / method)
        if (ep_dir / "snapshots.jsonl").is_file():
            episodes[method] = select_episode_phase(
                load_episode_streaming(ep_dir, method, label_scheme=label_scheme),
                args.phase,
            )
        elif args.missing_data == "error":
            raise ValueError(f"Requested method {method} is missing in {ep_dir}")
    if not episodes or any(not e.frames for e in episodes.values()):
        raise ValueError("Selected archive phase has no frames")
    families = {
        (
            e.manifest.get("schema_version"),
            e.manifest.get("sensor_model_version", "legacy"),
        )
        for e in episodes.values()
    }
    if len(families) > 1:
        raise ValueError("Selected methods belong to different archive/sensor families")
    source = _source(episodes)
    caps = {}
    warnings = []
    periods = {}
    for name, ep in episodes.items():
        if ep.manifest.get("render_phase") == "scoring_not_started":
            warnings.append(f"{name}: scoring never started; showing labelled final acquisition frame only")
        times = [f.elapsed_s for f in ep.frames]
        period = (
            median([b - a for a, b in zip(times, times[1:])]) if len(times) > 1 else 0.1
        )
        periods[name] = period
        front = any(
            decode_camera_rgb(ep, ep.frames[i]) is not None
            for i in {0, len(times) // 2, len(times) - 1}
        )
        caps[name] = {
            "capture_fps": round(1 / period, 6),
            "scoring_frames": ep.manifest.get("scoring_frames"),
            "expected_scoring_frames": ep.manifest.get("expected_scoring_frames"),
            "context_only": ep.manifest.get("render_phase") == "scoring_not_started",
            "render_phase": ep.manifest.get("render_phase", args.phase),
            "front": front,
            "chase": ep.has_third_person,
            "frames": len(times),
            "recorded_width": any(f.vehicle_width_m is not None for f in ep.frames),
            "camera_path_start": "recorded front bumper" if all(f.front_bumper_ego_x_m is not None for f in ep.frames)
            else "recorded front bumper or body half-length/config fallback",
            "vehicle_occlusion_mask": False,
        }
        widths = [f.vehicle_width_m for f in ep.frames if f.vehicle_width_m is not None]
        caps[name]["width_source"] = "archive" if widths else "visualization config"
        caps[name]["width_range_m"] = [min(widths), max(widths)] if widths else None
        caps[name]["front_intrinsics"] = asdict(ep.intrinsics)
        if getattr(args, "deep", False):
            caps[name]["front_missing_frames"] = sum(
                decode_camera_rgb(ep, f) is None for f in ep.frames
            )
            caps[name]["chase_missing_frames"] = sum(
                decode_third_person_rgb(ep, f) is None for f in ep.frames
            )
            caps[name]["inspection"] = "all native frames decoded"
        else:
            caps[name]["inspection"] = "archive timestamps plus sampled front media"
        if not caps[name]["recorded_width"]:
            warnings.append(
                f"{name}: vehicle width uses visualization config, not recorded body geometry"
            )
    auto = args.camera_views == ["auto"]
    if not auto and (
        set(args.camera_views) - {"front", "chase"}
        or len(set(args.camera_views)) != len(args.camera_views)
    ):
        raise ValueError("Use --camera-views auto or unique front/chase values")
    views = (
        tuple(v for v in ("front", "chase") if all(c[v] for c in caps.values()))
        if auto
        else tuple(args.camera_views)
    )
    if auto and "chase" not in views:
        warnings.append(
            "Chase unavailable for the pair; using a common front-only/BEV layout"
        )
    if (
        not auto
        and args.missing_data == "error"
        and any(not c[v] for c in caps.values() for v in views)
    ):
        raise ValueError(
            "A requested camera stream is missing; use auto or --missing-data annotate"
        )
    for metric in args.plot:
        if not all(
            any(
                (v := PLOT_METRICS[metric].value(f)) is not None and math.isfinite(v)
                for f in ep.frames
            )
            for ep in episodes.values()
        ):
            if args.missing_data == "error":
                raise ValueError(
                    f"Metric {metric} is not recorded for all selected methods"
                )
            warnings.append(f"{metric}: unavailable samples remain gaps")
    for layer in shown:
        availability = {}
        for name, ep in episodes.items():
            if layer == "bev-refined" and name not in ("rtsnet_history", "rtsnet_ltv_mpc"):
                continue
            availability[name] = any(
                {
                    "front-detection": f.detection_box_xyxy is not None,
                    "front-centroid": False,
                    "virtual-reference": f.lookahead_ego_xy is not None,
                    "controller-reference": bool(
                        f.predicted_horizon_ego_xy or f.breadcrumb_ego_xy
                    ),
                    "chase-labels": caps[name]["chase"] and f.has_observer_geometry,
                    "chase-distance": caps[name]["chase"]
                    and f.observed_body_clearance_m is not None,
                    "bev-raw": bool(f.raw_observations_ego_xy),
                    "bev-selected": f.lookahead_ego_xy is not None,
                    "bev-refined": bool(f.refined_history_ego_xy),
                    "observer-gt": f.has_observer_geometry,
                    "map-context": bool(f.route_world or f.road_left_world),
                    "debug-meta": True,
                }[layer]
                for f in ep.frames
            )
        if not availability or not all(availability.values()):
            message = f"{layer}: required layer inputs not recorded for {availability}"
            if args.missing_data == "error":
                raise ValueError(message)
            warnings.append(message)
    duration = max(ep.duration_s for ep in episodes.values())
    start, end = args.time or (0.0, duration)
    if (
        not all(math.isfinite(t) for t in (start, end))
        or start < 0
        or end < start
        or end > duration + 1e-6
        or (args.time and start == end)
    ):
        raise ValueError(
            "Invalid time window; use 0 <= START < END within archive duration"
        )
    at = getattr(args, "at", None)
    if at is not None and (not math.isfinite(at) or not start <= at <= end):
        raise ValueError("Preview time is outside the selected archive interval")
    map_cache = load_static_map_cache(
        next(iter(episodes.values())).map_name, [group, group.parent, args.results_dir]
    )
    if not map_cache:
        warnings.append(
            "Static map not recorded; archived route context is observer-only"
        )
    cfg = replace(
        cfg,
        profile=profile,
        show_layers=tuple(args.show_layer),
        hide_layers=tuple(args.hide_layer),
        camera_views=views,
        camera_views_explicit=not auto,
        plot_metrics=tuple(args.plot),
        playback_speed=args.speed,
    )
    times = (
        [at]
        if at is not None
        else [
            start + i * args.speed / fps
            for i in range(
                max(1, math.ceil((end - start) * fps / args.speed - 1e-8))
                if args.time
                else max(1, math.floor((end - start + min(0.005, args.speed / fps / 2)) * fps / args.speed) + 1)
            )
        ]
    )
    timeline = []
    for i, t in enumerate(times):
        slots = {}
        for method in methods:
            ep = episodes.get(method)
            if ep is None:
                slots[method] = SyncedSlot(method, "unavailable", None, None)
                continue
            stamps = [f.elapsed_s for f in ep.frames]
            j = bisect_right(stamps, t + 1e-7) - 1
            record = ep.frames[max(0, j)]
            state = "active"
            if ep.manifest.get("render_phase") == "scoring_not_started":
                state = "not_started"
            elif t > ep.duration_s + 0.005:
                state = "terminated"
            elif j < 0 or t - record.elapsed_s > periods[method] * 1.1 + 0.005:
                record = None
                state = "unavailable"
            slots[method] = SyncedSlot(method, state, ep, record)
        timeline.append(SyncedFrame(i, t, slots))
    fonts = FontBank(cfg.fonts.sans, cfg.fonts.mono)
    spec = {
        "command": args.command,
        "preview": {"view": args.view, "at_s": at}
        if args.command == "preview"
        else None,
        "single_method": single,
        "mode": mode,
        "methods": list(methods),
        "theme": {
            "family": theme,
            "appearance": appearance,
            "display_name": cfg.theme.display_name,
        },
        "profile": profile,
        "phase": args.phase,
        "camera_views": list(views),
        "show_layers": sorted(shown),
        "hide_layers": sorted(hidden),
        "plots": list(cfg.plot_metrics or DEFAULT_PLOT_METRICS),
        "layout": asdict(cfg.layout),
        "bev": asdict(cfg.bev),
        "video": {
            "resolution": resolution,
            "fps": fps,
            "speed": args.speed,
            "time": [start, end],
        },
        "capabilities": caps,
        "warnings": warnings,
        "fonts": {
            "sans": list(cfg.fonts.sans),
            "mono": list(cfg.fonts.mono),
            "resolved_sans": fonts.sans.getFamilyName(),
            "resolved_mono": fonts.mono.getFamilyName(),
        },
        "theme_colors": asdict(cfg.colors),
        "source": source,
        "renderer_sha256": {
            p.name: file_sha256(p) for p in Path(__file__).parent.glob("*.py")
        },
    }
    return cfg, RenderInputs(episodes, timeline, map_cache, duration), spec, single


def _planned(kinds, single):
    videos = {
        "dashboard": "dashboard-comparison.mp4",
        "camera": "camera-comparison.mp4",
        "bev": "bev-following.mp4",
        "third_person": "third-person-comparison.mp4",
        "single": f"method-{single}-detail.mp4",
    }
    result = [f"videos/{videos[k]}" for k in kinds if k in videos]
    if "keyframes" in kinds:
        result.append("keyframes/*.png")
    if "plots" in kinds:
        result.extend(
            f"figures/{n}.png"
            for n in ("pub_routes", "pub_states", "performance_summary")
        )
    return result


def _publish(args, group, cfg, inputs, spec, single, kinds):
    with create_job(args.output_dir, group.name, group, spec) as job:
        layout = {"single": "single", "quad": "quad"}.get(spec.get("mode"), "comparison")
        manifest = render_group_artifacts(
            group,
            results_root=args.results_dir,
            artifacts=set(kinds),
            layout=layout,
            cfg=cfg,
            output_dir=job.staging,
            resolution=spec["video"]["resolution"],
            fps=spec["video"]["fps"],
            speed=args.speed,
            phase=args.phase,
            prepared=inputs,
            method=single,
            preview=(args.view, args.at) if args.command == "preview" else None,
        )
        paths = {}
        for name in manifest["artifacts"]:
            target = (
                name
                if name.startswith("keyframes/")
                else f"{'videos' if name.endswith('.mp4') else 'figures'}/{name}"
            )
            if target != name:
                confined_path(job.staging, name).rename(
                    confined_path(job.staging, target)
                )
            paths[name] = target
        manifest["artifacts"] = [paths[n] for n in manifest["artifacts"]]
        for keyframe in manifest["keyframes"]:
            keyframe["artifact"] = paths[keyframe["artifact"]]
        manifest["source"] = {
            "group": group.name,
            "group_dir": str(group.resolve()),
            "episodes": spec["source"],
        }
        manifest["frame_count"] = len(inputs.timeline)
        manifest["media_duration_s"] = len(inputs.timeline) / spec["video"]["fps"]
        (job.staging / "artifact-manifest.json").unlink()
        location = job.complete(manifest, spec)
    return {
        "manifest": str(location.resolve()),
        "keyframes": manifest["keyframes"],
        "artifacts": manifest["artifacts"],
    }


def _verify(args):
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    root = args.manifest.parent.parent
    errors = []
    media = {}
    if data.get("status") != "complete" or data.get("spec_sha256") != json_sha256(
        data.get("spec")
    ):
        errors.append("Invalid completion status or render spec hash")
    for name, digest in data.get("artifacts_sha256", {}).items():
        try:
            path = confined_path(root, name)
            if file_sha256(path) != digest:
                errors.append(f"{name}: hash mismatch")
                continue
            if path.suffix == ".png":
                image = cv2.imread(str(path))
                if image is None:
                    errors.append(f"{name}: PNG decode failed")
                else:
                    media[name] = {"width": image.shape[1], "height": image.shape[0]}
                    if name.startswith("keyframes/") and (
                        image.shape[1], image.shape[0]
                    ) != parse_resolution(data["spec"]["video"]["resolution"]):
                        errors.append(f"{name}: wrong dimensions")
            elif path.suffix == ".mp4":
                cap = cv2.VideoCapture(str(path))
                try:
                    if not cap.isOpened():
                        raise ValueError("Cannot open video")
                    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    if args.deep:
                        count = 0
                        while cap.read()[0]:
                            count += 1
                    media[name] = {
                        "frame_count": count,
                        "fps": fps,
                        "width": w,
                        "height": h,
                    }
                    if (
                        count != data["frame_count"]
                        or abs(fps - data["spec"]["video"]["fps"]) > 0.01
                    ):
                        errors.append(f"{name}: frame count/FPS differs from manifest")
                    if (w, h) != parse_resolution(data["spec"]["video"]["resolution"]):
                        errors.append(f"{name}: wrong dimensions")
                finally:
                    cap.release()
        except (OSError, ValueError) as error:
            errors.append(f"{name}: {error}")
    if set(data.get("artifacts", [])) != set(data.get("artifacts_sha256", {})):
        errors.append("Artifact index/hash inventory mismatch")
    if args.results_dir or getattr(args, "method_dir", []):
        method_dirs = _parse_method_dirs(
            getattr(args, "method_dir", []), alias_map=ALIASES_ROUND5
        )
        for method, source in data["source"]["episodes"].items():
            candidates = []
            if method in method_dirs:
                candidates.append(method_dirs[method])
            if args.results_dir:
                candidates.extend([
                    args.results_dir / data["source"]["group"] / method,
                    args.results_dir / method,
                ])
            if source.get("directory"):
                candidates.append(Path(source["directory"]))
            directory = next(
                (p for p in candidates if (p / "snapshots.jsonl").is_file()), None
            )
            if directory is None:
                errors.append(f"{method}: source archive missing")
                continue
            for name, digest in source["files_sha256"].items():
                if file_sha256(confined_path(directory, name)) != digest:
                    errors.append(f"{method}/{name}: source hash mismatch")
    return {
        "status": "failed" if errors else "verified",
        "errors": errors,
        "media": media,
    }, 3 if errors else 0


def _print_human(payload):
    if "themes" in payload:
        for theme in payload["themes"]:
            print(f"{theme['display_name']}  ({theme['family']}/{theme['appearance']})")
    elif "groups" in payload:
        for item in payload["groups"]:
            if "manifest" in item:
                print(f"Completed: {item['manifest']}")
                for artifact in item["artifacts"]:
                    print(f"  {artifact}")
            else:
                spec = item["spec"]
                print(
                    f"{item['group']}: {', '.join(spec['methods'])}; {spec['theme']['display_name']}; {spec['profile']}"
                )
                print(
                    f"  Cameras: {', '.join(spec['camera_views']) or 'not recorded'}; {spec['video']['resolution']}; {spec['video']['fps']} fps"
                )
                for warning in spec["warnings"]:
                    print(f"  Note: {warning}")
                for artifact in item.get("planned_artifacts", []):
                    print(f"  Planned: {artifact}")
    else:
        print(
            f"{payload['status'].upper()}: {len(payload.get('media', {}))} media files checked"
        )
        for error in payload.get("errors", []):
            print(f"  {error}")


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in arguments
    try:
        args = parser().parse_args(arguments)
        if args.command == "themes":
            payload = {
                "themes": [
                    {
                        "family": t.family,
                        "appearance": t.appearance,
                        "display_name": t.display_name,
                        "colors": asdict(t.colors),
                    }
                    for t in ThemeRegistry().list_themes()
                    if (not args.theme or t.family == args.theme)
                    and (not args.appearance or t.appearance == args.appearance)
                ]
            }
            status = 0
        elif args.command == "verify":
            payload, status = _verify(args)
        else:
            kinds = getattr(args, "artifacts", ["keyframes"])
            if "all" in kinds:
                if len(kinds) != 1:
                    raise ValueError("all cannot be combined with other artifact names")
                kinds = ["dashboard", "camera", "bev", "keyframes", "plots"]
            if set(kinds) - KINDS:
                raise ValueError("Unknown artifact kind")
            payload = {"groups": []}
            status = 0
            for group in _groups(args.results_dir, args.group):
                cfg, inputs, spec, single = _prepare(args, group)
                validate_destination(args.output_dir, group.name, group)
                if args.command == "inspect":
                    payload["groups"].append({"group": group.name, "spec": spec})
                elif getattr(args, "dry_run", False):
                    payload["groups"].append(
                        {
                            "group": group.name,
                            "spec": spec,
                            "planned_artifacts": _planned(kinds, single),
                        }
                    )
                else:
                    payload["groups"].append(
                        _publish(args, group, cfg, inputs, spec, single, kinds)
                    )
        if as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            _print_human(payload)
        return status
    except KeyboardInterrupt:
        print("Visualization cancelled", file=sys.stderr)
        return 130
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        if as_json:
            print(json.dumps({"error": str(error)}, ensure_ascii=False))
        return 2 if isinstance(error, (ValueError, KeyError, TypeError)) else 1
