"""Publication-ready Matplotlib figures for Baseline / Proposed Method experiment comparison."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text

from leader_following.visualization.data_loader import LoadedEpisode
from leader_following.visualization.methods import METHOD_LABELS
from leader_following.visualization.vis_config import VisConfig


def _style_ax(ax, cfg: VisConfig) -> None:
    c = cfg.colors
    ax.set_facecolor(c.panel)
    ax.tick_params(colors=c.text_secondary, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(c.plot_axis)
    ax.grid(True, color=c.plot_grid, linewidth=0.8)


def _save_figure(fig: Figure, out_path: Path, cfg: VisConfig) -> Path:
    for label in fig.findobj(Text):
        label.set_fontfamily(cfg.fonts.sans)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor=cfg.colors.background)
    return out_path


def save_publication_routes(
    episodes: dict[str, LoadedEpisode], out_path: Path, cfg: VisConfig
) -> Path:
    """Save paired route trajectory comparison figure."""
    c = cfg.colors
    style = cfg.theme.style
    fig = Figure(figsize=(4.2, 4.2), dpi=200, facecolor=c.background)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    _style_ax(ax, cfg)

    ref = next(iter(episodes.values()), None)
    if ref and ref.frames:
        last = ref.frames[-1]
        if last.route_world:
            rx, ry = zip(*last.route_world)
            ax.plot(
                rx, ry, linestyle=(0, style.reference_dash), color=c.plot_reference,
                lw=1.4, label="Planned Route",
            )
        leader_track = last.lead_track_world or tuple(f.lead_xy for f in ref.frames)
        if leader_track:
            lx, ly = zip(*leader_track)
            ax.plot(
                lx, ly, linestyle=(0, style.ground_truth_dash), color=c.ground_truth,
                lw=1.6, label="Lead Vehicle (GT)",
            )

    for m, ep in episodes.items():
        if ep is None or not ep.frames:
            continue
        pts = ep.frames[-1].ego_track_world or tuple(f.ego_xy for f in ep.frames)
        if pts:
            ex, ey = zip(*pts)
            ax.plot(
                ex,
                ey,
                "-",
                color=c.method_color(m),
                lw=style.method_line_width,
                label=getattr(ep, "method_label", METHOD_LABELS.get(m, m)),
            )

    ax.set_title("Paired Route Trajectories (World XY)", color=c.text_primary, fontsize=11, fontweight="bold")
    ax.set_xlabel("World X [m]", color=c.text_secondary)
    ax.set_ylabel("World Y [m]", color=c.text_secondary)
    ax.set_aspect("equal", adjustable="datalim")
    leg = ax.legend(facecolor=c.panel_elevated, edgecolor=c.border, labelcolor=c.text_primary, fontsize=9)
    leg.get_frame().set_alpha(0.9)
    return _save_figure(fig, out_path, cfg)


def save_publication_states(
    episodes: dict[str, LoadedEpisode], out_path: Path, cfg: VisConfig
) -> Path:
    """Save synchronized state & control comparison figure."""
    c = cfg.colors
    style = cfg.theme.style
    line_width = style.method_line_width
    reference_ls = (0, style.reference_dash)
    fig = Figure(figsize=(12, 10), dpi=160, facecolor=c.background)
    FigureCanvasAgg(fig)
    axes = fig.subplots(4, 1, sharex=True)
    has_gap_target = any(
        frame.nominal_bumper_gap_m is not None
        for episode in episodes.values()
        for frame in episode.frames
    )
    gap_title = "Projected Bumper Gap [m]"
    if has_gap_target:
        gap_title += " (Dashed: Controller Target)"
    titles = [
        gap_title,
        "Speed Tracking [m/s] (Dashed: Lead Speed)",
        "Route Offset [m]",
        "Control Commands: Accel [m/s²] (Solid) & Steer [rad] (Dashed)",
    ]
    for ax, title in zip(axes, titles):
        _style_ax(ax, cfg)
        ax.set_title(title, color=c.text_primary, fontsize=10.5, loc="left", fontweight="bold")

    ref = max(episodes.values(), key=lambda e: len(e.frames), default=None)
    if ref and ref.frames:
        ts = [f.elapsed_s for f in ref.frames]
        axes[1].plot(
            ts, [f.lead_speed_mps for f in ref.frames], ls=reference_ls,
            color=c.plot_reference, lw=1.4, label="Lead",
        )

    for m, ep in episodes.items():
        if ep is None or not ep.frames:
            continue
        col = c.method_color(m)
        ts = [f.elapsed_s for f in ep.frames]
        gaps = [f.bumper_gap_m if f.bumper_gap_m is not None else math.nan for f in ep.frames]
        ep_label = getattr(ep, "method_label", METHOD_LABELS.get(m, m))
        axes[0].plot(ts, gaps, color=col, lw=line_width, label=ep_label)
        targets = [
            f.nominal_bumper_gap_m if f.nominal_bumper_gap_m is not None else math.nan
            for f in ep.frames
        ]
        if any(math.isfinite(target) for target in targets):
            axes[0].plot(ts, targets, color=col, ls=reference_ls, lw=1.4)
        axes[1].plot(
            ts, [f.ego_speed_mps for f in ep.frames], color=col, lw=line_width,
            label=ep_label,
        )
        ctes = [f.cross_track_error_m if f.cross_track_error_m is not None else math.nan for f in ep.frames]
        axes[2].plot(ts, ctes, color=col, lw=line_width, label=ep_label)
        axes[3].plot(
            ts, [f.accel_cmd_mps2 for f in ep.frames], color=col, lw=line_width,
            label=f"{ep_label} accel",
        )
        axes[3].plot(
            ts, [f.steer_cmd_rad for f in ep.frames], ls=reference_ls, color=col, lw=line_width,
        )

    axes[0].legend(facecolor=c.panel_elevated, edgecolor=c.border, labelcolor=c.text_primary, fontsize=8.5, ncol=4)
    axes[-1].set_xlabel("Elapsed Simulation Time [s]", color=c.text_secondary)
    fig.suptitle("Closed-Loop State & Control Comparison", color=c.text_primary, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_figure(fig, out_path, cfg)


def save_performance_summary(
    episodes: dict[str, LoadedEpisode], out_path: Path, cfg: VisConfig
) -> Path:
    """Save fair cross-method quantitative summary bar chart."""
    c = cfg.colors
    fig = Figure(figsize=(12, 4.5), dpi=160, facecolor=c.background)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 4)

    metrics = [
        ("projected_gap_rmse_m", "bumper_gap_rmse_m", "Gap RMSE [m]"),
        ("route_offset_rmse_m", "cross_track_rmse_m", "Route Offset RMSE [m]"),
        ("minimum_projected_gap_m", "minimum_bumper_gap_m", "Min Bumper Gap [m]"),
        ("computation_latency_p95_ms", "inference_latency_p95_ms", "Step Latency p95 [ms]"),
    ]
    methods = list(episodes)

    for ax, (key, legacy_key, title) in zip(axes, metrics):
        _style_ax(ax, cfg)
        values = []
        for method in methods:
            evaluation = episodes[method].evaluation
            value = evaluation.get(key, evaluation.get(legacy_key))
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                value = None
            values.append(value)
        bars = ax.bar(
            [getattr(episodes[method], "method_label", METHOD_LABELS.get(method, method)) for method in methods],
            [value if value is not None else 0.0 for value in values],
            color=[c.method_color(method) for method in methods],
            width=0.55,
        )
        for bar, value in zip(bars, values):
            txt = f"{value:.2f}" if value is not None else "N/A"
            ax.text(
                bar.get_x() + bar.get_width() * 0.5,
                bar.get_height(),
                txt,
                ha="center",
                va="bottom",
                color=c.text_primary,
                fontsize=8.5,
            )
        ax.set_title(title, color=c.text_primary, fontsize=10, fontweight="bold")

    fig.suptitle("Paired Performance Summary", color=c.text_primary, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return _save_figure(fig, out_path, cfg)
