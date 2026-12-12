"""Generate 6-method CARLA qualitative chase+BEV figure and 3-pair steering timeline."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import skia

from leader_following.visualization.camera_clipping import clip_path_ahead
from leader_following.visualization.data_loader import (
    decode_third_person_rgb,
    load_episode_streaming,
    select_episode_phase,
)
from leader_following.visualization.skia_camera import chase_mount_from_manifest
from leader_following.visualization.skia_canvas import make_fill, make_stroke, rgb_numpy_to_skia_image
from leader_following.visualization.trajectory_ribbon import project_centerline, reference_layers
from leader_following.visualization.transforms import project_chase_ego_points

PROJECT = Path(__file__).resolve().parents[2]
R4_OBS = PROJECT / "results/runs/round4-integration/20261207-final/observer"
R5_OBS_D = PROJECT / "results/runs/round5-six-method/20261208T0058Z-final/observer/raw_ltv_mpc"
R5_OBS_E = PROJECT / "results/runs/round5-six-method/20261208T0058Z-final/observer-recovered/classical_rts_ltv_mpc"
OUT_DIR = Path(__file__).resolve().parent

TARGET_SCORING_S = 18.5  # 90-degree low-speed turn segment

# Uniform semantic colors across all 6 panels
COL_REF = "#10B981"      # Emerald green: supported reference spline
COL_EXT = "#F59E0B"      # Amber: tangent-extrapolated tail (Method A)
COL_MPC = "#00D4FF"      # Cyan: LTV-MPC predicted ego trajectory (D, E, F)
COL_EST_LEAD = "#F43F5E" # Coral-red: estimated leader position
COL_RAW = "#94A3B8"      # Slate gray: raw noisy 20 Hz observations (BEV inset)
COL_GT = "#FBBF24"       # Gold star: GT leader pose (eval-only, BEV inset)


def _draw_chase_polyline(canvas: skia.Canvas, pts_ego, mount, color: str, width: float, dash=None, height_m: float = 0.05) -> None:
    pts = [p for p in pts_ego if p[0] >= 1.5]
    if len(pts) < 2:
        return
    pixels = project_chase_ego_points(pts, mount, height_m=height_m)
    if len(pixels) < 2:
        return
    path = skia.Path()
    path.moveTo(pixels[0][0], pixels[0][1])
    for u, v in pixels[1:]:
        path.lineTo(u, v)
    canvas.drawPath(path, make_stroke("#0B1320", width + 2.2, alpha=210, dash=dash))
    canvas.drawPath(path, make_stroke(color, width, alpha=250, dash=dash))


def _render_chase_panel(ep, rec, mount, method: str) -> np.ndarray:
    rgb = decode_third_person_rgb(ep, rec)
    if rgb is None:
        raise RuntimeError(f"Missing chase RGB for {method} frame {rec.frame}")
    h, w = rgb.shape[:2]
    surface = skia.Surface(w, h)
    canvas = surface.getCanvas()
    img = rgb_numpy_to_skia_image(rgb)
    dst = skia.Rect.MakeWH(float(w), float(h))
    canvas.drawImageRect(img, dst, skia.SamplingOptions(skia.FilterMode.kLinear))

    # 1. Uniform semantic reference spline (supported + extrapolated)
    front_x = (
        rec.front_bumper_ego_x_m
        if rec.front_bumper_ego_x_m is not None
        else (rec.vehicle_length_m or 4.7) / 2.0
    )
    for reference, _lbl, is_extrapolated in reference_layers(rec):
        if not reference:
            continue
        col = COL_EXT if is_extrapolated else COL_REF
        dash = (7.0, 5.0) if is_extrapolated else None
        width = 2.4 if is_extrapolated else 3.2
        path = skia.Path()
        for section in clip_path_ahead(reference, front_x):
            for start, end in project_centerline(section, mount):
                path.moveTo(start[0], start[1])
                path.lineTo(end[0], end[1])
        canvas.drawPath(path, make_stroke("#0B1320", width + 2.2, alpha=210, dash=dash))
        canvas.drawPath(path, make_stroke(col, width, alpha=250, dash=dash))

    # 2. Actual recorded MPC predicted ego trajectory (D, E, F)
    if method in ("raw_ltv_mpc", "classical_rts_ltv_mpc", "rtsnet_ltv_mpc") and len(rec.ego_plan_ego_xy) >= 2:
        _draw_chase_polyline(canvas, rec.ego_plan_ego_xy, mount, COL_MPC, 2.6, dash=(8.0, 5.0), height_m=0.09)

    # 3. Estimated leader marker (last supported/refined history point or object sensor)
    est_pt = None
    if rec.refined_history_ego_xy:
        est_pt = rec.refined_history_ego_xy[-1]
    elif rec.raw_observations_ego_xy:
        est_pt = rec.raw_observations_ego_xy[-1]
    if est_pt is not None and est_pt[0] >= 1.5:
        px = project_chase_ego_points([est_pt], mount, height_m=0.45)
        if px:
            u, v = px[0]
            canvas.drawCircle(u, v, 7.5, make_fill("#FFFFFF", alpha=230))
            canvas.drawCircle(u, v, 5.2, make_fill(COL_EST_LEAD, alpha=255))

    png_bytes = surface.makeImageSnapshot().encodeToData()
    arr = cv2.imdecode(np.frombuffer(bytes(png_bytes), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def _ego_to_bev_plot_xy(pts_ego) -> tuple[np.ndarray, np.ndarray]:
    """Map right-handed ego (x_fwd, y_left) to heading-up BEV plot (x_right=-y_left, y_fwd=x_fwd)."""
    arr = np.asarray(pts_ego, dtype=float)
    return -arr[:, 1], arr[:, 0]


def verify_coordinate_projection(mount) -> dict:
    """Offline synthetic geometry tests verifying Chase Camera vs BEV heading-up parity."""
    checks = {}
    # 1. Straight, left (+y), right (-y) targets at x=10 m
    px = project_chase_ego_points([(10.0, 0.0), (10.0, 2.0), (10.0, -2.0)], mount)
    u_center, u_left, u_right = px[0][0], px[1][0], px[2][0]
    bx, by = _ego_to_bev_plot_xy([(10.0, 0.0), (10.0, 2.0), (10.0, -2.0)])
    assert abs(u_center - 320.0) < 1e-6 and abs(bx[0]) < 1e-9, "Straight center mismatch"
    assert u_left < u_center and bx[1] < 0.0, "Left target (+y) must project left in both Chase and BEV"
    assert u_right > u_center and bx[2] > 0.0, "Right target (-y) must project right in both Chase and BEV"
    checks["straight_and_lr_targets"] = {
        "chase_u": [round(u_center, 2), round(u_left, 2), round(u_right, 2)],
        "bev_x_right": [round(float(v), 2) for v in bx],
    }

    # 2. Left turn (R=20 m, theta in [0, 0.5] rad): y_left > 0 -> chase u < 320 and bev x_right < 0
    th = np.linspace(0.05, 0.5, 10)
    left_turn = np.column_stack([20.0 * np.sin(th), 20.0 * (1.0 - np.cos(th))])
    px_lt = project_chase_ego_points(left_turn.tolist(), mount)
    bx_lt, _ = _ego_to_bev_plot_xy(left_turn)
    assert all(u < u_center for u, _ in px_lt) and np.all(bx_lt < 0.0), "Left turn orientation mismatch"

    # 3. Right turn (y_left < 0): chase u > 320 and bev x_right > 0
    right_turn = np.column_stack([20.0 * np.sin(th), -20.0 * (1.0 - np.cos(th))])
    px_rt = project_chase_ego_points(right_turn.tolist(), mount)
    bx_rt, _ = _ego_to_bev_plot_xy(right_turn)
    assert all(u > u_center for u, _ in px_rt) and np.all(bx_rt > 0.0), "Right turn orientation mismatch"

    # 4. Ego CCW yaw rotation (+0.2 rad) of a world-axis target (10, 0) -> y_ego < 0 (appears right)
    yaw = 0.2
    c, s = np.cos(yaw), np.sin(yaw)
    ego_rot = (10.0 * c, -10.0 * s)
    px_rot = project_chase_ego_points([ego_rot], mount)[0][0]
    bx_rot, _ = _ego_to_bev_plot_xy([ego_rot])
    assert px_rot > u_center and bx_rot[0] > 0.0, "CCW ego yaw rotation parity mismatch"

    # 5. Synthetic MPC prediction points curving left
    mpc_pts = [(2.0 + 0.5 * k, 0.03 * (k ** 2)) for k in range(1, 8)]
    px_mpc = project_chase_ego_points(mpc_pts, mount)
    bx_mpc, _ = _ego_to_bev_plot_xy(mpc_pts)
    assert all(u < u_center for u, _ in px_mpc) and np.all(bx_mpc < 0.0), "MPC prediction parity mismatch"
    checks["synthetic_tests_passed"] = True
    return checks


def _draw_bev_inset(parent_ax, rec, method: str) -> None:
    """Draw compact heading-up ego-frame BEV inset in bottom-right of chase panel."""
    inset = parent_ax.inset_axes([0.67, 0.03, 0.31, 0.44])
    inset.set_facecolor("#0F172A")
    inset.patch.set_alpha(0.86)
    for spine in inset.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(0.8)

    # Right-handed ego frame (x_fwd, y_left) -> heading-up BEV (x_right=-y_left, y_up=x_fwd)
    if len(rec.raw_observations_ego_xy) >= 1:
        bx, by = _ego_to_bev_plot_xy(rec.raw_observations_ego_xy)
        inset.scatter(bx, by, s=6, c=COL_RAW, alpha=0.75, zorder=2)

    for reference, _lbl, is_extrapolated in reference_layers(rec):
        if not reference or len(reference) < 2:
            continue
        bx, by = _ego_to_bev_plot_xy(reference)
        if is_extrapolated:
            inset.plot(bx, by, color=COL_EXT, lw=1.4, ls="--", zorder=3)
        else:
            inset.plot(bx, by, color=COL_REF, lw=1.7, zorder=3)

    if method in ("raw_ltv_mpc", "classical_rts_ltv_mpc", "rtsnet_ltv_mpc") and len(rec.ego_plan_ego_xy) >= 2:
        bx, by = _ego_to_bev_plot_xy(rec.ego_plan_ego_xy)
        inset.plot(bx, by, color=COL_MPC, lw=1.5, ls="--", zorder=4)

    if rec.lead_pose_ego is not None:
        bx, by = _ego_to_bev_plot_xy([rec.lead_pose_ego[:2]])
        inset.scatter(bx, by, marker="*", s=34, c=COL_GT, edgecolors="#0F172A", linewidths=0.4, zorder=5)

    # Ego marker at (0, 0)
    inset.scatter([0.0], [0.0], marker="^", s=26, c="#FFFFFF", edgecolors="#0F172A", linewidths=0.5, zorder=6)

    inset.set_xlim(-6.5, 6.5)
    inset.set_ylim(-1.0, 21.0)
    inset.set_xticks([])
    inset.set_yticks([])
    inset.text(
        0.05, 0.94, "BEV", transform=inset.transAxes,
        color="#E2E8F0", fontsize=6.5, fontweight="bold", va="top",
    )


def generate_carla_six_method() -> None:
    # 2x3 grid: Top row = LQR+CTH/PI (A, B, C), Bottom row = LTV-MPC (D, E, F)
    specs = [
        ("A", "baseline", R4_OBS / "baseline", "(a) A: Raw (0.8 s) + LQR/PI"),
        ("B", "classical_rts", R4_OBS / "classical_rts", "(b) B: Classical RTS + LQR/PI"),
        ("C", "rtsnet_history", R4_OBS / "rtsnet_history", "(c) C: RTSNet + LQR/PI"),
        ("D", "raw_ltv_mpc", R5_OBS_D, "(d) D: Raw (1.0 s) + LTV-MPC"),
        ("E", "classical_rts_ltv_mpc", R5_OBS_E, "(e) E: Classical RTS + LTV-MPC"),
        ("F", "rtsnet_ltv_mpc", R4_OBS / "rtsnet_ltv_mpc", "(f) F: RTSNet + LTV-MPC"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.15), dpi=220)
    provenance = []
    coord_checks = None

    for ax, (label, method, ep_dir, title) in zip(axes.flat, specs):
        ep = load_episode_streaming(ep_dir, method, label_scheme="round5")
        sc = select_episode_phase(ep, "scoring")
        t0 = sc.frames[0].elapsed_s
        rec = min(sc.frames, key=lambda f: abs((f.elapsed_s - t0) - TARGET_SCORING_S))
        mount = chase_mount_from_manifest(ep.manifest)
        if coord_checks is None:
            coord_checks = verify_coordinate_projection(mount)
            print("Coordinate verification passed:", coord_checks["synthetic_tests_passed"])

        panel_rgb = _render_chase_panel(ep, rec, mount, method)
        ax.imshow(panel_rgb)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=3.5)
        ax.axis("off")

        # Compact telemetry badge in top-left
        dt_s = rec.elapsed_s - t0
        badge = f"t={dt_s:.1f}s | v={rec.ego_speed_mps:.1f} m/s | $\\delta$={rec.steer_cmd_rad:+.3f} rad"
        ax.text(
            0.02, 0.96, badge, transform=ax.transAxes,
            color="#F8FAFC", fontsize=7.3, va="top",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F172A", alpha=0.78, edgecolor="#475569", linewidth=0.6),
        )

        _draw_bev_inset(ax, rec, method)

        provenance.append(
            {
                "method_label": f"Method {label}",
                "method_id": method,
                "source_observer_dir": str(ep_dir.relative_to(PROJECT)).replace("\\", "/"),
                "third_person_file": str(rec.third_person_path).replace("\\", "/") if rec.third_person_path else None,
                "scoring_frame_index": rec.index,
                "carla_frame": rec.frame,
                "scoring_elapsed_s": round(dt_s, 3),
                "ego_speed_mps": round(rec.ego_speed_mps, 3),
                "steer_cmd_rad": round(rec.steer_cmd_rad, 4),
                "has_mpc_ego_plan": bool(len(rec.ego_plan_ego_xy) >= 2),
                "raw_obs_count": len(rec.raw_observations_ego_xy),
                "supported_ref_count": len(rec.supported_reference_ego_xy),
            }
        )

    legend_handles = [
        Line2D([0], [0], color=COL_REF, lw=2.4, label="Supported Reference Spline"),
        Line2D([0], [0], color=COL_EXT, lw=2.0, ls="--", label="Tangent Extrapolation (Method A)"),
        Line2D([0], [0], color=COL_MPC, lw=2.2, ls="--", label="LTV-MPC Predicted Trajectory (D, E, F)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_EST_LEAD, markersize=6.5, label="Estimated Leader (Chase)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_RAW, markersize=4.5, label="Raw 20 Hz Obs. (BEV)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=COL_GT, markeredgecolor="#0F172A", markersize=8.0, label="GT Leader (eval-only, BEV)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.004),
    )
    fig.subplots_adjust(left=0.008, right=0.992, top=0.945, bottom=0.115, wspace=0.02, hspace=0.13)
    out_fig = OUT_DIR / "fig_carla_qualitative.png"
    fig.savefig(out_fig, dpi=220)
    plt.close(fig)

    (OUT_DIR / "fig_carla_qualitative_provenance.json").write_text(
        json.dumps({"target_scoring_s": TARGET_SCORING_S, "coordinate_verification": coord_checks, "panels": provenance}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Saved:", out_fig)


def generate_paired_ablation_timelines() -> None:
    R4_NUM = PROJECT / "results/runs/round4-integration/20261207-final/numeric"
    R5_NUM = PROJECT / "results/runs/round5-six-method/20261208T0058Z-final/numeric"

    pairs = [
        (
            "Raw History",
            ("A: Raw (0.8 s) + LQR/PI", R4_NUM / "baseline", "#64748B", "--"),
            ("D: Raw (1.0 s) + LTV-MPC", R5_NUM / "raw_ltv_mpc", "#2563EB", "-"),
        ),
        (
            "Classical RTS",
            ("B: RTS + LQR/PI", R4_NUM / "classical_rts", "#64748B", "--"),
            ("E: RTS + LTV-MPC", R5_NUM / "classical_rts_ltv_mpc", "#0D9488", "-"),
        ),
        (
            "RTSNet",
            ("C: RTSNet + LQR/PI", R4_NUM / "rtsnet_history", "#64748B", "--"),
            ("F: RTSNet + LTV-MPC", R4_NUM / "rtsnet_ltv_mpc", "#D97706", "-"),
        ),
    ]

    def _load_steer(ep_dir: Path):
        rows = [
            json.loads(l)["snapshot"]
            for l in (ep_dir / "snapshots.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]
        sc = [r for r in rows if r.get("phase") == "scoring"]
        t0 = sc[0]["observation"]["timestamp"]
        t = [r["observation"]["timestamp"] - t0 for r in sc]
        steer = [r["controller"].get("steering_request_rad", np.nan) for r in sc]
        return t, steer

    fig, axes = plt.subplots(3, 1, figsize=(7.0, 4.15), sharex=True, sharey=True, dpi=220)
    for idx, (ax, (group_title, left_spec, right_spec)) in enumerate(zip(axes, pairs)):
        # Driving phase shading
        ax.axvspan(14.0, 31.0, color="#F1F5F9", alpha=0.95, zorder=0)
        if idx == 0:
            ax.text(7.0, 0.305, "Approach", ha="center", va="bottom", fontsize=7.3, color="#475569", clip_on=False)
            ax.text(22.5, 0.305, "90° Turn (3–4 m/s)", ha="center", va="bottom", fontsize=7.3, color="#475569", clip_on=False)
            ax.text(50.5, 0.305, "Re-accel & Cruise (7–16 m/s)", ha="center", va="bottom", fontsize=7.3, color="#475569", clip_on=False)

        for lbl, ep_dir, col, ls in (left_spec, right_spec):
            t, steer = _load_steer(ep_dir)
            ax.plot(t, steer, label=lbl, color=col, linestyle=ls, linewidth=1.15 if ls == "-" else 0.95, alpha=0.93, zorder=3 if ls == "-" else 2)

        ax.axhline(0.0, color="#CBD5E1", lw=0.6, zorder=1)
        ax.set_ylim(-0.22, 0.29)
        ax.set_xlim(0.0, 70.0)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=7.5)
        ax.legend(loc="lower right", ncol=2, fontsize=7.3, frameon=True, framealpha=0.92)
        ax.text(0.012, 0.90, group_title, transform=ax.transAxes, fontsize=8.0, fontweight="bold", va="top", color="#1E293B")

    axes[1].set_ylabel("Steering Command $\\delta_{\\mathrm{cmd}}$ (rad)", fontsize=8.6)
    axes[-1].set_xlabel("Scoring Time $t$ (s)", fontsize=8.6)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.935, bottom=0.115, hspace=0.14)
    out_tl = OUT_DIR / "fig_ablation_timelines.png"
    fig.savefig(out_tl, dpi=220)
    plt.close(fig)
    print("Saved:", out_tl)


def main() -> None:
    generate_carla_six_method()
    generate_paired_ablation_timelines()


if __name__ == "__main__":
    main()
