"""Static CARLA map geometry exporter and offline cache loader."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _trace_waypoint_chain(
    start_wp: Any, end_wp: Any, step_m: float = 2.0, max_steps: int = 200
) -> list[Any]:
    """Walk from start_wp toward end_wp along the same road/lane."""
    chain = [start_wp]
    cur = start_wp
    target_loc = end_wp.transform.location
    for _ in range(max_steps):
        cur_loc = cur.transform.location
        if (
            math.hypot(cur_loc.x - target_loc.x, cur_loc.y - target_loc.y)
            <= step_m * 1.25
        ):
            chain.append(end_wp)
            break
        nxt = cur.next(step_m)
        if not nxt:
            break
        # Prefer same lane_id & road_id
        same = [
            w
            for w in nxt
            if w.road_id == cur.road_id and w.lane_id == cur.lane_id
        ]
        cur = same[0] if same else nxt[0]
        chain.append(cur)
    return chain


def _lane_edges_from_chain(
    chain: list[Any],
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """Return (centerline, left_edge, right_edge) 2D world polylines."""
    center: list[list[float]] = []
    left: list[list[float]] = []
    right: list[list[float]] = []
    for wp in chain:
        loc = wp.transform.location
        yaw = math.radians(wp.transform.rotation.yaw)
        half_w = float(getattr(wp, "lane_width", 3.5)) * 0.5
        # CARLA y-right, CW-yaw: right vector is (-sin(yaw), cos(yaw))
        rx, ry = -math.sin(yaw) * half_w, math.cos(yaw) * half_w
        cx, cy = float(loc.x), float(loc.y)
        center.append([round(cx, 3), round(cy, 3)])
        right.append([round(cx + rx, 3), round(cy + ry, 3)])
        left.append([round(cx - rx, 3), round(cy - ry, 3)])
    return center, left, right


def export_map_cache(
    carla_map: Any, output_path: Path, *, step_m: float = 2.5
) -> Path:
    """Export static road/lane/junction geometry from a CARLA map to JSON."""
    topology = carla_map.get_topology()
    road_polylines: list[list[list[float]]] = []
    lane_centerlines: list[list[list[float]]] = []
    lane_markings: list[list[list[float]]] = []
    junction_polygons: list[list[list[float]]] = []
    seen_junctions: set[int] = set()

    for wp_start, wp_end in topology:
        chain = _trace_waypoint_chain(wp_start, wp_end, step_m=step_m)
        if len(chain) < 2:
            continue
        center, left, right = _lane_edges_from_chain(chain)
        lane_centerlines.append(center)
        if getattr(wp_start, "is_junction", False):
            junc = wp_start.get_junction() if hasattr(wp_start, "get_junction") else None
            jid = getattr(junc, "id", None)
            if jid is not None and jid not in seen_junctions:
                seen_junctions.add(jid)
                bb = getattr(junc, "bounding_box", None)
                if bb is not None:
                    ext = bb.extent
                    loc = bb.location
                    junction_polygons.append(
                        [
                            [round(loc.x - ext.x, 3), round(loc.y - ext.y, 3)],
                            [round(loc.x + ext.x, 3), round(loc.y - ext.y, 3)],
                            [round(loc.x + ext.x, 3), round(loc.y + ext.y, 3)],
                            [round(loc.x - ext.x, 3), round(loc.y + ext.y, 3)],
                        ]
                    )
        else:
            road_polylines.append(left)
            road_polylines.append(right)
            lane_markings.append(center)

    payload = {
        "map_name": str(getattr(carla_map, "name", "unknown")).split("/")[-1],
        "step_m": step_m,
        "road_polylines": road_polylines,
        "lane_centerlines": lane_centerlines,
        "lane_markings": lane_markings,
        "junction_polygons": junction_polygons,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    return output_path
