"""Observer-only acceptance of the actual scoring geometry, outside runtime."""

from leader_following.sim.route_roster import (
    synchronized_route_index,
    validate_capture_scoring_geometry,
)


def capture_geometry_receipt(route_points, scoring_positions, specification, *, route_index_hints=None, ego_speed_mps=None):
    """Return PASS/REJECT evidence without replacing a mismatched label.

    Dynamic speed is not a geometry class and requires an independent declared
    geometry_class. Historical stop_go was explicitly a straight-road scenario.
    Driver hints may precede the final physics interval: resynchronize them to
    actual capture positions here, without changing the driver's control state.
    """
    classes = {"straight", "gentle_curve", "sharp_turn", "s_curve", "roundabout_uturn"}
    stage = specification.get("stage")
    expected = specification.get("geometry_class", specification.get("curvature_class", stage))
    if expected == "stop_go":
        expected = "straight"
    try:
        if stage in classes and expected != stage:
            raise ValueError("REJECT: conflicting declared scoring geometry")
        if expected not in classes:
            raise ValueError("REJECT: explicit scoring geometry class is required")
        target_support = specification.get("geometry_plan", {}).get("target_support_m")
        if expected != "straight" and target_support is None:
            raise ValueError("REJECT: nonstraight capture requires declared full target support")
        if route_index_hints is not None:
            if len(route_index_hints) != len(scoring_positions):
                raise ValueError("REJECT: route hints do not align with capture positions")
            route_index_hints = [
                synchronized_route_index(route_points, point, hint)
                for point, hint in zip(scoring_positions, route_index_hints, strict=True)
            ]
        evidence = validate_capture_scoring_geometry(
            route_points, scoring_positions, expected,
            target_support_m=target_support,
            route_index_hints=route_index_hints,
            ego_speed_mps=ego_speed_mps,
        )
        return {"status": "PASS", "expected_class": expected, **evidence}
    except ValueError as error:
        return {"status": "REJECT", "expected_class": expected, "reason": str(error)}
