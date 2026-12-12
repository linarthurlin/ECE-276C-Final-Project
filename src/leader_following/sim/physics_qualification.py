"""Bounded two-vehicle physical validity experiment using owned CARLA."""

import argparse
import json
import math
from pathlib import Path
import traceback
import numpy as np

from leader_following.config import load_benchmark, file_digest
from leader_following.sim.carla_session import CarlaSession
from leader_following.sim.server_manager import (
    ManagedServer,
    ServerOptions,
    port_available,
)
from leader_following.sim.sensor_sync import FrameSynchronizer
from leader_following.sim.ego_motion import planar_speed_mps
from leader_following.sim.vehicle_physics import (
    actor_telemetry,
    ground_sample,
    physics_properties,
    settled,
    validate_timestep,
    ScenarioDriver,
    apply_vehicle_controls,
)


def straight_route(world_map, minimum_m=100):
    for spawn in world_map.get_spawn_points():
        first = world_map.get_waypoint(spawn.location)
        points = [first]
        current = first
        for _ in range(int(minimum_m / 2)):
            options = current.next(2.0)
            if not options:
                break
            current = min(
                options,
                key=lambda p: abs(
                    math.remainder(
                        p.transform.rotation.yaw - first.transform.rotation.yaw, 360
                    )
                ),
            )
            if (
                abs(
                    math.remainder(
                        current.transform.rotation.yaw - first.transform.rotation.yaw,
                        360,
                    )
                )
                > 2
                or abs(current.transform.location.z - first.transform.location.z) > 0.4
            ):
                break
            points.append(current)
        if len(points) > minimum_m / 2:
            return spawn, points
    raise ValueError(
        "No qualified flat straight route among installed recommended spawn points"
    )


def summarize(rows, settings, events, required):
    checks = {}
    details = {}
    for role in ("ego", "leader"):
        grouped = {
            name: [r[role] for r in rows if r["phase"] == name]
            for name in ("stationary", "acceleration", "braking", "steering")
        }
        stat = grouped["stationary"]
        acc = grouped["acceleration"]
        brake = grouped["braking"]
        steer = grouped["steering"]
        ground = [
            r[role]["origin_above_road_m"]
            for r in rows
            if r["phase"] not in ("settling", "collision")
            and r[role]["origin_above_road_m"] is not None
        ]
        baseline = (
            float(
                np.median(
                    [
                        r["origin_above_road_m"]
                        for r in stat
                        if r["origin_above_road_m"] is not None
                    ]
                )
            )
            if any(r["origin_above_road_m"] is not None for r in stat)
            else None
        )
        drift = max(r["z_m"] for r in stat) - min(r["z_m"] for r in stat)
        maximum = max(r["speed_mps"] for r in acc)
        stop = brake[-1]["speed_mps"]
        yaw = abs(math.remainder(steer[-1]["yaw_deg"] - steer[0]["yaw_deg"], 360))
        deviation = (
            max((abs(h - baseline) for h in ground), default=None)
            if baseline is not None
            else None
        )
        result = {
            "stationary_z_drift_m": drift,
            "maximum_acceleration_speed_mps": maximum,
            "end_braking_speed_mps": stop,
            "steering_yaw_change_deg": yaw,
            "stationary_origin_above_road_m": baseline,
            "motion_height_deviation_m": deviation,
            "ground_samples": len(ground),
            "ground_sample_policy": "last sampled road rays refreshed every five ticks",
        }
        details[role] = result
        checks[role + "_stationary"] = (
            "PASS" if drift <= required["stationary_vertical_drift_m"] else "FAIL"
        )
        checks[role + "_acceleration"] = (
            "PASS"
            if maximum > required["minimum_acceleration_speed_mps"]
            and max(r["applied_control"]["throttle"] for r in acc) > 0.1
            else "FAIL"
        )
        checks[role + "_braking"] = (
            "PASS"
            if stop < required["maximum_stopped_speed_mps"]
            and maximum - stop > 1
            and max(r["applied_control"]["brake"] for r in brake) > 0.7
            else "FAIL"
        )
        checks[role + "_steering"] = (
            "PASS" if yaw > required["minimum_steering_yaw_deg"] else "FAIL"
        )
        checks[role + "_ground_relative"] = (
            "PASS"
            if deviation is not None
            and deviation <= required["motion_height_deviation_m"]
            else "FAIL"
        )
        checks[role + "_active"] = (
            "PASS" if all(r[role]["active"] for r in rows) else "FAIL"
        )
    validate_timestep(settings)
    checks["substepping"] = "PASS"
    checks["native_collision_event"] = "PASS" if events else "FAIL"
    return {
        "checks": checks,
        "vehicles": details,
        "status": "PASS" if all(v == "PASS" for v in checks.values()) else "FAIL",
    }


def run(
    output, mode="batch", map_name=None, config_path=Path("configs/benchmark.toml")
):
    import carla

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = load_benchmark(config_path)
    cfg = config["physics_qualification"]
    dt = config["simulator"]["fixed_delta_seconds"]
    map_name = map_name or cfg["map"]
    # One shared benchmark; override only the selected scenario map in memory.
    config["experiment"]["groups"] = [
        {"id": "physics_probe", "map": map_name, "paired_seed": 1111}
    ]
    manager = ManagedServer(
        ServerOptions(
            Path(config["simulator"]["executable"]),
            port=config["execution"]["rpc_port"],
            traffic_manager_port=config["execution"]["traffic_manager_port"],
            offscreen_verified=True,
            log_path=output / "server.log",
            temp_directory=output / "temp",
        )
    )
    rows = []
    events = []
    receipt = {
        "scope": "physical_validity_diagnostic",
        "map_requested": map_name,
        "mode": mode,
        "config_sha256": file_digest(config_path),
        "config": config,
        "tire_contact_state": "NOT AVAILABLE: geometry/kinematics/visual evidence only",
    }

    def phase(s):
        print(s, flush=True)
        with (output / "phases.log").open("a", encoding="utf-8") as f:
            f.write(s + "\n")

    try:
        with CarlaSession(
            manager,
            config,
            "physics_probe",
            fixed_delta_seconds=dt,
            connection_timeout=120,
            rpc_timeout=120,
            no_rendering_mode=mode == "batch",
            phase_logger=phase,
        ) as session:
            session.prepare_episode()
            world = session.world
            world.set_weather(carla.WeatherParameters.ClearNoon)
            receipt["available_maps"] = session.client.get_available_maps()
            receipt["map_actual"] = world.get_map().name
            settings = world.get_settings()
            receipt["world_settings"] = {
                k: getattr(settings, k)
                for k in (
                    "synchronous_mode",
                    "fixed_delta_seconds",
                    "no_rendering_mode",
                    "substepping",
                    "max_substep_delta_time",
                    "max_substeps",
                    "tile_stream_distance",
                    "actor_active_distance",
                )
            }
            validate_timestep(receipt["world_settings"])
            spawn, waypoints = straight_route(world.get_map())
            library = world.get_blueprint_library()
            geometry = [
                [w.transform.location.x, w.transform.location.y, w.transform.location.z]
                for w in waypoints
            ]
            receipt["route"] = geometry
            recommended_lift = spawn.location.z - waypoints[0].transform.location.z
            receipt["spawn_policy"] = {
                "source": "map.get_spawn_points recommended ego pose",
                "recommended_road_clearance_m": recommended_lift,
                "leader": "same map-recommended clearance over forward waypoint; no running pose overrides",
            }
            actors = {}
            for role, bpname, index in (
                ("ego", config["vehicle"]["blueprint"], 0),
                ("leader", config["vehicle"]["leader_blueprint"], 10),
            ):
                bp = library.find(bpname)
                bp.set_attribute("role_name", "hero" if role == "ego" else "leader")
                transform = spawn if role == "ego" else waypoints[index].transform
                if role == "leader":
                    transform.location.z += recommended_lift
                actor = session.own_actor(world.spawn_actor(bp, transform))
                actors[role] = actor
                actor.set_simulate_physics(True)
                actor.set_enable_gravity(True)
                actor.apply_control(carla.VehicleControl(brake=1))
            session.tick()
            receipt["vehicle_physics"] = {
                r: physics_properties(a) for r, a in actors.items()
            }
            receipt["physics_policy"] = {
                "simulate_physics_commanded": True,
                "gravity_commanded": True,
                "autopilot": False,
                "traffic_manager_used": False,
                "hybrid_physics": False,
                "pose_overwrites_after_spawn": False,
                "target_velocity_forcing": False,
            }
            for role, actor in actors.items():
                if not actor.is_active:
                    raise RuntimeError("Inactive actor before native sensor")
                detector = session.own_actor(
                    world.spawn_actor(
                        library.find("sensor.other.collision"),
                        carla.Transform(),
                        attach_to=actor,
                    ),
                    sensor=True,
                )
                detector.listen(
                    lambda e, role=role: events.append(
                        {
                            "role": role,
                            "frame": e.frame,
                            "other_actor": e.other_actor.id,
                        }
                    )
                )
            cameras = {}
            if mode == "visualization":
                for name, mount in (
                    (
                        "side",
                        carla.Transform(
                            carla.Location(x=10, y=-12, z=1.4), carla.Rotation(yaw=90)
                        ),
                    ),
                    (
                        "chase",
                        carla.Transform(
                            carla.Location(x=-6, z=3), carla.Rotation(pitch=-12)
                        ),
                    ),
                ):
                    bp = library.find("sensor.camera.rgb")
                    for k, v in {
                        "image_size_x": 1280,
                        "image_size_y": 720,
                        "fov": 90,
                        "sensor_tick": dt,
                    }.items():
                        bp.set_attribute(k, str(v))
                    camera = session.own_actor(
                        world.spawn_actor(bp, mount, attach_to=actors["ego"]),
                        sensor=True,
                    )
                    sync = FrameSynchronizer()
                    session.own_cleanup(sync.close)
                    camera.listen(sync.push)
                    cameras[name] = sync
                    (output / name).mkdir()
            # Sensor registration is not an image-ready barrier. Advance a
            # bounded unscored GPU warmup before exact-frame camera reads.
            if cameras:
                for _ in range(3):
                    session.tick()
            grounds = {r: {"height_m": None} for r in actors}
            ticks = 0

            def sample(stage, save=False):
                nonlocal ticks
                frame = session.tick()
                snap = world.get_snapshot()
                ticks += 1
                row = {
                    "frame": frame,
                    "timestamp_s": snap.timestamp.elapsed_seconds,
                    "phase": stage,
                }
                for role, actor in actors.items():
                    state = snap.find(actor.id)
                    if ticks % 5 == 0 or grounds[role]["height_m"] is None:
                        grounds[role] = ground_sample(
                            world,
                            actor,
                            state.get_transform(),
                            cfg["road_layer_tolerance_m"],
                        )
                    row[role] = actor_telemetry(actor, state, grounds[role])
                rows.append(row)
                for name, sync in cameras.items():
                    image = sync.read(frame, timeout=10)
                    if save:
                        image.save_to_disk(
                            str(output / name / f"{stage}-{frame:06d}.png")
                        )
                return row

            window = max(2, round(cfg["settle_window_s"] / dt))
            for i in range(round(cfg["settle_timeout_s"] / dt)):
                row = sample("settling", save=i in (0, window, 2 * window))
                if all(
                    settled(
                        [r[role] for r in rows],
                        window,
                        cfg["settle_vertical_speed_mps"],
                        cfg["settle_vertical_drift_m"],
                        cfg["attitude_limit_deg"],
                    )
                    for role in actors
                ):
                    break
            else:
                raise RuntimeError("Physical settling timeout")
            receipt["settling_ticks"] = i + 1
            phase("settled")
            for phase_config in cfg["phases"]:
                name = phase_config["name"]
                count = round(phase_config["duration_s"] / dt)
                control = {k: phase_config[k] for k in ("throttle", "brake", "steer")}
                phase(name)
                apply_vehicle_controls(
                    session.client,
                    [
                        (actor, carla.VehicleControl(**control))
                        for actor in actors.values()
                    ],
                )
                for i in range(count):
                    sample(name, save=i == count - 1)
            leader = actors["leader"]
            ego = actors["ego"]
            lead = leader.get_location()
            start = ego.get_location()
            yaw = math.radians(leader.get_transform().rotation.yaw)
            goal = np.array([lead.x + 8 * math.cos(yaw), lead.y + 8 * math.sin(yaw)])
            line = np.linspace(
                [start.x, start.y],
                goal,
                max(4, int(math.hypot(goal[0] - start.x, goal[1] - start.y) / 2)),
            )
            driver = ScenarioDriver(
                line,
                config["vehicle"]["wheelbase_m"],
                config["limits"]["full_scale_steering_rad"],
            )
            leader.apply_control(carla.VehicleControl(brake=1, hand_brake=True))
            events.clear()
            phase("collision")
            for i in range(round(cfg["collision_timeout_s"] / dt)):
                t = ego.get_transform()
                command = driver.command(
                    (t.location.x, t.location.y),
                    t.rotation.yaw,
                    planar_speed_mps(ego),
                    5,
                    dt_s=dt,
                )
                apply_vehicle_controls(
                    session.client, [(ego, carla.VehicleControl(**command))]
                )
                sample("collision", save=i % 20 == 0)
                if events:
                    break
            receipt.update(summarize(rows, receipt["world_settings"], events, cfg))
            receipt["collision_events"] = events
    except BaseException:
        receipt["status"] = "FAIL"
        receipt["error"] = traceback.format_exc()
        phase(receipt["error"])
    finally:
        with (output / "telemetry.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, allow_nan=False) + "\n")
        receipt["server"] = {
            "pid": manager.pid,
            "exit_verified": manager.exit_verified,
            "ports_released": {str(p): port_available(p) for p in manager.ports},
        }
        receipt["telemetry_sha256"] = file_digest(output / "telemetry.jsonl")
        (output / "receipt.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=("batch", "visualization"), default="batch")
    p.add_argument("--map")
    p.add_argument("--config", type=Path, default=Path("configs/benchmark.toml"))
    a = p.parse_args()
    r = run(a.output, a.mode, a.map, a.config)
    print(json.dumps({k: r[k] for k in ("status", "server")}))
    raise SystemExit(0 if r["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
