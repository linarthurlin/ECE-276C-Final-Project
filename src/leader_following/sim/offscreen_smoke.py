"""Verify the bounded CARLA 0.9.16 off-screen RGB smoke receipt."""

import json
from pathlib import Path

from leader_following.config import file_digest


DEFAULT_OFFSCREEN_RECEIPT = Path(
    "reports/experiments/setup/carla-0.9.16-offscreen-rgb-smoke.json"
)


def _unique_receipt_object(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate fields")
    return fields


def verify_offscreen_smoke(receipt_path: Path, executable: Path) -> bool:
    """Authorize off-screen RGB for the executable identified by the smoke."""

    label = "CARLA 0.9.16 off-screen RGB smoke receipt"
    try:
        receipt = json.loads(
            receipt_path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_receipt_object,
        )
    except (OSError, ValueError) as error:
        raise ValueError(
            f"Unable to read {label} at {receipt_path}: {error}"
        ) from error
    if (
        not isinstance(receipt, dict)
        or type(receipt.get("schema_version")) is not int
        or receipt["schema_version"] != 1
        or receipt.get("kind") != "carla-offscreen-rgb-smoke"
        or receipt.get("carla_client_version") != "0.9.16"
        or receipt.get("carla_server_version") != "0.9.16"
    ):
        raise ValueError(f"Invalid {label} schema or versions")

    frame = receipt.get("rgb_frame")
    tick_limit = receipt.get("probe_tick_limit")
    if (
        receipt.get("offscreen_rendering") != "-RenderOffScreen"
        or receipt.get("camera_rendering_enabled") is not True
        or receipt.get("ue_viewport_open") is not False
        or receipt.get("no_rendering_mode") is not False
        or type(tick_limit) is not int
        or not 1 <= tick_limit <= 8
        or not isinstance(frame, dict)
        or any(
            type(frame.get(key)) is not int
            for key in ("frame_id", "width", "height", "rgb_min", "rgb_max")
        )
        or frame["frame_id"] < 0
        or min(frame["width"], frame["height"]) <= 0
        or not 0 <= frame["rgb_min"] < frame["rgb_max"] <= 255
    ):
        raise ValueError(f"Invalid {label} rendering or RGB frame evidence")

    shutdown = receipt.get("shutdown_receipt")
    if (
        not isinstance(shutdown, dict)
        or shutdown.get("server_exit_verified") is not True
        or type(shutdown.get("server_pid")) is not int
        or shutdown["server_pid"] <= 0
        or type(shutdown.get("server_exit_code")) is not int
        or type(shutdown.get("rpc_port")) is not int
        or not 1024 <= shutdown["rpc_port"] <= 65533
        or type(shutdown.get("traffic_manager_port")) is not int
        or not 1024 <= shutdown["traffic_manager_port"] <= 65535
    ):
        raise ValueError(f"Invalid {label} owned server shutdown evidence")
    rpc, tm = shutdown["rpc_port"], shutdown["traffic_manager_port"]
    ports = shutdown.get("ports_released")
    expected_ports = {str(rpc), str(rpc + 1), str(rpc + 2), str(tm)}
    if (
        len(expected_ports) != 4
        or not isinstance(ports, dict)
        or ports.keys() != expected_ports
        or any(released is not True for released in ports.values())
    ):
        raise ValueError(f"Invalid {label} four-port release evidence")

    if receipt.get("executable_sha256") != file_digest(executable):
        raise ValueError(f"{label} executable SHA-256 does not match {executable}")
    return True
