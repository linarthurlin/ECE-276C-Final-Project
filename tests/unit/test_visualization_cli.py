import base64
from hashlib import sha256
import json
from pathlib import Path

import pytest

from leader_following.visualization.cli import main
from leader_following.visualization.render import main as render_main


@pytest.fixture
def archive(tmp_path):
    source = tmp_path / "source" / "curve"
    rgb = base64.b64encode(bytes([15, 30, 45]) * 16 * 9).decode()
    for method in ("baseline", "rtsnet_history"):
        episode = source / method
        episode.mkdir(parents=True)
        frames = [
            json.dumps(
                {
                    "schema_version": 2,
                    "snapshot": {
                        "camera": {
                            "frame": i,
                            "timestamp": 5.0 + i * 0.125,
                            "width": 16,
                            "height": 9,
                            "rgb": {"rgb_base64": rgb},
                        },
                        "observation": {"frame": i, "timestamp": 5.0 + i * 0.125},
                        "observer": {
                            "follower_position": [i, 0, 0],
                            "leader_position": [10 + i, 0, 0],
                        },
                    },
                }
            )
            for i in range(5)
        ]
        snapshot_bytes = ("\n".join(frames) + "\n").encode()
        (episode / "snapshots.jsonl").write_bytes(snapshot_bytes)
        (episode / "manifest.json").write_text(
            json.dumps(
                {
                    "method": method,
                    "schema_version": 2,
                    "group": "curve",
                    "sensor_model_version": "test",
                    "snapshots_sha256": sha256(snapshot_bytes).hexdigest(),
                    "phase_frame_bounds": {
                        "scoring": {"first_frame": 2, "last_frame": 4}
                    },
                }
            )
        )
    return source


def _run(args, capsys):
    status = main([*map(str, args), "--json"])
    output = capsys.readouterr()
    return status, json.loads(output.out), output.err


def test_inspect_resolves_aliases_precedence_and_camera(archive, tmp_path, capsys):
    settings = tmp_path / "visualization.toml"
    settings.write_text(
        '[visualization]\ntheme = "solar"\nprofile = "research"\n'
        "[video]\ndefault_fps = 24\n"
    )
    status, payload, _ = _run(
        [
            "inspect",
            "--results-dir",
            archive.parent,
            "--methods",
            "B",
            "A",
            "--config",
            settings,
            "--appearance",
            "dark",
            "--fps",
            20,
        ],
        capsys,
    )
    assert status == 0
    spec = payload["groups"][0]["spec"]
    assert spec["methods"] == ["rtsnet_history", "baseline"]
    assert spec["theme"]["family"] == "solar"
    assert spec["theme"]["appearance"] == "dark"
    assert spec["profile"] == "research"
    assert spec["camera_views"] == ["front"]
    assert spec["video"]["fps"] == 20
    assert spec["capabilities"]["baseline"]["capture_fps"] == 8
    assert "chase" in str(spec["warnings"]).lower()


def test_preview_uses_exact_cursor_instead_of_encoder_grid(archive, tmp_path, capsys):
    output = tmp_path / "output"
    status, payload, _ = _run(
        [
            "preview",
            "--results-dir",
            archive,
            "--view",
            "camera",
            "--at",
            "0.31",
            "--output-dir",
            output,
            "--resolution",
            "320x180",
        ],
        capsys,
    )
    assert status == 0
    job = payload["groups"][0]
    assert job["keyframes"][0]["elapsed_s"] == 0.31
    assert job["keyframes"][0]["methods"]["baseline"]["record_elapsed_s"] == 0.25
    manifest = Path(job["manifest"])
    assert manifest.name == "artifact-manifest.json"
    assert manifest.parent.name == "metadata"
    assert (manifest.parent.parent / "keyframes" / "preview-camera.png").is_file()
    spec = json.loads(manifest.read_text())["spec"]
    assert spec["preview"] == {"view": "camera", "at_s": 0.31}
    assert spec["single_method"] is None


@pytest.mark.parametrize(
    "extra",
    [
        ["--methods", "A", "baseline"],
        ["--methods", "C"],
        ["--speed", "nan"],
        ["--resolution", "321x181"],
        ["--show-layer", "unknown"],
        ["--show-layer", "bev-raw", "--hide-layer", "bev-raw"],
        ["--plot", "unknown"],
        ["--time", "0.25", "0.2"],
        ["--camera-views", "front", "chase"],
    ],
)
def test_invalid_resolved_inputs(archive, capsys, extra):
    status, output, error = _run(["inspect", "--results-dir", archive, *extra], capsys)
    assert status == 2
    assert output["error"]
    assert error


def test_render_dry_run_and_subcommand_adapter(archive, tmp_path, capsys):
    out = tmp_path / "outputs"
    status = render_main(
        [
            "render",
            "--results-dir",
            str(archive),
            "--artifacts",
            "camera",
            "--output-dir",
            str(out),
            "--dry-run",
            "--json",
        ]
    )
    assert status == 0
    data = json.loads(capsys.readouterr().out)
    assert data["groups"][0]["planned_artifacts"] == ["videos/camera-comparison.mp4"]
    assert not out.exists()


def test_real_encode_verify_and_tamper(archive, tmp_path, capsys):
    output = tmp_path / "output"
    status, payload, _ = _run(
        [
            "render",
            "--results-dir",
            archive,
            "--artifacts",
            "bev",
            "keyframes",
            "--resolution",
            "320x180",
            "--fps",
            "20",
            "--speed",
            "2",
            "--time",
            "0.14",
            "0.4",
            "--output-dir",
            output,
        ],
        capsys,
    )
    assert status == 0
    manifest = Path(payload["groups"][0]["manifest"])
    job = manifest.parent.parent
    status, checked, _ = _run(
        ["verify", "--manifest", manifest, "--results-dir", archive.parent, "--deep"],
        capsys,
    )
    assert status == 0
    assert checked["media"]["videos/bev-following.mp4"]["frame_count"] == 3
    png = next((job / "keyframes").glob("*.png"))
    png.write_bytes(b"broken")
    status, checked, _ = _run(["verify", "--manifest", manifest], capsys)
    assert status == 3
    assert "hash" in str(checked["errors"])


def test_themes_list_exact_tokens(capsys):
    status, output, _ = _run(["themes", "--theme", "solar"], capsys)
    assert status == 0
    assert [x["appearance"] for x in output["themes"]] == ["light", "dark"]
    assert all(x["colors"]["background"].startswith("#") for x in output["themes"])


def test_explicit_unrecorded_layer_is_not_silently_accepted(archive, capsys):
    status, output, _ = _run(
        ["inspect", "--results-dir", archive, "--show-layer", "front-centroid"], capsys
    )
    assert status == 2
    assert "not recorded" in output["error"]

def test_native_scoring_endpoint_and_shorter_failed_arm(archive):
    from leader_following.visualization.cli import _prepare, parser

    for method in ("baseline", "rtsnet_history"):
        path = archive / method / "snapshots.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for i, row in enumerate(rows):
            row["snapshot"]["camera"]["timestamp"] = 5 + i * 0.05
            row["snapshot"]["observation"]["timestamp"] = 5 + i * 0.05
        if method == "baseline":
            rows = rows[:4]
        payload = ("\n".join(map(json.dumps, rows)) + "\n").encode()
        path.write_bytes(payload)
        manifest_path = path.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["snapshots_sha256"] = sha256(payload).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
    args = parser().parse_args([
        "render", "--results-dir", str(archive), "--methods", "A", "B",
        "--phase", "scoring", "--fps", "20", "--dry-run",
    ])
    _, inputs, _, _ = _prepare(args, archive)
    assert len(inputs.timeline) == 3
    assert inputs.timeline[-1].slots["rtsnet_history"].record.frame == 4
    assert inputs.timeline[-1].slots["baseline"].state == "terminated"


def test_single_method_mode_and_mode_validation(archive, tmp_path, capsys):
    output = tmp_path / "out_single"
    status, payload, _ = _run(
        [
            "preview",
            "--results-dir",
            archive,
            "--methods",
            "A",
            "--at",
            "0.2",
            "--output-dir",
            output,
        ],
        capsys,
    )
    assert status == 0
    assert (output / "visualization" / "curve").exists()

    status, err_payload, _ = _run(
        ["inspect", "--results-dir", archive, "--methods", "A", "B", "--mode", "quad"],
        capsys,
    )
    assert status == 2
    assert "requires 4 method" in err_payload["error"]


def test_quad_round3_aliases_and_round2_compat(tmp_path, capsys):
    source = tmp_path / "round3" / "curve"
    rgb = base64.b64encode(bytes([20, 40, 60]) * 16 * 9).decode()
    for method in ("baseline", "classical_rts", "rtsnet_history", "rtsnet_ltv_mpc"):
        ep = source / method
        ep.mkdir(parents=True)
        frames = [
            json.dumps(
                {
                    "schema_version": 2,
                    "snapshot": {
                        "camera": {"frame": i, "timestamp": 5.0 + i * 0.1, "width": 16, "height": 9, "rgb": {"rgb_base64": rgb}},
                        "observation": {"frame": i, "timestamp": 5.0 + i * 0.1, "follower_speed_mps": 12.5},
                        "observer": {"follower_position": [i, 0, 0], "leader_position": [10 + i, 0, 0]},
                        "controller": {"steering_request_rad": -0.05},
                    },
                }
            )
            for i in range(4)
        ]
        sb = ("\n".join(frames) + "\n").encode()
        (ep / "snapshots.jsonl").write_bytes(sb)
        (ep / "manifest.json").write_text(
            json.dumps(
                {
                    "method": method,
                    "experiment_round": 3,
                    "schema_version": 2,
                    "group": "curve",
                    "sensor_model_version": "test",
                    "snapshots_sha256": sha256(sb).hexdigest(),
                }
            )
        )
    status, payload, _ = _run(
        ["inspect", "--results-dir", source, "--methods", "A", "B", "C", "D"],
        capsys,
    )
    assert status == 0
    spec = payload["groups"][0]["spec"]
    assert spec["mode"] == "quad"
    assert spec["methods"] == ["baseline", "classical_rts", "rtsnet_history", "rtsnet_ltv_mpc"]
    assert spec["source"]["classical_rts"]["method_label"] == "Method B"
    assert spec["source"]["rtsnet_history"]["method_label"] == "Method C"
    assert spec["source"]["rtsnet_ltv_mpc"]["method_label"] == "Method D"

    out = tmp_path / "quad_out"
    status, _, _ = _run(
        ["preview", "--results-dir", source, "--methods", "A", "B", "C", "D", "--at", "0.1", "--output-dir", out],
        capsys,
    )
    assert status == 0
    assert list((out / "visualization" / "curve").glob("*/keyframes/preview-dashboard.png"))

    status, err_payload, _ = _run(
        ["inspect", "--results-dir", source, "--methods", "A", "B", "C"],
        capsys,
    )
    assert status == 2
    assert "Unsupported method count" in err_payload["error"]
