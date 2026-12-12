from copy import deepcopy

import pytest

from scripts.run_reference_round import (
    experiment_command,
    executed_job,
    pinned_inputs,
    build_job_plan,
    build_scenario_roster,
    require_completed_training,
)


def source_rosters():
    def scene(name, seconds):
        return {
            "id": name,
            "split": "development",
            "map": "Town01",
            "coordinates_carla_xyz": [[0, 0, 0], [100, 0, 0]],
            "acceptance_criteria": {
                "scoring_duration_s": seconds,
                "minimum_scoring_progress_m": 20,
            },
        }

    return [
        {
            "config_sha256": "old",
            "scenarios": [scene(n, 25) for n in ("gentle_left", "stop_go", "sharp_s")],
        },
        {"config_sha256": "old", "scenarios": [scene("s_curve_leadin", 60)]},
    ]


def test_reference_roster_changes_binding_without_mutating_geometry_or_thresholds():
    original = source_rosters()
    before = deepcopy(original)
    roster = build_scenario_roster(original, "new")
    assert original == before
    assert roster["config_sha256"] == "new"
    expected = {s["id"]: s for r in original for s in r["scenarios"]}
    assert all(s == expected[s["id"]] for s in roster["scenarios"])


def test_reference_plan_uses_full_s_horizon_and_limited_classical_scope():
    roster = build_scenario_roster(source_rosters(), "new")
    jobs = build_job_plan(roster, 0.05)
    assert len(jobs) == 13
    assert {j["frames"] for j in jobs if j["scenario"] == "s_curve_leadin"} == {1200}
    assert {j["scenario"] for j in jobs if j["method"] == "classical_rts"} == {
        "straight",
        "gentle_left",
        "sharp_s",
    }
    assert all(
        j["mode"] == "visualization" for j in jobs if j["method"] != "classical_rts"
    )
    assert all(j["status"] == "NOT RUN" for j in jobs)


def test_reference_roster_rejects_sealed_map_and_missing_required_scene():
    sources = source_rosters()
    sources[1]["scenarios"][0]["map"] = "Town05"
    with pytest.raises(ValueError, match="development"):
        build_scenario_roster(sources, "new")
    with pytest.raises(ValueError, match="Missing"):
        build_scenario_roster(source_rosters()[:1], "new")


@pytest.mark.parametrize("status", ["training", "interrupted"])
def test_reference_release_rejects_unfinished_fit(status):
    with pytest.raises(ValueError, match="completed"):
        require_completed_training(
            {"status": status, "training": {"completed_epochs": 18}}
        )


def test_reference_release_requires_normal_stop_and_real_selected_epoch():
    receipt = {
        "status": "candidate_pending_root_fidelity_validation",
        "training": {
            "completed_epochs": 38,
            "best_epoch": 28,
            "stop_reason": "early_stopping",
        },
    }
    require_completed_training(receipt)
    receipt["training"]["stop_reason"] = None
    with pytest.raises(ValueError, match="stop"):
        require_completed_training(receipt)


def test_commands_use_formal_checkpoint_and_exact_long_horizon(tmp_path):
    job = {
        "scenario": "s_curve_leadin",
        "method": "rtsnet_history",
        "frames": 1200,
        "mode": "visualization",
        "sensor_seed": 276,
    }
    command = experiment_command(job, tmp_path, system_version="identity")
    assert command[command.index("--frames") + 1] == "1200"
    assert "--third-person" in command
    assert "--round-label" in command
    assert command[command.index("--checkpoint") + 1].endswith(
        "reference-checkpoint/rtsnet.pt"
    )
    assert "multimap-pilot" not in " ".join(command)
    classical = experiment_command(
        dict(job, method="classical_rts", mode="batch"),
        tmp_path,
        system_version="identity",
    )
    assert "--checkpoint" not in classical
    assert "--third-person" not in classical


def test_execution_state_does_not_keep_planned_not_run_or_invent_acceptance():
    planned = {"status": "NOT RUN", "method": "baseline"}
    actual = executed_job(planned, {"execution_status": "completed", "exit_code": 1})
    assert actual["status"] == "EXECUTED"
    assert actual["scientific_acceptance"] == "UNASSESSED"
    assert actual["exit_code"] == 1


def test_straight_route_and_visualization_settings_are_pinned(tmp_path):
    from scripts import run_reference_round as module

    settings = {"qualification": {"route_path": "configs/routes/straight.json"}}
    paths = pinned_inputs(tmp_path, settings)
    assert module.ROOT / "configs/routes/straight.json" in paths
    assert module.ROOT / "configs/visualization.toml" in paths
    assert tmp_path / "scenarios.json" in paths


@pytest.mark.parametrize("reuse", [False, True])
def test_missing_pair_archives_still_execute_all_supporting_attempts(
    tmp_path, monkeypatch, reuse
):
    """Workflow failure fixture only; no simulator, CUDA, or research data."""
    from scripts import run_reference_round as module
    from leader_following.sim import server_manager

    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(
        module.subprocess, "check_output", lambda *a, **k: "fixture-head\n"
    )
    monkeypatch.setattr(server_manager, "port_available", lambda port: True)
    run = tmp_path / "run"
    config = run / "inputs/benchmark.toml"
    config.parent.mkdir(parents=True)
    config.write_text(
        '[controller]\nperiod_s=0.05\n[qualification]\nroute_path="configs/routes/straight.json"\n[execution]\nrpc_port=21320\ntraffic_manager_port=21330\n'
    )
    roster = build_scenario_roster(source_rosters(), module.sha(config))
    module.write(run / "scenarios.json", roster)
    module.write(
        run / "run-plan.json",
        {
            "config": "inputs/benchmark.toml",
            "config_sha256": module.sha(config),
            "roster": "scenarios.json",
            "roster_sha256": module.sha(run / "scenarios.json"),
            "jobs": build_job_plan(roster, 0.05),
        },
    )
    for name in (
        "configs/routes/straight.json",
        "configs/visualization.toml",
        "pyproject.toml",
        "uv.lock",
    ):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("fixture")
    fit = tmp_path / "results/rtsnet/formal-90"
    fit.mkdir(parents=True)
    (fit / "rtsnet.pt").write_bytes(b"workflow fixture only")
    (fit / "config.toml").write_bytes(config.read_bytes())
    candidate = {
        "status": "candidate_pending_root_fidelity_validation",
        "config_sha256": module.sha(config),
        "training": {
            "completed_epochs": 75,
            "best_epoch": 70,
            "stop_reason": "epoch_budget",
        },
    }
    module.write(fit / "receipt.json", candidate)
    module.write(fit / "run.json", {"source_code_sha256": {}, "manifests": []})
    module.write(
        fit / "checkpoint-validation.json",
        {"checkpoint_sha256": module.sha(fit / "rtsnet.pt")},
    )
    monkeypatch.setattr(module, "wait_for_reference", lambda *a, **k: candidate)
    monkeypatch.setattr(module, "plot_training", lambda *a: None)
    if reuse:
        old_pair = tmp_path / "old/episodes/straight"
        for method in ("baseline", "rtsnet_history", "classical_rts"):
            module.write(old_pair / method / "manifest.json", {"scoring_frames": 500})
        plan = module.read(run / "run-plan.json")
        plan["reuse"] = "reuse.json"
        module.write(run / "run-plan.json", plan)
        module.write(
            run / "reuse.json",
            {
                "source_run": "old",
                "previous_system_version": "old-system",
                "checkpoint_sha256": module.sha(fit / "rtsnet.pt"),
                "scenarios": {
                    "straight": {
                        "episodes": {
                            m: f"old/episodes/straight/{m}"
                            for m in ("baseline", "rtsnet_history", "classical_rts")
                        },
                        "jobs": [
                            dict(j, execution_status="completed", exit_code=0)
                            for j in plan["jobs"]
                            if j["scenario"] == "straight"
                        ],
                    }
                },
            },
        )
        monkeypatch.setattr(
            module, "verify_reuse_manifest", lambda *a, **k: None, raising=False
        )
    attempted = []
    commands = []

    def command_fixture(command, log_base, **kwargs):
        commands.append(command)
        if "--cpu-receipt" in command:
            module.write(command[command.index("--output") + 1], {"status": "PASS"})
        elif "--method" in command:
            method = command[command.index("--method") + 1]
            attempted.append(method)
            if method == "classical_rts":
                output = module.Path(command[command.index("--output") + 1])
                module.write(
                    output / "manifest.json",
                    {
                        "server": {
                            "exit_verified": True,
                            "ports_released": {
                                str(p): True for p in (21320, 21321, 21322, 21330)
                            },
                        }
                    },
                )
        return {
            "execution_status": "completed",
            "exit_code": 1 if "render" in command else 0,
        }

    monkeypatch.setattr(module, "run_command", command_fixture)
    state = module.execute(run, wait_seconds=1)
    assert (
        attempted.count("baseline")
        == attempted.count("rtsnet_history")
        == (4 if reuse else 5)
    )
    assert attempted.count("classical_rts") == (2 if reuse else 3)
    assert sum(job["status"] == "REUSED" for job in state["jobs"]) == (
        3 if reuse else 0
    )
    assert len(state["jobs"]) == 13
    method_indices = [i for i, c in enumerate(commands) if "--method" in c]
    render_indices = [i for i, c in enumerate(commands) if "render" in c]
    if render_indices:
        assert min(render_indices) > max(method_indices)
    if reuse:
        first_render = commands[min(render_indices)]
        assert first_render[first_render.index("--results-dir") + 1] == str(
            tmp_path / "old/episodes"
        )
        assert first_render[first_render.index("--resolution") + 1] == "2560x1440"
    assert all(export["status"] == "BLOCKED" for export in state["exports"])
    assert state["round1_gate"] == "INCOMPLETE"
    assert state["round2_started"] is False


def test_prepare_records_authorized_successor_in_new_directory(tmp_path, monkeypatch):
    import json
    from scripts import run_reference_round as module

    monkeypatch.setattr(module, "ROOT", tmp_path)
    run = tmp_path / "new"
    inputs = run / "inputs"
    inputs.mkdir(parents=True)
    (inputs / "benchmark.toml").write_text("[controller]\nperiod_s=0.05\n")
    for name, roster in zip(
        ("scenarios-feasible.json", "s-curve-leadin.json"),
        source_rosters(),
        strict=True,
    ):
        (inputs / name).write_text(json.dumps(roster))
    old = tmp_path / "old"
    old.mkdir()
    marker = old / "execution.json"
    marker.write_text('{"stage":"BLOCKED"}')
    binding = {"source_run": "old", "scenarios": {}}
    monkeypatch.setattr(
        module, "build_reuse_manifest", lambda *a, **k: binding, raising=False
    )
    plan = module.prepare(run, reuse_run=old)
    assert plan["reuse"] == "reuse.json"
    assert module.read(run / plan["reuse"]) == binding
    assert marker.read_text() == '{"stage":"BLOCKED"}'
