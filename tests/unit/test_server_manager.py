from pathlib import Path
from unittest.mock import Mock

import pytest

from leader_following.sim.server_manager import ManagedServer, ServerOptions


def options(*, port=24500, traffic_manager_port=8000):
    return ServerOptions(
        Path("server.exe"),
        port=port,
        traffic_manager_port=traffic_manager_port,
        startup_timeout=0.03,
        shutdown_timeout=0.03,
        poll_interval=0.001,
        offscreen_verified=True,
    )


def test_production_server_requires_windows_crash_ownership(monkeypatch):
    from types import SimpleNamespace
    from leader_following.sim import server_manager

    monkeypatch.setattr(server_manager, "os", SimpleNamespace(name="posix"))
    with pytest.raises(RuntimeError, match="Windows"):
        with ManagedServer(options(), port_available=lambda _: True):
            pytest.fail("production launch must fail before spawn")


def test_refuses_unmanaged_server_without_starting_process():
    spawn = Mock()
    with pytest.raises(RuntimeError, match="in use"):
        with ManagedServer(options(), spawn=spawn, port_available=lambda p: False):
            pass
    spawn.assert_not_called()


def test_success_owns_process_and_releases_ports():
    process = Mock(pid=12)
    process.poll.return_value = None
    process.wait.return_value = 0
    occupied = set()

    def spawn(*args, **kwargs):
        occupied.add(24500)
        return process

    process.terminate.side_effect = lambda: occupied.clear()
    with ManagedServer(
        options(), spawn=spawn, port_available=lambda p: p not in occupied
    ) as manager:
        assert manager.pid == 12
        assert manager.ownership_token
        assert "-RenderOffScreen" in manager.command
    process.terminate.assert_called_once()
    assert not occupied


def test_startup_timeout_stops_owned_process():
    process = Mock(pid=13)
    process.poll.return_value = None
    with pytest.raises(TimeoutError):
        with ManagedServer(
            options(), spawn=Mock(return_value=process), port_available=lambda p: True
        ):
            pass
    process.terminate.assert_called_once()


def test_second_manager_rejected_when_port_leases_overlap():
    occupied = set()

    def spawn(*args, **kwargs):
        process = Mock(pid=14)
        process.poll.return_value = None
        process.terminate.side_effect = lambda: occupied.clear()
        occupied.add(24500)
        return process

    with ManagedServer(
        options(), spawn=spawn, port_available=lambda p: p not in occupied
    ):
        with pytest.raises(RuntimeError, match="already"):
            with ManagedServer(options(), spawn=Mock(), port_available=lambda p: True):
                pass


def test_distinct_managed_servers_can_run_concurrently_and_close_independently():
    occupied = set()
    processes = {}

    def make_server(settings, pid):
        process = Mock(pid=pid)
        process.poll.return_value = None
        processes[settings.port] = process

        def spawn(*args, **kwargs):
            occupied.add(settings.port)
            process.terminate.side_effect = lambda: occupied.discard(settings.port)
            return process

        return ManagedServer(
            settings, spawn=spawn, port_available=lambda p: p not in occupied
        )

    first = make_server(options(port=24500, traffic_manager_port=8000), 30)
    second = make_server(options(port=24600, traffic_manager_port=9000), 31)
    first.__enter__()
    second.__enter__()
    try:
        assert first.process is processes[24500]
        assert second.process is processes[24600]
        first.close()
        assert not first.process
        processes[24500].terminate.assert_called_once()
        processes[24600].terminate.assert_not_called()
        assert second.process is processes[24600]
        assert processes[24600].poll() is None
        assert 24600 in occupied
    finally:
        second.close()
    processes[24600].terminate.assert_called_once()
    assert not occupied


def test_unverified_offscreen_requires_explicit_probe():
    settings = options()
    settings.offscreen_verified = False
    with pytest.raises(ValueError, match="smoke"):
        ManagedServer(settings)


def test_terminate_timeout_escalates_only_owned_pid():
    import subprocess

    process = Mock(pid=20)
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("server", 0.03), 0]
    occupied = set()

    def spawn(*args, **kwargs):
        occupied.add(24500)
        return process

    process.kill.side_effect = lambda: occupied.clear()
    with ManagedServer(
        options(), spawn=spawn, port_available=lambda p: p not in occupied
    ):
        pass
    process.kill.assert_called_once()
    assert process.wait.call_count == 2


def test_owned_job_handle_is_closed_before_waiting_for_server_exit():
    process = Mock(pid=21)
    process.poll.return_value = None
    calls = []
    occupied = set()
    process.wait.side_effect = lambda timeout: calls.append("wait") or 0

    def spawn(*args, **kwargs):
        occupied.add(24500)
        return process

    manager = ManagedServer(
        options(), spawn=spawn, port_available=lambda p: p not in occupied
    )
    manager.__enter__()
    manager._close_job = lambda: (calls.append("job_close"), occupied.clear())

    manager.close()

    assert calls == ["job_close", "wait"]
    process.terminate.assert_not_called()
    assert manager.exit_verified


def test_spawn_failure_releases_port_leases():
    with pytest.raises(OSError, match="spawn"):
        with ManagedServer(
            options(),
            spawn=Mock(side_effect=OSError("spawn")),
            port_available=lambda p: True,
        ):
            pass
    with pytest.raises(TimeoutError):
        with ManagedServer(
            options(),
            spawn=Mock(return_value=Mock(poll=Mock(return_value=None))),
            port_available=lambda p: True,
        ):
            pass


def test_process_exit_during_startup_is_not_retried():
    process = Mock(pid=22)
    process.poll.return_value = 1
    spawn = Mock(return_value=process)
    with pytest.raises(RuntimeError, match="exited during startup"):
        with ManagedServer(options(), spawn=spawn, port_available=lambda p: True):
            pass
    spawn.assert_called_once()
    process.wait.assert_called_once()


def test_port_release_failure_is_reported():
    process = Mock(pid=23)
    process.poll.return_value = None
    occupied = set()

    def spawn(*args, **kwargs):
        occupied.add(24500)
        return process

    with pytest.raises(RuntimeError, match="not released"):
        with ManagedServer(
            options(), spawn=spawn, port_available=lambda p: p not in occupied
        ):
            pass


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 0, -1])
def test_server_rejects_unbounded_timeouts(value):
    with pytest.raises(ValueError):
        ServerOptions(Path("server.exe"), startup_timeout=value)


@pytest.mark.parametrize("host", ["0.0.0.0", "127.0.0.1"])
def test_port_probe_rejects_real_wildcard_and_loopback_listeners(host):
    import socket
    from leader_following.sim.server_manager import port_available

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((host, 0))
        listener.listen(1)
        selected = listener.getsockname()[1]
        assert not port_available(selected)
    assert port_available(selected)


def test_optional_server_log_is_closed_after_owned_shutdown(tmp_path):
    process = Mock(pid=24)
    process.poll.return_value = None
    occupied = set()
    streams = []

    def spawn(*args, **kwargs):
        streams.append(kwargs["stdout"])
        kwargs["stdout"].write(b"owned server startup\n")
        occupied.add(24500)
        return process

    process.terminate.side_effect = lambda: occupied.clear()
    settings = options()
    settings.log_path = tmp_path / "server.log"
    with ManagedServer(
        settings, spawn=spawn, port_available=lambda p: p not in occupied
    ):
        pass
    assert streams[0].closed
    assert settings.log_path.read_bytes().startswith(
        b"owned server startup\nMANAGED_START pid=24 token="
    )


def test_custom_temp_directory_is_passed_as_child_temp_and_tmp(tmp_path):
    process = Mock(pid=241)
    process.poll.return_value = None
    occupied = set()
    captured = {}

    def spawn(command, **kwargs):
        captured.update(kwargs["env"])
        occupied.add(24500)
        return process

    process.terminate.side_effect = lambda: occupied.clear()
    settings = options()
    settings.temp_directory = tmp_path / "episode-01"
    with ManagedServer(
        settings, spawn=spawn, port_available=lambda p: p not in occupied
    ):
        pass

    assert settings.temp_directory.is_dir()
    assert captured["TEMP"] == str(settings.temp_directory.resolve())
    assert captured["TMP"] == str(settings.temp_directory.resolve())


def test_managed_server_passes_writable_carla_cache_to_child(monkeypatch):
    process = Mock(pid=242)
    process.poll.return_value = None
    occupied = set()
    captured = {}

    def spawn(command, **kwargs):
        captured.update(kwargs["env"])
        occupied.add(24500)
        return process

    process.terminate.side_effect = lambda: occupied.clear()
    monkeypatch.delenv("CARLA_CACHE_DIR", raising=False)
    with ManagedServer(
        options(), spawn=spawn, port_available=lambda p: p not in occupied
    ):
        pass

    expected = Path(__file__).resolve().parents[2] / "results" / "carla-cache"
    assert captured["CARLA_CACHE_DIR"] == str(expected.resolve())
    assert expected.is_dir()


@pytest.mark.parametrize("failure", ["terminate", "kill", "second_wait"])
def test_failed_shutdown_preserves_live_process_ownership_until_retry(failure):
    import subprocess

    process = Mock(pid=25)
    process.poll.return_value = None
    process.wait.side_effect = subprocess.TimeoutExpired("server", 0.03)
    if failure == "terminate":
        process.terminate.side_effect = OSError("terminate refused")
    if failure == "kill":
        process.kill.side_effect = OSError("kill refused")
    occupied = set()

    def spawn(*args, **kwargs):
        occupied.add(24500)
        return process

    manager = ManagedServer(
        options(), spawn=spawn, port_available=lambda p: p not in occupied
    )
    manager.__enter__()
    token = manager.ownership_token
    try:
        with pytest.raises(RuntimeError, match="shutdown failed"):
            manager.close()
        assert manager.process is process
        assert manager.pid == 25
        assert manager.ownership_token == token
        assert not manager.exit_verified
        other_options = options()
        other_options.port = 24600
        with pytest.raises(RuntimeError, match="already"):
            with ManagedServer(
                other_options, spawn=Mock(), port_available=lambda p: True
            ):
                pass
    finally:
        occupied.clear()
        process.poll.return_value = 0
        process.wait.side_effect = None
        process.wait.return_value = 0
        manager.close()
    assert manager.process is None
    assert manager.exit_verified


def test_shutdown_exit_evidence_survives_clearing_process_handle():
    process = Mock(pid=26)
    process.poll.return_value = None
    process.wait.return_value = -15
    occupied = set()

    def spawn(*args, **kwargs):
        occupied.add(24500)
        return process

    process.terminate.side_effect = lambda: occupied.clear()
    manager = ManagedServer(
        options(), spawn=spawn, port_available=lambda p: p not in occupied
    )
    with manager:
        pass
    assert manager.exit_verified
    assert manager.exit_code == -15


def test_reused_manager_does_not_reuse_exit_evidence_for_new_process():
    import subprocess

    process = Mock(pid=27)
    process.poll.return_value = None
    process.wait.return_value = 0
    occupied = set()

    def spawn(*args, **kwargs):
        occupied.add(24500)
        return process

    process.terminate.side_effect = lambda: occupied.clear()
    manager = ManagedServer(
        options(), spawn=spawn, port_available=lambda p: p not in occupied
    )
    with manager:
        pass
    assert manager.exit_verified
    manager.__enter__()
    process.terminate.side_effect = None
    process.wait.side_effect = subprocess.TimeoutExpired("server", 0.03)
    try:
        with pytest.raises(RuntimeError, match="shutdown failed"):
            manager.close()
        assert not manager.exit_verified
        assert manager.process is process
    finally:
        occupied.clear()
        process.poll.return_value = 0
        process.wait.side_effect = None
        manager.close()
