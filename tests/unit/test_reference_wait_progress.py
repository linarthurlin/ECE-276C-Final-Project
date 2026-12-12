"""Never open a replace-published training receipt while fitting is active."""

import json

import pytest

from scripts import run_reference_round as reference


@pytest.fixture
def publications(tmp_path, monkeypatch):
    candidate = tmp_path / "receipt.json"
    cpu = tmp_path / "checkpoint-validation.json"
    progress = tmp_path / "progress.jsonl"
    candidate.write_text(json.dumps({
        "status": "candidate_pending_root_fidelity_validation",
        "training": {"completed_epochs": 38, "best_epoch": 28, "stop_reason": "early_stopping"},
        "checkpoint": {"sha256": "a" * 64}, "config_sha256": "b" * 64,
    }), encoding="utf-8")
    cpu_receipt = {
        "status": "PASS",
        "checks": dict.fromkeys(("fidelity", "provenance", "validation", "runtime_latency"), "PASS"),
        "training_receipt_sha256": reference.sha(candidate),
        "checkpoint_sha256": "a" * 64, "config_sha256": "b" * 64,
    }
    clock = {"now": 0.0}
    monkeypatch.setattr(reference.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(reference.time, "sleep", lambda seconds: clock.update(now=clock["now"] + seconds))
    return candidate, cpu, progress, cpu_receipt, clock


def _events(path, *events):
    path.write_bytes(b"".join(json.dumps(event).encode() + b"\n" for event in events))


def _forbid_receipts(monkeypatch):
    calls = []

    def forbidden(path):
        calls.append(path)
        pytest.fail(f"Opened replace-published receipt before safe completion: {path}")

    monkeypatch.setattr(reference, "read", forbidden)
    return calls


def test_active_fit_only_reads_append_only_progress_and_reports_epoch(publications, monkeypatch, capsys):
    candidate, cpu, progress, _, clock = publications
    _events(progress, {"event": "started", "completed_epochs": 0}, {"event": "epoch_completed", "epoch": 28})
    _forbid_receipts(monkeypatch)
    with pytest.raises(TimeoutError):
        reference.wait_for_reference(candidate, cpu, timeout_s=0)
    assert clock["now"] == 0
    assert json.loads(capsys.readouterr().out)["completed_epochs"] == 28


def test_completed_event_without_cpu_publication_does_not_open_candidate(publications, monkeypatch):
    candidate, cpu, progress, _, _ = publications
    _events(progress, {"event": "completed", "completed_epochs": 38})
    _forbid_receipts(monkeypatch)
    with pytest.raises(TimeoutError):
        reference.wait_for_reference(candidate, cpu, timeout_s=0)


def test_only_complete_event_and_cpu_receipt_allow_final_candidate_read(publications, monkeypatch):
    candidate, cpu, progress, payload, clock = publications
    _events(progress, {"event": "started", "completed_epochs": 28})
    calls = []
    original_read = reference.read

    def guarded(path):
        assert cpu.exists()
        assert progress.read_bytes().endswith(b'"completed_epochs": 38}\n')
        calls.append(path)
        return original_read(path)

    def finish(seconds):
        assert calls == []
        clock["now"] += seconds
        _events(progress, {"event": "completed", "completed_epochs": 38})
        cpu.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(reference, "read", guarded)
    monkeypatch.setattr(reference.time, "sleep", finish)
    result = reference.wait_for_reference(candidate, cpu, timeout_s=60)
    assert result["training"]["completed_epochs"] == 38
    assert set(calls) == {candidate, cpu}


def test_partial_last_line_is_not_a_terminal_event_until_newline(publications, monkeypatch):
    candidate, cpu, progress, payload, _ = publications
    cpu.write_text(json.dumps(payload), encoding="utf-8")
    progress.write_bytes(b'{"event":"started","completed_epochs":28}\n{"event":"completed","completed_epochs":38')
    _forbid_receipts(monkeypatch)
    with pytest.raises(TimeoutError):
        reference.wait_for_reference(candidate, cpu, timeout_s=0)


def test_partial_line_can_finish_on_the_next_poll(publications, monkeypatch):
    candidate, cpu, progress, payload, clock = publications
    cpu.write_text(json.dumps(payload), encoding="utf-8")
    progress.write_bytes(b'{"event":"completed","completed_epochs":38}')
    original_read = reference.read

    def guarded(path):
        assert progress.read_bytes().endswith(b"\n")
        return original_read(path)

    def finish(seconds):
        clock["now"] += seconds
        with progress.open("ab") as stream:
            stream.write(b"\n")

    monkeypatch.setattr(reference, "read", guarded)
    monkeypatch.setattr(reference.time, "sleep", finish)
    assert reference.wait_for_reference(candidate, cpu, timeout_s=60)["status"].startswith("candidate")


@pytest.mark.parametrize("old_terminal", ["interrupted", "completed"])
@pytest.mark.parametrize("restart", ["started", "resumed"])
def test_restart_event_resets_old_terminal_state(publications, monkeypatch, old_terminal, restart):
    candidate, cpu, progress, payload, _ = publications
    cpu.write_text(json.dumps(payload), encoding="utf-8")
    _events(progress, {"event": old_terminal, "completed_epochs": 28},
            {"event": restart, "completed_epochs": 28}, {"event": "epoch_completed", "epoch": 29})
    _forbid_receipts(monkeypatch)
    with pytest.raises(TimeoutError):
        reference.wait_for_reference(candidate, cpu, timeout_s=0)


def test_latest_interrupted_event_fails_without_receipt_reads(publications, monkeypatch):
    candidate, cpu, progress, _, _ = publications
    _events(progress, {"event": "resumed", "completed_epochs": 28}, {"event": "interrupted", "completed_epochs": 28})
    _forbid_receipts(monkeypatch)
    with pytest.raises(RuntimeError, match="interrupted"):
        reference.wait_for_reference(candidate, cpu, timeout_s=0)


def test_complete_malformed_progress_line_is_not_silently_skipped(publications, monkeypatch):
    candidate, cpu, progress, _, _ = publications
    progress.write_bytes(b'{"event":"started","completed_epochs":0}\n{malformed}\n')
    _forbid_receipts(monkeypatch)
    with pytest.raises(json.JSONDecodeError):
        reference.wait_for_reference(candidate, cpu, timeout_s=0)


def test_missing_progress_is_not_permission_to_read_candidate(publications, monkeypatch):
    candidate, cpu, _, _, _ = publications
    _forbid_receipts(monkeypatch)
    with pytest.raises(TimeoutError):
        reference.wait_for_reference(candidate, cpu, timeout_s=0)


def test_append_only_publication_succeeds_while_progress_reader_is_open(tmp_path):
    progress = tmp_path / "progress.jsonl"
    _events(progress, {"event": "started", "completed_epochs": 28})
    with progress.open("rb") as reader:
        with progress.open("ab") as writer:
            writer.write(b'{"event":"epoch_completed","epoch":29}\n')
        assert json.loads(reader.read().splitlines()[-1])["epoch"] == 29


@pytest.mark.parametrize("change", ["FAIL", "missing_check", "stale_receipt", "wrong_checkpoint", "wrong_config"])
def test_cpu_qualification_must_pass_and_bind_exact_final_candidate(publications, change):
    candidate, cpu, progress, payload, _ = publications
    _events(progress, {"event": "completed", "completed_epochs": 38})
    if change == "FAIL":
        payload["status"] = "FAIL"
    elif change == "missing_check":
        del payload["checks"]["runtime_latency"]
    else:
        field = {"stale_receipt": "training_receipt_sha256", "wrong_checkpoint": "checkpoint_sha256", "wrong_config": "config_sha256"}[change]
        payload[field] = "0" * 64
    cpu.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises((RuntimeError, ValueError), match="qualification|receipt|checkpoint|config"):
        reference.wait_for_reference(candidate, cpu, timeout_s=0)
