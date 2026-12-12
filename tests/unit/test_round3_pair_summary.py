"""Paired offline comparisons preserve failures and historical method identities."""

import json

import pytest

from leader_following.sim import pair_summary


METHODS = ("baseline", "classical_rts", "rtsnet_history", "rtsnet_ltv_mpc")


def _archive(tmp_path, monkeypatch, methods=METHODS):
    for method in methods:
        episode = tmp_path / method
        episode.mkdir()
        manifest = {
            "method": method,
            "scope": "development",
            "parity_hash": "paired",
            "snapshots_sha256": "snapshot",
            "method_label": "Method B (Round 2 archive)",
            "server": {"exit_verified": True, "ports_released": {"rpc": True}},
        }
        (episode / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Metric extraction has independent archive tests. Values distinguish every
    # arm and the failed D run must survive unchanged in the actual report.
    def metrics(episode):
        i = METHODS.index(episode.name)
        return {
            "snapshots_sha256": "snapshot",
            "bumper_gap_m": [],
            "true_leader_path_rmse_m": [0.8, 0.6, 0.4, 0.3][i],
            "outcome": "collision" if i == 3 else "horizon_reached",
        }

    monkeypatch.setattr(pair_summary, "pilot_metrics", metrics)
    return tmp_path


def test_four_method_default_includes_required_comparisons_and_failed_run(
    tmp_path, monkeypatch
):
    root = _archive(tmp_path, monkeypatch)
    report = pair_summary.summaries(root)
    assert tuple(report["by_method"]) == METHODS
    differences = report["paired_differences"]
    expected = {
        "classical_rts_minus_baseline": -0.2,
        "rtsnet_history_minus_classical_rts": -0.2,
        "rtsnet_ltv_mpc_minus_rtsnet_history": -0.1,
        "rtsnet_ltv_mpc_minus_baseline": -0.5,
    }
    for key, value in expected.items():
        assert differences[key]["descriptive_only"][
            "true_leader_path_rmse_m"
        ] == pytest.approx(value)
    assert report["by_method"]["rtsnet_ltv_mpc"]["outcome"] == "collision"
    assert differences["rtsnet_ltv_mpc_minus_baseline"]["outcomes"] == [
        "horizon_reached",
        "collision",
    ]


def test_round2_default_keeps_original_pair_key_and_archive_identity(
    tmp_path, monkeypatch
):
    root = _archive(tmp_path, monkeypatch, methods=("baseline", "rtsnet_history"))
    before = (root / "rtsnet_history" / "manifest.json").read_bytes()
    report = pair_summary.summaries(root)
    assert set(report["paired_differences"]) == {"rtsnet_history_minus_baseline"}
    assert (root / "rtsnet_history" / "manifest.json").read_bytes() == before


def test_explicit_nonadjacent_subset_compares_selected_methods_only(
    tmp_path, monkeypatch
):
    root = _archive(tmp_path, monkeypatch)
    report = pair_summary.summaries(root, required=("classical_rts", "rtsnet_ltv_mpc"))
    assert tuple(report["by_method"]) == ("classical_rts", "rtsnet_ltv_mpc")
    assert set(report["paired_differences"]) == {"rtsnet_ltv_mpc_minus_classical_rts"}


@pytest.mark.parametrize("failure", ["shutdown", "parity", "snapshot"])
def test_four_method_pairing_keeps_existing_provenance_gates(
    tmp_path, monkeypatch, failure
):
    root = _archive(tmp_path, monkeypatch)
    path = root / "rtsnet_ltv_mpc" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if failure == "shutdown":
        manifest["server"]["exit_verified"] = False
    elif failure == "parity":
        manifest["parity_hash"] = "different"
    else:
        manifest["snapshots_sha256"] = "different"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        pair_summary.summaries(root)


@pytest.mark.parametrize("selected", [(), ("baseline", "baseline"), ("retired",)])
def test_invalid_subsets_fail_before_writing_evaluations(
    tmp_path, monkeypatch, selected
):
    root = _archive(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="subset"):
        pair_summary.summaries(root, required=selected)
    assert not list(root.glob("*/evaluation.json"))


@pytest.mark.parametrize(
    "options,selected",
    [
        (["--main-methods-only"], ("baseline", "rtsnet_history")),
        (
            ["--methods", "classical_rts", "rtsnet_ltv_mpc"],
            ("classical_rts", "rtsnet_ltv_mpc"),
        ),
    ],
)
def test_cli_exports_only_selected_arms(tmp_path, monkeypatch, options, selected):
    root = _archive(tmp_path, monkeypatch)
    pair_summary.main([str(root), *options])
    report = json.loads((root / "paired-summary.json").read_text(encoding="utf-8"))
    assert tuple(report["by_method"]) == selected
    assert (
        len((root / "episode-metrics.csv").read_text(encoding="utf-8").splitlines())
        == 3
    )
