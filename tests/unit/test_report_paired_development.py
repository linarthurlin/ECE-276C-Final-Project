import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/reporting"))

from report_paired_development import _aggregate, _count_status, _expected_cases


def test_pair_status_keeps_failed_method_visible(tmp_path, monkeypatch):
    import json
    import report_paired_development as reporter

    root = tmp_path / "runs"
    root.mkdir()
    methods = ["baseline", "classical_rts", "rtsnet_history"]
    roster = {
        "scenarios": ["straight", "gentle_left", "stop_go"],
        "sensor_seeds": [276, 277, 278],
        "methods": methods,
        "simulation_seed": 1111,
        "path_policy_sha256": "a" * 64,
    }
    (root / "roster.json").write_text(json.dumps(roster))
    for method in methods:
        p = root / "straight" / "seed-276" / method
        p.mkdir(parents=True)
        (p / "manifest.json").write_text(
            json.dumps(
                {
                    "shared_path_policy_sha256": "a" * 64,
                    "sensor_seed": 276,
                    "simulation_seed": 1111,
                }
            )
        )
        (p / "snapshots.jsonl").write_text("")

    def report(*args):
        return {
            "status": "FAIL",
            "cross_arm": {
                key: {"status": "PASS"}
                for key in ["scenario_hash_match", "pre_roll_stream_match"]
            },
            "runs": [
                {
                    "method": m,
                    "status": "FAIL" if m == "rtsnet_history" else "PASS",
                    "metrics": {},
                }
                for m in methods
            ],
        }

    monkeypatch.setattr(reporter, "write_report", report)
    summary = reporter.build_paired_development(root, tmp_path / "out")
    assert summary["pairs"][0]["status"] == "FAIL"


def test_expected_cases_retains_complete_27_case_roster():
    roster = {
        "scenarios": ["straight", "gentle_left", "stop_go"],
        "sensor_seeds": [276, 277, 278],
        "methods": ["baseline", "classical_rts", "rtsnet_history"],
    }

    cases = _expected_cases(roster)

    assert len(cases) == 27
    assert {case["sensor_seed"] for case in cases} == {276, 277, 278}


def test_aggregate_uses_all_observed_runs_and_population_std():
    stats = _aggregate([1.0, 3.0, None, float("nan")])

    assert stats == {"n": 2, "mean": 2.0, "std": 1.0, "min": 1.0, "max": 3.0}


def test_status_counts_include_notrun_cases():
    assert _count_status(
        [{"status": "PASS"}, {"status": "FAIL"}, {"status": "NOT RUN"}]
    ) == {
        "PASS": 1,
        "FAIL": 1,
        "NOT RUN": 1,
    }
