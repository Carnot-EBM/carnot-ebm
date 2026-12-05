"""REQ-VICTRIS-9811: independent mathematics, label custody and qualification."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

from carnot.victris import scrc_ocpq_tecp_9811 as op

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts/experiments/experiment_9811_v829_victris_scrc_ocpq_tecp.py"
SPEC = importlib.util.spec_from_file_location("v829_runner", CLI)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_scrc_selected_only_pac_certificate():
    """SCENARIO-VICTRIS-9811-SCRC: reproduce SCRC-I numerator and denominator."""
    model = op.SCRC(alpha=0.2, participation=0.4)
    samples = [(0.95, 0) for _ in range(1800)] + [(0.5, 1) for _ in range(1800)]
    cert = model.calibrate(samples)
    assert cert["confidence_threshold"] == 0.95
    assert cert["selected_n"] == 1800
    assert cert["selected_errors"] == 0
    denominator = 0.5 - math.sqrt(math.log(4 / 0.05) / 7200)
    numerator = math.sqrt(math.log(4 * 4 * 5 / 0.05) / 7200)
    assert cert["participation_lower_bound"] == pytest.approx(denominator)
    assert cert["risk_upper_bound"] == pytest.approx(numerator / denominator)
    assert model.prediction_set(0.95) == [0]
    assert model.prediction_set(0.5) == []
    assert model.calibrate([(0.5, 1)] * 100)["certified"] is False
    assert model.prediction_set(0.95) == []
    assert model.calibrate([])["selected_n"] == 0
    assert not model.prediction_set(0.9)
    # Minority errors do not force a symmetric residual radius above 0.5.
    assert op.SCRC().calibrate([(0.95, int(i % 30 == 0)) for i in range(4096)])["certified"]
    for samples in ([(math.nan, 0)], [(0.8, 2)]):
        with pytest.raises(ValueError):
            model.calibrate(samples)


def test_ocpq_query_only_reward_update_and_budget():
    """SCENARIO-VICTRIS-9811-OCPQ: hand-compute inverse-propensity reward."""
    controller = op.OCPQ(10, 1, seed=31)
    assert controller.issue([0.8, 0.2]) is None
    old = list(controller.log_weights)
    with pytest.raises(ValueError):
        controller.issue([0.6, 0.4])
    with pytest.raises(ValueError):
        controller.observe(None)
    controller.observe(1)
    epsilon, eta = controller.query_probability, controller.eta
    raw = [
        w - eta * (1 - (1 - m * 0.1 if m >= 0.6 else 0)) / epsilon
        for w, m in zip(old, controller.thresholds)
    ]
    assert controller.log_weights == pytest.approx([w - max(raw) for w in raw])
    assert controller.queries == 1
    weights = list(controller.log_weights)
    assert controller.issue([0.8, 0.2]) is not None
    with pytest.raises(ValueError):
        controller.observe(0)
    controller.observe(None)
    assert controller.log_weights == weights
    for _ in range(8):
        assert controller.issue([0.8, 0.2]) is not None
        controller.observe(None)
    assert controller.query_rate == 0.1
    with pytest.raises(ValueError):
        controller.issue([0.8, 0.2])
    with pytest.raises(ValueError):
        controller.observe(None)
    zero = op.OCPQ(2, 0)
    assert 0 in zero.issue([1.0, 0.0])
    zero.observe(None)
    assert zero.query_rate == 0


def test_entropy_split_rank_and_full_support():
    """SCENARIO-VICTRIS-9811-TECP: entropy counts independent cases, not siblings."""
    guard = op.TECP(alpha=0.1)
    assert guard.entropy([[1.0, 0.0], [0.5, 0.5]]) == pytest.approx(math.log(2))
    assert guard.calibrate([0.1 * i for i in range(19)]) == pytest.approx(1.7)
    assert guard.prediction_set([[[1.0, 0.0]], [[0.5, 0.5]]]) == [0, 1]
    guard.calibrate([0.0] * 19)
    assert guard.prediction_set([[[1.0, 0.0]], [[0.5, 0.5]]]) == [0]
    assert math.isinf(guard.calibrate([]))
    assert guard.prediction_set([[[0.5, 0.5]]]) == [0]
    assert op.split_quantile([1.0] * 9, 0.1) == 1
    with pytest.raises(ValueError):
        guard.entropy([])


@pytest.mark.parametrize(
    "call",
    [
        lambda: op.SCRC(alpha=1),
        lambda: op.SCRC(participation=0),
        lambda: op.OCPQ(0, 0),
        lambda: op.OCPQ(2, 3),
        lambda: op.OCPQ(2, True),
        lambda: op.OCPQ(2, 0).issue([0.3, 0.3]),
        lambda: op.OCPQ(2, 1).issue([math.nan, 0]),
        lambda: op.TECP(alpha=0),
        lambda: op.TECP().entropy([[1.1, -0.1]]),
        lambda: op.TECP().entropy([[]]),
        lambda: op.split_quantile([-1], 0.1),
        lambda: op.conformal_elo(["a"], [[0.1]]),
    ],
)
def test_invalid_math_inputs(call):
    """REQ-VICTRIS-9811-QUALIFY: malformed inputs cannot enter calibration."""
    with pytest.raises(ValueError):
        call()


@pytest.fixture(scope="module")
def work():
    return runner.measure()


def test_controls_archive_and_legal_policy(work):
    """SCENARIO-VICTRIS-9811-ARCHIVE: independent folds and all 30 generations."""
    data = work["deterministic_work"]
    for family in ("scrc_rows", "ocpq_rows", "tecp_rows"):
        assert data[family] and all(row["passed"] for row in data[family])
    for row in data["ocpq_rows"]:
        assert row["queries"] <= row["query_budget"]
        assert row["query_rate"] == row["queries"] / row["n"]
        assert row["deployed_n"] + row["queries"] == row["n"]
        assert row["revealed_labels"] == row["queries"]
        assert row["empirical_coverage"] == row["covered_n"] / row["deployed_n"]
    prior = runner.load_prior()
    assert data["archive_versions"][:-1] == prior["archive_versions"]
    assert data["fixture_utility_rows"][:-1] == prior["fixture_utility_rows"]
    elo = data["conformal_elo_summary"]
    assert len(elo["ratings"]) == 30 and len(elo["matchups"]) == 435
    assert elo["calibration_seed"] != elo["evaluation_seed"]
    for row in elo["ratings"]:
        assert row["interval_lower"] <= row["elo"] <= row["interval_upper"]
    assert len(
        {t["case_id"] for t in elo["calibration_traces"] + elo["evaluation_traces"]}
    ) == 30 * (255 + 512)
    policy = op.Policy()
    for fixture in runner.eb.synthetic_tactical_observations() * 2:
        clean = runner.eb.sanitize_observation(fixture["obs"])
        assert policy.decide(fixture["obs"], {}) in runner.eb.generate_candidate_turns(clean)
    assert {"query", "guarded", "fallback"} <= set(policy.routes)
    assert op.controls() == {k: data[k] for k in ("scrc_rows", "ocpq_rows", "tecp_rows")}


def test_authentication_ast_and_atomic_publication(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9811-ARCHIVE: authenticate bytes and parse imports."""
    path = tmp_path / runner.PRIOR_PATH
    path.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    path.write_bytes((ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 29
    path.write_text("{}")
    with pytest.raises(ValueError):
        runner.load_prior(tmp_path)
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(path))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    source = tmp_path / "tests/python/test_old.py"
    source.parent.mkdir(parents=True)
    source.write_text("from carnot.victris import scrc_ocpq_tecp_9811\n")
    assert runner.importers(tmp_path) == ["tests/python/test_old.py"]
    source.write_text("# scrc_ocpq_tecp_9811\n")
    assert runner.importers(tmp_path) == []
    output = tmp_path / "atomic.json"
    runner.atomic_json(output, {"ok": True})
    with pytest.raises(ValueError):
        runner.atomic_json(output, {"bad": math.nan})
    assert json.loads(output.read_text()) == {"ok": True}


def test_subprocess_timeout_and_coverage(tmp_path):
    """REQ-VICTRIS-9811-QUALIFY: real children and complete owned coverage."""
    receipt = runner.run_command([sys.executable, "-c", "print('receipt')"], "tiny", tmp_path)
    assert receipt["exit_code"] == 0 and not receipt["timed_out"]
    assert Path(receipt["log"]["path"]).read_text().strip() == "receipt"
    receipt = runner.run_command([sys.executable, "-c", "raise SystemExit(3)"], "bad", tmp_path)
    assert receipt["exit_code"] == 3
    receipt = runner.run_command(
        [sys.executable, "-c", "import time; time.sleep(30)"], "timeout", tmp_path, timeout=0.02
    )
    assert receipt["timed_out"]
    path = tmp_path / "coverage.json"
    assert runner.coverage_summary(path)["percent"] == 0
    runner.atomic_json(
        path,
        {
            "files": {runner.OWNED[0]: {"missing_lines": [1], "excluded_lines": [2]}},
            "totals": {"percent_covered": 50.0},
        },
    )
    coverage = runner.coverage_summary(path)
    assert coverage["missing"] and coverage["excluded"] and not coverage["files_present"]


def test_verifier_report_normalization(tmp_path):
    """SCENARIO-VICTRIS-9811-QUALIFY: info passes, warnings and bad reports fail."""
    path = tmp_path / "verifier.log"
    receipt = {"exit_code": 0, "timed_out": False, "log": {"path": str(path)}}
    for report, passed in [
        ({"max_severity": 0, "flags": [{"severity": "info"}]}, True),
        ({"max_severity": 1, "flags": [{"severity": "warning"}]}, False),
        ({"max_severity": 0, "flags": [{"severity": "critical"}]}, False),
        ({"max_severity": 0, "flags": [{"severity": "unknown"}]}, False),
        ({"flags": []}, False),
        ({"max_severity": -1, "flags": []}, True),
        ({"max_severity": 0, "flags": ["bad"]}, False),
        ({"reports": []}, False),
    ]:
        path.write_text(json.dumps(report))
        assert runner.verifier_check(receipt)["passed"] is passed
    path.write_text("malformed")
    assert not runner.verifier_check(receipt)["passed"]
    path.write_text("[]")
    assert not runner.verifier_check(receipt)["passed"]


def test_gate_policy_and_tamper_replay(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9811-QUALIFY: health never affects ready score or verdict."""
    checks = [
        {"name": name, "exit_code": 0, "timed_out": False, "passed": True} for name in runner.CHECKS
    ]
    coverage = {"percent": 100.0, "missing": [], "excluded": [], "files_present": True}
    health = {
        "ran": [],
        "passed": [],
        "failed": ["historical"],
        "timeouts": ["health"],
        "wall_time_s": 600,
        "affects_gate": False,
    }
    artifact = runner.build(work, checks, coverage, health)
    assert artifact["victris_v30_ready_score"] == 1
    assert artifact["verdict_class"] == "null"
    assert artifact["arena_strength_established"] is False
    assert artifact["heldout_matches_played"] == 0
    assert artifact["target_model"] == "not_applicable_no_model_load"
    assert artifact["MODEL_SPECS"] == []
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert artifact["task_id"] == "exp9811-victris-exau-geom-conformal-kan"
    boundary = {**work, "max_tick_ms": 1000.0, "within_1000ms_budget": True}
    assert runner.build(boundary, checks, coverage, health)["victris_v30_ready_score"] == 1
    assert (
        runner.build({**boundary, "max_tick_ms": 1000.1}, checks, coverage, health)[
            "victris_v30_ready_score"
        ]
        == 0
    )
    assert runner.build(work, [], coverage, health)["victris_v30_ready_score"] == 0
    for field, value in [("within_1000ms_budget", False), ("direct_importers", ["old.py"])]:
        assert (
            runner.build({**work, field: value}, checks, coverage, health)[
                "victris_v30_ready_score"
            ]
            == 0
        )
    bad_sources = [{"path": str(tmp_path / "absent"), "sha256": "0"}]
    assert (
        runner.build({**work, "source_hashes": bad_sources}, checks, coverage, health)[
            "victris_v30_ready_score"
        ]
        == 0
    )
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    monkeypatch.setattr(runner, "measure", lambda: work)
    assert runner.replay(path)
    runner.atomic_json(path, artifact)
    assert runner.replay(path)
    artifact["rows"][0]["n"] += 1
    runner.atomic_json(path, artifact)
    with pytest.raises(ValueError, match="artifact"):
        runner.replay(path)
    runner.atomic_json(path, {**work, "reproducibility_checksum": "wrong"})
    with pytest.raises(ValueError, match="work"):
        runner.replay(path)
    runner.atomic_json(path, {**work, "source_hashes": bad_sources})
    with pytest.raises(ValueError, match="source"):
        runner.replay(path)


def test_main_publication_and_health(work, tmp_path, monkeypatch):
    """REQ-VICTRIS-9811-QUALIFY: CLI gates precede bounded non-blocking health."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda: work)
    failed_health, fail_gate = True, False

    def command(command, name, raw, timeout=300, cwd=None):
        if name == "owned_pytest":
            runner.atomic_json(
                raw / "coverage.json",
                {
                    "files": {p: {"missing_lines": [], "excluded_lines": []} for p in runner.OWNED},
                    "totals": {"percent_covered": 100.0},
                },
            )
        log = raw / f"{name}.log"
        log.write_text(
            json.dumps({"max_severity": 0, "flags": []})
            if name == "adversarial"
            else "FAILED test_old.py::test_old\nERROR test_other.py\n"
            if name == "health" and failed_health
            else "ok\n"
        )
        if name == "health":
            assert timeout <= 600
        return {
            "name": name,
            "command": command,
            "exit_code": int(name == "health" and failed_health or name == "ruff" and fail_gate),
            "timed_out": name == "health" and failed_health,
            "wall_time_s": 0.1,
            "log": runner.reference(log),
        }

    monkeypatch.setattr(runner, "run_command", command)
    assert runner.main(["--date", "20261205"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    artifact = json.loads(path.read_text())
    assert len(artifact["health_run"]["failed"]) == 2
    assert artifact["health_run"]["timeouts"]
    assert list(artifact["phase_timings_s"].values()) == sorted(
        artifact["phase_timings_s"].values()
    )
    assert artifact["runner_identity"]["pid"] > 0
    failed_health = False
    assert runner.main([]) == 0
    assert json.loads(path.read_text())["health_run"]["passed"]
    fail_gate = True
    assert runner.main([]) == 1
    runner.atomic_json(tmp_path / "work.json", work)
    assert runner.main(["--replay", str(tmp_path / "work.json")]) == 0


def test_real_cli_replay_entrypoint(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9811-ARCHIVE: CLI dispatch replays in a fresh namespace."""
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    monkeypatch.setattr(sys, "argv", [str(CLI), "--replay", str(path)])
    with pytest.raises(SystemExit) as exit_code:
        runpy.run_path(str(CLI), run_name="__main__")
    assert exit_code.value.code == 0
