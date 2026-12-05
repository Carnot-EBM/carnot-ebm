"""REQ-VICTRIS-9824: independent math, replay custody and honest qualification."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
import runpy
import sys

import pytest
from scipy.stats import binom

from carnot.victris import victris_safer_continual_cal_9824 as op

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts/experiments/experiment_9824_v830_victris_safer_continual_cal.py"
SPEC = importlib.util.spec_from_file_location("v830_runner", CLI)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def cases(prefix, n, score=0.2):
    return [(f"{prefix}:{i}", [None, score, score + 0.1, score]) for i in range(n)]


def test_exact_binomial_inverse_and_crc():
    """SCENARIO-VICTRIS-9824-SAFER: invert the binomial tail independently."""
    for n in (1, 7, 31, 200):
        for k in range(n):
            upper = op.clopper_pearson_upper(k, n, 0.05)
            assert binom.cdf(k, n, upper) == pytest.approx(0.05, abs=1e-11)
    assert op.clopper_pearson_upper(0, 0, 0.05) == 1
    assert op.clopper_pearson_upper(5, 5, 0.05) == 1
    assert op.clopper_pearson_upper(0, 20, 0.05) == pytest.approx(1 - 0.05 ** (1 / 20))
    model = op.SaferClopperPearsonController()
    assert model.prediction_set([0.1, 0.2, 0.3, 0.4]) == []
    cert = model.calibrate(cases("sample", 100), cases("filter", 100))
    assert cert["certified"] and cert["sampling_budget"] == 2
    assert cert["risk_upper_bound"] == pytest.approx(op.clopper_pearson_upper(0, 100, 0.05 / 3))
    assert cert["filter_threshold"] == 0.2
    assert cert["crc_corrected_risk"] == pytest.approx(1 / 101)
    assert model.prediction_set([0.1, 0.8, 0.1, 0.1]) == [0]
    assert model.prediction_set([0.3, 0.4, 0.1, 0.1]) == []
    assert not model.calibrate([], [])["certified"]
    assert not model.calibrate(cases("s", 100), [])["certified"]
    assert not model.calibrate(cases("s", 100), cases("f", 1))["certified"]
    assert not model.calibrate([(str(i), [None] * 4) for i in range(100)], [])["certified"]
    tied = cases("f", 19)
    tied[-1] = ("f:18", [0.9] * 4)
    cert = model.calibrate(cases("s", 100), tied)
    assert cert["filter_threshold"] == 0.2
    assert cert["crc_corrected_risk"] == 0.1


def test_replay_rescores_labeled_examples_and_bounds_memory():
    """SCENARIO-VICTRIS-9824-REPLAY: fresh scorer, Mondrian ranks and LRU."""
    buffer = op.ContinualCalibrationReplayBuffer(capacity=19, max_regimes=2)
    assert math.isinf(buffer.quantile("solo", "v1"))
    assert math.isinf(buffer.recalibrate("missing", lambda x, y: x, "v1"))
    for i in range(20):
        buffer.add("solo", str(i), i / 20, i % 2)
    assert len(buffer.buffers["solo"]) == 19
    assert buffer.buffers["solo"][0][0] == "1"
    with pytest.raises(ValueError, match="duplicate"):
        buffer.add("solo", "1", 0.1, 0)
    assert buffer.recalibrate("solo", lambda x, y: x, "v1") == pytest.approx(0.9)
    assert buffer.quantile("solo", "v1") == pytest.approx(0.9)
    assert math.isinf(buffer.quantile("solo", "v2"))
    assert buffer.recalibrate("solo", lambda x, y: x + 1 + y, "v2") > 1
    buffer.add("pressure", "p", 0.9, 1)
    buffer.quantile("solo", "v2")
    buffer.add("board", "b", 0.1, 0)
    assert "pressure" not in buffer.buffers
    assert len(buffer.buffers) == 2
    buffer.invalidate("solo")
    buffer.invalidate("absent")
    assert math.isinf(buffer.quantile("solo", "v2"))
    with pytest.raises(ValueError):
        buffer.recalibrate("solo", lambda x, y: math.nan, "bad")
    buffer.add("solo", "new", 0.5, 0)
    assert math.isinf(buffer.quantile("solo", "v2"))


def test_shift_guard_latches_until_fresh_condition_calibration():
    """SCENARIO-VICTRIS-9824-SHIFT: paired drift, condition and CDF alarms."""
    guard = op.ConformityScoreShiftGuard(window=16)
    assert guard.assess("solo", 0.1, 0.1)["fallback"]
    assert not guard.calibrate("solo", [0.1] * 2)
    assert guard.calibrate("solo", [0.1] * 64)
    assert not guard.assess("solo", 0.1, 0.1)["fallback"]
    assert guard.assess("solo", 0.1, 0.8)["reason"] == "paired_score_shift"
    assert guard.assess("solo", 0.1, 0.1)["fallback"]
    assert guard.calibrate("pressure", [0.8] * 64)
    assert not guard.assess("pressure", 0.8, 0.8)["fallback"]
    assert guard.assess("board", 0.8, 0.8)["reason"] == "condition_change"
    guard.calibrate("solo", [0.1] * 64)
    for _ in range(16):
        result = guard.assess("solo", 0.8, 0.8)
    assert result["reason"] == "score_cdf_shift"


@pytest.mark.parametrize(
    "call",
    [
        lambda: op.clopper_pearson_upper(-1, 10, 0.05),
        lambda: op.clopper_pearson_upper(2, 1, 0.05),
        lambda: op.clopper_pearson_upper(True, 1, 0.05),
        lambda: op.clopper_pearson_upper(0, 1, 1),
        lambda: op.SaferClopperPearsonController(alpha=0),
        lambda: op.SaferClopperPearsonController(budgets=(2, 1)),
        lambda: op.SaferClopperPearsonController(budgets=()),
        lambda: op.SaferClopperPearsonController().calibrate(cases("same", 1), cases("same", 1)),
        lambda: op.SaferClopperPearsonController().calibrate([("x", [0.1])], []),
        lambda: op.SaferClopperPearsonController().calibrate([("", [0.1] * 4)], []),
        lambda: op.SaferClopperPearsonController().prediction_set([math.nan] * 4),
        lambda: op.ContinualCalibrationReplayBuffer(capacity=0),
        lambda: op.ContinualCalibrationReplayBuffer(max_regimes=True),
        lambda: op.ContinualCalibrationReplayBuffer().add("", "x", 0.1, 0),
        lambda: op.ContinualCalibrationReplayBuffer().add("s", "x", math.inf, 0),
        lambda: op.ContinualCalibrationReplayBuffer().add("s", "x", 0.1, 2),
        lambda: op.ConformityScoreShiftGuard(window=0),
        lambda: op.ConformityScoreShiftGuard(tolerance=-1),
        lambda: op.ConformityScoreShiftGuard().assess("s", -1, 0),
        lambda: op.ConformityScoreShiftGuard().calibrate("", [0.1] * 64),
        lambda: op.conformal_elo(["x"], [[1.0]]),
    ],
)
def test_invalid_inputs(call):
    """REQ-VICTRIS-9824-QUALIFY: invalid evidence never mutates learned state."""
    with pytest.raises(ValueError):
        call()


@pytest.fixture(scope="module")
def work():
    return runner.measure()


def test_controls_archive_and_legal_ticks(work):
    """SCENARIO-VICTRIS-9824-QUALIFY: 31 generations, independent evidence."""
    data = work["deterministic_work"]
    for key in ("safer_rows", "replay_rows", "shift_rows"):
        assert data[key] and all(row["passed"] for row in data[key])
    prior = runner.load_prior()
    assert data["archive_versions"][:-1] == prior["archive_versions"]
    assert data["fixture_utility_rows"][:-1] == prior["fixture_utility_rows"]
    elo = data["conformal_elo_summary"]
    assert len(elo["ratings"]) == 31 and len(elo["matchups"]) == 465
    assert elo["calibration_seed"] != elo["evaluation_seed"]
    for row in elo["ratings"]:
        assert row["interval_lower"] <= row["elo"] <= row["interval_upper"]
    assert len(
        {r["case_id"] for r in elo["calibration_traces"] + elo["evaluation_traces"]}
    ) == 31 * (127 + 256)
    policy = op.Policy()
    for fixture in runner.eb.synthetic_tactical_observations():
        obs = fixture["obs"]
        turn = policy.decide(obs, {})
        assert turn in runner.eb.generate_candidate_turns(runner.eb.sanitize_observation(obs))
    assert "fallback" in policy.routes
    assert op.controls() == {k: data[k] for k in ("safer_rows", "replay_rows", "shift_rows")}


def test_authentication_importers_and_coverage(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9824-QUALIFY: pins and AST imports define scope."""
    path = tmp_path / runner.PRIOR_PATH
    path.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    path.write_bytes((ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 30
    path.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(path))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    test = tmp_path / "tests/python/test_consumer.py"
    test.parent.mkdir(parents=True)
    test.write_text("from carnot.victris import victris_safer_continual_cal_9824\n")
    assert runner.importers(tmp_path) == ["tests/python/test_consumer.py"]
    test.write_text("# victris_safer_continual_cal_9824\n")
    assert runner.importers(tmp_path) == []
    coverage = tmp_path / "coverage.json"
    assert not runner.coverage_summary(coverage)["files_present"]
    runner.atomic_json(
        coverage,
        {
            "files": {p: {"missing_lines": [], "excluded_lines": []} for p in runner.OWNED},
            "totals": {"percent_covered": 100.0},
        },
    )
    assert runner.coverage_summary(coverage)["files_present"]


def passing_checks():
    return [{"name": n, "exit_code": 0, "timed_out": False, "passed": True} for n in runner.CHECKS]


def test_gate_health_independence_and_tamper_rejection(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9824-QUALIFY: missing gates and tampering fail closed."""
    coverage = {"percent": 100.0, "missing": [], "excluded": [], "files_present": True}
    health = {
        "ran": [],
        "passed": [],
        "failed": ["old"],
        "timeouts": ["old"],
        "wall_time_s": 600,
        "affects_gate": False,
    }
    checks = passing_checks()
    artifact = runner.build(work, checks, coverage, health)
    assert artifact["victris_v31_ready_score"] == 1
    assert artifact["honest_verdict"] == "complete_null_victris_v31_safer_continual_cal"
    assert artifact["verdict_class"] == "null" and artifact["heldout_matches_played"] == 0
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert artifact["MODEL_SPECS"] == []
    assert runner.build(work, [], coverage, health)["victris_v31_ready_score"] == 0
    assert (
        runner.build(work, checks, {**coverage, "percent": 99}, health)["victris_v31_ready_score"]
        == 0
    )
    for key, value in (("direct_importers", ["old.py"]), ("external_1000ms_budget_passed", False)):
        assert (
            runner.build({**work, key: value}, checks, coverage, health)["victris_v31_ready_score"]
            == 0
        )
    missing_sources = [{"path": str(tmp_path / "absent"), "sha256": "0"}]
    assert (
        runner.build({**work, "source_hashes": missing_sources}, checks, coverage, health)[
            "victris_v31_ready_score"
        ]
        == 0
    )
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    monkeypatch.setattr(runner, "measure", lambda: work)
    assert runner.replay(path)
    runner.atomic_json(path, artifact)
    assert runner.replay(path)
    changed = copy.deepcopy(artifact)
    changed["rows"][0]["passed"] = False
    runner.atomic_json(path, changed)
    with pytest.raises(ValueError, match="artifact"):
        runner.replay(path)
    runner.atomic_json(path, {**work, "reproducibility_checksum": "wrong"})
    with pytest.raises(ValueError, match="work"):
        runner.replay(path)
    runner.atomic_json(path, {**work, "source_hashes": missing_sources})
    with pytest.raises(ValueError, match="source"):
        runner.replay(path)


def test_main_publication_health_and_sidecars(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9824-QUALIFY: CLI scope, health and hashed sidecars."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda: work)
    fail_gate, failed_health = False, True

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
            if failed_health and name.startswith("health")
            else "ok\n"
        )
        if name.startswith("health"):
            assert timeout <= 600
        return {
            "name": name,
            "command": command,
            "exit_code": int(
                name.startswith("health") and failed_health or name == "ruff" and fail_gate
            ),
            "timed_out": name.startswith("health") and failed_health,
            "wall_time_s": 0.1,
            "log": runner.reference(log),
        }

    monkeypatch.setattr(runner, "run_command", command)
    assert runner.main(["--date", "20261205"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    artifact = json.loads(path.read_text())
    assert artifact["health_run"]["failed"] and artifact["health_run"]["timeouts"]
    assert artifact["victris_v31_ready_score"] == 1
    assert list(artifact["phase_timings_s"].values()) == sorted(
        artifact["phase_timings_s"].values()
    )
    assert artifact["runner_identity"]["pid"] > 0
    sidecar = artifact["work_sidecar"]
    assert runner.sha(Path(sidecar["path"])) == sidecar["sha256"]
    assert runner.replay(path)
    failed_health = False
    assert runner.main([]) == 0
    assert json.loads(path.read_text())["health_run"]["passed"]
    fail_gate = True
    assert runner.main([]) == 1
    with pytest.raises(ValueError, match="date"):
        runner.main(["--date", "invalid"])
    runner.atomic_json(tmp_path / "work.json", work)
    assert runner.main(["--replay", str(tmp_path / "work.json")]) == 0
    blob = json.loads(path.read_text())
    Path(blob["work_sidecar"]["path"]).write_text("{}")
    runner.atomic_json(path, blob)
    with pytest.raises(ValueError, match="sidecar"):
        runner.replay(path)


def test_real_foreign_cwd_cli_replay(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9824-QUALIFY: real entrypoint and cold replay E2E."""
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    monkeypatch.setattr(sys, "argv", [str(CLI), "--replay", str(path)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(CLI), run_name="__main__")
    assert result.value.code == 0
    receipt = runner.run_command(
        [sys.executable, "-u", str(CLI), "--replay", str(path)], "cold", tmp_path, cwd=Path("/tmp")
    )
    assert receipt["exit_code"] == 0
