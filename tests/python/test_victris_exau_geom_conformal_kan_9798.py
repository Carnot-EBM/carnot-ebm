"""REQ-VICTRIS-9798: independent mathematical and publication controls."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

from carnot.victris import exau_geom_conformal_kan_9798 as op

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts/experiments/experiment_9798_v828_victris_exau_geom_conformal_kan.py"
SPEC = importlib.util.spec_from_file_location("v828_runner", CLI)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_exaul_unlocking_and_feedback_isolation():
    """SCENARIO-VICTRIS-9798-EXAUL: compute the Exp3-IX update independently."""
    model = op.ExAUL(100, seed=0)
    answer = model.issue(0.6)
    before = list(model.log_weights)
    selected = [t <= 0.6 for t in model.thresholds]
    mass = sum(a == answer for a in selected) / 5
    loss = model.loss(answer, 1)
    model.observe(1 if answer else None)
    raw = [
        w - model.eta * loss / (mass + model.gamma) if a == answer else w
        for w, a in zip(before, selected, strict=True)
    ]
    assert model.log_weights == pytest.approx([v - max(raw) for v in raw])
    assert model.pending is None
    with pytest.raises(ValueError, match="pending"):
        model.observe(None)
    model.issue(0.0)
    pending = model.pending
    weights = list(model.log_weights)
    with pytest.raises(ValueError):
        model.issue(0.3)
    with pytest.raises(ValueError):
        model.observe(None if pending[0] else 1)
    assert model.log_weights == weights and model.pending == pending
    with pytest.raises(ValueError):
        model.observe(2)
    model.observe(0 if pending[0] else None)
    assert model.loss(False, 0) == pytest.approx((1 + math.sqrt(100) * 0.1) / 11)
    assert model.loss(True, 1) == pytest.approx(10 / 11)


def test_geometry_bounds_and_no_evidence():
    """SCENARIO-VICTRIS-9798-GEOMETRY: distance penalty and conditional bounds."""
    guard = op.GeometryGuard([0.1] * 8 + [0.8, 1.0], alpha=0.2)
    assert guard.adjust(0.1, 0.1) == (0.1, "dense")
    adjusted, group = guard.adjust(0.1, 0.9)
    assert adjusted > 0.1 and group == "sparse"
    assert not guard.accept(0.1, 0.1)
    samples = [(0.05, 0.1, int(i % 50 == 0)) for i in range(2048)]
    cert = guard.calibrate(samples)
    bound = 41 / 2048 + math.sqrt(math.log(16 / 0.05) / (2 * 2048))
    assert cert["dense"]["risk_upper_bound"] == pytest.approx(bound)
    assert cert["sparse"]["threshold"] == -1
    assert guard.accept(0.05, 0.1) and not guard.accept(0.05, 0.9)
    assert cert["dense"]["participation_lower_bound"] > 0.9
    assert guard.calibrate([(0.9, 0.1, 1)])["dense"]["threshold"] == -1


def test_spline_partition_cubic_fit_and_conformal_rank():
    """SCENARIO-VICTRIS-9798-KAN: exact cubic basis and finite-sample ranks."""
    for x in (0.0, 0.01, 0.3, 0.7, 1.0):
        basis = op.cubic_basis(x)
        assert sum(basis) == pytest.approx(1)
        assert min(basis) >= 0
    assert op.cubic_basis(0)[0] == 1 and op.cubic_basis(1)[-1] == 1
    train = [(i / 100, (i / 100) ** 3) for i in range(101)]
    model = op.ConformalKAN(train)
    assert model.predict(0.42)[0] == pytest.approx(0.42**3, abs=1e-5)
    assert model.predict(0.4)[1] > 0
    calibration = [(i / 20, (i / 20) ** 3 + i / 100) for i in range(1, 20)]
    scores = sorted(abs(y - model.predict(x)[0]) / model.predict(x)[1] for x, y in calibration)
    assert model.calibrate(calibration) == pytest.approx(scores[17])
    lower, upper = model.interval(0.4)
    assert lower < model.predict(0.4)[0] < upper
    assert math.isinf(op.split_quantile([], 0.1))
    assert op.split_quantile([1.0] * 9, 0.1) == 1.0
    model.calibrate([(0.1, 0.1)])
    assert model.interval(0.2) == (-math.inf, math.inf)


@pytest.mark.parametrize(
    "call",
    [
        lambda: op.ExAUL(0),
        lambda: op.ExAUL(1, alpha=1),
        lambda: op.ExAUL(2).issue(math.nan),
        lambda: op.ExAUL(2).issue(1.0),
        lambda: op.GeometryGuard([]),
        lambda: op.GeometryGuard([math.nan]),
        lambda: op.GeometryGuard([0.1]).calibrate([]),
        lambda: op.GeometryGuard([0.1]).calibrate([(0.1, 0.1, 2)]),
        lambda: op.cubic_basis(-1),
        lambda: op.ConformalKAN([]),
        lambda: op.ConformalKAN([(0.1, math.nan)]),
        lambda: op.split_quantile([-1], 0.1),
        lambda: op.split_quantile([], 0),
    ],
)
def test_invalid_math_inputs(call):
    """REQ-VICTRIS-9798-QUALIFY: malformed inputs cannot become evidence."""
    with pytest.raises(ValueError):
        call()


@pytest.fixture(scope="module")
def work():
    return runner.measure()


def test_controls_policy_archive_and_independent_identities(work):
    """SCENARIO-VICTRIS-9798-ARCHIVE: full legal ticks and 406 synthetic pairs."""
    data = work["deterministic_work"]
    for family in ("exaul_rows", "geometry_rows", "kan_rows"):
        assert data[family] and all(row["passed"] for row in data[family])
    for row in data["exaul_rows"]:
        assert row["selective_risk_violation"] == pytest.approx(
            row["errors"] - row["alpha"] * row["answered"]
        )
        assert row["regret"] == pytest.approx(row["learner_loss"] - min(row["fixed_losses"]))
        assert row["revealed_labels"] == row["answered"]
        assert 0 < row["answering_coverage"] < 1
    prior = runner.load_prior()
    assert data["archive_versions"][:-1] == prior["archive_versions"]
    assert data["fixture_utility_rows"][:-1] == prior["fixture_utility_rows"]
    elo = data["conformal_elo_summary"]
    assert len(elo["ratings"]) == 29 and len(elo["matchups"]) == 406
    assert elo["evidence_scope"] == "offline_synthetic_elo_not_arena_strength"
    policy = op.Policy()
    for fixture in runner.eb.synthetic_tactical_observations() * 2:
        clean = runner.eb.sanitize_observation(fixture["obs"])
        assert policy.decide(fixture["obs"], {}) in runner.eb.generate_candidate_turns(clean)
    with pytest.raises(ValueError):
        op.conformal_elo(["a"], [[1]])


def test_authentication_ast_and_atomic_publication(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9798-ARCHIVE: authenticate bytes and parse imports."""
    path = tmp_path / runner.PRIOR_PATH
    path.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    path.write_bytes((ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 28
    path.write_text("{}")
    with pytest.raises(ValueError):
        runner.load_prior(tmp_path)
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(path))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    source = tmp_path / "tests/python/test_old.py"
    source.parent.mkdir(parents=True)
    source.write_text("from carnot.victris import exau_geom_conformal_kan_9798\n")
    assert runner.importers(tmp_path) == ["tests/python/test_old.py"]
    source.write_text("# exau_geom_conformal_kan_9798\n")
    assert runner.importers(tmp_path) == []
    output = tmp_path / "atomic.json"
    runner.atomic_json(output, {"ok": True})
    with pytest.raises(ValueError):
        runner.atomic_json(output, {"bad": math.nan})
    assert json.loads(output.read_text()) == {"ok": True}


def test_subprocess_timeout_and_coverage(tmp_path):
    """REQ-VICTRIS-9798-QUALIFY: real children and complete owned coverage."""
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
    """SCENARIO-VICTRIS-9798-QUALIFY: info passes, warnings and bad reports fail."""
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
    """SCENARIO-VICTRIS-9798-QUALIFY: health never affects ready score or verdict."""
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
    assert artifact["victris_v29_ready_score"] == 1
    assert artifact["verdict_class"] == "null"
    assert artifact["arena_strength_established"] is False
    assert artifact["heldout_matches_played"] == 0
    assert artifact["target_model"] == "not_applicable_no_model_load"
    assert artifact["MODEL_SPECS"] == []
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert artifact["task_id"] == "exp9798-victris-exau-geom-conformal-kan"
    boundary = {**work, "max_tick_ms": 1000.0, "within_1000ms_budget": True}
    assert runner.build(boundary, checks, coverage, health)["victris_v29_ready_score"] == 1
    assert (
        runner.build({**boundary, "max_tick_ms": 1000.1}, checks, coverage, health)[
            "victris_v29_ready_score"
        ]
        == 0
    )
    assert runner.build(work, [], coverage, health)["victris_v29_ready_score"] == 0
    for field, value in [("within_1000ms_budget", False), ("direct_importers", ["old.py"])]:
        assert (
            runner.build({**work, field: value}, checks, coverage, health)[
                "victris_v29_ready_score"
            ]
            == 0
        )
    bad_sources = [{"path": str(tmp_path / "absent"), "sha256": "0"}]
    assert (
        runner.build({**work, "source_hashes": bad_sources}, checks, coverage, health)[
            "victris_v29_ready_score"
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
    """REQ-VICTRIS-9798-QUALIFY: CLI gates precede bounded non-blocking health."""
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
            assert timeout == 600
        return {
            "name": name,
            "command": command,
            "exit_code": int(name == "health" and failed_health or name == "ruff" and fail_gate),
            "timed_out": name == "health" and failed_health,
            "wall_time_s": 0.1,
            "log": runner.reference(log),
        }

    monkeypatch.setattr(runner, "run_command", command)
    assert runner.main(["--date", "20261204"]) == 0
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
    """SCENARIO-VICTRIS-9798-ARCHIVE: CLI dispatch replays in a fresh namespace."""
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    monkeypatch.setattr(sys, "argv", [str(CLI), "--replay", str(path)])
    with pytest.raises(SystemExit) as exit_code:
        runpy.run_path(str(CLI), run_name="__main__")
    assert exit_code.value.code == 0


def test_conservative_calibration_confidence_correction():
    """SCENARIO-VICTRIS-9798-KAN: DKW correction adds declared sampling slack."""
    model = op.ConformalKAN([(i / 40, (i / 40) ** 2) for i in range(41)])
    samples = [(i / 200, (i / 200) ** 2 + i / 1000) for i in range(201)]
    residuals = sorted(abs(y - model.predict(x)[0]) / model.predict(x)[1] for x, y in samples)
    epsilon = math.sqrt(math.log(1 / 0.05) / (2 * len(samples)))
    rank = math.ceil((len(samples) + 1) * (1 - model.alpha + epsilon))
    assert model.calibrate(samples, delta=0.05) == pytest.approx(residuals[rank - 1])
    with pytest.raises(ValueError):
        model.calibrate(samples, delta=1)
    assert math.isinf(model.calibrate([(0.1, 0.1)], delta=0.05))
