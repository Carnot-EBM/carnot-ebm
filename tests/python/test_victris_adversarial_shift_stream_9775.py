"""Local fixtures for REQ-VICTRIS-9775-INJECTION/-SHIFT/-STREAM/-ARCHIVE/-QUALIFY."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys

import numpy as np
import pytest

from carnot.victris import adversarial_shift_stream_9775 as op

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts/experiments/experiment_9775_v826_victris_adversarial_shift_stream.py"
SPEC = importlib.util.spec_from_file_location("v826_runner", CLI)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_injection_potential_and_mistake_contraction():
    """SCENARIO-VICTRIS-9775-INJECTION: independent exact VC-one potentials."""
    guard = op.AdversarialInjectionAbstentionGuard(beta=2)
    assert guard.potential(()) == 0
    assert guard.potential((0.25, 0.5, 0.75)) == 2
    assert guard.issue(0.3) == 0
    with pytest.raises(ValueError):
        guard.issue(0.4)
    before = guard.potential(guard.versions)
    guard.observe(1, injected=True)
    assert guard.versions == (0.25,)
    assert guard.potential(guard.versions) <= 0.75 * before
    assert guard.mistakes == 1
    assert guard.summary()["mistake_bound_compliant"]
    guard.issue(0.9)
    with pytest.raises(ValueError):
        guard.observe(0)
    with pytest.raises(ValueError):
        guard.observe(2)
    guard.observe(1)
    with pytest.raises(ValueError):
        guard.observe(1)
    selective = op.AdversarialInjectionAbstentionGuard(beta=0.5)
    versions = selective.versions
    assert selective.issue(0.5) is None
    selective.observe(1)
    assert selective.versions == versions
    assert selective.summary()["clean_abstentions"] == 1
    assert selective.issue(0.9) == 1
    selective.observe(1)
    assert selective.summary()["predictions"] == 1
    assert selective.clean_abstention_probability() <= 2 / selective.beta
    assert op.AdversarialInjectionAbstentionGuard().summary()["n"] == 0


@pytest.mark.parametrize(
    "factory",
    [
        lambda: op.AdversarialInjectionAbstentionGuard(beta=0),
        lambda: op.AdversarialInjectionAbstentionGuard(thresholds=()),
        lambda: op.AdversarialInjectionAbstentionGuard(thresholds=(0.2, 0.2)),
        lambda: op.AdversarialInjectionAbstentionGuard(thresholds=(float("nan"),)),
        lambda: op.ModelShiftConformalAuditor([]),
        lambda: op.ModelShiftConformalAuditor([1.1]),
        lambda: op.ModelShiftConformalAuditor([0.2], alpha=1),
        lambda: op.StreamingResidualQuantileOCP(dimension=0),
        lambda: op.StreamingResidualQuantileOCP(forgetting=0),
        lambda: op.StreamingResidualQuantileOCP(step=0),
        lambda: op.StreamingResidualQuantileOCP(alpha=0),
    ],
)
def test_invalid_parameters(factory):
    """REQ-VICTRIS-9775-QUALIFY: invalid state is rejected at construction."""
    with pytest.raises(ValueError):
        factory()


def test_exact_shift_metrics_and_conservative_margin():
    """SCENARIO-VICTRIS-9775-SHIFT: ties and unequal empirical CDF sizes."""
    auditor = op.ModelShiftConformalAuditor([0, 0, 0.5, 0.5])
    result = auditor.audit([0.5, 1], base_margin=0.4)
    assert result["ks"] == pytest.approx(0.5)
    assert result["wasserstein"] == pytest.approx(0.5)
    assert result["quantile_drift"] == pytest.approx(0.5)
    assert result["adjusted_margin"] == pytest.approx(0.9)
    same = auditor.audit([0, 0, 0.5, 0.5], base_margin=0.4)
    assert same["ks"] == same["wasserstein"] == 0
    assert same["adjusted_margin"] == 0.4
    downward = op.ModelShiftConformalAuditor([0.8, 0.9]).audit([0.1, 0.2], 0.9)
    assert downward["quantile_drift"] == 0
    assert downward["adjusted_margin"] == 1
    for values, margin in [([], 0.2), ([float("inf")], 0.2), ([0.2], -1)]:
        with pytest.raises(ValueError):
            auditor.audit(values, margin)
    assert op.quantile([0.1, 0.5, 0.9], 0.5) == 0.5


def test_streaming_recursion_matches_discounted_batch():
    """SCENARIO-VICTRIS-9775-STREAM: RLS equals independent normal equations."""
    model = op.StreamingResidualQuantileOCP(dimension=2, forgetting=0.9, step=0.2)
    normal, rhs = np.eye(2), np.zeros(2)
    with pytest.raises(ValueError):
        model.observe(0.1)
    for x, y in [([1.0, 0.2], 0.7), ([1.0, -0.4], -0.3), ([1.0, 0.8], 1.2)]:
        prediction, q = model.issue(x)
        assert prediction == pytest.approx(np.dot(x, np.linalg.solve(normal, rhs)))
        with pytest.raises(ValueError):
            model.issue(x)
        with pytest.raises(ValueError):
            model.observe(float("nan"))
        residual = abs(y - prediction)
        assert model.observe(y) == pytest.approx(residual)
        assert model.q == pytest.approx(max(0, q + 0.2 * ((residual > q) - 0.1)))
        normal = 0.9 * normal + np.outer(x, x)
        rhs = 0.9 * rhs + np.array(x) * y
        assert model.theta == pytest.approx(np.linalg.solve(normal, rhs))
    with pytest.raises(ValueError):
        model.issue([1])
    with pytest.raises(ValueError):
        model.issue([1, float("inf")])
    model.q = 0.001
    pred, _ = model.issue([0, 0])
    model.observe(pred)
    assert model.q == 0


def test_cpu_controls_policy_and_synthetic_elo():
    """REQ-VICTRIS-9775-INJECTION/-SHIFT/-STREAM/-ARCHIVE: exercised controls."""
    data = op.controls()
    assert all(row["passed"] for rows in data.values() for row in rows)
    assert {r["regime"] for r in data["injection_rows"]} == {"clean", "adaptive_injections"}
    assert any(r["abstentions"] for r in data["injection_rows"])
    assert any(r["mistakes"] for r in data["injection_rows"])
    assert len(data["stream_rows"]) == 12
    prior = runner.load_prior()
    policy = op.Policy()
    turns, utilities = [], []
    for fixture in runner.eb.synthetic_tactical_observations() * 3:
        turn = policy.decide(fixture["obs"], {})
        assert turn in runner.eb.generate_candidate_turns(
            runner.eb.sanitize_observation(fixture["obs"])
        )
        turns.append(turn)
        utilities.append(policy.last_utility)
    versions = [*prior["archive_versions"], "v27_exp9775"]
    elo = op.conformal_elo(versions, [*prior["fixture_utility_rows"], utilities[:24]])
    assert len(elo["ratings"]) == 27
    assert len(elo["matchups"]) == 351
    assert elo["evidence_scope"] == "offline_synthetic_elo_not_arena_strength"
    assert 0 < elo["heldout_interval_coverage"] <= 1
    with pytest.raises(ValueError):
        op.conformal_elo(["a"], [[1]])


def test_authentication_importers_and_atomic_publication(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9775-ARCHIVE/-QUALIFY: byte custody and AST consumers."""
    path = tmp_path / runner.PRIOR_PATH
    path.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    path.write_bytes((ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 26
    path.write_text("{}")
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(path))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    source = tmp_path / "tests/python/test_old.py"
    source.parent.mkdir(parents=True)
    source.write_text("from carnot.victris import adversarial_shift_stream_9775\n")
    assert runner.importers(tmp_path) == ["tests/python/test_old.py"]
    source.write_text("# adversarial_shift_stream_9775 is just a note\n")
    assert runner.importers(tmp_path) == []
    output = tmp_path / "atomic.json"
    runner.atomic_json(output, {"ok": True})
    assert json.loads(output.read_text()) == {"ok": True}
    with pytest.raises(ValueError):
        runner.atomic_json(output, {"bad": math.nan})
    assert json.loads(output.read_text()) == {"ok": True}


def test_subprocess_receipts_and_timeout(tmp_path, monkeypatch):
    """REQ-VICTRIS-9775-QUALIFY: actual child exits and bounded process safety."""
    receipt = runner.run_command([sys.executable, "-c", "print('receipt')"], "tiny", tmp_path)
    assert receipt["exit_code"] == 0 and not receipt["timed_out"]
    assert Path(receipt["log"]["path"]).read_text().strip() == "receipt"
    receipt = runner.run_command([sys.executable, "-c", "raise SystemExit(3)"], "failure", tmp_path)
    assert receipt["exit_code"] == 3
    receipt = runner.run_command(
        [sys.executable, "-c", "import time; time.sleep(30)"], "timeout", tmp_path, timeout=0.02
    )
    assert receipt["timed_out"]


def test_coverage_missing_incomplete_and_excluded(tmp_path):
    """REQ-VICTRIS-9775-QUALIFY: both owned implementation files are mandatory."""
    path = tmp_path / "coverage.json"
    assert runner.coverage_summary(path)["percent"] == 0
    path.write_text(
        json.dumps(
            {
                "files": {runner.OWNED[0]: {"missing_lines": [1], "excluded_lines": [2]}},
                "totals": {"percent_covered": 50.0},
            }
        )
    )
    coverage = runner.coverage_summary(path)
    assert coverage["missing"] and coverage["excluded"] and not coverage["files_present"]


def test_gate_policy_null_and_tamper_replay(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9775-QUALIFY: health is informational; missing gates fail."""
    work = runner.measure()
    checks = [{"name": name, "exit_code": 0, "timed_out": False} for name in runner.CHECKS]
    coverage = {"percent": 100.0, "missing": [], "excluded": [], "files_present": True}
    health = {
        "ran": [],
        "passed": [],
        "failed": ["historical"],
        "timeouts": ["health"],
        "wall_time_s": 120,
        "affects_gate": False,
    }
    artifact = runner.build(work, checks, coverage, health)
    assert artifact["victris_v27_ready_score"] == 1
    assert artifact["verdict_class"] == "null"
    assert artifact["arena_strength_established"] is False
    assert artifact["heldout_matches_played"] == 0
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert runner.build(work, [], coverage, health)["victris_v27_ready_score"] == 0
    for field, value in [("within_1000ms_budget", False), ("direct_importers", ["old.py"])]:
        assert (
            runner.build({**work, field: value}, checks, coverage, health)[
                "victris_v27_ready_score"
            ]
            == 0
        )
    bad_sources = [{"path": str(tmp_path / "absent"), "sha256": "0"}]
    assert (
        runner.build({**work, "source_hashes": bad_sources}, checks, coverage, health)[
            "victris_v27_ready_score"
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
    altered = {**work, "reproducibility_checksum": "wrong"}
    runner.atomic_json(path, altered)
    with pytest.raises(ValueError, match="work"):
        runner.replay(path)
    runner.atomic_json(path, {**work, "source_hashes": bad_sources})
    with pytest.raises(ValueError, match="source"):
        runner.replay(path)


def test_main_local_publication_and_health_receipts(tmp_path, monkeypatch):
    """REQ-VICTRIS-9775-QUALIFY: local fixtures cover CLI orchestration and exit."""
    work = runner.measure()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda: work)
    failed_health = True
    fail_gate = False

    def command(command, name, raw, timeout=300, cwd=None):
        if name == "owned_pytest":
            report = {
                "files": {p: {"missing_lines": [], "excluded_lines": []} for p in runner.OWNED},
                "totals": {"percent_covered": 100.0},
            }
            runner.atomic_json(raw / "coverage.json", report)
        log = raw / f"{name}.log"
        log.write_text(
            "FAILED test_old.py::test_old\nERROR test_other.py\n"
            if name == "health" and failed_health
            else "ok\n"
        )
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
    failed_health = False
    assert runner.main([]) == 0
    assert json.loads(path.read_text())["health_run"]["passed"]
    fail_gate = True
    assert runner.main([]) == 1
    runner.atomic_json(tmp_path / "work.json", work)
    assert runner.main(["--replay", str(tmp_path / "work.json")]) == 0


def test_real_cli_replay_entrypoint(tmp_path, monkeypatch):
    """REQ-VICTRIS-9775-QUALIFY: real CLI dispatch runs deterministic replay."""
    work = runner.measure()
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    monkeypatch.setattr(sys, "argv", [str(CLI), "--replay", str(path)])
    with pytest.raises(SystemExit) as exit_code:
        runpy.run_path(str(CLI), run_name="__main__")
    assert exit_code.value.code == 0
