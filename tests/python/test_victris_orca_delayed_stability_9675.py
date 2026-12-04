"""REQ-VICTRIS-9675: equations, finite ranks, state safety and publication."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest

from carnot.victris import orca_delayed_stability_conformal as m


def test_orca_score_then_update_and_budget() -> None:
    """SCENARIO-VICTRIS-9675-ORCA: verify Brier gradient and no future labels."""
    c = m.ORCAMetaCalibrator(weight=0.0, eta=0.5, budget=3)
    first = c.predict(1.0)
    assert first["confidence"] == 0.5 and not first["early_stop"]
    assert first["radius"] is None
    with pytest.raises(ValueError):
        c.predict(1.0)
    with pytest.raises(ValueError):
        c.release(math.nan)
    assert c.weight == 0
    c.release(1)
    assert c.weight == 0.125
    with pytest.raises(ValueError):
        c.release(1)
    for _ in range(20):
        c.predict(1)
        c.release(1)
    c.steps = 0
    row = c.predict(1)
    assert row["radius"] is not None
    c.release(1)
    c.steps = 2
    assert c.predict(-1)["budget_exhausted"]
    c.release(0)
    assert m.conformal_radius([], 0.2) == math.inf
    assert m.conformal_radius([0.1], 0.2) == math.inf
    assert m.conformal_radius([0.1] * 9, 0.2) >= 0.1
    for kwargs in [dict(eta=0), dict(budget=0), dict(alpha=1), dict(weight=math.nan)]:
        with pytest.raises(ValueError):
            m.ORCAMetaCalibrator(**kwargs)
    for value in [math.nan, 2]:
        with pytest.raises(ValueError):
            m.ORCAMetaCalibrator().predict(value)
    for scores, alpha in [([math.nan], 0.2), ([2], 0.2), ([], 0)]:
        with pytest.raises(ValueError):
            m.conformal_radius(scores, alpha)
    fitted = m.meta_calibrate()
    assert fitted == m.meta_calibrate() and fitted["candidate_rows"]


def test_delay_threshold_roots_and_greedy() -> None:
    """SCENARIO-VICTRIS-9675-DELAY: independently solve characteristic roots."""
    assert m.delay_threshold(2) == pytest.approx((math.sqrt(5) - 1) / 2)
    assert m.delay_threshold(0) == 2
    for delay in [0, 1, 2, 4]:
        guard = m.DelayedStabilityGuard(delay=delay)
        dose = guard.gain * (max(guard.eigenvalues) + guard.kappa)
        assert 0 < dose < m.delay_threshold(delay)
        assert guard.spectral_radius() < 1
        trace = [guard.tick(0) for _ in range(128)]
        assert abs(trace[-1]) < 0.01
        assert m.mode_radius(delay, 1.2 * m.delay_threshold(delay)) > 1
    for kwargs in [
        dict(delay=-1),
        dict(gain=0),
        dict(eigenvalues=[]),
        dict(eigenvalues=[-1]),
        dict(kappa=math.nan),
        dict(gain=1e-20),
    ]:
        with pytest.raises(ValueError):
            m.DelayedStabilityGuard(**kwargs)
    with pytest.raises(ValueError):
        m.delay_threshold(-1)
    guard = m.DelayedStabilityGuard()
    with pytest.raises(ValueError):
        guard.tick(math.inf)
    matrix = [[2.0, -1.0], [-1.0, 1.0]]
    result = m.greedy_correctors(matrix, budget=2)
    assert result["selected"] == [1, 0]
    assert all(a > b for a, b in zip(result["coherence"], result["coherence"][1:]))
    for mat, budget in [
        ([[0.0]], 1),
        ([[1.0]], 2),
        ([[1.0, 1.0]], 1),
        ([[1.0, 1.0], [0.0, 1.0]], 1),
    ]:
        with pytest.raises(ValueError):
            m.greedy_correctors(mat, budget)


def test_attribution_finite_rank_and_bounded_rollback() -> None:
    """SCENARIO-VICTRIS-9675-ROLLBACK: finite exchangeable rank and state restore."""
    c = m.ConformalRollback(alpha=0.2, capacity=2)
    c.checkpoint(-1, {"weight": 0})
    assert c.attribute([0.1, 0.9, 0.1]) == [0, 2]
    for _ in range(9):
        c.calibrate([0.1, 0.9, 0.1], 1)
    assert c.attribute([0.1, 0.9, 0.1]) == [1, 1]
    assert c.restore([0.1, 0.9, 0.1])["state"] == {"weight": 0}
    c.checkpoint(0, {"weight": 1})
    c.checkpoint(2, {"weight": 2})
    assert len(c.checkpoints) == 2
    assert c.restore([0, 1, 0])["checkpoint_step"] == 0
    assert c.restore([1, 0, 0])["state"] is None
    for args in [dict(alpha=0), dict(capacity=0)]:
        with pytest.raises(ValueError):
            m.ConformalRollback(**args)
    for scores in [[], [math.nan], [-1]]:
        with pytest.raises(ValueError):
            c.attribute(scores)
    for step in [-1, 3]:
        with pytest.raises(ValueError):
            c.calibrate([0, 1], step)
    with pytest.raises(ValueError):
        c.checkpoint(1, {})
    c.calibrate([0, 1, 0], 0)
    assert c.distances[-1] == 1
    before = deepcopy(c.checkpoints)
    c.restore([0, 1, 0])["state"]["weight"] = 99
    assert c.checkpoints == before


def test_controls_bot_and_lineage(tmp_path: Path) -> None:
    """REQ-VICTRIS-9675-QUALIFY: measured methods and nineteen actual policies."""
    controls = m.evaluate_controls()
    assert controls == m.evaluate_controls()
    assert all(controls[k] and all(r["passed"] for r in controls[k]) for k in m.TABLES)
    assert m.authenticate_lineage(m.ROOT)["authenticated"]
    assert not m.authenticate_lineage(tmp_path)["authenticated"]
    bot = m.VictrisV19ORCADelayedBot()
    obs = m.v18.v17.v16.v15.crm.eb.synthetic_tactical_observations()[0]["obs"]
    assert bot.decide(obs, {})
    for score in [0.1, 0.2, 0.3, 1.0]:
        bot.observe(score, "low")
    assert bot.decide_with_diagnostics(obs)["released_outcomes"] == 4
    with pytest.raises(ValueError):
        bot.observe(-1, "low")
    bot.reset_state()
    assert bot.released == 0
    assert m.decide(obs, {})
    bench = m.benchmark(m.ROOT)
    assert len(bench["conformal_elo_rows"]) == 19
    assert bench["archive_versions"] == list(m.GENERATIONS)
    assert bench["within_1000ms_budget"]
    assert not bench["heldout_rows"] and bench["heldout_matches_played"] == 0


def test_qualification_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9675-QUALIFY: health and internal durations cannot gate."""
    work = m.measure(m.ROOT, tmp_path / "raw", "20261201")
    assert not m.receipts_pass(work, {})
    assert m.build(work, {})["victris_v19_ready_score"] == 0
    calls: list[str] = []

    def fake_child(name: str, argv: list[str], logs: Path, **kw: Any) -> dict[str, Any]:
        assert not any(k.startswith("COVERAGE_") for k in os.environ)
        calls.append(name)
        return dict(name=name, argv=argv, passed=True, timed_out=False, duration_s=0)

    monkeypatch.setenv("COVERAGE_CUSTOM_POLLUTION", "bad")
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    monkeypatch.setattr(m.v16.lifecycle, "child", fake_child)
    monkeypatch.setattr(m.v16.lifecycle, "measured", lambda *a: dict(complete=True, percent=100))
    validation = m.qualify(work)
    assert "cold_work" in calls and not any("health" in c for c in calls)
    health = m.health_run(work)
    assert len(health["ran"]) == 2 and health["affects_gate"] is False
    assert health["coverage_env_scrubbed"]
    (tmp_path / "raw" / "older_health.xml").write_text(
        '<testsuites><testsuite><testcase classname="old" name="pass"/>'
        '<testcase classname="old" name="fail"><failure message="bad"/></testcase>'
        '<testcase classname="old" name="skip"><skipped/></testcase></testsuite></testsuites>'
    )
    detailed = m.health_run(work)
    assert detailed["test_outcomes"][0]["passed"] == ["old::pass"]
    assert detailed["test_outcomes"][0]["failed"] == ["old::fail"]
    assert detailed["test_outcomes"][0]["skipped"] == ["old::skip"]
    (tmp_path / "raw" / "older_health.xml").write_text("<incomplete")
    assert m.health_run(work)["test_outcomes"][0]["report_incomplete"]
    assert os.environ["COVERAGE_CUSTOM_POLLUTION"] == "bad"
    monkeypatch.setattr(m, "receipts_pass", lambda *a: True)
    monkeypatch.setattr(m, "cold_pass", lambda *a: True)
    baseline = m.build(work, validation)
    assert baseline["victris_v19_ready_score"] == 1
    assert baseline["gate_policy"] == "current_milestone_only_v1"
    assert baseline["verdict_class"] == "null"
    validation["health_run"] = dict(failed=["old"], timeouts=["old"], affects_gate=False)
    work["benchmark"]["tick_latency_measurements"]["max_tick_ms"] = 900
    assert m.build(work, validation)["victris_v19_ready_score"] == 1
    work["benchmark"]["within_1000ms_budget"] = False
    assert m.build(work, validation)["victris_v19_ready_score"] == 0
    work["benchmark"]["within_1000ms_budget"] = True
    work["benchmark"]["arena_sim_installed"] = True
    assert m.build(work, validation)["verdict_class"] == "disqualified"
    assert m.direct_importers() == work["scope"]["direct_importers"]


def test_real_cli_and_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9675-QUALIFY: execute foreign-CWD and reject tampering."""
    output = tmp_path / (m.NAME + ".json")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    print("[exp9675-test] before_cli", flush=True)
    child = subprocess.run(
        [
            str(m.ROOT / ".venv/bin/python"),
            str(m.ROOT / m.CLI),
            "--output",
            str(output),
            "--checks-only",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    print("[exp9675-test] after_cli", flush=True)
    assert child.returncode == 0, child.stdout + child.stderr
    raw = next((tmp_path / "raw" / m.NAME / "invocations").iterdir())
    path = raw / "candidate.json"
    assert m.replay(path)["passed"]
    assert m.main(["--cold-work", str(raw / "work.json")]) == 0
    assert m.main(["--cold-replay", str(path)]) == 0
    assert m.main(["--date", "20261130"]) == 1
    original = json.loads(path.read_text())
    changed = deepcopy(original)
    changed["victris_v19_ready_score"] = 1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="reduction_drift"):
        m.replay(path)
    path.write_text(json.dumps(original))
    work_path = raw / "work.json"
    work = json.loads(work_path.read_text())
    for table, key, error in [
        (m.TABLES[0], None, "control_drift"),
        ("benchmark", "fixture_utility_rows", "benchmark_drift"),
        ("benchmark", "tick_latency_measurements", "timing_reduction_drift"),
    ]:
        changed = deepcopy(work)
        if key == "fixture_utility_rows":
            changed[table][key][0][0] += 1
        elif key:
            changed[table][key]["mean_tick_ms"] += 1
        else:
            changed[table][0]["passed"] = False
        work_path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match=error):
            m.replay_work(work_path)
    work_path.write_text("{}")
    with pytest.raises(ValueError, match="operand_hash"):
        m.replay(path)
    assert m.main(["--cold-replay", str(path)]) == 1
    monkeypatch.setattr(m, "measure", lambda *a: work)
    monkeypatch.setattr(m, "qualify", lambda *a: {})
    assert m.main(["--output", str(output)]) == 1
    monkeypatch.setattr(m, "build", lambda *a: {"victris_v19_ready_score": 1})
    monkeypatch.setattr(m, "health_run", lambda *a: {"affects_gate": False})
    monkeypatch.setattr(m, "publish_primary", lambda p, value, validator: validator(p))
    monkeypatch.setattr(m.v16.lifecycle, "terminal", lambda *a: {"passed": True})
    assert m.main(["--output", str(output)]) == 0
