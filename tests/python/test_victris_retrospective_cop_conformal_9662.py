"""REQ-VICTRIS-9662: numerical equations, released evidence and honest publication."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

import pytest

from carnot.victris import retrospective_cop_conformal as m


def test_retrospective_exact_loo_and_release() -> None:
    """SCENARIO-VICTRIS-9662-RETRO: delete each point independently to check LOO."""
    c = m.RetrospectiveCalibrator(window=4)
    for y in [1.0, 2.0, 4.0, 8.0]:
        c.predict()
        c.release(y)
    expected = [abs(y - (15 - y) / 3) for y in [1, 2, 4, 8]]
    assert c.scores() == pytest.approx(expected)
    assert c.scores() != c.frozen
    before = c.scores()
    c.predict()
    with pytest.raises(ValueError):
        c.predict()
    with pytest.raises(ValueError):
        c.release(math.nan)
    assert c.scores() == before
    c.release(16)
    assert c.values == [2, 4, 8, 16]
    with pytest.raises(ValueError):
        c.release(1)
    c.alpha_t = -0.1
    assert c.predict() == (-math.inf, math.inf)
    c.release(0)
    c.alpha_t = 1.1
    assert c.predict() == (math.inf, -math.inf)
    c.release(0)
    forward = m.RetrospectiveCalibrator(retrospective=False)
    assert forward.predict() == (-math.inf, math.inf)
    forward.release(0.2)
    assert forward.scores() == [0.2]
    forward.alpha_t = 0.5
    forward.predict()
    forward.release(0.1)
    for args in [dict(window=1), dict(alpha=0), dict(gamma=-1)]:
        with pytest.raises(ValueError):
            m.RetrospectiveCalibrator(**args)


def test_cop_equations_and_invalid_releases() -> None:
    """SCENARIO-VICTRIS-9662-COP: Algorithm 1 keeps primary and hint separate."""
    c = m.COPController(alpha=0.2, eta=0.1, scale=1)
    assert c.predict("low") == 1
    c.release(0.5)
    assert c.primary == pytest.approx(0.98)
    assert c.predict("low") == pytest.approx(0.96)
    with pytest.raises(ValueError):
        c.predict("low")
    for bad in [-1, math.nan, math.inf]:
        with pytest.raises(ValueError):
            c.release(bad)
    c.release(2)
    assert c.primary == pytest.approx(1.06)
    with pytest.raises(ValueError):
        c.release(1)
    assert m.COPController(scale=0).predict("x") == 1
    for args in [dict(alpha=1), dict(eta=0), dict(scale=2)]:
        with pytest.raises(ValueError):
            m.COPController(**args)


def test_swap_loss_enumeration() -> None:
    """SCENARIO-VICTRIS-9662-DUALITY: enumerate all threshold replacement losses."""
    c = m.SwapRegretTracker()
    for score in [0.1, 0.4, 0.9, 0.8]:
        c.release("risk", 0.8, score)
    row = c.rows()[0]
    loss = lambda q: sum(max(0.8 * (s - q), -0.2 * (s - q)) for s in [0.1, 0.4, 0.9, 0.8])
    expected = loss(0.8) - min(loss(i / 100) for i in range(101))
    assert row["swap_regret"] == pytest.approx(expected)
    assert row["coverage"] == 0.75
    assert row["duality_bound"] >= row["coverage_error"]
    assert row["reverse_regret_bound"] == pytest.approx(4 * 0.05**2 * 0.51 / (0.11**2 * 4))
    for values in [("risk", 0.805, 0.2), ("risk", 0.8, math.nan), ("risk", 0.8, 2)]:
        with pytest.raises(ValueError):
            c.release(*values)


def test_controls_bot_and_lineage(tmp_path: Path) -> None:
    """REQ-VICTRIS-9662-QUALIFY: deterministic streams and eighteen actual policies."""
    controls = m.evaluate_controls()
    assert controls == m.evaluate_controls()
    assert all(controls[k] and all(r["passed"] for r in controls[k]) for k in m.TABLES)
    assert {r["condition"] for r in controls[m.TABLES[0]]} == {"abrupt", "smooth"}
    for row in controls[m.TABLES[0]]:
        assert row["unbounded_counts"] == [
            sum(r["unbounded"] for r in trace) for trace in row["trace_rows"]
        ]
    assert any(r["condition"] == "undercoverage_control" for r in controls[m.TABLES[2]])
    assert m.authenticate_lineage(m.ROOT)["authenticated"]
    assert not m.authenticate_lineage(tmp_path)["authenticated"]
    bot = m.VictrisV18RetrospectiveCOPBot()
    obs = m.v17.v16.v15.crm.eb.synthetic_tactical_observations()[0]["obs"]
    assert bot.decide(obs, {})
    for score in [0.1, 0.2, 0.3]:
        bot.observe(score, "low")
    assert bot.decide_with_diagnostics(obs)["released_outcomes"] == 3
    bot.observe(1.0, "low")
    assert not bot.decide_with_diagnostics(obs)["v18_evidence_safe"]
    with pytest.raises(ValueError):
        bot.observe(-1, "low")
    bot.reset_state()
    assert bot.released == 0
    assert m.decide(obs, {})
    bench = m.benchmark(m.ROOT)
    assert len(bench["conformal_elo_rows"]) == 18
    assert bench["archive_versions"] == list(m.GENERATIONS)
    assert bench["within_1000ms_budget"]
    assert not bench["heldout_rows"] and bench["heldout_matches_played"] == 0


def test_qualification_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9662-QUALIFY: health and internal durations cannot gate."""
    work = m.measure(m.ROOT, tmp_path / "raw", "20261201")
    assert not m.receipts_pass(work, {})
    assert m.build(work, {})["victris_v18_ready_score"] == 0
    calls: list[str] = []

    def fake_child(name: str, argv: list[str], logs: Path, **kw: Any) -> dict[str, Any]:
        assert not any(k.startswith("COVERAGE_") for k in os.environ)
        calls.append(name)
        return dict(name=name, argv=argv, passed=True, timed_out=False, duration_s=0)

    monkeypatch.setenv("COVERAGE_CUSTOM_POLLUTION", "bad")
    monkeypatch.setenv("PYTEST_ADDOPTS", "")
    monkeypatch.setattr(m.v17.v16.lifecycle, "child", fake_child)
    monkeypatch.setattr(
        m.v17.v16.lifecycle, "measured", lambda *a: dict(complete=True, percent=100)
    )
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
    assert baseline["victris_v18_ready_score"] == 1
    assert baseline["gate_policy"] == "current_milestone_only_v1"
    assert baseline["verdict_class"] == "null"
    validation["health_run"] = dict(failed=["old"], timeouts=["old"], affects_gate=False)
    work["benchmark"]["tick_latency_measurements"]["max_tick_ms"] = 900
    assert m.build(work, validation)["victris_v18_ready_score"] == 1
    work["benchmark"]["within_1000ms_budget"] = False
    assert m.build(work, validation)["victris_v18_ready_score"] == 0
    work["benchmark"]["within_1000ms_budget"] = True
    work["benchmark"]["arena_sim_installed"] = True
    assert m.build(work, validation)["verdict_class"] == "disqualified"
    assert m.direct_importers() == work["scope"]["direct_importers"]


def test_real_cli_and_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9662-QUALIFY: execute foreign-CWD and reject tampering."""
    output = tmp_path / (m.NAME + ".json")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    print("[exp9662-test] before_cli", flush=True)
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
    print("[exp9662-test] after_cli", flush=True)
    assert child.returncode == 0, child.stdout + child.stderr
    raw = next((tmp_path / "raw" / m.NAME / "invocations").iterdir())
    path = raw / "candidate.json"
    assert m.replay(path)["passed"]
    assert m.main(["--cold-work", str(raw / "work.json")]) == 0
    assert m.main(["--cold-replay", str(path)]) == 0
    assert m.main(["--date", "20261130"]) == 1
    original = json.loads(path.read_text())
    changed = deepcopy(original)
    changed["victris_v18_ready_score"] = 1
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
    monkeypatch.setattr(m, "build", lambda *a: {"victris_v18_ready_score": 1})
    monkeypatch.setattr(m, "health_run", lambda *a: {"affects_gate": False})
    monkeypatch.setattr(m, "publish_primary", lambda p, value, validator: validator(p))
    monkeypatch.setattr(m.v17.v16.lifecycle, "terminal", lambda *a: {"passed": True})
    assert m.main(["--output", str(output)]) == 0
