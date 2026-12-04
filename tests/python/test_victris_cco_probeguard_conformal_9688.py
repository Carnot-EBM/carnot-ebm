"""REQ-VICTRIS-9688: fixed-point oversight, graph coverage and honest publication."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

import pytest

from carnot.victris import cco_probeguard_conformal as m


def test_cco_penalty_delay_and_bound() -> None:
    """SCENARIO-VICTRIS-9688-CCO: score before release and bound adversarial risk."""
    assert m.collective_penalty([0, 1], [1, 0]) == 2 * m.Q
    for left, right in [([], []), ([0], []), ([math.nan], [0]), ([2], [0])]:
        with pytest.raises(ValueError):
            m.collective_penalty(left, right)
    for kwargs in [dict(alpha=0), dict(eta=0), dict(max_delay=-1), dict(max_delay=65)]:
        with pytest.raises(ValueError):
            m.CCOController(**kwargs)
    for delay in (0, 1, 4):
        c = m.CCOController(max_delay=delay)
        losses: list[int] = []
        for tick in range(256):
            if tick >= delay and delay:
                c.release(tick - delay, losses[tick - delay], tick)
            row = c.select([0, 0], [1, 0.5], 1)
            losses.append(int(not row["baseline"]))
            if not delay:
                c.release(tick, losses[tick], tick)
            assert len(c.pending) <= delay + 1
        for tick in list(c.pending):
            c.release(tick, losses[tick], 255)
        assert sum(losses) / len(losses) <= c.risk_bound()
        assert c.total_loss_q == sum(losses) * m.Q
        assert c.lambda_q32 > 0
    c = m.CCOController(max_delay=1)
    assert c.risk_bound() == 1
    assert c.select([0], [0], 1)["baseline"]
    before = deepcopy(c.__dict__)
    for args in [(0, 1, 0), (0, 0, -1), (0, 0, 2), (99, 0, 0), (0, math.nan, 0)]:
        with pytest.raises(ValueError):
            c.release(*args)
        assert c.__dict__ == before
    c.release(0, 0, 0)
    with pytest.raises(ValueError):
        c.release(0, 0, 0)
    c.select([0], [1], 0)
    c.select([0], [1], 1)
    with pytest.raises(ValueError):
        c.select([0], [1], 1)
    for gain in [-1, math.inf, 2]:
        with pytest.raises(ValueError):
            m.CCOController().select([0], [1], gain)


def test_itcr_rank_graph_and_budgets() -> None:
    """SCENARIO-VICTRIS-9688-ITCR: simultaneous finite ranks and ancestor closure."""
    g = m.ITCRGraph([[0.01] * 99] * 3, alpha=0.2)
    assert sum(g.budgets_q) <= math.floor(0.2 * m.Q)
    assert g.step(0.99, [])["accepted"]
    assert not g.step(0.5, [0])["accepted"]
    assert not g.step(1.0, [1])["accepted"]
    assert len(g.nodes) == 3
    with pytest.raises(ValueError):
        g.step(1, [])
    empty = m.ITCRGraph([[], []])
    assert empty.step(1, [])["prediction_set"] == [0, 1]
    for kwargs in [
        dict(calibration=[]),
        dict(calibration=[[]], alpha=0),
        dict(calibration=[[]] * 65),
        dict(calibration=[[math.nan]]),
    ]:
        with pytest.raises(ValueError):
            m.ITCRGraph(**kwargs)
    for parents in [[0], [-1]]:
        with pytest.raises(ValueError):
            m.ITCRGraph([[]]).step(0.5, parents)
    with pytest.raises(ValueError):
        m.ITCRGraph([[]]).step(math.nan, [])
    distances = [0.01] * 18 + [0.4, 0.9]
    covered = sum(
        distance <= m.ITCRGraph([distances[:i] + distances[i + 1 :]], alpha=0.2).radii[0]
        for i, distance in enumerate(distances)
    )
    assert covered >= 16


def test_probeguard_certification_and_active_probe() -> None:
    """SCENARIO-VICTRIS-9688-PROBEGUARD: agreement alone never certifies truth."""
    p = m.ProbeGuard()
    assert p.assess([1, 1], [0, 0], ["a", "a"], True)["abstain"]
    p.calibrate([("unanimous", 0.0, 0)] * 128 + [("divided", 0.0, 0)] * 128)
    assert len(p.certification_rows) == 6
    assert not p.assess([1, 1], [0, 0], ["a", "a"], True)["abstain"]
    calls: list[bool] = []

    def probe() -> bool:
        calls.append(True)
        return False

    bad = p.assess([1, 1], [0, 0], ["a", "a"], False, probe)
    assert calls == [True] and bad["probe_escalated"] and bad["abstain"]
    assert p.assess([1, 1], [0, 0], ["a", "a"], False)["abstain"]
    assert not p.assess([1, 1], [0, 0], ["a", "a"], False, lambda: True)["abstain"]
    assert p.assess([1, 1], [0, 1], ["a", "b"], True)["abstain"]
    divided = p.assess([1, 0, 1], [0, 0, 0], ["a", "a", "a"], True)
    assert divided["stratum"] == "divided" and divided["agreement"] == pytest.approx(2 / 3)
    assert p.assess([1, 0], [0, 0], ["a", "a"], False)["abstain"]
    p.calibrate([("unanimous", 0, 1)] * 128)
    assert p.thresholds == {}
    for args in [([], [], []), ([1], [], ["a"]), ([1], [math.nan], ["a"])]:
        with pytest.raises(ValueError):
            p.assess(*args, True)
    for rows in [[("bad", 0, 0)], [("unanimous", -1, 0)], [("unanimous", 0, 2)]]:
        with pytest.raises(ValueError):
            p.calibrate(rows)
    for kwargs in [dict(alpha=0), dict(delta=1)]:
        with pytest.raises(ValueError):
            m.ProbeGuard(**kwargs)


def test_controls_bot_and_lineage(tmp_path: Path) -> None:
    """REQ-VICTRIS-9688-QUALIFY: twenty policies and causal local adaptation."""
    controls = m.evaluate_controls()
    assert controls == m.evaluate_controls()
    assert all(controls[k] and all(r["passed"] for r in controls[k]) for k in m.TABLES)
    assert m.authenticate_lineage(m.ROOT)["authenticated"]
    assert not m.authenticate_lineage(tmp_path)["authenticated"]
    bot = m.VictrisV20CCOProbeGuardBot()
    obs = m.eb.synthetic_tactical_observations()[0]["obs"]
    assert isinstance(bot.decide(obs, {}), dict)
    bot.observe(0.1, "low")
    bot.decide_with_diagnostics(obs)
    bot.observe(1, "low")
    with pytest.raises(ValueError):
        bot.observe(0, "low")
    bot.reset_state()
    assert bot.controller.issued == 0
    assert isinstance(m.decide(obs), dict)
    bench = m.benchmark(m.ROOT)
    assert len(bench["conformal_elo_rows"]) == 20
    assert bench["archive_versions"] == list(m.GENERATIONS)
    assert bench["within_1000ms_budget"]
    assert bench["fixture_utility_rows"][:19] == m.v19.benchmark(m.ROOT)["fixture_utility_rows"]
    assert bench["heldout_matches_played"] == 0 and bench["heldout_rows"] == []


def test_qualification_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9688-QUALIFY: health and internal durations cannot gate."""
    work = m.measure(m.ROOT, tmp_path / "raw", "20261201")
    assert not m.receipts_pass(work, {})
    assert m.build(work, {})["victris_v20_ready_score"] == 0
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
    assert baseline["victris_v20_ready_score"] == 1
    assert baseline["gate_policy"] == "current_milestone_only_v1"
    assert baseline["verdict_class"] == "null"
    validation["health_run"] = dict(failed=["old"], timeouts=["old"], affects_gate=False)
    work["benchmark"]["tick_latency_measurements"]["max_tick_ms"] = 900
    assert m.build(work, validation)["victris_v20_ready_score"] == 1
    work["benchmark"]["within_1000ms_budget"] = False
    assert m.build(work, validation)["victris_v20_ready_score"] == 0
    work["benchmark"]["within_1000ms_budget"] = True
    work["benchmark"]["arena_sim_installed"] = True
    assert m.build(work, validation)["verdict_class"] == "disqualified"
    assert m.direct_importers() == work["scope"]["direct_importers"]


def test_real_cli_and_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9688-QUALIFY: execute foreign-CWD and reject tampering."""
    output = tmp_path / (m.NAME + ".json")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    print("[exp9688-test] before_cli", flush=True)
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
    print("[exp9688-test] after_cli", flush=True)
    assert child.returncode == 0, child.stdout + child.stderr
    raw = next((tmp_path / "raw" / m.NAME / "invocations").iterdir())
    path = raw / "candidate.json"
    assert m.replay(path)["passed"]
    assert m.main(["--cold-work", str(raw / "work.json")]) == 0
    assert m.main(["--cold-replay", str(path)]) == 0
    assert m.main(["--date", "20261130"]) == 1
    original = json.loads(path.read_text())
    changed = deepcopy(original)
    changed["victris_v20_ready_score"] = 1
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
    monkeypatch.setattr(m, "build", lambda *a: {"victris_v20_ready_score": 1})
    monkeypatch.setattr(m, "health_run", lambda *a: {"affects_gate": False})
    monkeypatch.setattr(m, "publish_primary", lambda p, value, validator: validator(p))
    monkeypatch.setattr(m.v16.lifecycle, "terminal", lambda *a: {"passed": True})
    assert m.main(["--output", str(output)]) == 0
