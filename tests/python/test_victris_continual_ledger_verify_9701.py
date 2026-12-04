"""REQ-VICTRIS-9701: causal controls, authenticated lineage and owned-only gates."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

import pytest

from carnot.victris import continual_ledger_verify_conformal as m


def test_coverage_collapse() -> None:
    """SCENARIO-VICTRIS-9701-CALIBRATION: coverage warns before accuracy fails."""
    for kwargs in [dict(window=1), dict(window=513), dict(tolerance=0)]:
        with pytest.raises(ValueError):
            m.CoverageCollapseMonitor(**kwargs)
    monitor = m.CoverageCollapseMonitor(window=4, tolerance=0.1)
    for _ in range(8):
        assert not monitor.update(True, True)["early_warning"]
    row = monitor.update(False, True)
    assert row["early_warning"] and row["rollback"] and row["tighten"]
    assert row["coverage_drop"] > row["accuracy_drop"]
    assert len(monitor.labels) == 8
    before = deepcopy(monitor.__dict__)
    with pytest.raises(ValueError):
        monitor.update(1, True)
    assert before == monitor.__dict__
    control = m.CoverageCollapseMonitor(window=4)
    for _ in range(8):
        control.update(True, True)
    for _ in range(4):
        assert not control.update(True, False)["early_warning"]


def test_ledger_damping_and_signed_budget() -> None:
    """SCENARIO-VICTRIS-9701-LEDGER: bounded noise damps nonnegative duals."""
    for kwargs in [dict(dim=0), dict(variance_bound=-1), dict(variance_bound=math.nan)]:
        with pytest.raises(ValueError):
            m.LedgerGuard(**kwargs)
    low, high = m.LedgerGuard(), m.LedgerGuard(variance_bound=4)
    assert (
        low.update([0.5, -0.5], 0.8, 0.2)["multipliers"][0]
        > high.update([0.5, -0.5], 0.8, 0.2)["multipliers"][0]
    )
    for i in range(64):
        row = low.update([0.1 + (-1) ** i * 0.1, -0.2], 0.2, 0.3)
    assert all(x >= 0 for x in row["multipliers"])
    assert row["hard_violation"][0] >= row["budget_violation"][0] >= 0
    assert row["regret_envelope"] > 0 and row["violation_envelope"] > 0
    assert row["comparator_regret"] == pytest.approx(0.6 - 6.4)
    before = deepcopy(low.__dict__)
    for constraints, loss, comparator in [
        ([], 0, 0),
        ([math.nan, 0], 0, 0),
        ([2, 0], 0, 0),
        ([0, 0], -1, 0),
    ]:
        with pytest.raises(ValueError):
            low.update(constraints, loss, comparator)
        assert low.__dict__ == before


def test_verifier_asymmetry_and_shift() -> None:
    """SCENARIO-VICTRIS-9701-VERIFY: errors widen typed escalation margins."""
    with pytest.raises(ValueError):
        m.VerifierGuard(window=1)
    guard = m.VerifierGuard(window=4)
    assert guard.assess(1, "a")["decision"] == "escalate"
    for _ in range(4):
        guard.update("accept", True, "a")
        guard.update("reject", False, "a")
    assert guard.assess(1, "a")["decision"] == "accept"
    assert guard.assess(0, "a")["decision"] == "reject"
    before = guard.assess(0.5, "a")
    guard.update("accept", False, "a")
    guard.update("reject", True, "a")
    after = guard.assess(0.5, "a")
    assert after["accept_margin"] > before["accept_margin"]
    assert after["reject_margin"] < before["reject_margin"]
    assert after["false_accept_rate"] > 0 and after["false_reject_rate"] > 0
    assert guard.assess(0.9, "b")["shift"]
    guard.update("escalate", True, "b")
    assert guard.assess(0.9, "b")["shift"]
    state = deepcopy(guard.__dict__)
    for args in [("bad", True, "a"), ("accept", 1, "a"), ("accept", True, "")]:
        with pytest.raises(ValueError):
            guard.update(*args)
        assert state == guard.__dict__
    with pytest.raises(ValueError):
        guard.assess(math.nan, "b")


def test_controls_bot_and_lineage(tmp_path: Path) -> None:
    """REQ-VICTRIS-9701-QUALIFY: real policies retain all 21 generations."""
    controls = m.evaluate_controls()
    assert controls == m.evaluate_controls()
    assert all(controls[k] and all(r["passed"] for r in controls[k]) for k in m.TABLES)
    assert m.authenticate_lineage(m.ROOT)["authenticated"]
    assert not m.authenticate_lineage(tmp_path)["authenticated"]
    bot = m.VictrisV21ContinualLedgerVerifyBot()
    obs = m.eb.synthetic_tactical_observations()[0]["obs"]
    with pytest.raises(ValueError):
        bot.observe(0, "a", True, True)
    assert isinstance(bot.decide(obs, {}), dict)
    with pytest.raises(ValueError):
        bot.decide(obs)
    bot.observe(0.1, "a", True, True)
    bot.decide_with_diagnostics(obs)
    bot.observe(1, "b", False, False)
    bot.signal = dict(rollback=True, tighten=True)
    assert bot.decide_with_diagnostics(obs)["coverage_signal"]["rollback"]
    bot.observe(0, "b", True, True)
    bot.reset_state()
    assert bot.last is None
    assert isinstance(m.decide(obs), dict)
    bench = m.benchmark(m.ROOT)
    assert bench["archive_versions"] == list(m.GENERATIONS)
    assert len(bench["conformal_elo_rows"]) == 21
    assert bench["within_1000ms_budget"]
    assert bench["fixture_utility_rows"][:20] == m.v20.benchmark(m.ROOT)["fixture_utility_rows"]
    assert bench["heldout_matches_played"] == 0 and bench["heldout_rows"] == []


def test_qualification_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9701-QUALIFY: missing checks fail; health is inert."""
    work = m.measure(m.ROOT, tmp_path / "raw", "20261202")
    assert not m.receipts_pass(work, {})
    assert m.build(work, {})["victris_v21_ready_score"] == 0
    calls: list[str] = []

    def fake_child(name: str, argv: list[str], logs: Path, **kw: Any) -> dict[str, Any]:
        assert not any(k.startswith("COVERAGE_") for k in os.environ)
        calls.append(name)
        return dict(name=name, argv=argv, passed=True, timed_out=False, duration_s=0)

    monkeypatch.setenv("COVERAGE_POLLUTION", "bad")
    monkeypatch.setattr(m.v16.lifecycle, "child", fake_child)
    monkeypatch.setattr(m.v16.lifecycle, "measured", lambda *a: dict(complete=True, percent=100))
    validation = m.qualify(work)
    assert "cold_work" in calls and not any("health" in c for c in calls)
    health = m.health_run(work)
    assert len(health["ran"]) == 2 and health["affects_gate"] is False
    assert health["coverage_env_scrubbed"]
    assert os.environ["COVERAGE_POLLUTION"] == "bad"
    monkeypatch.setattr(m, "receipts_pass", lambda *a: True)
    monkeypatch.setattr(m, "cold_pass", lambda *a: True)
    value = m.build(work, validation)
    assert value["victris_v21_ready_score"] == 1
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["verdict_class"] == "null"
    validation["health_run"] = dict(failed=["old"], timeouts=["old"], affects_gate=False)
    work["benchmark"]["tick_latency_measurements"]["max_tick_ms"] = 900
    assert m.build(work, validation)["victris_v21_ready_score"] == 1
    work["benchmark"]["within_1000ms_budget"] = False
    assert m.build(work, validation)["victris_v21_ready_score"] == 0
    work["benchmark"]["arena_sim_installed"] = True
    assert m.build(work, validation)["verdict_class"] == "disqualified"
    assert m.direct_importers() == []


def test_health_outcomes_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9701-QUALIFY: preserve exact failures and timeout receipts."""
    work = dict(raw=str(tmp_path), scope=dict(direct_importers=[]))
    (tmp_path / "older_health.xml").write_text(
        '<testsuites><testsuite><testcase classname="old" name="ok"/>'
        '<testcase classname="old" name="bad"><failure/></testcase>'
        '<testcase classname="old" name="skip"><skipped/></testcase>'
        "</testsuite></testsuites>"
    )
    (tmp_path / "repository_health.xml").write_text("<incomplete")
    (tmp_path / "health").mkdir()
    (tmp_path / "health/repository_python_health.stdout").write_text(
        "tests/python/test_old.py::test_ok PASSED\n"
        "[gw0] FAILED tests/python/test_old.py::test_bad\n"
        "tests/python/test_old.py::test_stalled\n"
    )
    monkeypatch.setattr(
        m.v16.lifecycle,
        "child",
        lambda name, *a, **kw: dict(name=name, passed=False, timed_out=True, duration_s=0),
    )
    health = m.health_run(work)
    assert len(health["failed"]) == 2 and len(health["timeouts"]) == 2
    assert health["test_outcomes"][0]["passed"] == ["old::ok"]
    assert health["test_outcomes"][0]["failed"] == ["old::bad"]
    assert health["test_outcomes"][0]["skipped"] == ["old::skip"]
    assert health["test_outcomes"][1]["report_incomplete"]
    assert health["test_outcomes"][1]["passed"] == ["tests/python/test_old.py::test_ok"]
    assert health["test_outcomes"][1]["failed"] == ["tests/python/test_old.py::test_bad"]
    assert health["test_outcomes"][1]["interrupted"] == ["tests/python/test_old.py::test_stalled"]


def test_real_cli_and_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9701-QUALIFY: foreign CLI and hash-bound cold replay."""
    output = tmp_path / (m.NAME + ".json")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    print("[exp9701-test] before_cli", flush=True)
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
    print("[exp9701-test] after_cli", flush=True)
    assert child.returncode == 0, child.stdout + child.stderr
    raw = next((tmp_path / "raw" / m.NAME / "invocations").iterdir())
    candidate = raw / "candidate.json"
    assert m.replay(candidate)["passed"]
    assert m.main(["--cold-work", str(raw / "work.json")]) == 0
    assert m.main(["--cold-replay", str(candidate)]) == 0
    assert m.main(["--date", "20261130"]) == 1
    original = json.loads(candidate.read_text())
    changed = deepcopy(original)
    changed["victris_v21_ready_score"] = 1
    candidate.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="reduction_drift"):
        m.replay(candidate)
    candidate.write_text(json.dumps(original))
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
        m.replay(candidate)
    assert m.main(["--cold-replay", str(candidate)]) == 1
    monkeypatch.setattr(m, "measure", lambda *a: work)
    monkeypatch.setattr(m, "qualify", lambda *a: {})
    assert m.main(["--output", str(output)]) == 1
    monkeypatch.setattr(m, "build", lambda *a: {"victris_v21_ready_score": 1})
    monkeypatch.setattr(m, "health_run", lambda *a: {"affects_gate": False})
    monkeypatch.setattr(m, "publish_primary", lambda p, value, validator: validator(p))
    monkeypatch.setattr(m.v16.lifecycle, "terminal", lambda *a: {"passed": True})
    assert m.main(["--output", str(output)]) == 0


def test_real_match_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9701-QUALIFY: installed simulator must actually step matches."""

    class Arena:
        def __init__(self, opponent: str) -> None:
            self._hello: dict[str, Any] = {}

        def reset(self, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
            return dict(m.eb.synthetic_tactical_observations()[0]["obs"], tick=0), {}

        def step(self, turn: dict[str, Any]) -> tuple[Any, int, bool, bool, Any]:
            assert turn["tick"] == 0
            return {}, 0, True, False, dict(end=dict(result="draw"))

        def close(self) -> None:
            pass

    import sys
    from types import SimpleNamespace

    historical = m.v20.benchmark(m.ROOT)
    monkeypatch.setitem(sys.modules, "arena_sim", SimpleNamespace(ArenaEnv=Arena))
    live = m.live_matches()
    assert len(live["heldout_rows"]) == live["heldout_matches_played"] > 0
    assert all(row["result"] == "draw" for row in live["heldout_rows"])
    historical["arena_sim_installed"] = True
    monkeypatch.setattr(m.v20, "benchmark", lambda root: historical)
    bench = m.benchmark(m.ROOT)
    assert bench["heldout_matches_played"] == 16
    assert bench["within_1000ms_budget"]
