"""REQ-VICTRIS-9713: deterministic controls and current-milestone qualification."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest

from carnot.victris import universal_monotone_harmonic_conformal as m


def test_universal_portfolio() -> None:
    """SCENARIO-VICTRIS-9713-PORTFOLIO: weights equal uniform-prior integration."""
    for endpoints in [(0.2, 0.8), (-1, 1), (0, math.nan)]:
        with pytest.raises(ValueError):
            m.UniversalPortfolioAdapter(*endpoints)
    adapter = m.UniversalPortfolioAdapter()
    grid, quadrature = np.polynomial.legendre.leggauss(64)
    grid = (grid + 1) / 2
    wealth = np.ones(64)
    gradients, predictions = [], []
    for score in [0.1] * 20 + [0.95] * 30 + [0.3, 0.8] * 12:
        prediction = adapter.threshold()
        expected = float(np.sum(quadrature * wealth * grid) / np.sum(quadrature * wealth))
        assert adapter.aggressive_weight() == pytest.approx(expected, abs=1e-12)
        row = adapter.update(score)
        g = float(score <= prediction) - 0.8
        gradients.append(g)
        predictions.append(prediction)
        endpoints = [1 - g * (x - 0.5) for x in (0.8, 0.2)]
        wealth *= (1 - grid) * endpoints[0] + grid * endpoints[1]
        regret = sum(g * p for g, p in zip(gradients, predictions, strict=True)) - min(
            sum(gradients) * x for x in (0.8, 0.2)
        )
        assert row["linearized_regret"] == pytest.approx(regret)
        assert 0.2 <= row["threshold"] <= 0.8
    assert not row["coverage_bound_is_guarantee"]
    before = deepcopy(adapter.__dict__)
    for invalid in [-0.1, math.nan, 1.1]:
        with pytest.raises(ValueError):
            adapter.update(invalid)
        assert before == adapter.__dict__


def test_monotone_projection() -> None:
    """SCENARIO-VICTRIS-9713-MONOTONE: projection pools rather than sorts bands."""
    assert m.MonotoneThresholdGuard.project([0.9, 0.1, 0.5]) == pytest.approx([0.5] * 3)
    assert m.MonotoneThresholdGuard.project([0.1, 0.8, 0.2]) == pytest.approx([0.1, 0.5, 0.5])
    guard = m.MonotoneThresholdGuard()
    for score in [0.0, 1.0, 0.7, 0.2] * 32:
        row = guard.update(score)
        assert row["accept_tau"] <= row["escalate_tau"] <= row["reject_tau"]
        assert row["band_crossings"] == 0
    before = deepcopy(guard.__dict__)
    with pytest.raises(ValueError):
        guard.update(math.inf)
    assert before == guard.__dict__


def test_harmonic_calibration() -> None:
    """SCENARIO-VICTRIS-9713-HARMONIC: exact bin residuals cannot cancel across bins."""
    tracker = m.HarmonicActionCalibrator()
    assert tracker.forecast() == pytest.approx([1 / 3] * 3)
    assert tracker.summary()["pooled_calibration_error"] == 0
    for action in range(3):
        prediction = [float(i == action) for i in range(3)]
        row = tracker.update(prediction, action)
        assert row["pooled_calibration_error"] == 0
        assert row["pooled_error_bound"] == 0
    assert sum(tracker.forecast()) == pytest.approx(1)
    row = tracker.update([1, 0, 0], 1)
    assert row["pooled_calibration_error"] == pytest.approx(1 / 6)
    assert row["pooled_error_bound"] >= row["pooled_calibration_error"]
    assert all(r["error_bound"] >= r["calibration_error"] for r in row["per_action_rows"])
    before = deepcopy(tracker.__dict__)
    for prediction, action in [([], 0), ([1, 1, 0], 0), ([math.nan, 0, 1], 0), ([1, 0, 0], 3)]:
        with pytest.raises(ValueError):
            tracker.update(prediction, action)
        assert before == tracker.__dict__


def test_controls_bot_and_lineage(tmp_path: Path) -> None:
    """REQ-VICTRIS-9713-QUALIFY: retain immutable history and causal updates."""
    controls = m.evaluate_controls()
    assert controls == m.evaluate_controls()
    assert all(controls[k] and all(r["passed"] for r in controls[k]) for k in m.TABLES)
    assert m.authenticate_lineage(m.ROOT)["authenticated"]
    assert not m.authenticate_lineage(tmp_path)["authenticated"]
    bot = m.VictrisV22UniversalMonotoneHarmonicBot()
    obs = m.eb.synthetic_tactical_observations()[0]["obs"]
    with pytest.raises(ValueError):
        bot.observe(0, "a", True, True)
    assert isinstance(bot.decide(obs, {}), dict)
    with pytest.raises(ValueError):
        bot.decide(obs)
    before = deepcopy(bot.__dict__)
    with pytest.raises(ValueError):
        bot.observe(0, "", True, True)
    assert bot.last == before["last"]
    bot.observe(0.1, "a", True, True)
    bot.decide_with_diagnostics(obs)
    bot.observe(1, "b", False, False)
    bot.reset_state()
    assert bot.last is None
    assert isinstance(m.decide(obs), dict)
    bench = m.benchmark(m.ROOT)
    assert bench["archive_versions"] == list(m.GENERATIONS)
    assert len(bench["conformal_elo_rows"]) == 22
    assert bench["within_1000ms_budget"]
    prior = json.loads((m.ROOT / m.V21_PATH).read_bytes())
    assert bench["fixture_utility_rows"][:21] == prior["fixture_utility_rows"]
    assert bench["inherited_archive_entries"] == prior["conformal_elo_rows"]
    if not bench["arena_sim_installed"]:
        assert bench["heldout_matches_played"] == 0 and bench["heldout_rows"] == []


def test_qualification_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9713-QUALIFY: missing checks fail; health is inert."""
    work = m.measure(m.ROOT, tmp_path / "raw", "20261202")
    assert not m.receipts_pass(work, {})
    assert m.build(work, {})["victris_v22_ready_score"] == 0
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
    assert value["victris_v22_ready_score"] == 1
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["verdict_class"] == "null"
    validation["health_run"] = dict(failed=["old"], timeouts=["old"], affects_gate=False)
    work["benchmark"]["tick_latency_measurements"]["max_tick_ms"] = 900
    assert m.build(work, validation)["victris_v22_ready_score"] == 1
    work["benchmark"]["within_1000ms_budget"] = False
    assert m.build(work, validation)["victris_v22_ready_score"] == 0
    work["benchmark"]["arena_sim_installed"] = True
    assert m.build(work, validation)["verdict_class"] == "disqualified"
    assert m.direct_importers() == []


def test_health_outcomes_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9713-QUALIFY: preserve exact failures and timeout receipts."""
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
    """SCENARIO-VICTRIS-9713-QUALIFY: foreign CLI and hash-bound cold replay."""
    output = tmp_path / (m.NAME + ".json")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    print("[exp9713-test] before_cli", flush=True)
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
    print("[exp9713-test] after_cli", flush=True)
    assert child.returncode == 0, child.stdout + child.stderr
    raw = next((tmp_path / "raw" / m.NAME / "invocations").iterdir())
    candidate = raw / "candidate.json"
    assert m.replay(candidate)["passed"]
    assert m.main(["--cold-work", str(raw / "work.json")]) == 0
    assert m.main(["--cold-replay", str(candidate)]) == 0
    assert m.main(["--date", "20261130"]) == 1
    original = json.loads(candidate.read_text())
    changed = deepcopy(original)
    changed["victris_v22_ready_score"] = 1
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
    monkeypatch.setattr(m, "build", lambda *a: {"victris_v22_ready_score": 1})
    monkeypatch.setattr(m, "health_run", lambda *a: {"affects_gate": False})
    monkeypatch.setattr(m, "publish_primary", lambda p, value, validator: validator(p))
    monkeypatch.setattr(m.v16.lifecycle, "terminal", lambda *a: {"passed": True})
    assert m.main(["--output", str(output)]) == 0


def test_real_match_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9713-QUALIFY: optional arena adapter must step actual games."""
    import sys
    from types import SimpleNamespace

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

    historical = m.v21.benchmark(m.ROOT)
    monkeypatch.setitem(sys.modules, "arena_sim", SimpleNamespace(ArenaEnv=Arena))
    live = m.live_matches()
    assert len(live["heldout_rows"]) == live["heldout_matches_played"] == 16
    assert all(row["result"] == "draw" for row in live["heldout_rows"])
    historical["arena_sim_installed"] = True
    monkeypatch.setattr(m.v21, "benchmark", lambda root: historical)
    bench = m.benchmark(m.ROOT)
    assert bench["heldout_matches_played"] == 16
    assert bench["within_1000ms_budget"]
