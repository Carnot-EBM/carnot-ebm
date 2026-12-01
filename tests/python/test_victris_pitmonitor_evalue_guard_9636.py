"""REQ-VICTRIS-9636-MONITOR/MARGIN/CONFORMAL/QUALIFY: v16 evidence and custody."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from carnot.victris import pitmonitor_evalue_guard as m


def test_pitmonitor_rank_mixture_and_change() -> None:
    """SCENARIO-VICTRIS-9636-MONITOR: compare an explicit prior-weighted mixture."""
    monitor = m.PITMonitor(seed=7)
    rng = np.random.default_rng(99)
    row: dict[str, Any] = {}
    for u in [*rng.uniform(0, 0.4, 80), *rng.uniform(0.8, 1, 80)]:
        row = monitor.step(float(u))
    assert row["alarm"]
    assert 1 <= row["changepoint_map"] <= 160
    assert sum(row["changepoint_posterior"]) + row["future_mass"] == pytest.approx(1)
    expected = math.exp(monitor.tail_log) + sum(math.exp(x) for x in monitor.components)
    assert math.exp(row["log_evalue"]) == pytest.approx(expected)
    stable = m.PITMonitor(seed=7)
    assert not any(stable.step(0.5)["alarm"] for _ in range(80))
    assert m.PITMonitor(seed=1).step(0.0)["step"] == 1
    for args in [{"alpha": 0}, {"hazard": 1}, {"bins": 0}]:
        with pytest.raises(ValueError):
            m.PITMonitor(**args)
    for u in [-1, 2, float("nan")]:
        with pytest.raises(ValueError):
            stable.step(u)


def test_margin_bets_and_simultaneous_certificate() -> None:
    """SCENARIO-VICTRIS-9636-MARGIN: unsafe null has expected factor at most one."""
    cert = m.EValueMarginCertifier([0.1, 0.3], alpha=0.2, delta=0.1)
    assert 0.2 * cert.factor(True) + 0.8 * cert.factor(False) == pytest.approx(1)
    for _ in range(100):
        row = cert.step(0.05)
    assert row["certified_margin"] == 0.1
    before = row["log_evalues"][0]
    assert cert.step(0.2)["log_evalues"][0] < before
    for args in [([], 0.1, 0.1), ([-1], 0.1, 0.1), ([1], 0, 0.1), ([1], 0.1, 1)]:
        with pytest.raises(ValueError):
            m.EValueMarginCertifier(*args)
    with pytest.raises(ValueError):
        cert.step(float("nan"))


def test_confounder_formula_ambiguous_and_batch_release() -> None:
    """SCENARIO-VICTRIS-9636-CONFORMAL: hand-calculated backdoor normalization."""
    data = [("a", "safe", "z0"), ("b", "bad", "z0"), ("a", "bad", "z1")]
    result = m.confounded_evalues([data, data], "a", ["safe", "bad"])
    assert result["safe"] == pytest.approx(0.5 / (3 / 4 * 2 / 2 + 2 / 4 * 1 / 2))
    assert result["bad"] == pytest.approx(0.5 / (3 / 4 * 1 / 2 + 2 / 4 * 2 / 2))
    other = [("a", "bad", "z0"), *data[1:]]
    mixed = m.confounded_evalues([data, other], "a", ["safe", "bad"])
    one = m.confounded_evalues([other], "a", ["safe", "bad"])
    assert mixed["safe"] == pytest.approx((result["safe"] + one["safe"]) / 2)
    with pytest.raises(ValueError):
        m.confounded_evalues([], "a", ["safe"])
    with pytest.raises(ValueError):
        m.confounded_evalues([[]], "a", [])
    batch = m.BatchConformalEPredictor()
    predicted = batch.predict([1, 2, 3], {"safe": [1, 2], "bad": [100, 200]})
    assert predicted["evalues"]["safe"] == pytest.approx((4 / 7 + 8 / 8) / 2)
    assert batch.capital == 1
    released = batch.release("safe")
    assert released["capital"] == predicted["evalues"]["safe"]
    assert m.BatchConformalEPredictor().predict([0], {"safe": [0]})["evalues"] == {"safe": 1}
    with pytest.raises(ValueError):
        batch.release("safe")
    with pytest.raises(ValueError):
        batch.predict([-1], {"safe": [1]})
    batch.predict([1], {"safe": [2]})
    with pytest.raises(ValueError):
        batch.predict([1], {"safe": [2]})
    with pytest.raises(ValueError):
        batch.release("missing")
    with pytest.raises(ValueError):
        m.BatchConformalEPredictor(alpha=0)


def test_loss_calibration_independent_split() -> None:
    """SCENARIO-VICTRIS-9636-CONFORMAL: coupled max loss uses calibrated shape."""
    row = m.decision_loss_calibration([[1, 4], [1, 3]], [[2, 3]] * 9, [[2, 2]])
    assert row["shape"] == [0.5, 1.5]
    assert row["quantile"] == 4
    assert row["coverage"] == 1
    assert row["scope"] == "split_conformal_decision_loss_diagnostic"
    assert m.decision_loss_calibration([[1, 1]], [[1, 1]], [[2, 2]])["quantile"] is None
    for train, cal, test in [([], [[1, 1]], [[1, 1]]), ([[1, -1]], [[1, 1]], [[1, 1]])]:
        with pytest.raises(ValueError):
            m.decision_loss_calibration(train, cal, test)


def test_guard_feedback_fallback_and_real_composition(monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9636-MARGIN: only measured feedback advances evidence."""
    obs = m.v15.crm.eb.synthetic_tactical_observations()[0]["obs"]
    bot = m.VictrisV16PITMonitorEValueGuardBot()
    first = bot.decide_with_diagnostics(obs)
    assert first["fallback"] and first["version_id"] == "v16_exp9636"
    assert first["within_1000ms_budget"] is True
    for _ in range(160):
        bot.observe(0.5, 0.01)
    assert not bot.decide_with_diagnostics(obs)["fallback"]
    assert bot.decide(obs)
    bot.drifted = True
    assert bot.decide_with_diagnostics(obs)["fallback"]
    bot.reset_state()
    assert bot.feedback_count == 0
    with pytest.raises(ValueError):
        bot.observe(0.5, float("nan"))
    assert m.decide(obs)
    monkeypatch.setattr(bot.monitor, "step", lambda _: {"alarm": True})
    bot.observe(0.9, 0.01)
    assert bot.drifted


def test_lineage_and_sixteen_generation_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-VICTRIS-9636-QUALIFY: pinned history and zero fabricated games."""
    lineage = m.authenticate_lineage(m.ROOT)
    assert lineage["authenticated"]
    assert lineage["v15_ready_score"] == 1
    assert lineage["exp9580_recorded"]["victris_v12_ready_score"] == 0
    assert lineage["v812_retro_recorded"]["experiments_completed"] == 0
    assert lineage["v813_retro_recorded"]["experiments_completed"] == 0
    assert not m.authenticate_lineage(tmp_path)["authenticated"]
    bench = m.benchmark(m.ROOT)
    assert len(bench["conformal_elo_rows"]) == 16
    assert bench["archive_versions"] == list(m.GENERATIONS)
    assert bench["within_1000ms_budget"] is True
    assert bench["heldout_matches_played"] == 0
    assert bench["heldout_rows"] == []
    monkeypatch.setattr(m, "detect_arena_sim", lambda _: {"arena_sim_installed": True})
    assert m.benchmark(tmp_path)["arena_sim_installed"]


def test_receipts_policy_replay_and_orchestration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-VICTRIS-9636-QUALIFY: health and internal timing never enter a gate."""
    work = m.measure(m.ROOT, tmp_path / "raw", "20261201")
    assert not m.receipts_pass(work, {})
    assert not m.build(work, {})["victris_v16_ready_score"]
    real_child = m.lifecycle.child
    calls: list[str] = []

    def fake_child(name: str, argv: list[str], logs: Path, **kwargs: Any) -> dict[str, Any]:
        calls.append(name)
        assert not any(k.startswith("COVERAGE_") for k in os.environ)
        return {"name": name, "argv": argv, "passed": True, "duration_s": 0, "timed_out": False}

    monkeypatch.setenv("COVERAGE_CUSTOM_POLLUTION", "bad")
    monkeypatch.setattr(m.lifecycle, "child", fake_child)
    monkeypatch.setattr(m.lifecycle, "measured", lambda *args: {"complete": True, "percent": 100})
    validation = m.qualify(work)
    assert "cold_work" in calls
    assert all("health" not in c for c in calls)
    assert os.environ["COVERAGE_CUSTOM_POLLUTION"] == "bad"
    monkeypatch.setattr(m, "receipts_pass", lambda *args: True)
    monkeypatch.setattr(m, "cold_pass", lambda *args: True)
    value = m.build(work, validation)
    assert value["victris_v16_ready_score"] == 1
    assert value["honest_verdict"] == "complete_null_victris_v16_pitmonitor_evalue_guard"
    assert value["gate_policy"] == "current_milestone_only_v1"
    unhealthy = deepcopy(validation)
    unhealthy["health_run"] = {
        "failed": ["old_test"],
        "timeouts": ["old_suite"],
        "affects_gate": False,
    }
    work["benchmark"]["tick_latency_measurements"]["max_tick_ms"] = 900
    assert m.build(work, unhealthy)["victris_v16_ready_score"] == 1
    work["benchmark"]["within_1000ms_budget"] = False
    assert m.build(work, unhealthy)["victris_v16_ready_score"] == 0
    work["benchmark"]["within_1000ms_budget"] = True
    work["benchmark"]["arena_sim_installed"] = True
    assert m.build(work, validation)["verdict_class"] == "disqualified"
    health = m.health_run(work)
    assert health["affects_gate"] is False
    assert len(health["what_ran"]) == 2
    assert not health["failed"] and not health["timeouts"]
    monkeypatch.setattr(
        m.lifecycle,
        "child",
        lambda name, *a, **k: {"name": name, "passed": False, "timed_out": True, "duration_s": 1},
    )
    health = m.health_run(work)
    assert len(health["failed"]) == len(health["timeouts"]) == 2
    monkeypatch.setattr(m.lifecycle, "child", real_child)
    clean = m.run_child(
        "clean_probe",
        [
            sys.executable,
            "-c",
            "import os; assert not any(k.startswith('COVERAGE_') for k in os.environ)",
        ],
        tmp_path,
    )
    assert clean["passed"]


def test_cold_checks_and_cli_from_foreign_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SCENARIO-VICTRIS-9636-QUALIFY: real CLI, cold work and tamper rejection."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    output = tmp_path / (m.NAME + ".json")
    argv = [sys.executable, str(m.ROOT / m.CLI), "--output", str(output)]
    print("[exp9636-test] before_cli_checks_only", flush=True)
    child = subprocess.run(
        [*argv, "--checks-only"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=90
    )
    print("[exp9636-test] after_cli_checks_only", flush=True)
    assert child.returncode == 0, child.stdout + child.stderr
    raw = next((tmp_path / "raw" / m.NAME / "invocations").iterdir())
    path = raw / "candidate.json"
    assert m.replay(path)["passed"]
    assert m.replay_work(raw / "work.json")["passed"]
    assert m.main(["--cold-work", str(raw / "work.json")]) == 0
    assert m.main(["--cold-replay", str(path)]) == 0
    assert m.main(["--date", "20261130"]) == 1
    original = json.loads(path.read_text())
    changed = deepcopy(original)
    changed["victris_v16_ready_score"] = 1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="reduction_drift"):
        m.replay(path)
    path.write_text(json.dumps(original))
    work = json.loads((raw / "work.json").read_text())
    original_work = deepcopy(work)
    work["benchmark"]["fixture_utility_rows"][0][0] += 1
    (raw / "work.json").write_text(json.dumps(work))
    with pytest.raises(ValueError, match="benchmark_drift"):
        m.replay_work(raw / "work.json")
    work = deepcopy(original_work)
    work["benchmark"]["tick_latency_measurements"]["mean_tick_ms"] += 1
    (raw / "work.json").write_text(json.dumps(work))
    with pytest.raises(ValueError, match="timing_reduction_drift"):
        m.replay_work(raw / "work.json")
    work = deepcopy(original_work)
    reference_path = Path(work["scope"]["coverage_config_reference"]["path"])
    content = reference_path.read_text()
    reference_path.write_text(content + "# tampered\n")
    (raw / "work.json").write_text(json.dumps(work))
    with pytest.raises(ValueError, match="operand_hash"):
        m.replay_work(raw / "work.json")
    reference_path.write_text(content)
    work["pitmonitor_rows"][0]["passed"] = False
    (raw / "work.json").write_text(json.dumps(work))
    with pytest.raises(ValueError, match="control_drift"):
        m.replay_work(raw / "work.json")
    with pytest.raises(ValueError, match="operand_hash"):
        m.replay(path)
    assert m.main(["--cold-replay", str(path)]) == 1
    monkeypatch.setattr(m, "measure", lambda *args: work)
    monkeypatch.setattr(m, "qualify", lambda *args: {})
    assert m.main(["--output", str(output)]) == 1
    monkeypatch.setattr(m, "build", lambda *args: {"victris_v16_ready_score": 1})
    monkeypatch.setattr(m, "health_run", lambda *args: {"affects_gate": False})
    monkeypatch.setattr(m, "publish_primary", lambda path, value, validator: validator(path))
    monkeypatch.setattr(m.lifecycle, "terminal", lambda *args: {"passed": True})
    assert m.main(["--output", str(output)]) == 0
