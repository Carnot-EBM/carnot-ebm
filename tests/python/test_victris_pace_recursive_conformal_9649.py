"""REQ-VICTRIS-9649-PACE/RECURSIVE/POLICY/QUALIFY: released evidence and custody."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest

from carnot.victris import pace_recursive_conformal as m


def test_pace_arithmetic_and_release() -> None:
    """SCENARIO-VICTRIS-9649-PACE: freeze shift before observing the outcome."""
    c = m.PACEController(alpha=0.2, reactive_weight=0.2, proactive_weight=0.4)
    row = c.predict([i / 10 for i in range(9)], shift=0.5)
    assert row["step_size"] == pytest.approx(0.2)
    assert row["threshold"] == 0.7
    assert c.alpha_t == 0.2
    with pytest.raises(ValueError, match="pending"):
        c.predict([0.1], 0)
    released = c.release(0.9)
    assert released["error"] == 1
    assert c.alpha_t == pytest.approx(0.04)
    assert c.predict([0.1], 0)["unbounded"]
    c.release(0.2)
    c.alpha_t = 1.1
    assert c.predict([0.1], 0)["empty"]
    c.release(0)
    with pytest.raises(ValueError):
        c.release(0)
    for args in [{"alpha": 0}, {"reactive_weight": -1}, {"proactive_weight": 2}]:
        with pytest.raises(ValueError):
            m.PACEController(**args)
    for scores, shift in [([], 0), ([math.nan], 0), ([0], -1), ([0], math.nan)]:
        with pytest.raises(ValueError):
            m.PACEController().predict(scores, shift)
    c.predict([0], 0)
    with pytest.raises(ValueError):
        c.release(math.nan)
    assert c.pending is not None


def test_fresh_folds_and_chain() -> None:
    """SCENARIO-VICTRIS-9649-RECURSIVE: disjoint folds and exact rank arithmetic."""
    c = m.FreshFoldCalibrator()
    one = c.stage({str(i): [i / 10] for i in range(9)}, beta=0.8)
    assert one["rank"] == 8 and one["threshold"] == 0.7
    two = c.stage({"fresh0": [0.1, 0.1], "fresh1": [0.9, 100]}, beta=0.5)
    assert two["survivors"] == 1 and two["threshold"] == 0.1
    assert two["prefix_lower_bound"] == pytest.approx(0.4)
    with pytest.raises(ValueError, match="reuse"):
        c.stage({"fresh1": [0, 0, 0]})
    assert c.stage({})["unbounded"]
    assert m.FreshFoldCalibrator().stage({"tie": [0]}, 0.5)["threshold"] == 0
    for cases, beta in [({"x": []}, 0.5), ({"x": [math.nan]}, 0.5), ({}, 1)]:
        with pytest.raises(ValueError):
            m.FreshFoldCalibrator().stage(cases, beta)
    rows = m.beta_chain([39, 39, 0], [0.9, 0.8, 0.7], draws=4000, seed=7)
    assert rows[0]["prefix_lower_bound"] == pytest.approx(0.9)
    assert rows[1]["prefix_lower_bound"] == pytest.approx(0.72)
    assert rows[2]["unbounded_fraction"] == 1
    assert rows[0]["mean_stage_coverage"] == pytest.approx(0.9, abs=0.01)
    assert rows[1]["mean_survivors"] < 39
    assert all(r["passed"] for r in rows)
    for sizes, levels, draws in [
        ([], [], 1),
        ([1], [], 1),
        ([-1], [0.9], 1),
        ([1], [1], 1),
        ([1], [0.9], 0),
    ]:
        with pytest.raises(ValueError):
            m.beta_chain(sizes, levels, draws=draws)


def test_three_zones_and_boundaries() -> None:
    """SCENARIO-VICTRIS-9649-POLICY: only released losses move boundaries."""
    c = m.AbstentionPolicy()
    assert c.select({"a": 0.1, "b": 0.8}) == {"zone": "single_action_commit", "actions": ["a"]}
    assert c.select({"a": 0.3, "b": 0.4})["zone"] == "set_valued_fallback"
    assert c.select({"a": 0.8})["zone"] == "selective_abstention"
    assert c.select({"a": 0.1, "b": 0.1})["zone"] == "set_valued_fallback"
    before = c.commit_boundary
    c.update(True)
    assert c.commit_boundary < before
    c.update(False)
    assert 0 <= c.commit_boundary <= c.fallback_boundary <= 1
    with pytest.raises(ValueError):
        c.select({"a": math.nan})
    with pytest.raises(ValueError):
        c.select({})


def test_bot_composes_guards_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9649-POLICY: clearance needs fresh and inherited evidence."""
    obs = m.v16.v15.crm.eb.synthetic_tactical_observations()[0]["obs"]
    bot = m.VictrisV17PACERecursiveConformalBot()
    first = bot.decide_with_diagnostics(obs)
    assert first["zone"] == "selective_abstention"
    assert first["version_id"] == "v17_exp9649"
    assert first["within_1000ms_budget"] is True
    assert bot.decide(obs) and m.decide(obs)
    for _ in range(160):
        bot.observe(0.5, 0.01, 0.1, 0.2)
    bot.calibrator.stage({str(i): [0.5] for i in range(20)})
    assert bot.decide_with_diagnostics(obs)["zone"] != "selective_abstention"
    bot.base.drifted = True
    assert bot.decide_with_diagnostics(obs)["zone"] == "selective_abstention"
    bot.reset_state()
    assert bot.base.feedback_count == 0 and not bot.calibrator.thresholds
    for values in [
        (0.5, -1, 0.1, 0),
        (math.nan, 0, 0.1, 0),
        (0.5, 0, math.nan, 0),
        (0.5, 0, 0.1, 2),
    ]:
        with pytest.raises(ValueError):
            bot.observe(*values)
    assert bot.base.feedback_count == 0
    monkeypatch.setattr(
        bot.base, "decide_with_diagnostics", lambda *a: dict(turn=first["turn"], fallback=False)
    )
    bot.calibrator.stage({"tiny": [0]}, 0.9)
    assert bot.decide_with_diagnostics(obs)["zone"] == "selective_abstention"


def test_controls_and_lineage(tmp_path: Path) -> None:
    """SCENARIO-VICTRIS-9649-QUALIFY: authenticate history without rewriting it."""
    controls = m.evaluate_controls()
    assert all(controls[k] and all(r["passed"] for r in controls[k]) for k in m.TABLES)
    assert controls == m.evaluate_controls()
    assert {r["condition"] for r in controls["pace_proactive_rows"]} == {
        "stable",
        "abrupt",
        "gradual",
    }
    lineage = m.authenticate_lineage(m.ROOT)
    assert lineage["authenticated"] and lineage["v16_ready_score"] == 1
    assert lineage["exp9580_recorded"]["victris_v12_ready_score"] == 0
    assert lineage["v812_retro_recorded"]["experiments_completed"] == 0
    assert lineage["v813_retro_recorded"]["experiments_completed"] == 0
    assert not m.authenticate_lineage(tmp_path)["authenticated"]
    bench = m.benchmark(m.ROOT)
    assert len(bench["conformal_elo_rows"]) == 17
    assert bench["archive_versions"] == list(m.GENERATIONS)
    assert bench["within_1000ms_budget"] is True
    assert bench["heldout_rows"] == [] and bench["heldout_matches_played"] == 0


def test_qualification_and_gate_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9649-QUALIFY: historical health and timing are inert."""
    work = m.measure(m.ROOT, tmp_path / "raw", "20261201")
    assert not m.receipts_pass(work, {})
    assert not m.cold_pass(work, {})
    assert m.build(work, {})["victris_v17_ready_score"] == 0
    calls: list[str] = []

    def fake_child(name: str, argv: list[str], logs: Path, **kwargs: Any) -> dict[str, Any]:
        assert not any(k.startswith("COVERAGE_") for k in os.environ)
        calls.append(name)
        return dict(name=name, argv=argv, passed=True, timed_out=False, duration_s=0)

    monkeypatch.setenv("COVERAGE_CUSTOM_POLLUTION", "bad")
    monkeypatch.setattr(m.v16.lifecycle, "child", fake_child)
    monkeypatch.setattr(m.v16.lifecycle, "measured", lambda *a: dict(complete=True, percent=100))
    validation = m.qualify(work)
    assert "cold_work" in calls and all("health" not in c for c in calls)
    assert os.environ["COVERAGE_CUSTOM_POLLUTION"] == "bad"
    health = m.health_run(work)
    assert len(health["what_ran"]) == 2 and not health["failed"]
    assert health["affects_gate"] is False
    monkeypatch.setattr(
        m.v16.lifecycle,
        "child",
        lambda name, *a, **k: dict(name=name, passed=False, timed_out=True, duration_s=1),
    )
    assert len(m.health_run(work)["timeouts"]) == 2
    monkeypatch.setattr(m, "receipts_pass", lambda *a: True)
    monkeypatch.setattr(m, "cold_pass", lambda *a: True)
    baseline = m.build(work, validation)
    assert baseline["victris_v17_ready_score"] == 1
    assert baseline["gate_policy"] == "current_milestone_only_v1"
    assert baseline["honest_verdict"] == "complete_null_victris_v17_pace_recursive_conformal"
    validation["health_run"] = dict(failed=["old"], timeouts=["old"], affects_gate=False)
    work["benchmark"]["tick_latency_measurements"]["max_tick_ms"] = 900
    assert m.build(work, validation)["victris_v17_ready_score"] == 1
    work["benchmark"]["within_1000ms_budget"] = False
    assert m.build(work, validation)["victris_v17_ready_score"] == 0
    work["benchmark"]["within_1000ms_budget"] = True
    work["benchmark"]["arena_sim_installed"] = True
    assert m.build(work, validation)["verdict_class"] == "disqualified"
    assert m.direct_importers() == work["scope"]["direct_importers"]


def test_real_cli_replay_and_tampering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9649-QUALIFY: actual foreign-directory CLI and tamper refusal."""
    output = tmp_path / (m.NAME + ".json")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    argv = [str(m.ROOT / ".venv/bin/python"), str(m.ROOT / m.CLI), "--output", str(output)]
    print("[exp9649-test] before_cli", flush=True)
    child = subprocess.run(
        [*argv, "--checks-only"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
    )
    print("[exp9649-test] after_cli", flush=True)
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
    changed["victris_v17_ready_score"] = 1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="reduction_drift"):
        m.replay(path)
    path.write_text(json.dumps(original))
    work = json.loads((raw / "work.json").read_text())
    original_work = deepcopy(work)
    for table, key, error in [
        ("benchmark", "fixture_utility_rows", "benchmark_drift"),
        ("benchmark", "tick_latency_measurements", "timing_reduction_drift"),
        ("pace_proactive_rows", None, "control_drift"),
    ]:
        changed = deepcopy(original_work)
        if key == "fixture_utility_rows":
            changed[table][key][0][0] += 1
        elif key:
            changed[table][key]["mean_tick_ms"] += 1
        else:
            changed[table][0]["passed"] = False
        (raw / "work.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match=error):
            m.replay_work(raw / "work.json")
    (raw / "work.json").write_text(json.dumps(original_work))
    cfg = Path(work["scope"]["coverage_config_reference"]["path"])
    cfg.write_text(cfg.read_text() + "# changed\n")
    with pytest.raises(ValueError, match="operand_hash"):
        m.replay_work(raw / "work.json")
    (raw / "work.json").write_text("{}")
    with pytest.raises(ValueError, match="operand_hash"):
        m.replay(path)
    assert m.main(["--cold-replay", str(path)]) == 1
    monkeypatch.setattr(m, "measure", lambda *a: work)
    monkeypatch.setattr(m, "qualify", lambda *a: {})
    assert m.main(["--output", str(output)]) == 1
    monkeypatch.setattr(m, "build", lambda *a: {"victris_v17_ready_score": 1})
    monkeypatch.setattr(m, "health_run", lambda *a: {"affects_gate": False})
    monkeypatch.setattr(m, "publish_primary", lambda p, value, validator: validator(p))
    monkeypatch.setattr(m.v16.lifecycle, "terminal", lambda *a: {"passed": True})
    assert m.main(["--output", str(output)]) == 0
