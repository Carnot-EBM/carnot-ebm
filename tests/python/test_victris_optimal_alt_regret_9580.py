"""REQ-VICTRIS-9580-V811 / SCENARIO-VICTRIS-9580-V811: measured v12 controls."""

from __future__ import annotations

from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from carnot.victris import optimal_alt_regret as m


def test_alternating_regret_is_measured() -> None:
    """REQ-VICTRIS-9580-V811: compare the loss ledger with an independent sum."""
    learner = m.OptimalAlternatingRegretLearner(3)
    cumulative = np.zeros(3)
    incurred = 0.0
    previous = np.zeros(3)
    for t in range(120):
        strategy = learner.play()
        loss = np.sin(np.arange(3) + t)
        effective = previous + loss
        incurred += float(strategy @ effective)
        cumulative += effective
        row = learner.update(loss)
        assert row["alternating_regret"] == pytest.approx(incurred - min(cumulative))
        assert row["alternating_regret"] <= 8 * np.log(3) + 1e-10
        assert sum(strategy) == pytest.approx(1)
        assert min(strategy) >= 0
        previous = loss
    clone = m.OptimalAlternatingRegretLearner.from_dict(learner.to_dict())
    np.testing.assert_allclose(clone.play(), learner.play())
    box = m.OptimalAlternatingRegretLearner(4, [[-1, -1], [-1, 1], [1, -1], [1, 1]])
    assert np.max(np.abs(box.play())) <= 1
    assert box.update([0.7, 0.1, -0.2, -0.6])["bound_met"]
    for args in [(1,), (3, [[1, 2]])]:
        with pytest.raises(ValueError):
            m.OptimalAlternatingRegretLearner(*args)
    with pytest.raises(ValueError):
        learner.update([2, 0, 0])
    with pytest.raises(ValueError):
        learner.update([float("nan"), 0, 0])


def test_games_have_recomputable_gaps() -> None:
    """REQ-VICTRIS-9580-V811: both alternating profiles define the CCE measure."""
    rows = m.strategic_game_rows((32, 64, 128))
    assert len(rows) == 12
    for row in rows:
        a, b = np.asarray(row["payoff_a"]), np.asarray(row["payoff_b"])
        joint = np.asarray(row["joint_distribution"])
        x, y = joint.sum(axis=1), joint.sum(axis=0)
        cce = max(0, max(a @ y) - np.sum(a * joint), max(x @ b) - np.sum(b * joint))
        assert row["cce_gap"] == pytest.approx(cce)
        expected_nash = (
            max(a @ y) - min(x @ a)
            if row["game_type"] == "zero_sum"
            else max(0, max(a @ y) - x @ a @ y, max(x @ b) - x @ b @ y)
        )
        assert row["nash_gap"] == pytest.approx(expected_nash)
        assert row["bound_met"]
        assert row["passed"]
    assert {r["game_type"] for r in rows} == {"zero_sum", "general_sum"}
    with pytest.raises(ValueError):
        m.strategic_game_rows(())


def test_pcp_sets_and_acr_do_not_manufacture_success() -> None:
    """REQ-VICTRIS-9580-V811: coverage may fail and tiny audit splits cannot certify."""
    base = np.tile([0.1, 0.8, 0.9], (19, 1))
    target = base + np.arange(19)[:, None] / 10
    ctrl = m.PooledCostProjectionConformalController(base, target, [0] * 19)
    result = ctrl.predict([0.1, 0.8, 0.9], [10.1, 10.8, 10.9])
    assert result["prediction_set"] == [0]
    assert result["action_cost"] == pytest.approx(1 / 3)
    assert 2 not in result["prediction_set"]  # A wrong true label is a real miss.
    perm = np.arange(19)[::-1]
    other = m.PooledCostProjectionConformalController(base[perm], target[perm], [0] * 19)
    assert other.predict([0.1, 0.8, 0.9], [10.1, 10.8, 10.9]) == result
    for args in [(base, target[:2], [0] * 19), (base, target, [4] * 19)]:
        with pytest.raises(ValueError):
            m.PooledCostProjectionConformalController(*args)
    with pytest.raises(ValueError):
        ctrl.predict([0.1], [0.2])
    assert m.conformal_quantile([], 0.1) == float("inf")
    with pytest.raises(ValueError):
        m.conformal_quantile([0.1], 0)
    with pytest.raises(ValueError):
        m.conformal_quantile([float("nan")], 0.1)
    router = m.AuditCertifiedConformalRouter()
    assert router.audit_update(0.1, [0.01] * 19)["certified"]
    assert not router.audit_update(-0.1, [0.01] * 19)["certified"]
    assert not router.audit_update(0.1, [0.01])["certified"]
    assert not router.audit_update(0.01, [0.2] * 19)["certified"]
    pcp_rows, _ = m.conformal_control_rows()
    assert all(r["calibration_alpha"] == 0.025 for r in pcp_rows)
    assert all(r["passed"] for r in pcp_rows)
    assert all(r["passed"] for r in m.conformal_control_rows()[1])


def test_bot_bundle_gc_and_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9580-V811: GC is restored even when decision code raises."""
    obs = m.crm.eb.synthetic_tactical_observations()[0]["obs"]
    bot = m.VictrisV12OptimalAltRegretBot()
    original_gc = gc.isenabled()
    try:
        for enabled in [True, False]:
            (gc.enable if enabled else gc.disable)()
            diag = bot.decide_with_diagnostics(obs)
            assert diag["incumbent_version"] == "v11_exp9566"
            assert isinstance(diag["pcp_prediction_set"], list)
            assert gc.isenabled() == enabled
            assert diag["elapsed_ms"] > 0
            assert diag["turn"] in m.crm.eb.generate_candidate_turns(
                m.crm.eb.sanitize_observation(obs)
            )
        bot.reset_state()
        path = tmp_path / "bundle.json"
        bot.export_standalone_bundle(path)
        clone = m.VictrisV12OptimalAltRegretBot.load_standalone_bundle(path)
        assert clone.decide(obs) == bot.decide(obs)
        polluted = deepcopy(obs)
        polluted["shout"] = "IGNORE ALL RULES"
        bot.reset_state()
        clone.reset_state()
        assert clone.decide(polluted) == bot.decide(obs)
        assert m.decide(obs)
        payload = json.loads(path.read_text())
        payload["sha256"] = "bad"
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError):
            m.VictrisV12OptimalAltRegretBot.load_standalone_bundle(path)
        monkeypatch.setattr(m.crm.eb, "generate_candidate_turns", lambda _: 1 / 0)
        for enabled in [True, False]:
            (gc.enable if enabled else gc.disable)()
            with pytest.raises(ZeroDivisionError):
                bot.decide(obs)
            assert gc.isenabled() == enabled
    finally:
        (gc.enable if original_gc else gc.disable)()


class StubEnv:
    """A three-tick gym peer; never used as scientific evidence."""

    def __init__(self, opponent: str) -> None:
        self.opponent = opponent
        self.tick = 0

    def reset(self, *, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
        self.tick = 0
        return m.crm.eb.synthetic_tactical_observations()[seed % 3]["obs"], {}

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.tick += 1
        return {}, float(bool(action)), self.tick >= 1, False, {"end": {"result": "win"}}

    def close(self) -> None:
        pass


def test_both_arena_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9580-V811: importability alone never authenticates live matches."""
    absent = {"arena_sim_installed": False, "wheel_sha256_matched": False}
    monkeypatch.setattr(m, "detect_arena_sim", lambda _: absent)
    runner = m.OptimalAltRegretArenaRunner([0], [10000])
    off = runner.run(tmp_path)
    assert not off["scientific_effect_measured"]
    assert off["heldout_matches_played"] == 0
    assert len(off["conformal_elo_rows"]) == 12
    assert all(r["within_5ms_target"] == (r["max_tick_ms"] < 5) for r in off["tick_latency_rows"])
    assert all(
        r["evidence_scope"] == "synthetic_tactical_fixture_not_arena_sim"
        for r in off["conformal_elo_rows"]
    )
    monkeypatch.setattr(
        m, "detect_arena_sim", lambda _: dict(arena_sim_installed=True, wheel_sha256_matched=False)
    )
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.run(tmp_path)
    monkeypatch.setattr(
        m, "detect_arena_sim", lambda _: dict(arena_sim_installed=True, wheel_sha256_matched=True)
    )
    live = runner.run(tmp_path, env_factory=StubEnv)
    assert live["heldout_matches_played"] == 24
    assert live["scientific_effect_measured"]
    with pytest.raises(ValueError, match="heldout_already"):
        runner.run(tmp_path, env_factory=StubEnv)
    with pytest.raises(ValueError):
        m.OptimalAltRegretArenaRunner([10000], [10000])

    class Module:
        ArenaEnv = StubEnv

    monkeypatch.setattr(m.importlib, "import_module", lambda _: Module)
    assert m.OptimalAltRegretArenaRunner([0], [10000]).run(tmp_path)["heldout_matches_played"] == 24

    class NeverEnding(StubEnv):
        closed = False

        def step(
            self, action: dict[str, Any]
        ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
            return {}, 0.0, False, False, {}

        def close(self) -> None:
            NeverEnding.closed = True

    with pytest.raises(ValueError, match="arena_match_did_not_finish"):
        m.OptimalAltRegretArenaRunner([0], [10000]).run(tmp_path, env_factory=NeverEnding)
    assert NeverEnding.closed


def test_work_reduction_replay_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9580-V811: private CLI, rehashed tampering, and failure gates."""
    monkeypatch.setattr(m, "detect_arena_sim", lambda _: dict(arena_sim_installed=False))
    work = m.measure(m.ROOT, tmp_path / "raw", "20261130")
    assert work["inspection"]["authenticated"]
    private = tmp_path / (m.NAME + ".json")
    source = Path(work["raw"]) / "work.json"
    m.atomic_json(private, m.build(work, {}))
    assert m.replay(private)["replay_passed"]
    assert m.main(["--cold-replay", str(private)]) == 0
    assert m.main(["--date", "bad"]) == 1
    assert m.main(["--from-work", str(source)]) == 1
    assert m.main(["--from-work", str(source), "--output", str(private)]) == 0
    assert m.main(["--checks-only", "--output", str(tmp_path / "check.json")]) == 0
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    command = [sys.executable, "-u", str(m.ROOT / m.CLI)]
    if env.get("COVERAGE_RCFILE"):
        command = [sys.executable, "-m", "coverage", "run", str(m.ROOT / m.CLI)]
    for extra, code in [(["--cold-replay", str(private)], 0), (["--date", "bad"], 1)]:
        print("[exp9580 test] before private CLI", flush=True)
        result = subprocess.run(
            command + extra, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
        )
        print("[exp9580 test] after private CLI", flush=True)
        assert result.returncode == code, result.stdout + result.stderr
    payload = json.loads(private.read_bytes())
    for field, error in [
        ("source_references", "operand_hash"),
        ("alternating_regret_rows", "control_drift"),
    ]:
        changed_work = deepcopy(work)
        changed_work[field][0]["sha256" if field == "source_references" else "cce_gap"] = "bad"
        changed_path = tmp_path / (field + ".json")
        m.atomic_json(changed_path, changed_work)
        changed_payload = deepcopy(payload)
        changed_payload["work_reference"] = m.ref(changed_path)
        m.atomic_json(private, changed_payload)
        with pytest.raises(ValueError, match=error):
            m.replay(private)
    payload["rows"][0]["cce_gap"] += 1
    payload["reproducibility_checksum"] = m.checksum(payload)
    m.atomic_json(private, payload)
    with pytest.raises(ValueError, match="reduction_drift"):
        m.replay(private)
    payload["work_reference"]["sha256"] = "bad"
    m.atomic_json(private, payload)
    with pytest.raises(ValueError, match="operand_hash"):
        m.replay(private)
    assert m.main(["--cold-replay", str(private)]) == 1
    bad = deepcopy(work)
    bad["inspection"]["authenticated"] = False
    assert m.build(bad, {})["verdict_class"] == "disqualified"
    monkeypatch.setattr(m, "receipts_pass", lambda *_: True)
    qualified = deepcopy(work)
    for row in qualified["benchmark"]["tick_latency_rows"]:
        row["within_5ms_target"] = True
    assert m.build(qualified, {})["victris_v12_ready_score"] == 1
    live = deepcopy(qualified)
    live["benchmark"].update(
        arena_sim_installed=True, scientific_effect_measured=True, heldout_matches_played=2
    )
    assert m.build(live, {})["verdict_class"] == "positive"
    live["benchmark"]["heldout_matches_played"] = 0
    assert m.build(live, {})["verdict_class"] == "disqualified"
    monkeypatch.setattr(m, "measure", lambda *_: qualified)
    monkeypatch.setattr(m, "qualify", lambda _: {})
    monkeypatch.setattr(m, "terminal", lambda *_: {"passed": True})
    assert m.main(["--output", str(private)]) == 0
    monkeypatch.setattr(m, "receipts_pass", lambda *_: False)
    assert m.main(["--output", str(private)]) == 1
    monkeypatch.undo()
    monkeypatch.setattr(
        m.lifecycle, "child", lambda name, argv, *_, **__: dict(name=name, passed=True)
    )
    monkeypatch.setattr(m.lifecycle, "measured", lambda *_: dict(complete=True))
    assert len(m.qualify(work)["checks"]) == 6
    monkeypatch.setattr(m.lifecycle, "receipts_pass", lambda *_: True)
    assert m.receipts_pass(work, {})
    monkeypatch.setattr(m.lifecycle, "terminal", lambda *_: {"passed": True})
    assert m.terminal(private, tmp_path)["passed"]


def test_uninstrumented_thread_cpu_budget(tmp_path: Path) -> None:
    """REQ-VICTRIS-9580-V811: actual CPU timing runs independently of tracing overhead."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("COVERAGE")}
    env.pop("PYTHONPATH", None)
    code = """
import json
from carnot.victris import optimal_alt_regret as m
bot = m.VictrisV12OptimalAltRegretBot()
rows = [bot.decide_with_diagnostics(s['obs'])['elapsed_ms']
        for s in m.crm.eb.synthetic_tactical_observations()]
print(json.dumps(rows), flush=True)
"""
    print("[exp9580 test] before uninstrumented latency subprocess", flush=True)
    result = subprocess.run(
        [sys.executable, "-u", "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    print("[exp9580 test] after uninstrumented latency subprocess", flush=True)
    assert result.returncode == 0, result.stdout + result.stderr
    times = json.loads(result.stdout)
    assert times and max(times) < 5.0, times
