"""REQ-VICTRIS-9725: local V822 fixtures; no historical conftest mutation."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from typing import Any

import pytest

from carnot.victris import coma_atts_gmocp_conformal as m


@pytest.fixture
def observation() -> dict[str, Any]:
    """A local deterministic tactical observation, independent of arena_sim."""
    return deepcopy(m.eb.synthetic_tactical_observations()[0]["obs"])


def test_coma_votes_and_causal_weights() -> None:
    """SCENARIO-VICTRIS-9725-COMA: independent votes and multiplicative updates."""
    with pytest.raises(ValueError):
        m.COMAAggregator(0)
    agg = m.COMAAggregator(3)
    sets = [{0}, {0, 1}, {2}]
    assert agg.predict(sets) == {0}
    prior = list(agg.weights)
    row = agg.observe(sets, 0)
    masses = [w * math.exp(-0.5 * e) for w, e in zip(prior, [0, 0, 1], strict=True)]
    expected = [0.98 * w / sum(masses) + 0.02 / 3 for w in masses]
    assert agg.weights == pytest.approx(expected)
    assert row["covered"] and row["empirical_coverage"] == 1
    assert row["conditional_miscoverage_bound"] == pytest.approx(0.1)
    for tick in range(80):
        sets = [{0, 1}, {1, 2}, {0, 2}]
        label = tick % 3
        before = list(agg.weights)
        predicted = agg.predict(sets)
        row = agg.observe(sets, label)
        assert row["weights_before"] == before
        assert row["covered"] == (label in predicted)
        assert sum(agg.weights) == pytest.approx(1)
        assert all(w > 0 for w in agg.weights)
        assert -1 <= row["weight_error_correlation"] <= 1
    before_state = deepcopy(agg.__dict__)
    for bad in ([], [{9}] * 3):
        with pytest.raises(ValueError):
            agg.observe(bad, 0)
        assert agg.__dict__ == before_state
    with pytest.raises(ValueError):
        agg.observe([{0}] * 3, 8)
    bad_agg = m.COMAAggregator(3)
    assert not bad_agg.observe([{0}] * 3, 2)["covered"]


def test_atts_rank_thresholds_and_lazy_tiers() -> None:
    """SCENARIO-VICTRIS-9725-ATTS: finite ranks, ties and no deeper callbacks."""
    guard = m.ATTSPruningGuard()
    assert guard.thresholds() == [math.inf] * 3
    assert not guard.evaluate([lambda: 1.0] * 3)["pruned"]
    for _ in range(99):
        guard.observe([0.2, 0.3, 0.4], True)
    assert guard.thresholds() == [0.2, 0.3, 0.4]
    for stage in range(3):
        calls: list[int] = []

        def tier(i: int) -> float:
            calls.append(i)
            return 1.0 if i == stage else 0.0

        row = guard.evaluate([lambda i=i: tier(i) for i in range(3)])
        assert row["pruned"] and row["prune_stage"] == stage
        assert calls == list(range(stage + 1))
        assert row["saved_evaluations"] == 2 - stage
        assert row["certified_false_prune_bound"] == pytest.approx(0.1)
        assert row["synchronization_waits"] == 0
    assert not guard.evaluate([lambda: 0.2, lambda: 0.3, lambda: 0.4])["pruned"]
    before = deepcopy(guard.__dict__)
    guard.observe([0.9] * 3, False)
    assert before == guard.__dict__
    for scores, desirable in [([], True), ([math.nan] * 3, True), ([0.2] * 3, 1)]:
        with pytest.raises(ValueError):
            guard.observe(scores, desirable)
    with pytest.raises(ValueError):
        guard.evaluate([])
    with pytest.raises(ValueError):
        guard.evaluate([lambda: math.nan] * 3)
    ordered = m.ATTSPruningGuard()
    for i in range(99):
        ordered.observe([i / 100] * 3, True)
    assert ordered.thresholds() == [0.96] * 3


def test_gmocp_graph_and_partial_feedback() -> None:
    """SCENARIO-VICTRIS-9725-GMOCP: graph edges and loss/size updates are causal."""
    for k, width in [(0, 1), (3, 0), (2, 3)]:
        with pytest.raises(ValueError):
            m.GraphFeedbackSelector(k, width)
    graph = m.GraphFeedbackSelector(3, 2)
    for tick in range(50):
        selected = graph.select()
        weights = list(graph.weights)
        feedback = {i: (float(i == 2), 1 + i) for i in selected}
        row = graph.observe(selected, feedback)
        assert len(row["edge_rows"]) == 2
        for i in range(3):
            expected = weights[i]
            if i in selected:
                residual, size = feedback[i]
                expected *= math.exp(-0.5 * (residual + size / 3))
            assert graph.weights[i] == pytest.approx(expected)
        assert row["saved_model_evaluations"] == 1
        assert row["subset_efficiency"] == pytest.approx(1 / 3)
        assert len(graph.edges) == 2 * (tick + 1)
    before = deepcopy(graph.__dict__)
    for selected, feedback in [
        ([], {}),
        ([0, 0], {0: (0, 1)}),
        ([9], {9: (0, 1)}),
        ([0], {0: (math.nan, 1)}),
        ([0], {}),
    ]:
        with pytest.raises(ValueError):
            graph.observe(selected, feedback)
        assert graph.__dict__ == before


def test_controls_and_bot(observation: dict[str, Any]) -> None:
    """REQ-VICTRIS-9725-QUALIFY: orthogonal controls and released-only adaptation."""
    controls = m.evaluate_controls()
    assert controls == m.evaluate_controls()
    assert all(controls[k] and all(r["passed"] for r in controls[k]) for k in m.TABLES)
    assert m.authenticate_lineage(m.ROOT)["authenticated"]
    bot = m.VictrisV23ComaAttsGmocpBot()
    with pytest.raises(ValueError):
        bot.observe(0.1, "a", True, True)
    first = bot.decide_with_diagnostics(observation)
    with pytest.raises(ValueError):
        bot.decide(observation)
    for args in [(math.nan, "a", True, True), (0.1, "", True, True), (0.1, "a", 1, True)]:
        with pytest.raises(ValueError):
            bot.observe(*args)
    bot.observe(0.1, "a", True, True)
    assert bot.last is None and bot.coma.rounds == 1
    assert first["model_evaluations"] == 2
    bot.decide(observation)
    bot.observe(1.0, "b", False, False)
    bot.reset_state()
    assert bot.last is None
    assert isinstance(m.decide(observation), dict)


def test_qualification_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9725-QUALIFY: missing checks fail; health is inert."""
    work = m.measure(m.ROOT, tmp_path / "raw", "20261202")
    assert not m.receipts_pass(work, {})
    assert m.build(work, {})["victris_v23_ready_score"] == 0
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
    assert value["victris_v23_ready_score"] == 1
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["verdict_class"] == "null"
    validation["health_run"] = dict(failed=["old"], timeouts=["old"], affects_gate=False)
    work["benchmark"]["tick_latency_measurements"]["max_tick_ms"] = 900
    assert m.build(work, validation)["victris_v23_ready_score"] == 1
    work["benchmark"]["within_1000ms_budget"] = False
    assert m.build(work, validation)["victris_v23_ready_score"] == 0
    work["benchmark"]["arena_sim_installed"] = True
    assert m.build(work, validation)["verdict_class"] == "disqualified"
    assert m.direct_importers() == []


def test_health_outcomes_and_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9725-QUALIFY: preserve exact failures and timeout receipts."""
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
    """SCENARIO-VICTRIS-9725-QUALIFY: foreign CLI and hash-bound cold replay."""
    output = tmp_path / (m.NAME + ".json")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    print("[exp9725-test] before_cli", flush=True)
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
    print("[exp9725-test] after_cli", flush=True)
    assert child.returncode == 0, child.stdout + child.stderr
    raw = next((tmp_path / "raw" / m.NAME / "invocations").iterdir())
    candidate = raw / "candidate.json"
    assert m.replay(candidate)["passed"]
    assert m.main(["--cold-work", str(raw / "work.json")]) == 0
    assert m.main(["--cold-replay", str(candidate)]) == 0
    assert m.main(["--date", "20261130"]) == 1
    original = json.loads(candidate.read_text())
    changed = deepcopy(original)
    changed["victris_v23_ready_score"] = 1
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
    monkeypatch.setattr(m, "build", lambda *a: {"victris_v23_ready_score": 1})
    monkeypatch.setattr(m, "health_run", lambda *a: {"affects_gate": False})
    monkeypatch.setattr(m, "publish_primary", lambda p, value, validator: validator(p))
    monkeypatch.setattr(m.v16.lifecycle, "terminal", lambda *a: {"passed": True})
    assert m.main(["--output", str(output)]) == 0


def test_real_match_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9725-QUALIFY: optional arena adapter must step actual games."""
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

    historical = m.prior_benchmark(m.ROOT)
    monkeypatch.setitem(sys.modules, "arena_sim", SimpleNamespace(ArenaEnv=Arena))
    live = m.live_matches()
    assert len(live["heldout_rows"]) == live["heldout_matches_played"] == 16
    assert all(row["result"] == "draw" for row in live["heldout_rows"])
    historical["arena_sim_installed"] = True
    monkeypatch.setattr(m, "prior_benchmark", lambda root: historical)
    bench = m.benchmark(m.ROOT)
    assert bench["heldout_matches_played"] == 16
    assert bench["within_1000ms_budget"]


def test_lineage_and_ordinal_certificate(tmp_path: Path) -> None:
    """REQ-VICTRIS-9725-QUALIFY: immutable archive and exhaustive finite-rank check."""
    assert not m.authenticate_lineage(tmp_path)["authenticated"]
    old = json.loads((m.ROOT / m.V22_PATH).read_bytes())
    bench = m.benchmark(m.ROOT)
    assert len(bench["archive_versions"]) == 23
    assert bench["archive_versions"] == [*old["archive_versions"], "v23_exp9725"]
    assert bench["fixture_utility_rows"][:22] == old["fixture_utility_rows"]
    assert bench["conformal_elo_rows"][:22] == old["conformal_elo_rows"]
    assert bench["inherited_archive_entries"] == old["conformal_elo_rows"]
    assert bench["within_1000ms_budget"]
    if not bench["arena_sim_installed"]:
        assert bench["heldout_matches_played"] == 0 and bench["heldout_rows"] == []
    rejected = 0
    for test in range(30):
        guard = m.ATTSPruningGuard()
        for calibration in range(30):
            if calibration != test:
                guard.observe([calibration / 30] * 3, True)
        rejected += guard.evaluate([lambda: test / 30] * 3)["pruned"]
    assert rejected / 30 <= 0.1


def test_real_rollout_stages(observation: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9725-ATTS: pruning avoids actual lookahead work in the bot."""
    bot = m.VictrisV23ComaAttsGmocpBot()
    first = bot.decide_with_diagnostics(observation)
    assert first["rollout_rows"]
    assert all(len(r["stage_rows"]) == 3 for r in first["rollout_rows"])
    bot.observe(0.0, "calibration", True, True)
    bot.atts.calibration = [[0.0] * 99 for _ in range(3)]
    calls: list[str] = []
    monkeypatch.setattr(bot, "lookahead", lambda *args: calls.append("lookahead") or 0.0)
    row = bot.decide_with_diagnostics(observation)
    assert all(r["pruned"] for r in row["rollout_rows"])
    assert calls == []
    bot.observe(1.0, "shift", False, False)


def test_coma_bound_and_graph_size_preference() -> None:
    """REQ-VICTRIS-9725-COMA: weighted Markov exclusion and past-only efficiency."""
    agg = m.COMAAggregator(3)
    for mask in range(8):
        sets = [{0} if mask & (1 << i) else {1} for i in range(3)]
        excluded_mass = sum(w for w, s in zip(agg.weights, sets, strict=True) if 0 not in s)
        if 0 not in agg.predict(sets):
            assert excluded_mass > 0.5
    graph = m.GraphFeedbackSelector(3, 2)
    for _ in range(60):
        subset = graph.select()
        graph.observe(subset, {i: (0.0, 1 if i == 0 else 3) for i in subset})
    assert graph.weights[0] > graph.weights[1]
    assert graph.weights[0] > graph.weights[2]
    selections = [graph.select()]
    for _ in range(3):
        subset = graph.select()
        graph.observe(subset, {i: (float(i == 0), 3 if i == 0 else 1) for i in subset})
        selections.append(subset)
    assert set().union(*map(set, selections)) == {0, 1, 2}
