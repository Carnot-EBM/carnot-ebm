"""REQ-VICTRIS-9737: local fixtures keep historical consumers outside V823 gates."""

from copy import deepcopy
import json
import math
from pathlib import Path
import runpy
import sys
from typing import Any

import pytest

from carnot.victris import semibandit_corrupted_csa_conformal as m


def passing_validation(tmp_path: Path) -> dict[str, Any]:
    """Local receipt fixtures test reduction without inheriting old harness state."""
    report = tmp_path / "coverage.json"
    m.write_json(
        report,
        dict(
            files={
                p: dict(executed_lines=[1], missing_lines=[], excluded_lines=[]) for p in m.OWNED
            }
        ),
    )
    checks = []
    for name in m.CHECK_NAMES:
        log = tmp_path / (name + ".log")
        log.write_text("local fixture command completed")
        checks.append(dict(name=name, exit_code=0, timed_out=False, log=m.reference(log)))
    return dict(checks=checks, coverage=m.coverage_summary(tmp_path))


def test_semibandit_importance_weights_and_hidden_labels() -> None:
    """SCENARIO-VICTRIS-9737-SEMIBANDIT: recompute updates without hidden labels."""
    g = m.SemiBanditConformalGuard(seed=4)
    scores = [0.1, 0.5, 0.9]
    issued = g.issue(scores)
    p = issued["probabilities"]
    assert sum(p) == pytest.approx(1)
    assert min(p) > 0
    score = 0.5
    missed = score > issued["threshold"]
    with pytest.raises(ValueError):
        g.observe(False, 0.9)
    row = g.observe(missed, None if missed else score)
    for edge in row["observations"]:
        i = edge["arm"]
        cutoff = g.grid[i] if missed else min(g.grid[i], score)
        q = sum(x for x, threshold in zip(p, g.grid, strict=True) if threshold >= cutoff)
        assert edge["observation_probability"] == pytest.approx(q)
        loss = 0.9 * float(score > g.grid[i]) + 0.1 * sum(s <= g.grid[i] for s in scores) / 3
        assert edge["estimated_loss"] == pytest.approx(loss / q)
        assert g.log_weights[i] == pytest.approx(-g.eta * loss / q)
    twin = m.SemiBanditConformalGuard(seed=4)
    assert twin.issue(scores) == issued
    with pytest.raises(ValueError):
        g.observe(False, 0.1)
    for bad in [[], [math.nan], [-1], [2]]:
        with pytest.raises(ValueError):
            g.issue(bad)
    g.issue(scores)
    with pytest.raises(ValueError):
        g.issue(scores)
    for args in [(True, 0.1), (False, None), (False, 2.0), (1, None)]:
        with pytest.raises(ValueError):
            g.observe(*args)
    g.observe(True, None)
    # Exercise full unlocking and partial unlocking with explicit seeded choices.
    for _ in range(20):
        issued = g.issue(scores)
        g.observe(False, 0.0)
        assert g.pending is None


def test_corrupted_filter_and_active_compensation() -> None:
    """SCENARIO-VICTRIS-9737-CORRUPTED: boundary truth and prior-only correction."""
    g = m.CorruptedFeedbackConformalGuard()
    with pytest.raises(ValueError):
        g.observe(False)
    assert g.issue() == 1.0
    with pytest.raises(ValueError):
        g.issue()
    row = g.observe(True)
    assert row["filtered"] and row["effective_miss"] == 0
    assert g.flip_count == 1 and g.probe_count == 1
    g.threshold = 0.5
    assert g.issue() == 0.5
    with pytest.raises(ValueError):
        g.observe(1)
    row = g.observe(True)
    assert row["compensation"] == 1.0
    assert g.threshold == pytest.approx(0.5 - g.eta * g.alpha)
    g.threshold = -0.1
    g.issue()
    assert g.observe(False)["effective_miss"] == 1
    for _ in range(20):
        g.issue()
        g.observe(False)
    assert g.probe_count >= 3


def test_csa_eprocess_certification_and_pathwise_bound() -> None:
    """SCENARIO-VICTRIS-9737-CSA: Algorithm 1 and simultaneous risk envelope."""
    g = m.ConformalSelectiveActingGuard()
    assert not g.act(0.1)
    for bad in [math.nan, -0.1, 1.1]:
        with pytest.raises(ValueError):
            g.act(bad)
    with pytest.raises(ValueError):
        g.observe(0.1, 1)
    g.observe(0.1, False)
    before = list(g.log_e)
    g.observe(0.1, False)
    bet = g.alpha / (1 - g.alpha) ** 2
    assert g.log_e[0] == pytest.approx(before[0] + math.log1p(bet * g.alpha))
    for _ in range(900):
        g.observe(0.1, False)
    assert g.act(0.5) and not g.act(0.9)
    assert g.deployed_threshold() == max(g.grid)
    assert g.risk_bound(100) == pytest.approx(
        min(1, g.alpha + math.sqrt(math.log(2 * 100 * 101 / g.delta) / 200))
    )
    assert g.risk_bound(0) == 1
    unsafe = m.ConformalSelectiveActingGuard()
    for _ in range(900):
        unsafe.observe(0.1, True)
    assert unsafe.deployed_threshold() is None
    g.observe(0.9, True)


def test_controls_are_replayable_and_corruptions_are_real() -> None:
    """REQ-VICTRIS-9737: independent environmental labels are never learner inputs."""
    first = m.controls()
    assert first == m.controls()
    for key in m.TABLES:
        assert first[key] and all(row["passed"] for row in first[key])
    for row in first["corrupted_feedback_rows"]:
        assert row["flipped_count"] == round(row["corruption_rate"] * row["rounds"])
        assert row["active_probe_count"] > 0
    assert any(r["acted"] for r in first["csa_rows"][0]["trace"])
    assert not any(r["acted"] for r in first["csa_rows"][1]["trace"])


def test_lineage_and_elo_authentication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-VICTRIS-9737-QUALIFY: exact bytes and unchanged archive entries."""
    prior = m.authenticate(m.ROOT)
    assert len(prior["conformal_elo_rows"]) == 23
    elo = m.conformal_elo(prior, prior["fixture_utility_rows"][-1])
    assert len(elo) == 24 and elo[:23] == prior["conformal_elo_rows"]
    assert elo[-1]["games_played"] == 23 * 24
    with pytest.raises(ValueError):
        m.authenticate(tmp_path)
    path = tmp_path / m.PRIOR_PATH
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    with pytest.raises(ValueError):
        m.authenticate(tmp_path)
    monkeypatch.setattr(m, "PRIOR_SHA", m.file_hash(path))
    with pytest.raises(ValueError):
        m.authenticate(tmp_path)


def test_simulator_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9737-QUALIFY: absence and wheel mismatch never invent games."""
    monkeypatch.setattr(m.importlib.util, "find_spec", lambda _: None)
    monkeypatch.delenv("CARNOT_ARENA_SIM_WHEEL", raising=False)
    assert not m.simulator(tmp_path)["arena_sim_installed"]
    wheel = tmp_path / "arena.whl"
    wheel.write_bytes(b"not the arena wheel")
    monkeypatch.setenv("CARNOT_ARENA_SIM_WHEEL", str(wheel))
    assert not m.simulator(tmp_path)["wheel_sha256_matched"]


def test_tactical_benchmark_and_frozen_sources() -> None:
    """REQ-VICTRIS-9737-QUALIFY: actual CPU decisions and immutable older bytes."""
    before = m.frozen_sources()
    bench = m.benchmark()
    assert len(bench["utilities"]) == 24
    assert bench["ticks_ms"] and all(math.isfinite(t) for t in bench["ticks_ms"])
    assert before == m.frozen_sources()
    assert m.direct_importers() == []


def test_command_receipts_and_timeout(tmp_path: Path) -> None:
    """REQ-VICTRIS-9737-QUALIFY: command exits and safety timeouts are measured."""
    good = m.run([sys.executable, "-c", 'print("receipt")'], "good", tmp_path)
    assert good["exit_code"] == 0 and not good["timed_out"]
    assert m.file_hash(Path(good["log"]["path"])) == good["log"]["sha256"]
    bad = m.run([sys.executable, "-c", "raise SystemExit(3)"], "bad", tmp_path)
    assert bad["exit_code"] == 3
    slow = m.run(
        [sys.executable, "-c", "import time; time.sleep(10)"], "slow", tmp_path, timeout=0.01
    )
    assert slow["timed_out"] and slow["exit_code"] != 0


def test_coverage_and_missing_checks_fail_closed(tmp_path: Path) -> None:
    """REQ-VICTRIS-9737-QUALIFY: missing, excluded or unchecked code cannot pass."""
    assert not m.coverage_summary(tmp_path)["complete"]
    files = {p: dict(executed_lines=[1, 2], missing_lines=[], excluded_lines=[]) for p in m.OWNED}
    m.write_json(tmp_path / "coverage.json", dict(files=files))
    assert m.coverage_summary(tmp_path)["complete"]
    files[m.OWNED[0]]["missing_lines"] = [3]
    m.write_json(tmp_path / "coverage.json", dict(files=files))
    assert not m.coverage_summary(tmp_path)["complete"]
    files[m.OWNED[0]]["missing_lines"] = []
    files[m.OWNED[0]]["excluded_lines"] = [3]
    m.write_json(tmp_path / "coverage.json", dict(files=files))
    assert not m.coverage_summary(tmp_path)["complete"]
    files.pop(m.OWNED[1])
    m.write_json(tmp_path / "coverage.json", dict(files=files))
    assert not m.coverage_summary(tmp_path)["complete"]


def test_build_health_independence_and_tampered_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-VICTRIS-9737-QUALIFY: unrun gates fail; health and internal latency are inert."""
    work = m.measure()
    validation = dict(checks=[], coverage=dict(complete=False))
    artifact = m.build(work, validation)
    assert artifact["victris_v24_ready_score"] == 0
    validation = passing_validation(tmp_path)
    clean = m.build(work, validation)
    assert clean["victris_v24_ready_score"] == 1
    work["health_run"] = dict(
        ran=["old"], passed=[], failed=["old"], timeouts=[], wall_time_s=1, affects_gate=False
    )
    assert m.build(work, validation)["victris_v24_ready_score"] == 1
    work["tick_latency_measurements"]["mean_tick_ms"] = 42
    assert m.build(work, validation)["victris_v24_ready_score"] == 1
    work["within_1000ms_budget"] = False
    assert m.build(work, validation)["victris_v24_ready_score"] == 0
    work["within_1000ms_budget"] = True
    work["source_hashes"][0]["sha256"] = "tampered"
    assert m.build(work, validation)["victris_v24_ready_score"] == 0
    work = m.measure()
    path = tmp_path / "work.json"
    m.write_json(path, work)
    assert m.cold_work(path)
    work["deterministic_work"]["semibandit_rows"][0]["passed"] = False
    m.write_json(path, work)
    with pytest.raises(ValueError):
        m.cold_work(path)
    work = m.measure()
    artifact = m.build(work, validation)
    m.write_json(path, artifact)
    assert m.replay(path)
    artifact["victris_v24_ready_score"] = 0
    m.write_json(path, artifact)
    with pytest.raises(ValueError):
        m.replay(path)
    artifact["victris_v24_ready_score"] = 1
    artifact["source_hashes"][0]["sha256"] = "tampered"
    m.write_json(path, artifact)
    with pytest.raises(ValueError):
        m.replay(path)


def test_qualification_and_health_command_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-VICTRIS-9737-QUALIFY: every required command runs; health stays bounded."""
    seen = []

    def fake(command: list[str], name: str, raw: Path, **kwargs: Any) -> dict[str, Any]:
        seen.append((command, name, kwargs))
        return dict(
            name=name, exit_code=0, timed_out=False, duration_s=0, failed_nodes=[], passed_nodes=[]
        )

    monkeypatch.setattr(m, "run", fake)
    validation = m.qualify(tmp_path)
    assert {r["name"] for r in validation["checks"]} == set(m.CHECK_NAMES)
    assert not validation["coverage"]["complete"]
    health = m.health_run(tmp_path)
    assert not health["affects_gate"] and len(health["ran"]) == 2
    assert all(k.get("timeout", 300) == 300 for _, _, k in seen)
    assert m.terminal(tmp_path / "candidate.json", tmp_path)
    monkeypatch.setattr(
        m,
        "run",
        lambda *a, **k: dict(
            name=a[1],
            exit_code=1,
            timed_out=True,
            duration_s=0,
            failed_nodes=["test::failed"],
            passed_nodes=[],
        ),
    )
    health = m.health_run(tmp_path)
    assert len(health["failed"]) == 2 and len(health["timeouts"]) == 2
    assert not m.terminal(tmp_path / "candidate.json", tmp_path)


def test_cli_modes_and_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-VICTRIS-9737-QUALIFY: cold CLI, fail-closed publication and entrypoint."""
    work = m.measure()
    monkeypatch.setattr(m, "measure", lambda: deepcopy(work))
    validation = passing_validation(tmp_path)
    monkeypatch.setattr(m, "qualify", lambda raw: validation)
    monkeypatch.setattr(
        m,
        "health_run",
        lambda raw: dict(
            ran=[], failed=[], timeouts=[], passed=[], affects_gate=False, wall_time_s=0
        ),
    )

    def terminal_fixture(candidate: Path, raw: Path) -> bool:
        m.write_json(raw / "terminal_receipts.json", [])
        return True

    monkeypatch.setattr(m, "terminal", terminal_fixture)
    path = tmp_path / "artifact.json"
    assert m.main(["--date", "20261203", "--output", str(path)]) == 0
    artifact = json.loads(path.read_text())
    assert artifact["verdict_class"] == "null" and artifact["heldout_matches_played"] == 0
    assert m.main(["--cold-replay", str(path)]) == 0
    work_path = tmp_path / "work.json"
    m.write_json(work_path, work)
    assert m.main(["--cold-work", str(work_path)]) == 0
    assert m.main(["--date", "bad"]) == 1
    monkeypatch.setattr(m, "terminal", lambda *a: False)
    assert m.main(["--output", str(tmp_path / "failed.json")]) == 1
    monkeypatch.setattr(m, "qualify", lambda raw: dict(checks=[], coverage=dict(complete=False)))
    assert m.main(["--output", str(tmp_path / "unqualified.json")]) == 1
    monkeypatch.setattr(m, "main", lambda: 0)
    monkeypatch.setattr(sys, "argv", [m.CLI])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(m.ROOT / m.CLI), run_name="__main__")
    assert exc.value.code == 0
