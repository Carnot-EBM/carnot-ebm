"""REQ-VICTRIS-9876: independent controller checks and artifact custody."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

from carnot.victris import cct_conformal_thinking_orca_9876 as op

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts/experiments/experiment_9876_v834_victris_cct_conformal_thinking_orca.py"
SPEC = importlib.util.spec_from_file_location("v834_runner", CLI)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_cct_transport_without_target_labels():
    """SCENARIO-VICTRIS-9876-CCT: transport predictions, preserve source labels."""
    c = op.CCT([(0.1, 0.3), (0.4, 0.6)], [(0.1, 0.0)] * 19, alpha=0.1)
    assert c.offset == pytest.approx(0.2)
    assert c.radius == pytest.approx(0.3)
    assert c.lower(0.8) == pytest.approx(0.5)
    assert op.CCT([(0.2, 0.2)], [(0.1, 0.0)] * 19).radius == pytest.approx(0.1)
    assert op.quantile([0.2], 0.01) == 1.0
    assert op.quantile([0.1, 0.2, 0.3], 0.5) == 0.2
    for pairs, calibration, alpha in [
        ([], [(0.1, 0)], 0.1),
        ([(0.1, 0.2)], [], 0.1),
        ([(math.nan, 0.2)], [(0.1, 0)], 0.1),
        ([(0.1, 0.2)], [(0.1, 2)], 0.1),
        ([(0.1, 0.2)], [(0.1, 0)], 0),
    ]:
        with pytest.raises(ValueError):
            op.CCT(pairs, calibration, alpha)
    for values, alpha in [([], 0.1), ([math.nan], 0.1), ([0.2], 1)]:
        with pytest.raises(ValueError):
            op.quantile(values, alpha)
    with pytest.raises(ValueError):
        c.lower(-1)


def test_dual_threshold_and_simultaneous_risk_selection():
    """SCENARIO-VICTRIS-9876-THINKING: exits and independent grid calibration."""
    c = op.ConformalThinking(lower=0.2, upper=0.8, budget=4)
    assert c.decide(0.9, 0) == "accept"
    assert c.decide(0.1, 0) == "halt"
    assert c.decide(0.5, 0) == "continue"
    assert c.decide(0.5, 4) == "budget"
    assert c.decide(0.35, 3) == "halt"
    validation = [([0.9, 0.95], 1), ([0.0, 0.0], 0)] * 500
    selected = op.ConformalThinking.calibrate(validation, target=0.2, budget=2)
    assert selected.calibration["qualified"]
    assert selected.calibration["accept_risk_ucb"] <= 0.2
    assert selected.calibration["halt_risk_ucb"] <= 0.2
    assert selected.decide(0.95, 0) == "accept"
    failed = op.ConformalThinking.calibrate([([0.9], 0)], target=0.01, budget=2)
    assert not failed.calibration["qualified"]
    assert failed.decide(0.99, 0) == "continue"
    for kwargs in (dict(lower=0.9, upper=0.2), dict(budget=0), dict(upper=math.nan)):
        with pytest.raises(ValueError):
            op.ConformalThinking(**kwargs)
    for value, used in ((math.nan, 0), (0.2, -1)):
        with pytest.raises(ValueError):
            c.decide(value, used)
    for samples, target in (([], 0.1), ([([], 1)], 0.1), ([([0.1], 2)], 0.1), (validation, 0)):
        with pytest.raises(ValueError):
            op.ConformalThinking.calibrate(samples, target=target)


def test_orca_score_then_brier_update_and_rolling_window():
    """REQ-VICTRIS-9876-ORCA: no current label enters the frozen decision."""
    c = op.ORCA(eta=0.5, window=3)
    score, lower = c.decide(0.5)
    assert score == 0.5 and lower == 0.0
    with pytest.raises(ValueError):
        c.decide(0.5)
    with pytest.raises(ValueError):
        c.observe(2)
    c.observe(1)
    # d Brier / db = 2*(0.5-1)*0.5*(1-0.5); step with eta=.5.
    assert c.bias == pytest.approx(0.125)
    assert c.weight == pytest.approx(0.0625)
    with pytest.raises(ValueError):
        c.observe(1)
    for _ in range(20):
        score, lower = c.decide(0.5)
        assert 0 <= lower <= score <= 1
        c.observe(1)
    assert score > 0.5 and len(c.residuals) == 3
    for kwargs in (dict(eta=0), dict(window=0), dict(alpha=1)):
        with pytest.raises(ValueError):
            op.ORCA(**kwargs)
    with pytest.raises(ValueError):
        c.decide(math.nan)


def test_cspo_sequence_score_prior_bounds_and_drift():
    """REQ-VICTRIS-9876-CSPO: whole-sequence clipping and released-only stats."""
    c = op.CSPO(window=4)
    assert c.score([math.log(2), math.log(8)]) == pytest.approx(4)
    assert c.score([math.log(2)] * 10) == pytest.approx(2)
    assert c.bounds() == (0.8, 1.2)
    assert c.clip([math.log(4)]) == pytest.approx(1.2)
    assert c.values == []
    c.observe([math.log(4)])
    assert c.bounds()[1] >= 4
    for value in (1.0, 0.5, 3.0, 2.0, 1.0):
        c.observe([math.log(value)])
    assert len(c.values) == 4 and c.drift >= 0 and 0 <= c.tail_rate <= 1
    assert c.bounds()[0] <= 1 <= c.bounds()[1]
    for kwargs in (dict(window=0), dict(alpha=0)):
        with pytest.raises(ValueError):
            op.CSPO(**kwargs)
    for values in ([], [math.nan], [21]):
        with pytest.raises(ValueError):
            c.clip(values)


def test_policy_and_fixture_controls():
    """REQ-VICTRIS-9876-ARCHIVE: legal v34 fallback integrates all controllers."""
    policy = op.Policy()
    with pytest.raises(ValueError, match="policy_feedback"):
        policy.observe(math.nan)
    for fixture in runner.eb.synthetic_tactical_observations():
        obs = fixture["obs"]
        assert policy.decide(obs, {}) in runner.eb.generate_candidate_turns(
            runner.eb.sanitize_observation(obs)
        )
        policy.observe(0.2)
    policy.thinking = op.ConformalThinking(lower=0.99, upper=1.0)
    policy.decide({}, {})
    policy.observe(1.0)
    policy.thinking = op.ConformalThinking(lower=0.0, upper=0.01)
    policy.decide({}, {})
    policy.observe(0.0)
    policy.thinking = op.ConformalThinking(lower=0.0, upper=1.0, budget=1)
    policy.decide({}, {})
    policy.observe(0.5)
    assert all(row["passed"] for rows in op.controller_checks().values() for row in rows)


@pytest.fixture(scope="module")
def work():
    return runner.measure()


def good_checks(work):
    return [
        dict(
            name=n,
            command=[runner.TEST, *work["direct_importers"]],
            exit_code=0,
            timed_out=False,
            passed=True,
        )
        for n in runner.CHECKS
    ]


def test_archive_elo_legal_ticks_and_provenance(work):
    """SCENARIO-VICTRIS-9876-QUALIFY: v35 extends authenticated actual utilities."""
    data = work["deterministic_work"]
    assert data["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert len(data["archive_versions"]) == 35
    assert data["archive_versions"][0] == "v1_exp9258"
    assert data["archive_versions"][-1] == "v35_exp9876"
    elo = data["conformal_elo_summary"]
    assert len(elo["matchups"]) == 595 and len(elo["ratings"]) == 35
    assert elo["calibration_seed"] != elo["evaluation_seed"]
    assert len(
        {r["case_id"] for r in elo["calibration_traces"] + elo["evaluation_traces"]}
    ) == 35 * (31 + 64)
    assert data["cct_rows"] and data["thinking_rows"] and data["orca_rows"] and data["cspo_rows"]
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[1.0]])
    policy = op.Policy()
    for f in runner.eb.synthetic_tactical_observations():
        turn = policy.decide(f["obs"], {})
        assert turn in runner.eb.generate_candidate_turns(runner.eb.sanitize_observation(f["obs"]))
        policy.observe(0.2)
    assert policy.routes


def test_prior_ast_and_coverage(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9876-QUALIFY: reject unauthenticated archives and gaps."""
    p = tmp_path / runner.PRIOR_PATH
    p.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    p.write_bytes((ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 34
    p.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(p))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    p = tmp_path / "tests/python/test_unrelated.py"
    p.parent.mkdir(parents=True)
    p.write_text("from carnot.victris import cct_conformal_thinking_orca_9876\n")
    assert runner.importers(tmp_path) == ["tests/python/test_unrelated.py"]
    p.write_text("# cct_conformal_thinking_orca_9876\n")
    assert runner.importers(tmp_path) == []
    assert not runner.coverage_summary(tmp_path / "absent")["files_present"]
    runner.atomic_json(
        p,
        {
            "files": {n: {"missing_lines": [], "excluded_lines": []} for n in runner.OWNED},
            "totals": {"percent_covered": 100.0},
        },
    )
    assert runner.coverage_summary(p)["files_present"]


def test_gate_health_independence_and_tamper(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9876-QUALIFY: health is evidence, never a readiness gate."""
    cov = dict(percent=100.0, missing=[], excluded=[], files_present=True)
    health = dict(
        ran=[], passed=[], failed=["old"], timeouts=["old"], wall_time_s=2, affects_gate=False
    )
    checks = good_checks(work)
    artifact = runner.build(work, checks, cov, health)
    assert artifact["milestone"] == "2026.12.834"
    assert artifact["task_id"] == "exp9876-victris-cct-conformal-thinking-orca"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9876
    assert artifact["victris_v35_ready_score"] == 1
    assert artifact["verdict_class"] == "null"
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert not artifact["arena_strength_established"] and artifact["heldout_matches_played"] == 0
    assert runner.build(work, [], cov, health)["victris_v35_ready_score"] == 0
    assert (
        runner.build(work, checks, {**cov, "percent": 99}, health)["victris_v35_ready_score"] == 0
    )
    assert (
        runner.build({**work, "external_1000ms_budget_passed": False}, checks, cov, health)[
            "victris_v35_ready_score"
        ]
        == 0
    )
    assert (
        runner.build({**work, "arena_sim_installed": True}, checks, cov, health)["verdict_class"]
        == "null"
    )
    bad = [{"path": str(tmp_path / "absent"), "sha256": "bad"}]
    assert (
        runner.build({**work, "source_hashes": bad}, checks, cov, health)["victris_v35_ready_score"]
        == 0
    )
    path = tmp_path / "candidate.json"
    monkeypatch.setattr(runner, "measure", lambda: work)
    for blob in (work, artifact):
        runner.atomic_json(path, blob)
        assert runner.replay(path)
    for blob, error in [
        ({**work, "source_hashes": bad}, "source"),
        ({**work, "reproducibility_checksum": "bad"}, "work"),
        ({**artifact, "generation_count": "bad"}, "artifact"),
    ]:
        runner.atomic_json(path, blob)
        with pytest.raises(ValueError, match=error):
            runner.replay(path)
    artifact["rows"][0]["passed"] = False
    runner.atomic_json(path, artifact)
    with pytest.raises(ValueError, match="artifact"):
        runner.replay(path)
    consumers = {**work, "direct_importers": ["tests/python/test_unrelated.py"]}
    assert runner.build(consumers, checks, cov, health)["victris_v35_ready_score"] == 0


def test_main_publication_and_failures(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9876-QUALIFY: real gate reduction, CLI and bounded health."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda: work)
    failed_gate, failed_health = False, True

    def command(command, name, raw, timeout=300, cwd=None):
        if name == "owned_pytest":
            runner.atomic_json(
                raw / "coverage.json",
                {
                    "files": {p: {"missing_lines": [], "excluded_lines": []} for p in runner.OWNED},
                    "totals": {"percent_covered": 100.0},
                },
            )
        if name == "cold_replay":
            assert cwd == Path("/tmp")
        log = raw / f"{name}.log"
        log.write_text(
            json.dumps({"max_severity": 0, "flags": []})
            if name == "adversarial"
            else "FAILED old::case\nERROR old::other\n"
            if failed_health and name.startswith("health")
            else "ok\n"
        )
        return dict(
            name=name,
            command=command,
            exit_code=int(
                name.startswith("health") and failed_health or name == "ruff" and failed_gate
            ),
            timed_out=name.startswith("health") and failed_health,
            wall_time_s=0.01,
            log=runner.reference(log),
        )

    monkeypatch.setattr(runner, "run_command", command)
    assert runner.main(["--date", "20261206"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    artifact = json.loads(path.read_bytes())
    assert artifact["milestone"] == "2026.12.834"
    assert artifact["task_id"] == "exp9876-victris-cct-conformal-thinking-orca"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9876
    assert artifact["victris_v35_ready_score"] == 1
    assert artifact["health_run"]["failed"] and artifact["health_run"]["timeouts"]
    assert artifact["runner_identity"]["pid"] > 0
    assert runner.replay(path)
    failed_health = False
    assert runner.main([]) == 0
    assert json.loads(path.read_bytes())["health_run"]["passed"]
    failed_gate = True
    assert runner.main([]) == 1
    with pytest.raises(ValueError, match="date"):
        runner.main(["--date", "invalid"])
    runner.atomic_json(tmp_path / "work.json", work)
    assert runner.main(["--replay", str(tmp_path / "work.json")]) == 0
    artifact = json.loads(path.read_bytes())
    Path(artifact["work_sidecar"]["path"]).write_text("{}")
    runner.atomic_json(path, artifact)
    with pytest.raises(ValueError, match="sidecar"):
        runner.replay(path)


def test_actual_cli_foreign_cwd(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9876-QUALIFY: real CLI replay follows E2E-018/021 custody."""
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    monkeypatch.setattr(sys, "argv", [str(CLI), "--replay", str(path)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(CLI), run_name="__main__")
    assert result.value.code == 0
    receipt = runner.run_command(
        [sys.executable, "-u", str(CLI), "--replay", str(path)], "cold", tmp_path, cwd=Path("/tmp")
    )
    assert receipt["exit_code"] == 0
