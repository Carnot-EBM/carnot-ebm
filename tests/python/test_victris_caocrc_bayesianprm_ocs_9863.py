"""REQ-VICTRIS-9863: independent controller mathematics and qualification custody."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

from carnot.victris import caocrc_bayesianprm_ocs_9863 as op

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts/experiments/experiment_9863_v833_victris_caocrc_bayesianprm_ocs.py"
SPEC = importlib.util.spec_from_file_location("v833_runner", CLI)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_caocrc_survival_ipw_and_capacity():
    """SCENARIO-VICTRIS-9863-CAOCRC: exact proxy law, delayed IPW and saturation."""
    c = op.CAOCRC(capacity=1, survival=(1.0, 0.5), delivery_probability=0.8)
    assert c.survival_at(0) == 1 and c.survival_at(2) == 0
    token = c.advance()
    before = c.radius
    assert c.receive(token, 1.0)
    assert c.radius - before == pytest.approx(c.eta * (1 - c.target) / 0.8)
    assert not c.receive(token, 1.0)
    c = op.CAOCRC(capacity=1, survival=(1.0, 1.0))
    first = c.advance()
    c.advance()
    assert c.saturated == 1 and len(c.pending) == 1
    assert c.receive(first, 0.0)
    assert c.radius < 0.5
    expired = c.advance()
    c.advance()
    c.advance()
    assert not c.receive(expired, 1.0) and c.expired > 0
    skipped = op.CAOCRC(survival=(0.01,), seed=1)
    assert not skipped.receive(skipped.advance(), 1.0)
    # Enumerate proxy outcomes analytically: F(d) * delivery cancels IPW.
    for delay, probability in enumerate((0.8, 0.6, 0.4)):
        expected = probability * 0.7 * ((0.9 - 0.2) / (probability * 0.7))
        assert expected == pytest.approx(0.7)
        c = op.CAOCRC(survival=(0.8, 0.6, 0.4), seed=1, delivery_probability=0.7)
        token = c.advance()
        for _ in range(delay):
            c.advance()
        before = c.radius
        assert c.receive(token, 0.9)
        assert c.radius - before == pytest.approx(c.eta * 0.7 / (probability * 0.7))
    a, b = op.CAOCRC(), op.CAOCRC()
    assert [a.advance() in a.pending for _ in range(30)] == [
        b.advance() in b.pending for _ in range(30)
    ]
    for kwargs in [
        dict(capacity=0),
        dict(survival=()),
        dict(survival=(0.2, 0.5)),
        dict(survival=(0.0,)),
        dict(target=1),
        dict(eta=0),
        dict(delivery_probability=0),
        dict(survival=(math.nan,)),
    ]:
        with pytest.raises(ValueError):
            op.CAOCRC(**kwargs)
    for loss in (-1.0, math.nan, 2.0):
        with pytest.raises(ValueError):
            a.receive(1, loss)
    with pytest.raises(ValueError):
        a.survival_at(-1)


def test_bayesian_exact_posterior_and_optimism():
    """SCENARIO-VICTRIS-9863-BAYES: Bayes likelihood and conservative tilt separate."""
    c = op.BayesianPRM(size=2)
    c.update([0.25, 0.75], 1, 1)
    assert c.weights([0.2, 0.8], 0) == pytest.approx([0.25, 0.75])
    out = c.estimate([0.2, 0.8], 3)
    denominator = 0.25 * math.exp(-0.6) + 0.75 * math.exp(-2.4)
    assert out["weights"][0] == pytest.approx(0.25 * math.exp(-0.6) / denominator)
    assert out["mean"] < out["raw_mean"]
    assert out["epistemic_variance"] > 0
    assert c.estimate([0.5, 0.5], 10)["mean"] == pytest.approx(0.5)
    c.update([0.0, 1.0], 0, 10000)
    assert all(math.isfinite(x) for x in c.weights([0.0, 1.0], 1000))
    for kwargs in (dict(size=0), dict(beta=0), dict(beta=math.inf)):
        with pytest.raises(ValueError):
            op.BayesianPRM(**kwargs)
    for values, k, n in [([], 0, 1), ([0.2, 1.2], 0, 1), ([0.2, 0.8], 2, 1), ([0.2, 0.8], 0, 0)]:
        with pytest.raises(ValueError):
            c.update(values, k, n)
    for values, tilt in [([0.2], 1), ([math.nan, 0.2], 1), ([0.1, 0.8], -1)]:
        with pytest.raises(ValueError):
            c.weights(values, tilt)


def test_ocs_preexecution_coupled_shift_and_risk_identity():
    """SCENARIO-VICTRIS-9863-OCS: decisions freeze before labels; bounded risk debt."""
    shield = op.OnlineConformalShield(target=0.2, eta=0.1)
    initial = shield.cutoff
    assert shield.decide(0.1)
    with pytest.raises(ValueError):
        shield.decide(0.1)
    shield.observe(1)
    assert shield.cutoff < initial
    assert not shield.decide(0.1, exogenous=0.5, endogenous=0.5)
    shield.observe(0)
    losses = []
    initial = shield.cutoff
    for i in range(100):
        executed = shield.decide(0.0, exogenous=0.01 * (i % 4), endogenous=0.01 * (i % 3))
        losses.append(int(executed))
        shield.observe(1)
    assert sum(losses) - 100 * shield.target == pytest.approx(
        (initial - shield.cutoff) / shield.eta
    )
    assert sum(losses) <= 100 * shield.target + initial / shield.eta + 1
    with pytest.raises(ValueError):
        shield.observe(0)
    for kwargs in (dict(target=0), dict(eta=-1)):
        with pytest.raises(ValueError):
            op.OnlineConformalShield(**kwargs)
    for score, exo, endo in ((math.nan, 0, 0), (1.2, 0, 0), (0.1, math.inf, 0)):
        with pytest.raises(ValueError):
            shield.decide(score, exo, endo)
    shield.decide(0.2)
    with pytest.raises(ValueError):
        shield.observe(2)


def test_policy_and_fixture_controls():
    """SCENARIO-VICTRIS-9863-OCS: both acceptance and legal fallback execute."""
    policy = op.Policy()
    for fixture in runner.eb.synthetic_tactical_observations():
        obs = fixture["obs"]
        turn = policy.decide(obs, {})
        assert turn in runner.eb.generate_candidate_turns(runner.eb.sanitize_observation(obs))
        policy.observe(0.2)
    policy.shield.cutoff = -1
    assert policy.decide({}, {}) in runner.eb.generate_candidate_turns(
        runner.eb.sanitize_observation({})
    )
    policy.observe(1.0)
    assert "legal_fallback" in policy.routes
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
    """SCENARIO-VICTRIS-9863-QUALIFY: v34 extends authenticated actual utilities."""
    data = work["deterministic_work"]
    assert data["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert len(data["archive_versions"]) == 34
    assert data["archive_versions"][0] == "v1_exp9258"
    assert data["archive_versions"][-1] == "v34_exp9863"
    elo = data["conformal_elo_summary"]
    assert len(elo["matchups"]) == 561 and len(elo["ratings"]) == 34
    assert elo["calibration_seed"] != elo["evaluation_seed"]
    assert len(
        {r["case_id"] for r in elo["calibration_traces"] + elo["evaluation_traces"]}
    ) == 34 * (31 + 64)
    assert data["caocrc_rows"] and data["bayesianprm_rows"] and data["ocs_rows"]
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[1.0]])
    policy = op.Policy()
    for f in runner.eb.synthetic_tactical_observations():
        turn = policy.decide(f["obs"], {})
        assert turn in runner.eb.generate_candidate_turns(runner.eb.sanitize_observation(f["obs"]))
        policy.observe(0.2)
    assert policy.routes


def test_prior_ast_and_coverage(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9863-QUALIFY: reject unauthenticated archives and gaps."""
    p = tmp_path / runner.PRIOR_PATH
    p.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    p.write_bytes((ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 33
    p.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(p))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    p = tmp_path / "tests/python/test_unrelated.py"
    p.parent.mkdir(parents=True)
    p.write_text("from carnot.victris import caocrc_bayesianprm_ocs_9863\n")
    assert runner.importers(tmp_path) == ["tests/python/test_unrelated.py"]
    p.write_text("# caocrc_bayesianprm_ocs_9863\n")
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
    """SCENARIO-VICTRIS-9863-QUALIFY: health is evidence, never a readiness gate."""
    cov = dict(percent=100.0, missing=[], excluded=[], files_present=True)
    health = dict(
        ran=[], passed=[], failed=["old"], timeouts=["old"], wall_time_s=2, affects_gate=False
    )
    checks = good_checks(work)
    artifact = runner.build(work, checks, cov, health)
    assert artifact["victris_v34_ready_score"] == 1
    assert artifact["verdict_class"] == "null"
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert not artifact["arena_strength_established"] and artifact["heldout_matches_played"] == 0
    assert runner.build(work, [], cov, health)["victris_v34_ready_score"] == 0
    assert (
        runner.build(work, checks, {**cov, "percent": 99}, health)["victris_v34_ready_score"] == 0
    )
    assert (
        runner.build({**work, "external_1000ms_budget_passed": False}, checks, cov, health)[
            "victris_v34_ready_score"
        ]
        == 0
    )
    assert (
        runner.build({**work, "arena_sim_installed": True}, checks, cov, health)["verdict_class"]
        == "null"
    )
    bad = [{"path": str(tmp_path / "absent"), "sha256": "bad"}]
    assert (
        runner.build({**work, "source_hashes": bad}, checks, cov, health)["victris_v34_ready_score"]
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
    assert runner.build(consumers, checks, cov, health)["victris_v34_ready_score"] == 0


def test_main_publication_and_failures(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9863-QUALIFY: real gate reduction, CLI and bounded health."""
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
    assert artifact["victris_v34_ready_score"] == 1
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
    """SCENARIO-VICTRIS-9863-QUALIFY: real CLI replay follows E2E-018/021 custody."""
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
