"""REQ-VICTRIS-9850: independent exact arithmetic and source-bound qualification."""

from __future__ import annotations

import copy
from fractions import Fraction as F
import importlib.util
import itertools
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

from carnot.victris import eclosure_caea_crt_9850 as op

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts/experiments/experiment_9850_v832_victris_eclosure_caea_crt.py"
SPEC = importlib.util.spec_from_file_location("v832_runner", CLI)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_crc_exact_all_states():
    """SCENARIO-VICTRIS-9850-ECLOSURE: all exchangeable states retain their budget."""
    baseline = op.crc_controller()
    improved = op.recertify_crc(baseline)
    assert baseline[(0, 0)] == F(3, 4)
    assert baseline[(1, 1)] == F(1, 2)
    assert any(improved[d] > baseline[d] for d in baseline)
    for _ in range(3):
        for state in itertools.combinations_with_replacement((0, 1), 3):
            total = sum(
                (F(1, 2) if z == 0 else F(1)) * improved[tuple(state[:i] + state[i + 1 :])]
                for i, z in enumerate(state)
            )
            assert total <= F(3, 2)
            assert op.crc_slack(state, improved) == F(3, 2) - total
        assert all(improved[d] >= baseline[d] for d in baseline)
        improved = op.recertify_crc(improved)
    with pytest.raises(ValueError, match="invalid"):
        op.recertify_crc({(0, 0): F(2), (0, 1): F(2), (1, 1): F(2)})


def test_ebh_exact_charges_and_null_subsets():
    """SCENARIO-VICTRIS-9850-ECLOSURE: every null subset has valid expected FDP."""
    for values in ([F(0)] * 3, [F(8), F(1), F(0)], [F(1), F(1), F(1)], [F(3), F(2), F(1)]):
        result = op.ebh_tails(values, F(1, 5))
        q, old = result["tails"], result["baseline_tails"]
        ordered = sorted(values, reverse=True)
        for r in range(1, 4):
            charge = sum((q[k - 1] - (q[k] if k < 3 else 0)) / k for k in range(r, 4))
            assert charge <= F(1, 15) * ordered[r - 1]
            assert q[r - 1] >= old[r - 1]
    assert op.ebh_tails([F(3), F(2), F(1)], F(1, 5))["tails"][0] > F(4, 15)
    rows = op.eclosure_checks()
    assert all(r["passed"] for r in rows)
    assert len([r for r in rows if r["family"] == "ebh_null_state"]) == 8
    for values, alpha in [([], F(1, 5)), ([F(-1)], F(1, 5)), ([F(1)], F(0))]:
        with pytest.raises(ValueError):
            op.ebh_tails(values, alpha)


def test_caea_nesting_rank_coverage_and_rollback():
    """SCENARIO-VICTRIS-9850-CAEA: scores use observed steps, labels only calibrate."""
    x = [1.0, 1.0, 7.0, 1.0, 1.0]
    score = op.caea_score(x, 2)
    assert op.caea_set(x, score) == [2]
    assert op.caea_set(x, math.inf) == list(range(5))
    assert op.caea_set(x, 0) == []
    old = set()
    for q in [0, 0.01, 1, score, 4, math.inf]:
        chosen = set(op.caea_set(x, q))
        assert old <= chosen
        old = chosen
    repaired = op.rollback(x, [2])
    assert repaired[:2] == x[:2] and repaired == [1.0] * 5
    assert op.rollback(x, []) == x
    assert op.split_quantile([], 0.1) == math.inf
    assert op.split_quantile([1.0], 0.1) == math.inf
    assert op.split_quantile([1, 2, 3], 0.5) == 2
    assert all(r["passed"] for r in op.caea_checks())
    for call in [
        lambda: op.caea_set([], 1),
        lambda: op.caea_set([math.nan], 1),
        lambda: op.caea_set(x, -1),
        lambda: op.caea_score(x, 5),
        lambda: op.split_quantile([1], 0),
        lambda: op.rollback(x, [-1]),
    ]:
        with pytest.raises(ValueError):
            call()


def test_care_exact_fwer_and_training_gradient():
    """SCENARIO-VICTRIS-9850-CARE: exact testing and independent OOF ordering."""
    assert op.binomial_p(0, 4, F(1, 2)) == F(1, 16)
    assert op.fixed_sequence([[1] * 12, [0] * 12], F(3, 10), F(1, 10)) == -1
    assert op.fixed_sequence([[0] * 12, [1] * 12], F(3, 10), F(1, 10)) == 0
    theta = 0.3
    values = [-1.0, 1.0, 1.0, 1.0]
    lam, grad = op.crt_radius(theta, values)
    epsilon = 1e-6
    numerical = (
        op.crt_radius(theta + epsilon, values)[0] - op.crt_radius(theta - epsilon, values)[0]
    ) / (2 * epsilon)
    assert grad == pytest.approx(numerical, abs=1e-8)
    assert 0 <= lam <= 1
    assert op.crt_radius(0, [1.0] * 4, alpha=1.0) == (0.0, 0.0)
    rows = op.care_crt_checks()
    assert all(r["passed"] for r in rows)
    fwer = next(r for r in rows if r["family"] == "exact_fwer")
    assert F(fwer["fwer_exact"]) <= F(1, 10)
    assert fwer["probability_mass_exact"] == "1"
    assert fwer["enumerated_histograms"] == 455
    independent_fwer = sum(
        F(math.comb(12, j)) * F(3, 10) ** j * F(7, 10) ** (12 - j) for j in (0, 1)
    )
    assert F(fwer["fwer_exact"]) == independent_fwer
    assert op.review_actions(-1, 3) == [0, 1, 2]
    assert op.review_actions(0, 3) == [0]
    with pytest.raises(ValueError):
        op.review_actions(3, 3)
    training = next(r for r in rows if r["family"] == "crt_oof_training")
    for fold in training["folds"]:
        assert set(fold["calibration_ids"]) | set(fold["prediction_ids"]) == set(fold["fit_ids"])
        assert not set(fold["calibration_ids"]) & set(fold["prediction_ids"])
        assert not set(fold["heldout_ids"]) & set(fold["fit_ids"])
    for call in [
        lambda: op.fixed_sequence([], F(1, 2), F(1, 10)),
        lambda: op.fixed_sequence([[2]], F(1, 2), F(1, 10)),
        lambda: op.binomial_p(-1, 2, F(1, 2)),
        lambda: op.crt_radius(2, values),
    ]:
        with pytest.raises(ValueError):
            call()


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
    """SCENARIO-VICTRIS-9850-QUALIFY: v33 extends authenticated actual utilities."""
    data = work["deterministic_work"]
    assert data["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert len(data["archive_versions"]) == 33
    assert data["archive_versions"][0] == "v1_exp9258"
    assert data["archive_versions"][-1] == "v33_exp9850"
    elo = data["conformal_elo_summary"]
    assert len(elo["matchups"]) == 528 and len(elo["ratings"]) == 33
    assert elo["calibration_seed"] != elo["evaluation_seed"]
    assert len(
        {r["case_id"] for r in elo["calibration_traces"] + elo["evaluation_traces"]}
    ) == 33 * (31 + 64)
    assert data["laci_verified_citation"] == "2611.37953"
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[1.0]])
    policy = op.Policy()
    for f in runner.eb.synthetic_tactical_observations():
        turn = policy.decide(f["obs"], {})
        assert turn in runner.eb.generate_candidate_turns(runner.eb.sanitize_observation(f["obs"]))
        policy.observe(0.2)
    assert policy.routes


def test_prior_ast_and_coverage(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9850-QUALIFY: reject unauthenticated archives and gaps."""
    p = tmp_path / runner.PRIOR_PATH
    p.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    p.write_bytes((ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 32
    p.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(p))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    p = tmp_path / "tests/python/test_unrelated.py"
    p.parent.mkdir(parents=True)
    p.write_text("from carnot.victris import eclosure_caea_crt_9850\n")
    assert runner.importers(tmp_path) == ["tests/python/test_unrelated.py"]
    p.write_text("# eclosure_caea_crt_9850\n")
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
    """SCENARIO-VICTRIS-9850-QUALIFY: health is evidence, never a readiness gate."""
    cov = dict(percent=100.0, missing=[], excluded=[], files_present=True)
    health = dict(
        ran=[], passed=[], failed=["old"], timeouts=["old"], wall_time_s=2, affects_gate=False
    )
    checks = good_checks(work)
    artifact = runner.build(work, checks, cov, health)
    assert artifact["victris_v33_ready_score"] == 1
    assert artifact["verdict_class"] == "null"
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert not artifact["arena_strength_established"] and artifact["heldout_matches_played"] == 0
    assert runner.build(work, [], cov, health)["victris_v33_ready_score"] == 0
    assert (
        runner.build(work, checks, {**cov, "percent": 99}, health)["victris_v33_ready_score"] == 0
    )
    assert (
        runner.build({**work, "external_1000ms_budget_passed": False}, checks, cov, health)[
            "victris_v33_ready_score"
        ]
        == 0
    )
    assert (
        runner.build({**work, "arena_sim_installed": True}, checks, cov, health)["verdict_class"]
        == "null"
    )
    bad = [{"path": str(tmp_path / "absent"), "sha256": "bad"}]
    assert (
        runner.build({**work, "source_hashes": bad}, checks, cov, health)["victris_v33_ready_score"]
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
        ({**artifact, "laci_verified_citation": "bad"}, "artifact"),
    ]:
        runner.atomic_json(path, blob)
        with pytest.raises(ValueError, match=error):
            runner.replay(path)
    artifact["rows"][0]["passed"] = False
    runner.atomic_json(path, artifact)
    with pytest.raises(ValueError, match="artifact"):
        runner.replay(path)
    consumers = {**work, "direct_importers": ["tests/python/test_unrelated.py"]}
    assert runner.build(consumers, checks, cov, health)["victris_v33_ready_score"] == 0


def test_main_publication_and_failures(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9850-QUALIFY: real gate reduction, CLI and bounded health."""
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
    assert runner.main(["--date", "20261205"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    artifact = json.loads(path.read_bytes())
    assert artifact["victris_v33_ready_score"] == 1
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
    """SCENARIO-VICTRIS-9850-QUALIFY: real CLI replay follows E2E-018/021 custody."""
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


def test_policy_fallback_and_missing_evidence(monkeypatch):
    """SCENARIO-VICTRIS-9850-CARE: refusal preserves at least one legal action."""
    policy = op.Policy()
    decide = policy.base.decide

    def invalid_choice(obs, hello):
        decide(obs, hello)
        return {"illegal": True}

    monkeypatch.setattr(policy.base, "decide", invalid_choice)
    assert policy.decide({}, {}) in runner.eb.generate_candidate_turns(
        runner.eb.sanitize_observation({})
    )
    policy.observe(0.5)
