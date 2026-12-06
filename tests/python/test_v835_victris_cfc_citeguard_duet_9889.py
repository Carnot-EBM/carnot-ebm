"""REQ-VICTRIS-QUALIFY-9889: independent controller and publication checks."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

from carnot.reporting import victris_cfc_citeguard_duet_9889 as op

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts/experiments/experiment_9889_v835_victris_cfc_citeguard_duet.py"
SPEC = importlib.util.spec_from_file_location("v835_runner", CLI)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_conditional_pac_thresholds():
    """REQ-VICTRIS-CFC-9889: risk shrinkage is group-specific and conservative."""
    c = op.CFCPAC({"easy": [0.1] * 200, "hard": [0.7] * 200}, alpha=0.2)
    assert c.threshold("easy") == pytest.approx(0.1)
    assert c.threshold("hard") == pytest.approx(0.7)
    assert c.margin("easy") == pytest.approx(math.sqrt(math.log(80) / 400))
    assert c.threshold("unknown") == 1.0
    assert op.CFCPAC({"easy": [0.1]}).threshold("easy") == 1.0
    for groups, alpha, delta in [
        ({}, 0.1, 0.05),
        ({"x": []}, 0.1, 0.05),
        ({"x": [math.nan]}, 0.1, 0.05),
        ({"x": [0.1]}, 0, 0.05),
        ({"x": [0.1]}, 0.1, 1),
    ]:
        with pytest.raises(ValueError):
            op.CFCPAC(groups, alpha, delta)


def test_claim_null_orientation_and_bh_step_up():
    """REQ-VICTRIS-FDR-9889: small p rejects unsupportedness, ties stay valid."""
    assert op.conformal_p([0.1, 0.2, 0.2], 0.2) == 0.75
    assert op.conformal_p([0.1] * 99, 0.9) == 0.01
    assert op.bh_filter([0.04, 0.03, 0.9], 0.1) == [0, 1]
    assert op.bh_filter([0.2, 0.3], 0.1) == []
    assert op.bh_filter([0.05, 0.05], 0.05) == [0, 1]
    assert op.bh_filter([], 0.1) == []
    for ref, value in [([], 0.1), ([0.1], math.nan), ([math.inf], 0.1)]:
        with pytest.raises(ValueError):
            op.conformal_p(ref, value)
    for p, q in [([math.nan], 0.1), ([1.1], 0.1), ([0.1], 0)]:
        with pytest.raises(ValueError):
            op.bh_filter(p, q)


def test_paraphrase_variance_stabilization():
    """REQ-VICTRIS-UQ-9889: symmetric aggregation exposes view disagreement."""
    stable = op.paraphrase_uq([0.2, 0.2, 0.2])
    assert stable["score"] == pytest.approx(0.2)
    assert stable["variance"] == 0
    spread = op.paraphrase_uq([0.1, 0.2, 0.9])
    assert spread == op.paraphrase_uq([0.9, 0.2, 0.1])
    assert spread["variance"] > 0 and spread["score"] > stable["score"]
    assert op.paraphrase_uq([0, 1])["score"] == 1.0
    for values in ([], [math.nan], [-0.1]):
        with pytest.raises(ValueError):
            op.paraphrase_uq(values)


def test_dual_projection_preserves_both_responses():
    """REQ-VICTRIS-DUET-9889: coupled, deficient and incompatible constraints."""
    old, new, desired = [[1.0, 0, 0]], [[1.0, 1, 0]], [0.3, 0.4, 0.2]
    delta = op.duet_project(desired, old, new)
    assert delta == pytest.approx([0, 0.7, 0.2], abs=1e-9)
    assert sum(a * b for a, b in zip(new[0], delta)) == pytest.approx(0.7)
    assert op.duet_project([1.0, 2], [[1.0, 0], [2.0, 0], [0.0, 0]], []) == [0, 2]
    assert op.duet_project([1.0, 2], [], []) == [1, 2]
    for desired, old, new in [
        ([], [], []),
        ([math.nan], [], []),
        ([1.0], [[1.0, 2]], []),
        ([1.0], [[1.0]], [[1.0]]),
    ]:
        with pytest.raises(ValueError):
            op.duet_project(desired, old, new)


def test_policy_legal_feedback_and_controller_controls():
    """REQ-VICTRIS-POLICY-9889: legal deterministic actions precede feedback."""
    policy, other = op.Policy(), op.Policy()
    with pytest.raises(ValueError):
        policy.observe(0.5)
    for fixture in runner.eb.synthetic_tactical_observations():
        obs = fixture["obs"]
        turn = policy.decide(obs, {})
        assert turn == other.decide(obs, {})
        assert turn in runner.eb.generate_candidate_turns(runner.eb.sanitize_observation(obs))
        assert policy.trace[-1]["claims"]
        with pytest.raises(ValueError):
            policy.decide(obs, {})
        with pytest.raises(ValueError):
            policy.observe(math.nan)
        policy.observe(0.8)
        other.observe(0.8)
    assert policy.weights[0] == 0 and policy.weights[1] != 0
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


def test_authenticated_archive_36_generation_elo(work):
    """REQ-VICTRIS-ELO-9889: genuine prior utilities, disjoint synthetic blocks."""
    data = work["deterministic_work"]
    assert data["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert data["archive_versions"][0] == "v1_exp9258"
    assert data["archive_versions"][-1] == "v36_exp9889"
    assert len(set(data["archive_versions"])) == 36
    elo = data["conformal_elo_summary"]
    assert len(elo["matchups"]) == 630 and len(elo["ratings"]) == 36
    assert elo["calibration_seed"] != elo["evaluation_seed"]
    assert (
        len({r["case_id"] for r in elo["calibration_traces"] + elo["evaluation_traces"]}) == 36 * 95
    )
    assert elo["passed"] and work["heldout_matches_played"] == 0
    assert work["direct_importers"] == []
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[1.0]])


def test_prior_ast_and_coverage(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9889-QUALIFY: reject unauthenticated archives and gaps."""
    p = tmp_path / runner.PRIOR_PATH
    p.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    p.write_bytes((ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 35
    p.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(p))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    p = tmp_path / "tests/python/test_unrelated.py"
    p.parent.mkdir(parents=True)
    p.write_text("from carnot.reporting import victris_cfc_citeguard_duet_9889\n")
    assert runner.importers(tmp_path) == ["tests/python/test_unrelated.py"]
    p.write_text("# victris_cfc_citeguard_duet_9889\n")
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
    """SCENARIO-VICTRIS-9889-QUALIFY: health is evidence, never a readiness gate."""
    cov = dict(percent=100.0, missing=[], excluded=[], files_present=True)
    health = dict(
        ran=[], passed=[], failed=["old"], timeouts=["old"], wall_time_s=2, affects_gate=False
    )
    checks = good_checks(work)
    artifact = runner.build(work, checks, cov, health)
    assert artifact["milestone"] == "2026.12.835"
    assert artifact["generation_count"] == 36
    assert artifact["task_id"] == "exp9889-victris-cfc-citeguard-duet"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9889
    assert artifact["victris_v36_ready_score"] == 1
    assert artifact["verdict_class"] == "null"
    assert artifact["honest_verdict"] == "complete_null_victris_v36_cfc_citeguard_duet"
    assert artifact["random_seed"] == 9889
    assert artifact["inference_substrate"] == "no_model_load_victris_v36"
    assert artifact["inference_substrate_class"] == "no_model_load"
    assert artifact["MODEL_SPECS"] == [] and artifact["generated_tokens"] == 0
    assert artifact["target_model"] == "not_applicable_no_model_load"
    assert artifact["verifier_is_oracle"] is False
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert not artifact["arena_strength_established"] and artifact["heldout_matches_played"] == 0
    assert runner.build(work, [], cov, health)["victris_v36_ready_score"] == 0
    assert (
        runner.build({**work, "max_tick_ms": 1000.01}, checks, cov, health)[
            "victris_v36_ready_score"
        ]
        == 0
    )
    assert (
        runner.build({**work, "max_tick_ms": 1000.0}, checks, cov, health)[
            "victris_v36_ready_score"
        ]
        == 1
    )
    assert (
        runner.build(work, checks, {**cov, "percent": 99}, health)["victris_v36_ready_score"] == 0
    )
    assert (
        runner.build({**work, "external_1000ms_budget_passed": False}, checks, cov, health)[
            "victris_v36_ready_score"
        ]
        == 0
    )
    assert (
        runner.build({**work, "arena_sim_installed": True}, checks, cov, health)["verdict_class"]
        == "null"
    )
    bad = [{"path": str(tmp_path / "absent"), "sha256": "bad"}]
    assert (
        runner.build({**work, "source_hashes": bad}, checks, cov, health)["victris_v36_ready_score"]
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
    assert runner.build(consumers, checks, cov, health)["victris_v36_ready_score"] == 0


def test_main_publication_and_failures(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9889-QUALIFY: real gate reduction, CLI and bounded health."""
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
    assert artifact["milestone"] == "2026.12.835"
    assert artifact["generation_count"] == 36
    assert artifact["task_id"] == "exp9889-victris-cfc-citeguard-duet"
    assert type(artifact["experiment_id"]) is int and artifact["experiment_id"] == 9889
    assert artifact["victris_v36_ready_score"] == 1
    assert artifact["health_run"]["failed"] and artifact["health_run"]["timeouts"]
    assert artifact["runner_identity"]["pid"] > 0
    assert artifact["started_at_utc"] < artifact["ended_at_utc"]
    assert sum(artifact["phase_timings_s"].values()) == pytest.approx(artifact["duration_s"])
    spans = artifact["phase_monotonic_spans"]
    assert all(a["end_s"] == b["start_s"] for a, b in zip(spans, spans[1:]))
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
    """SCENARIO-VICTRIS-9889-QUALIFY: real CLI replay follows E2E-018/021 custody."""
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
