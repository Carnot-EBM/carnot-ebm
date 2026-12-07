"""REQ-VICTRIS-9915-1 through REQ-VICTRIS-9915-10: v38 owned qualification."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

import experiment_9915_v837_victris_dscp_bcea_kancl as runner
from carnot.victris import victris_dscp_bcea_kancl_9915 as op


def test_dscp_weighted_quantile_and_input_boundaries():
    """SCENARIO-VICTRIS-9915-1: covariate proximity changes finite quantiles."""
    near = op.dscp([0.1] * 30 + [0.9] * 30, [0.0] * 30 + [1.0] * 30, 0.0)
    far = op.dscp([0.1] * 30 + [0.9] * 30, [0.0] * 30 + [1.0] * 30, 1.0)
    assert near["threshold"] < far["threshold"]
    assert near["weights"][0] > near["weights"][-1]
    assert op.weighted_quantile([0.2], [1.0], 0.01) == 1.0
    assert op.weighted_quantile([0.2] * 39, [1.0] * 39, 0.1) == 0.2
    for scores, weights, alpha in [
        ([], [], 0.1),
        ([0.1], [], 0.1),
        ([math.nan], [1], 0.1),
        ([0.1], [-1], 0.1),
        ([0.1], [math.inf], 0.1),
        ([0.1], [1], 0),
        ([0.1], [0], 0.1),
    ]:
        with pytest.raises(ValueError):
            op.weighted_quantile(scores, weights, alpha)
    for scores, covariates, target in [
        ([0.1], [], 0.0),
        ([0.1], [math.nan], 0.0),
        ([0.1], [0], 2.0),
    ]:
        with pytest.raises(ValueError):
            op.dscp(scores, covariates, target)


def test_confidence_pool_trusted_mass():
    """REQ-VICTRIS-9915-4: auxiliary mass is capped and zero trust is inert."""
    trusted = [0.3] * 39
    a = op.confidence_pool(trusted, [1.0] * 100, [0.0] * 100)
    assert a["threshold"] == 0.3 and a["auxiliary_mass"] == 0
    b = op.confidence_pool(trusted, [0.8] * 100, [1.0] * 100)
    assert b["auxiliary_mass"] <= len(trusted) + 1e-12
    assert b["threshold"] >= a["threshold"]
    for trusted, aux, confidence in [
        ([], [], []),
        ([0.1], [0.2], []),
        ([0.1], [math.nan], [0.5]),
        ([0.1], [0.2], [1.1]),
    ]:
        with pytest.raises(ValueError):
            op.confidence_pool(trusted, aux, confidence)


def test_bcea_three_way_post_acquisition():
    """SCENARIO-VICTRIS-9915-2: acquisition spends budget before recalibration."""
    b = op.EvidenceBudget(1)
    assert b.decide(0.1, 0.2) == "accept"
    assert b.decide(0.5, 0.2) == "acquire-evidence"
    assert b.remaining == 0 and b.spent == 1
    assert b.finish(0.3, 0.2) == "abstain"
    assert b.finish(0.1, 0.2) == "accept"
    assert b.decide(0.5, 0.2) == "abstain"
    for budget in [-1, 1.5, True]:
        with pytest.raises(ValueError):
            op.EvidenceBudget(budget)
    for risk, threshold in [(math.nan, 0.2), (0.2, math.inf), (-1, 0.2)]:
        with pytest.raises(ValueError):
            b.decide(risk, threshold)
        with pytest.raises(ValueError):
            b.finish(risk, threshold)


def test_kancl_local_gradients_and_anchors():
    """SCENARIO-VICTRIS-9915-3: support masking and importance preserve memory."""
    h = op.KnotGuard()
    old = [h.score(x) for x in [0, 0.25, 0.5]]
    for _ in range(10):
        h.update(0.9, 0.4)
    assert h.score(0.9) > 0 and h.importance[4] > 0
    assert [h.score(x) for x in [0, 0.25, 0.5]] == old
    assert h.penalty() > 0
    assert sum(h.basis(0.6)) == pytest.approx(1)
    h.update(0.1, 0.3)
    assert [h.score(x) for x in [0, 0.25, 0.5]] == old
    for value in [math.nan, -1.1, 1.1]:
        with pytest.raises(ValueError):
            h.score(value)
        with pytest.raises(ValueError):
            h.update(0.9, value)


def test_policy_legal_feedback_order_and_all_routes():
    """REQ-VICTRIS-9915-6: four controllers govern legal released-feedback ticks."""
    p = op.Policy()
    with pytest.raises(ValueError):
        p.observe(0.5)
    for f in runner.eb.synthetic_tactical_observations():
        turn = p.decide(f["obs"], {})
        assert turn in runner.eb.generate_candidate_turns(runner.eb.sanitize_observation(f["obs"]))
        with pytest.raises(ValueError):
            p.decide(f["obs"], {})
        with pytest.raises(ValueError):
            p.observe(math.nan)
        p.observe(0.8)
    assert p.trace and all(r["passed"] for r in op.controller_checks())
    assert p.head.weights[3] != 0
    for threshold, budget in [(1.0, 1), (0.0, 1), (0.0, 0)]:
        p = op.Policy()
        p.calibration = [threshold] * 39
        p.post_calibration = [threshold] * 39
        p.evidence = op.EvidenceBudget(budget)
        p.decide(runner.eb.synthetic_tactical_observations()[0]["obs"], {})
        p.observe(0.5)
    with pytest.raises(ValueError):
        op.conformal_elo(["x"] * 38, [[0.1]] * 38)


@pytest.fixture(scope="module")
def work():
    return runner.measure()


def checks(work):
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


def coverage():
    return dict(percent=100.0, missing=[], excluded=[], files_present=True)


def test_artifact_identity_and_gate_isolation(work):
    """REQ-VICTRIS-9915-8: exact identity is tested before canonical publication."""
    health = dict(
        ran=[], passed=[], failed=["legacy"], timeouts=["legacy"], wall_time_s=1, affects_gate=False
    )
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.837"
    assert a["task_id"] == "exp9915-victris-dscp-bcea-kancl"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9915
    assert a["victris_v38_ready_score"] == 1
    assert a["honest_verdict"] == "complete_null_victris_v38_dscp_bcea_kancl"
    assert a["verdict_class"] == "null" and a["heldout_matches_played"] == 0
    assert a["generation_count"] == len(a["rows"]) == len(a["per_unit_rows"]) == 38
    assert a["archive_versions"][-1] == "v38_exp9915"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["MODEL_SPECS"] == [] and a["generated_tokens"] == 0
    assert len(a["conformal_elo_summary"]["matchups"]) == 703
    assert (
        a["conformal_elo_summary"]["calibration_seed"]
        != a["conformal_elo_summary"]["evaluation_seed"]
    )
    assert runner.build(work, [], coverage(), health)["victris_v38_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v38_ready_score"
        ]
        == 0
    )
    for change in [
        {"max_tick_ms": 1000.01},
        {"external_1000ms_budget_passed": False},
        {"source_hashes": [{"path": "/absent", "sha256": "bad"}]},
        {"direct_importers": ["tests/python/absent.py"]},
    ]:
        assert (
            runner.build({**work, **change}, checks(work), coverage(), health)[
                "victris_v38_ready_score"
            ]
            == 0
        )
    assert (
        runner.build({**work, "max_tick_ms": 1000.0}, checks(work), coverage(), health)[
            "victris_v38_ready_score"
        ]
        == 1
    )
    assert (
        runner.build({**work, "arena_sim_installed": True}, checks(work), coverage(), health)[
            "verdict_class"
        ]
        == "null"
    )
    bad = copy.deepcopy(work)
    bad["deterministic_work"]["controller_rows"][0]["passed"] = False
    assert runner.build(bad, checks(work), coverage(), health)["victris_v38_ready_score"] == 0
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[0.1]])


def test_authentication_importers_and_coverage(tmp_path, monkeypatch):
    """REQ-VICTRIS-9915-1/7: missing bytes and non-test consumers fail closed."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    p = tmp_path / runner.PRIOR_PATH
    p.parent.mkdir(parents=True)
    p.write_bytes((runner.ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 37
    p.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(p))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    p = tmp_path / "tests/python/test_other.py"
    p.parent.mkdir(parents=True)
    p.write_text("from carnot.victris import victris_dscp_bcea_kancl_9915\n")
    assert runner.importers(tmp_path) == ["tests/python/test_other.py"]
    p.write_text("# victris_dscp_bcea_kancl_9915\n")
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


def test_replay_rejects_work_sources_and_reductions(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9915-4: a matching checksum cannot hide altered aggregates."""
    monkeypatch.setattr(runner, "measure", lambda: work)
    path = tmp_path / "work.json"
    a = runner.build(work, checks(work), coverage(), {})
    for blob in [work, a]:
        runner.atomic_json(path, blob)
        assert runner.replay(path)
    for blob, error in [
        ({**work, "reproducibility_checksum": "bad"}, "work"),
        ({**work, "source_hashes": [{"path": "/absent", "sha256": "bad"}]}, "source"),
        ({**a, "milestone": "bad"}, "artifact"),
        ({**a, "per_unit_rows": []}, "artifact"),
    ]:
        runner.atomic_json(path, blob)
        with pytest.raises(ValueError, match=error):
            runner.replay(path)
    runner.atomic_json(path, {**a, "work_sidecar": {"path": "/absent", "sha256": "bad"}})
    with pytest.raises(ValueError, match="sidecar"):
        runner.replay(path)


def test_main_publication_and_failures(work, tmp_path, monkeypatch):
    """REQ-VICTRIS-9915-9: bounded health cannot overturn current-code gates."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda: work)
    failed_gate, failed_health = False, True

    def command(command, name, raw, timeout=300, cwd=None):
        if name == "owned_pytest":
            config = (raw / "coverage.ini").read_text()
            assert all("*/" + Path(p).name in config for p in runner.OWNED)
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
    assert runner.main(["--date", "20261207"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    a = json.loads(path.read_bytes())
    assert a["milestone"] == "2026.12.837"
    assert a["task_id"] == "exp9915-victris-dscp-bcea-kancl"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9915
    assert a["victris_v38_ready_score"] == 1
    assert a["health_run"]["failed"] and a["health_run"]["timeouts"]
    assert a["started_at_utc"] < a["ended_at_utc"]
    assert sum(a["phase_timings_s"].values()) == pytest.approx(a["duration_s"])
    spans = a["phase_monotonic_spans"]
    assert all(x["end_s"] == y["start_s"] for x, y in zip(spans, spans[1:]))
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


def test_actual_cli_cold_replay(work, tmp_path, monkeypatch):
    """REQ-VICTRIS-9915-9: execute the CLI entrypoint and a foreign-CWD child."""
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    cli = runner.ROOT / runner.OWNED[1]
    monkeypatch.setattr(sys, "argv", [str(cli), "--replay", str(path)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(cli), run_name="__main__")
    assert result.value.code == 0
    receipt = runner.run_command(
        [sys.executable, "-u", str(cli), "--replay", str(path)], "cold", tmp_path, cwd=Path("/tmp")
    )
    assert receipt["exit_code"] == 0
