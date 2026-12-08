"""REQ-VICTRIS-9968-1 through REQ-VICTRIS-9968-9: current milestone evidence."""

import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

import experiment_9968_v841_victris_counterfactual_cgm_ebr as runner
from carnot.victris import victris_counterfactual_cgm_ebr_9968 as op
from carnot.victris.energy_bot import generate_candidate_turns, sanitize_observation
from carnot.victris.energy_bot import synthetic_tactical_observations


def test_counterfactual_unbiased_and_dr_robustness():
    """REQ-VICTRIS-9968-2: exact selection-law expectations remove logging bias."""
    for loss in (0.0, 1.0):
        p, prediction = 0.25, 0.3
        selected = op.CounterfactualOCP.signals(True, loss, p, prediction)
        omitted = op.CounterfactualOCP.signals(False, None, p, prediction)
        assert [p * a + (1 - p) * b for a, b in zip(selected, omitted)] == pytest.approx(
            [loss, loss]
        )
    # A correct outcome mean preserves DR expectation even with wrong propensity.
    observed = op.CounterfactualOCP.signals(True, 0.4, 0.7, 0.4)
    omitted = op.CounterfactualOCP.signals(False, None, 0.7, 0.4)
    assert 0.2 * observed[1] + 0.8 * omitted[1] == pytest.approx(0.4)
    c = op.CounterfactualOCP()
    assert c.update(True, 1.0, 0.2, 0.3)["dr_signal"] > 1
    c.update(False, None, 0.2, 0.3)
    assert 0 <= c.ipw_threshold <= 1 and 0 <= c.dr_threshold <= 1
    for args in [
        (True, None, 0.2, 0.3),
        (True, 2, 0.2, 0.3),
        (False, None, 0, 0.3),
        (False, None, 1.1, 0.3),
        (False, None, math.nan, 0.3),
        (False, None, 0.5, -1),
    ]:
        with pytest.raises(ValueError):
            c.update(*args)


def test_cgm_distributional_energy_and_intrinsic_stopping():
    """REQ-VICTRIS-9968-3/4: separate evidence, penalties, learning and stopping."""
    assert op.cgm_arbitrate([2, 0], [0, 0], 0, 1)["choice"] == 0
    assert op.cgm_arbitrate([0, 2], [0, 0], 0, 1)["choice"] == 1
    assert op.cgm_arbitrate([0, 0], [0, 0], 0, 1)["margin"] == 0
    for args in [([], [], 0, 0), ([0], [0, 1], 0, 0), ([math.nan], [0], 0, 0), ([0], [0], 2, 0)]:
        with pytest.raises(ValueError):
            op.cgm_arbitrate(*args)
    energy = op.DistributionalEnergy()
    x = [1.0, 0.2, 0.8]
    before = energy.evaluate(x, 0.0)
    after = energy.evaluate(x, 2.0)
    assert after["total"] - before["total"] == pytest.approx(2)
    assert before["spread"] > 0
    energy.update(x, 0.0)
    assert energy.evaluate(x, 0.0)["quality_mean"] < before["quality_mean"]
    for x_bad, penalty in [([], 0), ([1, 2, math.nan], 0), (x, -1)]:
        with pytest.raises(ValueError):
            energy.evaluate(x_bad, penalty)
    with pytest.raises(ValueError):
        energy.update(x, math.inf)
    stopped = op.intrinsic_stop(0.3)
    assert stopped["reason"] == "gradient_norm" and stopped["gradient_norm"] <= 1e-4
    assert all(b <= a for a, b in zip(stopped["energies"], stopped["energies"][1:]))
    assert op.intrinsic_stop(0.3, cap=1)["reason"] == "iteration_cap"
    for kwargs in [dict(center=math.nan), dict(center=0, cap=0), dict(center=0, tolerance=-1)]:
        with pytest.raises(ValueError):
            op.intrinsic_stop(**kwargs)


def test_policy_release_legal_turns_and_budget(monkeypatch):
    """REQ-VICTRIS-9968-5: no feedback leakage; only the external budget gates time."""
    p = op.Policy()
    with pytest.raises(ValueError, match="pending"):
        p.observe(None)
    for fixture in synthetic_tactical_observations():
        before = copy.deepcopy(p.energy.weights)
        turn = p.decide(fixture["obs"], {})
        assert turn in generate_candidate_turns(sanitize_observation(fixture["obs"]))
        assert p.energy.weights == before
        with pytest.raises(ValueError, match="pending"):
            p.decide(fixture["obs"], {})
        thresholds = (p.ocp.ipw_threshold, p.ocp.dr_threshold)
        with pytest.raises(ValueError, match="feedback"):
            p.observe(2)
        assert (p.ocp.ipw_threshold, p.ocp.dr_threshold) == thresholds
        assert p.energy.weights == before
        p.observe(None)
        assert p.energy.weights == before
        p.decide(fixture["obs"], {})
        p.observe(1)
    assert all(row["tick_ms"] <= 1000 for row in p.trace)
    clock = iter([0.0, 1.001])
    monkeypatch.setattr(op.time, "perf_counter", lambda: next(clock))
    with pytest.raises(TimeoutError, match="1000"):
        op.Policy().decide(synthetic_tactical_observations()[0]["obs"], {})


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


def test_verifier_four_severities_and_inconsistent_counts(tmp_path):
    """SCENARIO-VICTRIS-9968-2: one predicate applies to every severity branch."""
    path = tmp_path / "verifier.json"
    receipt = dict(log=dict(path=str(path)), exit_code=0, timed_out=False)
    for severity, flags, passed in [
        (-1, [], True),
        (0, [dict(severity="info")], True),
        (1, [dict(severity="warning")], False),
        (2, [dict(severity="critical")], False),
    ]:
        path.write_text(
            json.dumps(dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
        )
        assert runner.verifier_check(receipt)["passed"] is passed
        assert runner.verifier_check({**receipt, "exit_code": 1})["passed"] is passed
    for report in [
        dict(loaded=False),
        dict(loaded=True, max_severity=0, flags=[], warning_count=1),
        dict(loaded=True, max_severity=0, flags=[], critical_count=1),
        dict(loaded=True, max_severity=0, flags=[dict(severity="warning")]),
    ]:
        path.write_text(json.dumps(dict(reports=[report])))
        assert not runner.verifier_check(receipt)["passed"]
    for blob in [[], {"reports": []}, {"reports": [None]}, {"reports": [{}]}]:
        path.write_text(json.dumps(blob))
        assert not runner.verifier_check(receipt)["passed"]
    path.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))
    assert not runner.verifier_check({**receipt, "exit_code": 2})["passed"]
    assert not runner.verifier_check({**receipt, "timed_out": True})["passed"]
    path.write_text("bad json")
    assert not runner.verifier_check(receipt)["passed"]
    path.unlink()
    assert not runner.verifier_check(receipt)["passed"]


def test_identity_offline_boundary_and_gates(work):
    """REQ-VICTRIS-9968-6/7/8/9: old health and old readiness cannot influence gates."""
    health = dict(failed=["historical failure"], timeouts=["historical timeout"])
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.841"
    assert a["task_id"] == "exp9968-victris-counterfactual-cgm-ebr"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9968
    assert a["victris_v42_ready_score"] == 1 and a["verdict_class"] == "null"
    assert not a["arena_strength_established"] and a["heldout_matches_played"] == 0
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["MODEL_SPECS"] == [] and not a["verifier_is_oracle"]
    assert a["inference_substrate_class"] == "no_model_load"
    assert a["target_model"] == "not_applicable_no_model_load"
    assert len(a["rows"]) == len(a["per_unit_rows"]) == 42
    assert a["archive_versions"][-1] == "v42_exp9968"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    elo = a["conformal_elo_summary"]
    assert len(elo["matchups"]) == 861 and elo["calibration_seed"] != elo["evaluation_seed"]
    assert all(r["interval_lower"] <= r["elo"] <= r["interval_upper"] for r in a["rows"])
    assert runner.build(work, [], coverage(), health)["victris_v42_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v42_ready_score"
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
                "victris_v42_ready_score"
            ]
            == 0
        )
    assert (
        runner.build({**work, "max_tick_ms": 1000.0}, checks(work), coverage(), health)[
            "victris_v42_ready_score"
        ]
        == 1
    )
    assert (
        runner.build({**work, "arena_sim_installed": True}, checks(work), coverage(), health)[
            "verdict_class"
        ]
        == "null"
    )
    for versions, values in [(["x"], [[0.1]]), ([str(i) for i in range(42)], [[math.nan]] * 42)]:
        with pytest.raises(ValueError):
            op.conformal_elo(versions, values)


def test_authentication_ast_importers_and_coverage(tmp_path, monkeypatch):
    """REQ-VICTRIS-9968-1/7: authenticated history and AST-discovered consumers."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    path = tmp_path / runner.PRIOR_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes((runner.ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 41
    path.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(path))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    path = tmp_path / "tests/python/test_consumer.py"
    path.parent.mkdir(parents=True)
    path.write_text("from carnot.victris import victris_counterfactual_cgm_ebr_9968\n")
    assert runner.importers(tmp_path) == ["tests/python/test_consumer.py"]
    path.write_text("# victris_counterfactual_cgm_ebr_9968\n")
    assert runner.importers(tmp_path) == []
    assert not runner.coverage_summary(tmp_path / "absent")["files_present"]
    runner.atomic_json(
        path,
        dict(
            files={
                p: dict(
                    missing_lines=[],
                    excluded_lines=[],
                    summary=dict(num_statements=10, covered_lines=10),
                )
                for p in runner.OWNED
            }
        ),
    )
    assert runner.coverage_summary(path) == coverage()


def test_replay_tampering(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9968-3: reductions cannot be laundered through a checksum."""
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
        ({**a, "target_model": "fabricated"}, "artifact"),
    ]:
        runner.atomic_json(path, blob)
        with pytest.raises(ValueError, match=error):
            runner.replay(path)


def test_main_orchestration(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9968-4: all gates precede health; health cannot veto null."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda: work)
    failed_gate, failed_health = False, True
    seen = []

    def command(command, name, raw, timeout=300, cwd=None):
        seen.append(name)
        if name == "owned_pytest":
            runner.atomic_json(
                raw / "coverage.json",
                dict(
                    files={
                        p: dict(
                            missing_lines=[],
                            excluded_lines=[],
                            summary=dict(num_statements=10, covered_lines=10),
                        )
                        for p in runner.OWNED
                    }
                ),
            )
        if name == "health_python":
            assert all(n in seen for n in runner.CHECKS) and timeout <= 600
        path = raw / f"{name}.log"
        path.write_text(
            json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]))
            if name == "adversarial"
            else "FAILED old::case\nERROR old::other\n"
            if failed_health
            else "ok\n"
        )
        return dict(
            name=name,
            command=command,
            exit_code=int(
                (name.startswith("health") and failed_health) or (name == "ruff" and failed_gate)
            ),
            timed_out=name.startswith("health") and failed_health,
            wall_time_s=0.01,
            log=runner.reference(path),
        )

    monkeypatch.setattr(runner, "run_command", command)
    assert runner.main(["--date", "20261208"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    a = json.loads(path.read_bytes())
    assert a["milestone"] == "2026.12.841" and a["experiment_id"] == 9968
    assert a["task_id"] == "exp9968-victris-counterfactual-cgm-ebr"
    assert a["health_run"]["failed"] and a["health_run"]["timeouts"]
    spans = a["phase_monotonic_spans"]
    assert spans[0]["start_s"] == a["runner_identity"]["monotonic_start_s"]
    assert all(x["end_s"] == y["start_s"] for x, y in zip(spans, spans[1:]))
    assert sum(a["phase_timings_s"].values()) == pytest.approx(a["duration_s"])
    assert runner.replay(path)
    failed_health = False
    assert runner.main([]) == 0
    failed_gate = True
    assert runner.main([]) == 1
    with pytest.raises(ValueError):
        runner.main(["--date", "bad"])
    runner.atomic_json(tmp_path / "work.json", work)
    assert runner.main(["--replay", str(tmp_path / "work.json")]) == 0


def test_real_cli_replay(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9968-3: real entrypoint and replay from a foreign cwd."""
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    cli = runner.ROOT / runner.OWNED[1]
    monkeypatch.setattr(sys, "argv", [str(cli), "--replay", str(path)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(cli), run_name="__main__")
    assert result.value.code == 0
    receipt = runner.run_command(
        [sys.executable, str(cli), "--replay", str(path)], "cold", tmp_path, cwd=Path("/tmp")
    )
    assert receipt["exit_code"] == 0
