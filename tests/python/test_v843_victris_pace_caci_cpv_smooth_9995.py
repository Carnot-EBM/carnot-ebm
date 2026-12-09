"""REQ-VICTRIS-9995-1 through REQ-VICTRIS-9995-9: current owned evidence."""

import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

import experiment_9995_v843_victris_pace_caci_cpv_smooth as runner
from carnot.reporting import victris_pace_caci_cpv_smooth_9995 as op
from carnot.victris.energy_bot import generate_candidate_turns, sanitize_observation
from carnot.victris.energy_bot import synthetic_tactical_observations
from experiment_9811_v829_victris_scrc_ocpq_tecp import atomic_json, digest, reference, sha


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


def test_verifier_all_severity_branches_and_malformed_reports(tmp_path):
    """SCENARIO-VICTRIS-9995-VERIFIER: counts and flags must both be clean."""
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
    for blob in [
        [],
        {"reports": []},
        {"reports": [None]},
        {"reports": [{}]},
        dict(reports=[dict(loaded=True, max_severity=-1, flags=[])], warning_count=1),
    ]:
        path.write_text(json.dumps(blob))
        assert not runner.verifier_check(receipt)["passed"]
    path.write_text(json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])))
    assert not runner.verifier_check({**receipt, "exit_code": 2})["passed"]
    assert not runner.verifier_check({**receipt, "timed_out": True})["passed"]
    path.write_text("bad json")
    assert not runner.verifier_check(receipt)["passed"]
    path.unlink()
    assert not runner.verifier_check(receipt)["passed"]


def test_identity_offline_boundary_43_generations_and_current_gates(work):
    """REQ-VICTRIS-9995-6/7/8/9: history and health are never acceptance gates."""
    health = dict(failed=["historical failure"], timeouts=["historical timeout"])
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.843"
    assert a["task_id"] == "exp9995-victris-pace-caci-cpv-smooth"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9995
    assert a["victris_v44_ready_score"] == 1 and a["verdict_class"] == "null"
    assert isinstance(a["random_seed"], int) and a["random_seed"] == 9995
    assert a["reproducibility_checksum"].startswith("sha256:")
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert not a["arena_strength_established"] and a["heldout_matches_played"] == 0
    assert a["MODEL_SPECS"] == [] and not a["verifier_is_oracle"]
    assert a["target_model"] == "not_applicable_no_model_load"
    assert a["inference_substrate_class"] == "no_model_load"
    assert len(a["rows"]) == len(a["per_unit_rows"]) == 44
    assert a["archive_versions"][-1] == "v44_exp9995"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    elo = a["conformal_elo_summary"]
    assert len(elo["matchups"]) == 946 and elo["calibration_seed"] != elo["evaluation_seed"]
    assert all(r["interval_lower"] <= r["elo"] <= r["interval_upper"] for r in a["rows"])
    for name in (
        "pace_controller_summary",
        "cost_aware_aci_summary",
        "cpv_trajectory_summary",
        "smoothed_ct_summary",
    ):
        assert a[name]["trace"]
    assert runner.build(work, [], coverage(), health)["victris_v44_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v44_ready_score"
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
                "victris_v44_ready_score"
            ]
            == 0
        )
    assert (
        runner.build({**work, "max_tick_ms": 1000.0}, checks(work), coverage(), health)[
            "victris_v44_ready_score"
        ]
        == 1
    )
    assert (
        runner.build({**work, "arena_sim_installed": True}, checks(work), coverage(), health)[
            "verdict_class"
        ]
        == "null"
    )
    for versions, values in [(["x"], [[0.1]]), ([str(i) for i in range(43)], [[math.nan]] * 43)]:
        with pytest.raises(ValueError):
            op.conformal_elo(versions, values)


def test_authentication_ast_importers_and_owned_coverage(tmp_path, monkeypatch):
    """REQ-VICTRIS-9995-1/7: import inventory comes from executable AST nodes."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    path = tmp_path / runner.PRIOR_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes((runner.ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 43
    path.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", sha(path))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    path = tmp_path / "tests/python/test_consumer.py"
    path.parent.mkdir(parents=True)
    path.write_text("from carnot.victris import victris_pace_caci_cpv_smooth_9995\n")
    assert runner.importers(tmp_path) == ["tests/python/test_consumer.py"]
    path.write_text("# victris_pace_caci_cpv_smooth_9995\n")
    assert runner.importers(tmp_path) == []
    assert not runner.coverage_summary(tmp_path / "absent")["files_present"]
    atomic_json(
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
    atomic_json(path, dict(files={}))
    assert runner.coverage_summary(path)["percent"] == 0


def test_replay_rejects_rehashed_work_rows_identity_and_provenance(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9995-REPLAY: checksums never replace recomputation."""
    monkeypatch.setattr(runner, "measure", lambda: work)
    path = tmp_path / "work.json"
    a = runner.build(work, checks(work), coverage(), {})
    for blob in (work, a):
        atomic_json(path, blob)
        assert runner.replay(path)
    changed = copy.deepcopy(work)
    changed["deterministic_work"]["rows"][0]["elo"] += 1
    changed["reproducibility_checksum"] = "sha256:" + digest(changed["deterministic_work"])
    for blob, error in [
        (changed, "work"),
        ({**work, "reproducibility_checksum": "bad"}, "work"),
        ({**work, "source_hashes": [{"path": "/absent", "sha256": "bad"}]}, "source"),
        ({**a, "milestone": "bad"}, "artifact"),
        ({**a, "per_unit_rows": []}, "artifact"),
        ({**a, "target_model": "fabricated"}, "artifact"),
    ]:
        atomic_json(path, blob)
        with pytest.raises(ValueError, match=error):
            runner.replay(path)


def test_main_orders_all_gates_before_bounded_health(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9995-HEALTH: all phase clocks cover runner entry."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda prior=None: work)
    monkeypatch.setattr(runner, "load_prior", lambda: {})
    failed_gate, failed_health = False, True
    seen = []

    def command(command, name, raw, timeout=300, cwd=None):
        seen.append(name)
        if name == "owned_pytest":
            atomic_json(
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
        if name.startswith("health"):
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
            log=reference(path),
        )

    monkeypatch.setattr(runner, "run_command", command)
    assert runner.main(["--date", "20261209"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    a = json.loads(path.read_bytes())
    assert a["milestone"] == "2026.12.843" and a["experiment_id"] == 9995
    assert a["task_id"] == "exp9995-victris-pace-caci-cpv-smooth"
    assert a["victris_v44_ready_score"] == 1 and a["verdict_class"] == "null"
    assert a["health_run"]["failed"] and a["health_run"]["timeouts"]
    assert not a["health_run"]["affects_gate"]
    spans = a["phase_monotonic_spans"]
    assert [r["phase"] for r in spans] == [
        "launch",
        "input_load",
        "compute",
        "owned_gates",
        "cold_replay",
        "artifact_gates",
        "health_run",
        "publication",
    ]
    assert spans[0]["start_s"] == a["runner_identity"]["monotonic_start_s"]
    assert all(x["end_s"] == y["start_s"] for x, y in zip(spans, spans[1:]))
    assert sum(a["phase_timings_s"].values()) == pytest.approx(a["duration_s"])
    assert a["task_timestamps"]["wall_time_s"] == a["duration_s"]
    assert a["task_timestamps"]["started_at_utc"] and a["task_timestamps"]["ended_at_utc"]
    assert a["task_clock_reference"]["elapsed_clock"] == "time.monotonic"
    assert runner.replay(path)
    failed_health = False
    assert runner.main([]) == 0
    failed_gate = True
    assert runner.main([]) == 1
    with pytest.raises(ValueError):
        runner.main(["--date", "bad"])
    atomic_json(tmp_path / "work.json", work)
    assert runner.main(["--replay", str(tmp_path / "work.json")]) == 0


def test_real_entrypoint_cold_replay_outside_checkout(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9995-REPLAY: the actual CLI runs from a foreign cwd."""
    path = tmp_path / "work.json"
    atomic_json(path, work)
    cli = runner.ROOT / runner.OWNED[1]
    monkeypatch.setattr(sys, "argv", [str(cli), "--replay", str(path)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(cli), run_name="__main__")
    assert result.value.code == 0
    receipt = runner.run_command(
        [sys.executable, str(cli), "--replay", str(path)], "cold", tmp_path, cwd=Path("/tmp")
    )
    assert receipt["exit_code"] == 0


def test_pace_relative_mahalanobis_and_cost_aware_update():
    """REQ-VICTRIS-9995-2/3: shift precedes labels; severity affects future risk."""
    c = op.PACE()
    assert c.predict([0.0, 0.0])["shift_score"] == 0
    shifted = c.predict([1.0, 1.0])
    assert shifted["shift_score"] == pytest.approx(7.5)
    assert c.base_step < shifted["step_size"] < 2 * c.base_step
    assert c.predict([2.0, 2.0])["step_size"] > shifted["step_size"]
    for values in ([math.nan, 0], [1], [math.inf, 1]):
        with pytest.raises(ValueError):
            c.predict(values)
    with pytest.raises(ValueError):
        op.PACE(variance=[0, 1])
    low, high = op.CostAwareACI(), op.CostAwareACI()
    low.update(True, 0.2, 0.05)
    high.update(True, 1, 0.05)
    assert high.level < low.level
    before = high.level
    assert high.update(None, 1, 0.05)["released"] is False
    assert high.level == before
    assert high.update(False, 1, 0.05)["level"] > before
    assert high.update(True, 1, 100)["level"] == 0.01
    assert high.update(False, 0, 100)["level"] == 0.99
    for miss, severity, step in [(True, -1, 1), (True, math.nan, 1), (True, 1, -1)]:
        with pytest.raises(ValueError):
            high.update(miss, severity, step)


def test_trajectory_crc_ltt_and_tie_smoothing():
    """REQ-VICTRIS-9995-4/5: trajectory losses and tie blocks are explicit."""
    c = op.TrajectoryCRC()
    assert c.certify()["threshold"] is None
    for _ in range(160):
        c.observe([(0.1, False), (0.9, True)])
    result = c.certify()
    assert result["threshold"] == 0.5
    assert result["bounds"][0]["crc_bound"] == pytest.approx(1 / 161)
    assert result["bounds"][-1]["trajectory_losses"] == 160
    assert result["bounds"][0]["ltt_p_value"] <= 0.05 / 3
    assert result["training_n"] == 4 and result["calibration_n"] == 160
    before = copy.deepcopy(c.history)
    for trajectory in ([], [(math.nan, False)], [(0.2, 2)]):
        with pytest.raises(ValueError):
            c.observe(trajectory)
    assert c.history == before
    for samples, score in [([], 1), ([math.nan], 1), ([0], math.inf)]:
        if samples:
            with pytest.raises(ValueError):
                op.smoothed_p(samples, score, "block")
        else:
            assert op.smoothed_p(samples, score, "block") == 1
    p = op.smoothed_p([0.1, 0.1], 0.9, "block")
    assert 0 < p < 1 / 3
    assert p == op.smoothed_p([0.1, 0.1], 0.9, "block")
    assert op.smoothed_p([0.1, 0.1], 0.1, "block") > p
    assert p != op.smoothed_p([0.1, 0.1], 0.9, "other")


def test_policy_legal_prelabel_decisions_missing_feedback_and_budget(monkeypatch):
    """REQ-VICTRIS-9995-6: four controls affect legal decisions before labels."""
    p = op.Policy()
    with pytest.raises(ValueError):
        p.observe(None)
    for fixture in synthetic_tactical_observations():
        turn = p.decide(fixture["obs"], {})
        assert turn in generate_candidate_turns(sanitize_observation(fixture["obs"]))
        assert p.trace[-1]["tick_ms"] <= 1000
        before = copy.deepcopy((p.aci.level, p.cpv.history, p.calibration))
        with pytest.raises(ValueError):
            p.decide(fixture["obs"], {})
        with pytest.raises(ValueError):
            p.observe(math.nan)
        p.observe(None)
        assert (p.aci.level, p.cpv.history, p.calibration) == before
        p.decide(fixture["obs"], {})
        p.observe(1)
        assert p.trace[-1]["aci_update"]["released"]
    clock = iter([0.0, 1.001])
    monkeypatch.setattr(op.time, "perf_counter", lambda: next(clock))
    p = op.Policy()
    with pytest.raises(TimeoutError, match="1000"):
        p.decide(synthetic_tactical_observations()[0]["obs"], {})
    assert p.pending is None
