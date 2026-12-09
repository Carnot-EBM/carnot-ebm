"""REQ-VICTRIS-10007-1 through REQ-VICTRIS-10007-9: current owned evidence."""

import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

import experiment_10007_v844_victris_config_shift_cram_msm as runner
from carnot.reporting import victris_config_shift_cram_msm_10007 as op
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
    """SCENARIO-VICTRIS-10007-VERIFIER: counts and flags must both be clean."""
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
        receipt["exit_code"] = int(bool(flags))
        assert runner.verifier_check(receipt)["passed"] is passed
    receipt["exit_code"] = 0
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


def test_identity_offline_boundary_45_generations_and_current_gates(work):
    """REQ-VICTRIS-10007-6/7/8/9: history and health are never acceptance gates."""
    health = dict(failed=["historical failure"], timeouts=["historical timeout"])
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.844"
    assert a["task_id"] == "exp10007-victris-config-shift-cram-msm"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 10007
    assert a["victris_v45_ready_score"] == 1 and a["verdict_class"] == "null"
    assert type(a["random_seed"]) is int and a["random_seed"] == 10007
    assert a["reproducibility_checksum"] == "sha256:" + digest(a["deterministic_work"])
    assert len(a["reproducibility_checksum"]) == 71
    assert a["honest_verdict"] == "complete_null_victris_v45_config_shift_cram_msm"
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert not a["arena_strength_established"] and a["heldout_matches_played"] == 0
    assert a["MODEL_SPECS"] == [] and not a["verifier_is_oracle"]
    assert a["target_model"] == "not_applicable_no_model_load"
    assert a["inference_substrate_class"] == "no_model_load"
    assert len(a["rows"]) == len(a["per_unit_rows"]) == 45
    assert a["archive_versions"][-1] == "v45_exp10007"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    elo = a["conformal_elo_summary"]
    assert len(elo["matchups"]) == 990 and elo["calibration_seed"] != elo["evaluation_seed"]
    assert all(r["interval_lower"] <= r["elo"] <= r["interval_upper"] for r in a["rows"])
    for name in (
        "config_shift_recalibration_summary",
        "multi_agent_score_shift_summary",
        "cram_energy_bound_summary",
        "tract_invariance_summary",
    ):
        assert a[name]["trace"]
    assert runner.build(work, [], coverage(), health)["victris_v45_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v45_ready_score"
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
                "victris_v45_ready_score"
            ]
            == 0
        )
    assert (
        runner.build({**work, "max_tick_ms": 1000.0}, checks(work), coverage(), health)[
            "victris_v45_ready_score"
        ]
        == 0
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
    """REQ-VICTRIS-10007-1/7: import inventory comes from executable AST nodes."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    path = tmp_path / runner.PRIOR_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes((runner.ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 44
    path.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", sha(path))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    path = tmp_path / "tests/python/test_consumer.py"
    path.parent.mkdir(parents=True)
    path.write_text("from carnot.victris import victris_config_shift_cram_msm_10007\n")
    assert runner.importers(tmp_path) == ["tests/python/test_consumer.py"]
    path.write_text("# victris_config_shift_cram_msm_10007\n")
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
    """SCENARIO-VICTRIS-10007-REPLAY: checksums never replace recomputation."""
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
    """SCENARIO-VICTRIS-10007-HEALTH: all phase clocks cover runner entry."""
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
    assert a["milestone"] == "2026.12.844" and a["experiment_id"] == 10007
    assert a["task_id"] == "exp10007-victris-config-shift-cram-msm"
    assert a["victris_v45_ready_score"] == 1 and a["verdict_class"] == "null"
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
    """SCENARIO-VICTRIS-10007-REPLAY: the actual CLI runs from a foreign cwd."""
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


def test_configuration_quantiles_fragility_shift_and_bounded_memory():
    """REQ-VICTRIS-10007-2: calibration remains finite and names configuration changes."""
    c = op.ConfigShiftCalibration()
    config = ("cpu", 4, 1.0)
    base = c.predict(c.reference, config)
    assert base["shift_distance"] == 0 and base["threshold"] == 0.35
    shifted = c.predict([0.9] * 8, ("compact", 8, 2.0))
    assert shifted["config_changed"]
    assert shifted["shift_distance"] == 1 and shifted["threshold"] == 1
    assert shifted["coverage_lower_bound_diagnostic"] == 0
    assert not shifted["coverage_validity_established"]
    assert c.buffers == {}
    c.observe(config, 0.2)
    assert c.predict([0.2], config)["quantiles"][-1] == 1.0
    for i in range(40):
        c.observe(config, (i % 10) / 10)
    assert len(c.buffers[config]) == 32
    for horizon in range(1, 9):
        c.observe(("compact", horizon, 1.0), 0.3)
    assert len(c.buffers) == 8 and config not in c.buffers
    assert op.quantile([]) == 1
    for scores in ([], [math.nan], [-1], [1.1], [0.1] * 65):
        with pytest.raises(ValueError):
            c.predict(scores, config)
    for invalid in (("gpu", 4, 1.0), ("cpu", 0, 1.0), ("cpu", True, 1.0), ("cpu", 4, math.inf)):
        with pytest.raises(ValueError):
            c.predict([0.1], invalid)
        with pytest.raises(ValueError):
            c.observe(invalid, 0.1)
    with pytest.raises(ValueError):
        c.observe(config, math.nan)


def test_peer_only_shift_tightens_risk_on_unchanged_tasks():
    """REQ-VICTRIS-10007-3: peer influence can shift scores without task drift."""
    guard = op.MultiAgentScoreShiftGuard()
    solo = [0.1, 0.2, 0.3]
    clean = guard.evaluate(solo, solo)
    shifted = guard.evaluate(solo, [0.7, 0.8, 0.9])
    assert clean["risk_threshold"] == 0.8 and not clean["triggered"]
    assert shifted["triggered"] and shifted["task_distribution_stationary"]
    assert shifted["risk_threshold"] < clean["risk_threshold"]
    assert shifted["adjusted_scores"] == pytest.approx([0.7, 0.8, 0.9])
    assert not guard.evaluate(solo, solo, task_shift=0.2)["task_distribution_stationary"]
    for args in ((solo, [0.2]), (solo, [math.nan] * 3), (solo, solo, -1)):
        with pytest.raises(ValueError):
            guard.evaluate(*args)


def test_cram_constraint_preserving_recurrence_caps_and_pruning():
    """REQ-VICTRIS-10007-4: each recurrent step lowers energy within the feasible set."""
    energies, legal = [0.9, 0.7, 0.3, 0.1], [False, True, True, True]
    short = op.cram_descent(energies, legal, 1)
    full = op.cram_descent(energies, legal, 8)
    assert short["index"] == 2 and full["index"] == 3
    assert short["steps"] == 1 and full["steps"] == 2
    assert full["pruned_n"] >= 1
    assert all(a > b for a, b in zip(full["energy_trace"], full["energy_trace"][1:]))
    assert all(legal[i] for i in full["index_trace"])
    assert full == op.cram_descent(energies, legal, 8)
    for args in (
        ([], [], 1),
        ([0.1], [False], 1),
        ([0.1], [True], 0),
        ([0.1], [True], 9),
        ([0.1], [], 1),
        ([0.1], [1], 1),
    ):
        with pytest.raises(ValueError):
            op.cram_descent(*args)


def test_tract_detects_surface_dependence_and_keeps_strategic_signal():
    """SCENARIO-VICTRIS-10007-CONTROLS: endpoint cues must not drive utility learning."""
    obs = synthetic_tactical_observations()[0]["obs"]
    turns = generate_candidate_turns(sanitize_observation(obs))[:3]
    p = op.Policy()
    guard = op.TractInvarianceGuard()
    assert guard.check(obs, turns, p.score)["stable"]
    bad = lambda o, t: 0.8 if o.get("surface_endpoint") else 0.2
    result = guard.check(obs, turns, bad)
    assert not result["stable"] and result["max_score_delta"] > 0
    changed = copy.deepcopy(obs)
    changed["self"]["hp"] = 100
    assert p.score(obs, turns[0]) != p.score(changed, turns[0])
    with pytest.raises(ValueError):
        guard.check(obs, [], p.score)


def test_policy_composition_legal_plans_feedback_and_external_budget(monkeypatch):
    """REQ-VICTRIS-10007-6: bounded controls act before labels, never invent missing ones."""
    p = op.Policy()
    with pytest.raises(ValueError):
        p.observe(None)
    for fixture in synthetic_tactical_observations():
        obs = fixture["obs"]
        turn = p.decide(
            obs, {"peer_bias": 0.4, "runtime": "compact", "horizon": 8, "temperature": 2.0}
        )
        assert turn in generate_candidate_turns(sanitize_observation(obs))
        assert 0 <= p.trace[-1]["tick_ms"] < 1000.0
        before = copy.deepcopy((p.penalties, p.calibration.buffers))
        with pytest.raises(ValueError):
            p.decide(obs, {})
        with pytest.raises(ValueError):
            p.observe(math.nan)
        p.observe(None)
        assert (p.penalties, p.calibration.buffers) == before
        p.decide(obs, {})
        p.observe(1.0)
        assert p.trace[-1]["learning_applied"]
    assert p.penalties and p.calibration.buffers
    obs = synthetic_tactical_observations()[0]["obs"]
    p = op.Policy()
    p.score = lambda o, t: 0.8 if o.get("surface_endpoint") else 0.2
    p.decide(obs, {})
    p.observe(1)
    assert not p.penalties and not p.calibration.buffers
    p = op.Policy()
    p.penalties = {str(i): 0.2 for i in range(64)}
    p.decide(obs, {})
    p.observe(0.5)
    assert len(p.penalties) == 64
    for hello in (
        {"peer_bias": math.nan},
        {"peer_bias": 2},
        {"temperature": 0},
        {"runtime": "gpu"},
    ):
        with pytest.raises(ValueError):
            p.decide(obs, hello)
    with pytest.raises(ValueError):
        p.score({**obs, "self": {**obs["self"], "hp": math.nan}}, {})
    clock = iter([0.0, 1.0])
    monkeypatch.setattr(op.time, "perf_counter", lambda: next(clock))
    with pytest.raises(TimeoutError, match="1000"):
        p.decide(obs, {})
    assert p.pending is None
