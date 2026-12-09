"""REQ-VICTRIS-10021-1 through REQ-VICTRIS-10021-9: current owned evidence."""

import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

import experiment_10021_v845_victris_ecrc_slice_model_shift as runner
from carnot.reporting import victris_ecrc_slice_model_shift_10021 as op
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
    """SCENARIO-VICTRIS-10021-VERIFIER: counts and flags must both be clean."""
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
        dict(loaded=True, max_severity=-1, flags={}),
        dict(loaded=True, max_severity=-1, flags=""),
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


def test_identity_offline_boundary_46_generations_and_current_gates(work):
    """REQ-VICTRIS-10021-6/7/8/9: history and health are never acceptance gates."""
    health = dict(failed=["historical failure"], timeouts=["historical timeout"])
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.845"
    assert a["task_id"] == "exp10021-victris-ecrc-slice-model-shift"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 10021
    assert a["victris_v46_ready_score"] == 1 and a["verdict_class"] == "null"
    assert type(a["random_seed"]) is int and a["random_seed"] == 10021
    assert a["reproducibility_checksum"] == "sha256:" + digest(a["deterministic_work"])
    assert len(a["reproducibility_checksum"]) == 71
    assert a["honest_verdict"] == "complete_null_victris_v46_ecrc_slice_model_shift"
    assert a["generation_count"] == 46
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert not a["arena_strength_established"] and a["heldout_matches_played"] == 0
    assert a["MODEL_SPECS"] == [] and not a["verifier_is_oracle"]
    assert a["target_model"] == "not_applicable_no_model_load"
    assert a["inference_substrate_class"] == "no_model_load"
    assert len(a["rows"]) == len(a["per_unit_rows"]) == 46
    assert a["archive_versions"][-1] == "v46_exp10021"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    elo = a["conformal_elo_summary"]
    assert len(elo["matchups"]) == 1035 and elo["calibration_seed"] != elo["evaluation_seed"]
    assert all(r["interval_lower"] <= r["elo"] <= r["interval_upper"] for r in a["rows"])
    for name in (
        "ecrc_phase_diagram_summary",
        "slice_martingale_summary",
        "model_shift_audit_summary",
        "neuromorphic_transition_guard_summary",
    ):
        assert a[name]["trace"]
    assert runner.build(work, [], coverage(), health)["victris_v46_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v46_ready_score"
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
                "victris_v46_ready_score"
            ]
            == 0
        )
    assert (
        runner.build({**work, "max_tick_ms": 1000.0}, checks(work), coverage(), health)[
            "victris_v46_ready_score"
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
    """REQ-VICTRIS-10021-1/7: import inventory comes from executable AST nodes."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    path = tmp_path / runner.PRIOR_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes((runner.ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 45
    path.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", sha(path))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    path = tmp_path / "tests/python/test_consumer.py"
    path.parent.mkdir(parents=True)
    path.write_text("from carnot.victris import victris_ecrc_slice_model_shift_10021\n")
    assert runner.importers(tmp_path) == ["tests/python/test_consumer.py"]
    path.write_text("# victris_ecrc_slice_model_shift_10021\n")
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
    """SCENARIO-VICTRIS-10021-REPLAY: checksums never replace recomputation."""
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
    """SCENARIO-VICTRIS-10021-HEALTH: all phase clocks cover runner entry."""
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
    assert a["milestone"] == "2026.12.845" and a["experiment_id"] == 10021
    assert a["task_id"] == "exp10021-victris-ecrc-slice-model-shift"
    assert a["victris_v46_ready_score"] == 1 and a["verdict_class"] == "null"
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
    """SCENARIO-VICTRIS-10021-REPLAY: the actual CLI runs from a foreign cwd."""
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


def test_ecrc_small_window_frontiers_and_released_memory():
    """REQ-VICTRIS-10021-2: uncertainty remains visible in small samples."""
    c = op.ECRCController()
    empty = c.phase_diagram()
    assert empty["calibration_n"] == 0 and empty["threshold"] == 1.0
    tiny = c.phase_diagram([0.1] * 4)
    enough = c.phase_diagram([0.1] * 64)
    assert tiny["threshold"] > enough["threshold"]
    assert enough["threshold"] == 0.25
    assert all(r["betting_log_e"] >= 0 for r in enough["rows"])
    assert enough["method_thresholds"]["hoeffding"] == 0.25
    assert set(enough["method_thresholds"]) == {"hoeffding", "bernstein", "betting"}
    assert c.phase_diagram([1.0] * 32)["threshold"] == 1.0
    assert not enough["arena_validity_established"]
    for i in range(70):
        c.observe((i % 10) / 10)
    assert len(c.scores) == 64
    assert c.phase_diagram()["calibration_n"] == 64
    for bad in ([math.nan], [-1], [1.1], [0.1] * 65):
        with pytest.raises(ValueError):
            c.phase_diagram(bad)
    with pytest.raises(ValueError):
        c.observe(math.inf)


def test_slice_normalization_persistent_alarm_and_invalid_inputs():
    """REQ-VICTRIS-10021-3: fresh null conformalization precedes multiplication."""
    tracker = op.SliceMartingale()
    equal = tracker.update(0.2, [0.2] * 32)
    assert equal["e_value"] == pytest.approx(1.0)
    assert equal["log_capital"] == pytest.approx(0.0)
    for _ in range(5):
        high = tracker.update(1.0, [0.0] * 32)
    assert high["alarm"] and high["log_max_capital"] >= math.log(20)
    assert tracker.update(0.0, [1.0] * 32)["alarm"]
    assert high["null_simulations_n"] == 32
    before = copy.deepcopy(tracker.__dict__)
    for score, nulls in ((math.nan, [0.1]), (0.2, []), (0.2, [1.1])):
        with pytest.raises(ValueError):
            tracker.update(score, nulls)
    assert tracker.__dict__ == before
    # Under an enumerated exchangeable null, averaging over the observed index is one.
    pool = [0.1, 0.4, 0.8, 0.9]
    evalues = [
        op.SliceMartingale().update(x, pool[:i] + pool[i + 1 :])["e_value"]
        for i, x in enumerate(pool)
    ]
    assert sum(evalues) / len(evalues) == pytest.approx(1.0)


def test_matched_state_auditor_and_compiled_transitions():
    """REQ-VICTRIS-10021-4/5: configuration scores and constraints affect selection."""
    audit = op.ModelShiftAuditor()
    clean = audit.evaluate([0.1, 0.2], [0.1, 0.2], 0.5, ("cpu", 4, 1.0))
    shift = audit.evaluate([0.1, 0.2], [0.8, 0.9], 0.5, ("compact", 8, 2.0))
    assert clean["coverage_degradation"] == 0 and clean["learning_allowed"]
    assert shift["coverage_degradation"] == 1 and not shift["learning_allowed"]
    assert shift["risk_threshold"] < clean["risk_threshold"]
    for args in (([0.1], [0.2, 0.3], 0.5, ("cpu", 4, 1.0)), ([0.1], [0.2], -1, ("cpu", 4, 1.0))):
        with pytest.raises(ValueError):
            audit.evaluate(*args)
    energies, feasible = [0.9, 0.0, 0.6, 0.2], [True, False, True, True]
    short = op.compiled_transition_guard(energies, feasible, 1)
    full = op.compiled_transition_guard(energies, feasible, 8)
    assert short["index"] == 2 and full["index"] == 3
    assert full["steps"] == 2 and full["constraint_penalties_used"] is False
    assert all(feasible[i] for i in full["index_trace"])
    assert all(feasible[i] and feasible[j] for i, j in full["allowed_moves"])
    assert all(a > b for a, b in zip(full["energy_trace"], full["energy_trace"][1:]))
    for args in (
        ([], [], 1),
        ([0.1], [False], 1),
        ([0.1], [True], 0),
        ([0.1], [True], 9),
        ([0.1], [1], 1),
        ([0.1], [], 1),
    ):
        with pytest.raises(ValueError):
            op.compiled_transition_guard(*args)


def test_active_policy_learning_freeze_and_external_budget(monkeypatch):
    """REQ-VICTRIS-10021-6: only released outcomes after unshifted ticks train."""
    p = op.Policy()
    with pytest.raises(ValueError):
        p.observe(None)
    for fixture in synthetic_tactical_observations():
        p = op.Policy()
        obs = fixture["obs"]
        turn = p.decide(obs, {})
        assert turn in generate_candidate_turns(sanitize_observation(obs))
        assert 0 <= p.trace[-1]["tick_ms"] < 1000.0
        before = copy.deepcopy((p.penalties, p.ecrc.scores))
        with pytest.raises(ValueError):
            p.decide(obs, {})
        with pytest.raises(ValueError):
            p.observe(math.nan)
        p.observe(None)
        assert (p.penalties, p.ecrc.scores) == before
        p.decide(obs, {})
        p.observe(0.5)
        assert p.trace[-1]["learning_applied"]
    assert p.penalties and p.ecrc.scores
    obs = synthetic_tactical_observations()[0]["obs"]
    p.penalties = {str(i): 0.2 for i in range(64)}
    p.decide(obs, {})
    p.observe(1.0)
    assert len(p.penalties) == 64
    p.decide(obs, {"runtime": "compact", "horizon": 8, "temperature": 2.0})
    p.observe(1.0)
    assert not p.trace[-1]["learning_applied"]
    p = op.Policy()
    p.ecrc.scores = [0.0] * 64
    p.decide(obs, {"temperature": 2.0})
    assert p.trace[-1]["fallback_used"]
    p.observe(None)
    with pytest.raises(ValueError):
        p.decide(obs, {"runtime": "gpu"})
    with pytest.raises(ValueError):
        p.score({**obs, "self": {**obs["self"], "hp": math.nan}}, {})
    clock = iter([0.0, 1.0])
    monkeypatch.setattr(op.time, "perf_counter", lambda: next(clock))
    with pytest.raises(TimeoutError, match="1000"):
        p.decide(obs, {})
    assert p.pending is None


def test_optional_arena_absence_real_loop_safety_cap_and_budget(monkeypatch):
    """REQ-VICTRIS-10021-8: only actual completed local matches count as heldout."""
    from types import SimpleNamespace

    monkeypatch.setattr(runner.importlib.util, "find_spec", lambda name: None)
    absent = runner.evaluate_arena()
    assert absent["arena_sim_installed"] is False
    assert absent["heldout_rows"] == [] and not absent["arena_strength_established"]
    envs, capped = [], False

    class FakeEnv:
        def __init__(self, opponent):
            self._hello, self.n, self.closed = {}, 0, False
            envs.append(self)

        def reset(self, seed):
            return {"tick": 0}, {}

        def step(self, turn):
            assert turn["tick"] == self.n
            self.n += 1
            return (
                {"tick": self.n},
                0.0,
                self.n == 2 and not capped,
                False,
                {"end": {"result": "draw"}},
            )

        def close(self):
            self.closed = True

    class FakePolicy:
        def decide(self, obs, hello):
            return {}

        def observe(self, loss):
            assert loss is None

    monkeypatch.setitem(sys.modules, "arena_sim", SimpleNamespace(ArenaEnv=FakeEnv))
    monkeypatch.setattr(runner.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(runner, "Policy", FakePolicy)
    played = runner.evaluate_arena()
    assert played["arena_sim_installed"]
    assert len(played["heldout_rows"]) == 2 and len(played["tick_samples_ms"]) == 4
    assert all(r["completed"] and r["split"] == "heldout" for r in played["heldout_rows"])
    assert all(e.closed for e in envs)
    capped = True
    assert not any(r["completed"] for r in runner.evaluate_arena()["heldout_rows"])
    clock = iter([0.0, 1.0])
    monkeypatch.setattr(runner.time, "perf_counter", lambda: next(clock))
    with pytest.raises(TimeoutError, match="1000"):
        runner.evaluate_arena()
    assert envs[-1].closed
