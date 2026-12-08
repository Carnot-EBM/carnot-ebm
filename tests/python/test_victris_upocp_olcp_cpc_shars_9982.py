"""REQ-VICTRIS-9982-1 through REQ-VICTRIS-9982-9: owned offline evidence."""

import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

import experiment_9982_v842_victris_upocp_olcp_cpc_shars as runner
from carnot.victris import victris_upocp_olcp_cpc_shars_9982 as op
from carnot.victris.energy_bot import generate_candidate_turns, sanitize_observation
from carnot.victris.energy_bot import synthetic_tactical_observations


def test_upocp_exact_two_asset_recursion():
    """REQ-VICTRIS-9982-2: closed-form wealth uses no tuned learning rate."""
    c = op.UniversalPortfolioOCP()
    assert c.predict() == pytest.approx(1.875)
    first = c.update(2.0)
    assert first["miss"] and first["wealth"] == pytest.approx(2.5)
    assert first["portfolio_weight"] == 0.5
    assert c.predict() == pytest.approx(8.59375)
    second = c.update(0.0)
    assert not second["miss"] and second["wealth"] == pytest.approx(0.78125)
    assert c.n == 2 and c.misses == 1
    for score in (-1.0, math.nan, math.inf):
        before = copy.deepcopy(c.__dict__)
        with pytest.raises(ValueError):
            c.update(score)
        assert c.__dict__ == before
    for alpha in (0, 1, math.nan):
        with pytest.raises(ValueError):
            op.UniversalPortfolioOCP(alpha)


def test_localization_bandwidths_and_released_updates():
    """REQ-VICTRIS-9982-3: heterogeneous covariates produce different radii."""
    c = op.LocalizedOCP()
    initial = c.predict(0.0)
    assert initial["radius"] == pytest.approx(1.0)
    assert sum(initial["weights"]) == pytest.approx(1)
    for _ in range(20):
        c.update(0.0, 0.05)
        c.update(1.0, 0.9)
    low, high = c.predict(0.0), c.predict(1.0)
    assert low["expert_radii"][0] < high["expert_radii"][0]
    assert len(c.history) <= 32 and c.n == 40
    assert sum(low["weights"]) == pytest.approx(1)
    assert len(set(low["weights"])) > 1
    before = copy.deepcopy(c.__dict__)
    for x, score in [(math.nan, 0), (-1, 0), (0, 1.1), (0, math.inf)]:
        with pytest.raises(ValueError):
            c.update(x, score)
        assert c.__dict__ == before


def test_cpc_clipped_probabilities_and_nonmonotonic_bounds():
    """REQ-VICTRIS-9982-4: unsafe islands cannot be jumped over."""
    reference, optimized = [0.95, 0.05], [0.3, 0.7]
    c = op.ConformalPolicyControl()
    assert c.distribution(reference, optimized, 0.05) == pytest.approx(reference)
    assert c.distribution(reference, optimized, 20) == pytest.approx(optimized)
    assert c.safe_prefix([0.1, 0.8, 0.1], 0.2) == 0
    assert c.safe_prefix([0.8, 0.1], 0.2) == -1
    assert c.safe_prefix([0.1, 0.1], 0.2) == 1
    first = c.regulate(reference, optimized, 0.99)
    assert first["probabilities"] == pytest.approx(reference)
    assert first["choice"] == 1 and first["beta"] is None
    for i in range(400):
        c.update(int(i % 20 == 0), 0.0, 0.05 if i % 20 == 0 else 0.95)
    result = c.regulate(reference, optimized, 0.0)
    assert result["probabilities"] == pytest.approx(optimized)
    assert result["choice"] == 0 and result["beta"] == 20
    assert all(b <= 0.2 for b in result["risk_bounds"])
    for args in [
        ([], optimized, 1),
        ([1, 0], optimized, 1),
        (reference, [0.1, 0.1], 1),
        (reference, [math.nan, 0.5], 1),
        (reference, optimized, 0),
    ]:
        with pytest.raises(ValueError):
            c.distribution(*args)
    for draw in (-1, 1, math.nan):
        with pytest.raises(ValueError):
            c.regulate(reference, optimized, draw)
    before = copy.deepcopy(c.history)
    for args in [(2, 0, 0.5), (0, 2, 0.5), (0, math.nan, 0.5), (0, 0, 0), (0, 0, 1.1)]:
        with pytest.raises(ValueError):
            c.update(*args)
        assert c.history == before


def test_prefix_energy_latches_early_abstention():
    """REQ-VICTRIS-9982-5: benign suffixes cannot erase accumulated drift."""
    c = op.PrefixDriftGuard(limit=0.1)
    assert c.update(0.1, 0.1)["route"] == "continue"
    assert c.update(0.25, 0.0)["route"] == "refine"
    alarm = c.update(0.25, 0.0)
    assert alarm["route"] == "abstain" and alarm["cumulative_energy"] == 0.125
    assert c.update(0, 1)["route"] == "abstain"
    for args in [(math.nan, 0), (0, math.inf)]:
        with pytest.raises(ValueError):
            c.update(*args)
    with pytest.raises(ValueError):
        op.PrefixDriftGuard(limit=0)


def test_policy_legality_feedback_and_external_budget(monkeypatch):
    """REQ-VICTRIS-9982-5: only the external reply clock gates latency."""
    p = op.Policy()
    with pytest.raises(ValueError, match="pending"):
        p.observe(None)
    for fixture in synthetic_tactical_observations():
        state = copy.deepcopy((p.ocp.__dict__, p.local.__dict__, p.regulator.history))
        turn = p.decide(fixture["obs"], {})
        assert turn in generate_candidate_turns(sanitize_observation(fixture["obs"]))
        assert (p.ocp.__dict__, p.local.__dict__, p.regulator.history) == state
        with pytest.raises(ValueError, match="pending"):
            p.decide(fixture["obs"], {})
        with pytest.raises(ValueError, match="feedback"):
            p.observe(2)
        assert (p.ocp.__dict__, p.local.__dict__, p.regulator.history) == state
        p.observe(None)
        assert (p.ocp.__dict__, p.local.__dict__, p.regulator.history) == state
        p.decide(fixture["obs"], {})
        p.observe(1.0)
    assert all(r["tick_ms"] <= 1000 for r in p.trace)
    clock = iter([0.0, 1.001])
    monkeypatch.setattr(op.time, "perf_counter", lambda: next(clock))
    timed = op.Policy()
    with pytest.raises(TimeoutError, match="1000"):
        timed.decide(synthetic_tactical_observations()[0]["obs"], {})
    assert timed.pending is None


@pytest.fixture(scope="module")
def work():
    return runner.measure()


def test_policy_prefix_compares_aligned_safe_prefixes(monkeypatch):
    """REQ-VICTRIS-9982-5: equal plans have zero drift; unsafe prefixes stop early."""
    fixture = synthetic_tactical_observations()[0]["obs"]
    monkeypatch.setattr(op, "generate_candidate_turns", lambda obs: [{}])
    monkeypatch.setattr(op, "extract_candidate_features", lambda obs, turn: [1] + [0] * 7 + [1, 0])
    p = op.Policy()
    p.decide(fixture, {})
    assert len(p.trace[-1]["prefix"]) == 3
    assert all(r["cumulative_energy"] == 0 for r in p.trace[-1]["prefix"])
    guard_type = op.PrefixDriftGuard
    monkeypatch.setattr(op, "PrefixDriftGuard", lambda: guard_type(limit=0.03))
    monkeypatch.setattr(op, "generate_candidate_turns", lambda obs: [{"move": "risky"}, {}])
    monkeypatch.setattr(
        op,
        "extract_candidate_features",
        lambda obs, turn: (
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 1] if turn else [1, 0, 0, 2, 0, 0, 0, 0, 1, 0]
        ),
    )
    p = op.Policy()
    assert p.decide(fixture, {}) == {}
    assert p.trace[-1]["prefix"][-1]["route"] == "abstain"
    assert len(p.trace[-1]["prefix"]) == 2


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
    """SCENARIO-VICTRIS-9982-VERIFIER: counts and flags must both be clean."""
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
    """REQ-VICTRIS-9982-6/7/8/9: history and health are never acceptance gates."""
    health = dict(failed=["historical failure"], timeouts=["historical timeout"])
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.842"
    assert a["task_id"] == "exp9982-victris-upocp-olcp-cpc-shars"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9982
    assert a["victris_v43_ready_score"] == 1 and a["verdict_class"] == "null"
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert not a["arena_strength_established"] and a["heldout_matches_played"] == 0
    assert a["MODEL_SPECS"] == [] and not a["verifier_is_oracle"]
    assert a["target_model"] == "not_applicable_no_model_load"
    assert a["inference_substrate_class"] == "no_model_load"
    assert len(a["rows"]) == len(a["per_unit_rows"]) == 43
    assert a["archive_versions"][-1] == "v43_exp9982"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    elo = a["conformal_elo_summary"]
    assert len(elo["matchups"]) == 903 and elo["calibration_seed"] != elo["evaluation_seed"]
    assert all(r["interval_lower"] <= r["elo"] <= r["interval_upper"] for r in a["rows"])
    for name in (
        "upocp_summary",
        "olcp_summary",
        "cpc_regulator_summary",
        "shars_prefix_drift_summary",
    ):
        assert a[name]["trace"]
    assert runner.build(work, [], coverage(), health)["victris_v43_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v43_ready_score"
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
                "victris_v43_ready_score"
            ]
            == 0
        )
    assert (
        runner.build({**work, "max_tick_ms": 1000.0}, checks(work), coverage(), health)[
            "victris_v43_ready_score"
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
    """REQ-VICTRIS-9982-1/7: import inventory comes from executable AST nodes."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    path = tmp_path / runner.PRIOR_PATH
    path.parent.mkdir(parents=True)
    path.write_bytes((runner.ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 42
    path.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(path))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    path = tmp_path / "tests/python/test_consumer.py"
    path.parent.mkdir(parents=True)
    path.write_text("from carnot.victris import victris_upocp_olcp_cpc_shars_9982\n")
    assert runner.importers(tmp_path) == ["tests/python/test_consumer.py"]
    path.write_text("# victris_upocp_olcp_cpc_shars_9982\n")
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
    runner.atomic_json(path, dict(files={}))
    assert runner.coverage_summary(path)["percent"] == 0


def test_replay_rejects_rehashed_work_rows_identity_and_provenance(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9982-REPLAY: checksums never replace recomputation."""
    monkeypatch.setattr(runner, "measure", lambda: work)
    path = tmp_path / "work.json"
    a = runner.build(work, checks(work), coverage(), {})
    for blob in (work, a):
        runner.atomic_json(path, blob)
        assert runner.replay(path)
    changed = copy.deepcopy(work)
    changed["deterministic_work"]["rows"][0]["elo"] += 1
    changed["reproducibility_checksum"] = runner.digest(changed["deterministic_work"])
    for blob, error in [
        (changed, "work"),
        ({**work, "reproducibility_checksum": "bad"}, "work"),
        ({**work, "source_hashes": [{"path": "/absent", "sha256": "bad"}]}, "source"),
        ({**a, "milestone": "bad"}, "artifact"),
        ({**a, "per_unit_rows": []}, "artifact"),
        ({**a, "target_model": "fabricated"}, "artifact"),
    ]:
        runner.atomic_json(path, blob)
        with pytest.raises(ValueError, match=error):
            runner.replay(path)


def test_main_orders_all_gates_before_bounded_health(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9982-HEALTH: all phase clocks cover runner entry."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda prior=None: work)
    monkeypatch.setattr(runner, "load_prior", lambda: {})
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
            log=runner.reference(path),
        )

    monkeypatch.setattr(runner, "run_command", command)
    assert runner.main(["--date", "20261208"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    a = json.loads(path.read_bytes())
    assert a["milestone"] == "2026.12.842" and a["experiment_id"] == 9982
    assert a["task_id"] == "exp9982-victris-upocp-olcp-cpc-shars"
    assert a["victris_v43_ready_score"] == 1 and a["verdict_class"] == "null"
    assert a["health_run"]["failed"] and a["health_run"]["timeouts"]
    assert not a["health_run"]["affects_gate"]
    spans = a["phase_monotonic_spans"]
    assert [r["phase"] for r in spans] == [
        "launch",
        "input_load",
        "measurement",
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
    runner.atomic_json(tmp_path / "work.json", work)
    assert runner.main(["--replay", str(tmp_path / "work.json")]) == 0


def test_real_entrypoint_cold_replay_outside_checkout(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9982-REPLAY: the actual CLI runs from a foreign cwd."""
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
