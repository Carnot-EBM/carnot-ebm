"""REQ-VICTRIS-10035-1 through REQ-VICTRIS-10035-10: owned qualification."""

import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

import experiment_10035_v846_victris_ebh_care_bandit_shift as runner
from carnot.games import victris_v47_10035 as op
from carnot.victris.energy_bot import generate_candidate_turns, sanitize_observation
from carnot.victris.energy_bot import synthetic_tactical_observations
from experiment_9811_v829_victris_scrc_ocpq_tecp import atomic_json, digest, sha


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


def test_fuzzy_continuity_symmetry_and_validation():
    """REQ-VICTRIS-10035-2: smooth evidence conserves exchangeable null expectation."""
    scorer = op.FuzzyEValue()
    pool = [0.1, 0.4, 0.8, 0.9]
    values = [scorer.score(x, pool[:i] + pool[i + 1 :], 0.1)["e_value"] for i, x in enumerate(pool)]
    assert sum(values) / len(values) == pytest.approx(1.0)
    a, b = [scorer.score(x, [0.1, 0.5, 0.9], 0.1) for x in (0.6, 0.6001)]
    assert a["discrete_p"] == b["discrete_p"]
    assert a["e_value"] < b["e_value"]
    assert a["fuzzy_exclusion"] < b["fuzzy_exclusion"]
    assert scorer.score(1.0, [0.0] * 64, 1.0)["fuzzy_exclusion"] == 1.0
    for args in [
        (math.nan, [0.1], 0.1),
        (0.1, [], 0.1),
        (0.1, [1.1], 0.1),
        (0.1, [0.2], -0.1),
        (0.1, [0.2], math.nan),
    ]:
        with pytest.raises(ValueError):
            scorer.score(*args)


def test_egai_predictable_wealth_and_discoveries():
    """REQ-VICTRIS-10035-3: discoveries never mint extra risk wealth."""
    guard = op.EGAIGuard()
    first = guard.update(0.0)
    assert not first["rejected_unsafe_null"]
    before = guard.next_level()
    found = guard.update(1.0 / before)
    assert found["level"] == before and found["rejected_unsafe_null"]
    assert found["wealth_after"] < found["wealth_before"]
    for _ in range(100):
        guard.update(1.0)
    assert guard.wealth >= 0 and guard.spent <= guard.alpha
    assert guard.wealth + guard.spent == pytest.approx(guard.alpha)
    assert guard.rejections == 1
    state = copy.deepcopy(guard.__dict__)
    for value in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            guard.update(value)
    assert state == guard.__dict__


def test_care_independent_budgets_release_and_validation():
    """REQ-VICTRIS-10035-4: both loss bounds must meet their separate budgets."""
    care = op.CAREController()
    assert not care.bounds()["jointly_certified"]
    for _ in range(1024):
        care.observe(0.0, 0.0)
    assert care.bounds()["jointly_certified"]
    for pair, key in [((1.0, 0.0), "false_accept_upper"), ((0.0, 1.0), "critical_omission_upper")]:
        risk = op.CAREController()
        for _ in range(1024):
            risk.observe(*pair)
        assert not risk.bounds()["jointly_certified"] and risk.bounds()[key] == 1.0
    state = copy.deepcopy(care.__dict__)
    for pair in [(math.nan, 0.0), (0.0, 1.1)]:
        with pytest.raises(ValueError):
            care.observe(*pair)
    assert care.__dict__ == state


def test_bandit_affordability_unknowns_adaptation_and_certificates():
    """REQ-VICTRIS-10035-5: sample costs and all attributes control certification."""
    allocator = op.BanditAllocator()
    calls = []

    def verify(q, m):
        calls.append((q, m))
        return 1.0 if m != 1 else 0.1

    small = allocator.allocate(2, verify, 2)
    assert small["spent_units"] <= 2 and small["unknown_attributes_n"] > 0
    assert not small["certified_candidates"]
    assert all(m == 0 for _, m in calls)
    wide = allocator.allocate(2, verify, 256)
    assert {m for _, m in calls} == {0, 1, 2}
    assert wide["spent_units"] <= 256 and not wide["certified_candidates"]
    assert len(set(n for row in wide["counts"] for n in row)) > 1
    allocator.costs = (1, 1, 1)
    assert allocator.allocate(1, lambda q, m: 1.0, 30000)["certified_candidates"] == [0]
    assert not allocator.allocate(1, verify, 0)["trace"]
    for q, budget in [(0, 2), (1, -1), (True, 1), (1, math.nan)]:
        with pytest.raises(ValueError):
            allocator.allocate(q, verify, budget)
    with pytest.raises(ValueError):
        allocator.allocate(1, lambda q, m: math.nan, 1)


def test_policy_legal_fallback_released_feedback_and_external_budget(monkeypatch):
    """REQ-VICTRIS-10035-6/8: internal timings have no test threshold."""
    policy = op.Policy()
    obs = synthetic_tactical_observations()[0]["obs"]
    with pytest.raises(ValueError):
        policy.observe(None)
    turn = policy.decide(obs, {})
    assert turn in generate_candidate_turns(sanitize_observation(obs))
    assert policy.trace[-1]["fallback_used"]
    with pytest.raises(ValueError):
        policy.decide(obs, {})
    with pytest.raises(ValueError):
        policy.observe(math.nan, 0.0)
    policy.observe(None)
    assert not policy.care.losses and not policy.penalties
    policy.decide(obs, {})
    policy.observe(0.2, 0.1)
    assert policy.care.losses == [(0.2, 0.1)] and policy.penalties
    policy.decide(obs, {})
    policy.observe(0.1)
    assert len(policy.care.losses) == 1
    monkeypatch.setattr(policy.allocator, "allocate", lambda *a: dict(certified_candidates=[0]))
    monkeypatch.setattr(policy.care, "bounds", lambda: dict(jointly_certified=True))
    monkeypatch.setattr(policy.egai, "update", lambda e: dict(rejected_unsafe_null=True))
    policy.decide(obs, {})
    assert not policy.trace[-1]["fallback_used"]
    policy.observe(None)
    clock = iter([0.0, 1.0])
    monkeypatch.setattr(op.time, "perf_counter", lambda: next(clock))
    with pytest.raises(TimeoutError, match="1000"):
        policy.decide(obs, {})
    assert policy.pending is None


def test_identity_archive_and_current_gates(work):
    """REQ-VICTRIS-10035-1/7/9/10: health and historical readiness never gate."""
    health = dict(failed=["old failure"], timeouts=["old timeout"])
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.846"
    assert a["task_id"] == "exp10035-victris-ebh-care-bandit-shift"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 10035
    assert type(a["random_seed"]) is int and a["random_seed"] == 10035
    assert a["reproducibility_checksum"] == "sha256:" + digest(a["deterministic_work"])
    assert len(a["reproducibility_checksum"]) == 71
    assert a["victris_v47_ready_score"] == 1 and a["verdict_class"] == "null"
    assert a["honest_verdict"].startswith("complete_null")
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["generation"] == 47 and len(a["rows"]) == len(a["per_unit_rows"]) == 47
    assert a["archive_versions"][-1] == "v47_exp10035"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert len(a["conformal_elo_summary"]["matchups"]) == 1081
    assert (
        a["conformal_elo_summary"]["calibration_seed"]
        != a["conformal_elo_summary"]["evaluation_seed"]
    )
    assert a["heldout_matches_played"] == 0 and not a["arena_strength_established"]
    assert a["target_model"] == "not_applicable_no_model_load"
    assert a["MODEL_SPECS"] == [] and not a["verifier_is_oracle"]
    assert a["inference_substrate_class"] == "no_model_load"
    for name in (
        "fuzzy_evalue_summary",
        "egai_wealth_summary",
        "care_dual_bound_summary",
        "bandit_allocator_summary",
    ):
        assert a[name]["trace"]
    assert runner.build(work, [], coverage(), health)["victris_v47_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v47_ready_score"
        ]
        == 0
    )
    for change in [
        {"external_1000ms_budget_passed": False},
        {"source_hashes": [{"path": "/absent", "sha256": "bad"}]},
        {"direct_importers": ["tests/python/absent.py"]},
    ]:
        assert (
            runner.build({**work, **change}, checks(work), coverage(), health)[
                "victris_v47_ready_score"
            ]
            == 0
        )
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[0.1]])


def test_verifier_unified_predicate(tmp_path):
    """SCENARIO-VICTRIS-10035-5: clean/info pass, warning/critical fail closed."""
    path = tmp_path / "verifier.json"
    receipt = dict(log=dict(path=str(path)), exit_code=0, timed_out=False)
    for severity, flags, expected in [
        (-1, [], True),
        (0, [dict(severity="info")], True),
        (1, [dict(severity="warning")], False),
        (2, [dict(severity="critical")], False),
    ]:
        atomic_json(path, dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
        checked = {**receipt, "exit_code": int(bool(flags))}
        assert runner.verifier_check(checked)["passed"] is expected
    for blob in [
        {},
        {"reports": []},
        {"reports": [None]},
        {"reports": [dict(loaded=True, max_severity=-1, flags=[])], "warning_count": 1},
    ]:
        atomic_json(path, blob)
        assert not runner.verifier_check(receipt)["passed"]
    atomic_json(path, dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]))
    assert not runner.verifier_check({**receipt, "timed_out": True})["passed"]
    assert not runner.verifier_check({**receipt, "exit_code": 2})["passed"]
    path.write_text("not json")
    assert not runner.verifier_check(receipt)["passed"]
    path.unlink()
    assert not runner.verifier_check(receipt)["passed"]


def test_authentication_ast_inventory_coverage_and_replay(work, tmp_path, monkeypatch):
    """REQ-VICTRIS-10035-1/9: reject invented history and rehashed reductions."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    prior = tmp_path / runner.PRIOR_PATH
    prior.parent.mkdir(parents=True)
    atomic_json(prior, dict(archive_versions=[]))
    monkeypatch.setattr(runner, "PRIOR_SHA", sha(prior))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_consumer.py").write_text("from carnot.games import victris_v47_10035\n")
    assert runner.importers(tmp_path) == ["tests/test_consumer.py"]
    path = tmp_path / "coverage.json"
    assert runner.coverage_summary(path)["percent"] == 0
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
    monkeypatch.setattr(runner, "measure", lambda: work)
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
        ({**work, "source_hashes": [dict(path="/absent", sha256="bad")]}, "source"),
        ({**a, "milestone": "bad"}, "artifact"),
        ({**a, "per_unit_rows": []}, "artifact"),
    ]:
        atomic_json(path, blob)
        with pytest.raises(ValueError, match=error):
            runner.replay(path)


def test_main_phase_order_health_isolation_and_entrypoint(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-10035-7: completed owned gates precede bounded health."""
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
            assert all(n in seen for n in runner.CHECKS) and timeout <= 300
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
            log=dict(path=str(path)),
        )

    monkeypatch.setattr(runner, "run_command", command)
    assert runner.main(["--date", "20261210"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    a = json.loads(path.read_bytes())
    assert a["victris_v47_ready_score"] == 1 and a["health_run"]["failed"]
    assert not a["health_run"]["affects_gate"]
    assert a["runner_identity"]["monotonic_start_s"] == runner.ENTRY
    spans = a["phase_monotonic_spans"]
    assert list(a["phase_timings_s"]) == sorted(a["phase_timings_s"])
    assert [s["phase"] for s in spans] == [
        "launch",
        "input_load",
        "compute",
        "owned_gates",
        "cold_replay",
        "artifact_gates",
        "health_run",
        "publication",
    ]
    assert all(left["end_s"] == right["start_s"] for left, right in zip(spans, spans[1:]))
    assert sum(a["phase_timings_s"].values()) == pytest.approx(a["task_timestamps"]["wall_time_s"])
    failed_gate = True
    assert runner.main([]) == 1
    failed_gate, failed_health = False, False
    assert runner.main([]) == 0
    monkeypatch.setattr(runner, "replay", lambda p: True)
    assert runner.main(["--replay", str(path)]) == 0
    with pytest.raises(ValueError):
        runner.main(["--date", "not_a_date"])
    real = Path(runner.__file__)
    monkeypatch.setattr(sys, "argv", [str(real), "--replay", str(path)])
    import carnot.games.victris_v47_10035 as real_op

    monkeypatch.setattr(
        real_op, "conformal_elo", lambda *args: work["deterministic_work"]["conformal_elo_summary"]
    )
    # The real script entrypoint runs replay in a fresh module namespace.
    monkeypatch.setattr(sys, "argv", [str(real), "--help"])
    with pytest.raises(SystemExit) as ended:
        runpy.run_path(str(real), run_name="__main__")
    assert ended.value.code == 0


def test_optional_arena_absence_heldout_completion_safety_and_budget(monkeypatch):
    """REQ-VICTRIS-10035-8: only completed heldout games count; no training."""
    from types import SimpleNamespace

    monkeypatch.setattr(runner.importlib.util, "find_spec", lambda name: None)
    absent = runner.evaluate_arena()
    assert absent["heldout_rows"] == [] and not absent["arena_strength_established"]
    envs, capped = [], False

    class FakeEnv:
        def __init__(self, opponent):
            self._hello, self.n, self.closed = {}, 0, False
            envs.append(self)

        def reset(self, seed):
            return {"tick": 0}, {}

        def step(self, turn):
            self.n += 1
            return {"tick": self.n}, 0.0, self.n == 2 and not capped, False, {"end": {}}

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
    assert len(runner.evaluate_arena()["heldout_rows"]) == 2
    assert all(e.closed for e in envs)
    capped = True
    assert not any(r["completed"] for r in runner.evaluate_arena()["heldout_rows"])
    clock = iter([0.0, 1.0])
    monkeypatch.setattr(runner.time, "perf_counter", lambda: next(clock))
    with pytest.raises(TimeoutError, match="1000"):
        runner.evaluate_arena()
    assert envs[-1].closed
