"""REQ-V847-VICTRIS-1 through REQ-V847-VICTRIS-5: owned controller checks."""

import ast
import copy
import inspect
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import os
from datetime import UTC, datetime

import pytest

import experiment_10049_v847_victris_bbcrc_bcea_blocklock as runner
import carnot.games.victris_v48_10049 as op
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


def test_bbcrc_batches_weights_risk_and_released_scores():
    """REQ-V847-VICTRIS-1: both corrected risk curves use the frozen acquired score."""
    risk = op.BBCRCController("fixed_band_035_075_budget_2")
    empty = risk.stabilize()
    assert empty["threshold"] > 1 and empty["calibration_n"] == 0
    record = dict(score=0.8, policy_id=risk.policy_id)
    for _ in range(32):
        risk.observe(record, 0.0)
    result = risk.stabilize()
    assert result == risk.stabilize()
    assert result["threshold"] == 0.0 and result["batch_count"] == 8
    assert result["next_batch_correction"] == pytest.approx(1 / 9)
    assert result["threshold"] == max(result["bbcrc_threshold"], result["rbwa_threshold"])
    assert all(sum(w) == pytest.approx(1) for w in result["simplex_weights"])
    assert len(result["bootstrap_indices"]) == 8
    risk.observe(record, 1.0)
    assert risk.stabilize()["pending_n"] == 1
    bad = op.BBCRCController(risk.policy_id)
    for _ in range(32):
        bad.observe(record, 1.0)
    assert bad.stabilize()["threshold"] > 0.8
    assert all(0 <= r["bbcrc_risk"] <= 1 for r in bad.stabilize()["rows"])
    before = copy.deepcopy(risk.__dict__)
    for rec, loss in [
        (record, -1),
        (record, math.nan),
        ({**record, "score": 1.1}, 0),
        ({**record, "policy_id": "other"}, 0),
    ]:
        with pytest.raises(ValueError):
            risk.observe(rec, loss)
    assert risk.__dict__ == before


def test_bcea_fixed_map_actions_budget_and_validation():
    """REQ-V847-VICTRIS-2: one fixed score map applies before and after calibration."""
    bcea, calls = op.BCEAController(), []

    def acquire(index):
        calls.append(index)
        return [0.7, 0.9][index]

    assert bcea.score(0.9, acquire)["action"] == "answer"
    assert bcea.score(0.1, acquire)["action"] == "abstain"
    assert calls == []
    record = bcea.score(0.5, acquire)
    assert record["action"] == "acquire_evidence" and record["score"] == 0.9
    assert calls == [0, 1] and record["spent_units"] == 2
    assert bcea.score(0.5, acquire) == record
    assert op.BCEAController(0).score(0.5, acquire)["action"] == "abstain"
    for budget in (-1, 9, True):
        with pytest.raises(ValueError):
            op.BCEAController(budget)
    for value in (-0.1, math.nan, math.inf):
        with pytest.raises(ValueError):
            bcea.score(value, acquire)
    with pytest.raises(ValueError):
        bcea.score(0.5, lambda i: 2.0)


def test_blocklock_fixed_geometry_detects_drift_and_rolls_back():
    """REQ-V847-VICTRIS-3: replay selects a feasible move before commitment."""
    guard = op.BlockLockGuard()
    parts = [[0.1, 0.2], [0.2, 0.3]]
    stable = guard.verify(parts, [0.1 + 0.2, 0.2 + 0.3], [True, True])
    assert stable["index"] == 0 and not stable["rollback"]
    drift = guard.verify(parts, [0.9, 0.0], [True, True])
    assert drift["index"] == 0 and drift["speculative_index"] == 1
    assert drift["rollback"] and drift["reduction_drift"]
    assert guard.verify(parts, [0.0, 0.0], [False, True])["index"] == 1
    cancellation = [[1e16, 1.0, -1e16, 1.0]]
    assert guard.verify(cancellation, [math.fsum(cancellation[0])], [True])["rollback"]
    for values, fast, mask in [
        ([], [], []),
        (parts, [0.3], [True, True]),
        (parts, [0.3, 0.5], [False, False]),
        ([[0.0] * 17], [0.0], [True]),
        ([[math.inf]], [0.0], [True]),
        ([[0.0]], [math.nan], [True]),
    ]:
        with pytest.raises(ValueError):
            guard.verify(values, fast, mask)


def test_policy_composes_controls_without_unreleased_learning(monkeypatch):
    """REQ-V847-VICTRIS-1/2/3: guarded legal moves learn only from paired labels."""
    policy = op.Policy()
    obs = synthetic_tactical_observations()[0]["obs"]
    with pytest.raises(ValueError, match="no_pending"):
        policy.observe(None)
    turn = policy.decide(obs, {})
    assert turn in generate_candidate_turns(sanitize_observation(obs))
    trace = policy.trace[-1]
    assert trace["fallback_used"] and trace["blocklock"]["fixed_width"] == 16
    assert all(r["spent_units"] <= 2 for r in trace["bcea"])
    with pytest.raises(ValueError, match="pending_feedback"):
        policy.decide(obs, {})
    for loss, omission in [(math.nan, None), (0.0, math.inf)]:
        with pytest.raises(ValueError):
            policy.observe(loss, omission)
    policy.observe(None)
    assert not policy.bbcrc.records
    policy.decide(obs, {})
    policy.observe(0.0, 0.0)
    assert len(policy.bbcrc.records) == len(policy.care.losses) == 1
    monkeypatch.setattr(policy.bbcrc, "stabilize", lambda: dict(threshold=0.0))
    policy.decide(obs, {})
    assert not policy.trace[-1]["fallback_used"]
    policy.observe(None)


def test_direct_definitions_and_no_internal_timing_assertions():
    """REQ-V847-VICTRIS-5: strict imports avoid implicit helper exports."""
    assert op.V47Policy.__module__ == "carnot.games.victris_v47_10035"
    assert runner.digest.__module__ == "experiment_9811_v829_victris_scrc_ocpq_tecp"
    assert runner.code_importers.__module__ == "carnot.testing.code_importers"
    tree = ast.parse(Path(__file__).read_text())
    timing_names = {"tick_ms", "max_tick_ms", "wall_time_s", "duration_s"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            assert not any(
                isinstance(x, ast.Constant) and x.value in timing_names
                for x in ast.walk(node.test)
                if isinstance(x, ast.Constant) and isinstance(x.value, str)
            )
    assert "1000" not in inspect.getsource(
        test_policy_composes_controls_without_unreleased_learning
    )


def test_identity_archive_and_current_gates(work):
    """REQ-V847-VICTRIS-4/5: health and historical readiness never gate."""
    health = dict(failed=["old failure"], timeouts=["old timeout"])
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.847"
    assert a["task_id"] == "exp10049-victris-bbcrc-bcea-blocklock"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 10049
    assert type(a["random_seed"]) is int and a["random_seed"] == 10049
    assert a["reproducibility_checksum"] == "sha256:" + digest(a["deterministic_work"])
    assert len(a["reproducibility_checksum"]) == 71
    assert a["victris_v48_ready_score"] == 1 and a["verdict_class"] == "null"
    assert a["honest_verdict"].startswith("complete_null")
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["generation"] == 48 and len(a["rows"]) == len(a["per_unit_rows"]) == 48
    assert a["archive_versions"][-1] == "v48_exp10049"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert len(a["conformal_elo_summary"]["matchups"]) == 1128
    assert (
        a["conformal_elo_summary"]["calibration_seed"]
        != a["conformal_elo_summary"]["evaluation_seed"]
    )
    assert a["heldout_matches_played"] == 0 and not a["arena_strength_established"]
    assert a["target_model"] == "not_applicable_no_model_load"
    assert a["MODEL_SPECS"] == [] and not a["verifier_is_oracle"]
    assert a["inference_substrate_class"] == "no_model_load"
    assert a["external_1000ms_budget_passed"] is True
    for name in (
        "bbcrc_controller_summary",
        "bcea_controller_summary",
        "blocklock_guard_summary",
    ):
        assert a[name]["trace"]
    assert runner.build(work, [], coverage(), health)["victris_v48_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v48_ready_score"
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
                "victris_v48_ready_score"
            ]
            == 0
        )
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[0.1]])


def test_verifier_unified_predicate(tmp_path):
    """SCENARIO-V847-VICTRIS-5: clean/info pass, warning/critical fail closed."""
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
    """REQ-V847-VICTRIS-4/5: reject invented history and rehashed reductions."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    prior = tmp_path / runner.PRIOR_PATH
    prior.parent.mkdir(parents=True)
    atomic_json(prior, dict(archive_versions=[]))
    monkeypatch.setattr(runner, "PRIOR_SHA", sha(prior))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_consumer.py").write_text("from carnot.games import victris_v48_10049\n")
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
    assert runner.coverage_summary(path)["percent"] == 100.0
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
    """SCENARIO-V847-VICTRIS-5: completed owned gates precede bounded health."""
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
            assert all(n in seen for n in runner.CHECKS) and timeout <= 180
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
    assert a["victris_v48_ready_score"] == 1 and a["health_run"]["failed"]
    assert not a["health_run"]["affects_gate"]
    assert a["task_clock_reference"]["origin"] == "runner_entry"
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
    import carnot.games.victris_v48_10049 as real_op

    monkeypatch.setattr(
        real_op, "conformal_elo", lambda *args: work["deterministic_work"]["conformal_elo_summary"]
    )
    # Run the real entrypoint in a fresh module namespace.
    monkeypatch.setattr(sys, "argv", [str(real), "--help"])
    with pytest.raises(SystemExit) as ended:
        runpy.run_path(str(real), run_name="__main__")
    assert ended.value.code == 0


def test_optional_arena_absence_heldout_completion_safety_and_budget(monkeypatch):
    """REQ-V847-VICTRIS-5: only completed heldout games count; no training."""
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


def test_real_outside_checkout_replay(work, tmp_path):
    """SCENARIO-V847-VICTRIS-5: a cold child recomputes work without checkout path hints."""
    path = tmp_path / "replay.json"
    atomic_json(path, runner.build(work, checks(work), coverage(), {}))
    command = [sys.executable, "-u", str(Path(runner.__file__).resolve()), "--replay", str(path)]
    environment = {
        k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("COVERAGE_")
    }
    print(datetime.now(UTC).isoformat(), "outside-checkout replay before", flush=True)
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    print(datetime.now(UTC).isoformat(), "outside-checkout replay after", flush=True)
    assert result.returncode == 0, result.stdout.decode()
    changed = json.loads(path.read_bytes())
    changed["per_unit_rows"] = []
    atomic_json(path, changed)
    print(datetime.now(UTC).isoformat(), "cold tamper replay before", flush=True)
    result = subprocess.run(
        command,
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    print(datetime.now(UTC).isoformat(), "cold tamper replay after", flush=True)
    assert result.returncode != 0 and b"cold_artifact_mismatch" in result.stdout
