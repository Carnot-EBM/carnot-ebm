"""REQ-V851-VICTRIS-1 through REQ-V851-VICTRIS-6: owned controller checks."""

import ast
import copy
import json
import math
from pathlib import Path
import runpy
import subprocess
import sys
import os
from datetime import UTC, datetime

import pytest

import experiment_10105_v851_victris_compcrc_rankgap_ragcov_kanhw as runner
import carnot.games.victris_compcrc_rankgap_ragcov_kanhw_10105 as op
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


def test_direct_definitions_and_no_internal_timing_assertions():
    """REQ-V851-VICTRIS-6: strict imports avoid implicit helper exports."""
    assert op.V51Policy.__module__ == "carnot.games.victris_critical_token_scope_score_ising_10091"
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


def test_identity_archive_and_current_gates(work):
    """REQ-V851-VICTRIS-5/6: health and historical readiness never gate."""
    health = dict(failed=["old failure"], timeouts=["old timeout"])
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.851"
    assert a["task_id"] == "exp10105-victris-compcrc-rankgap-ragcov-kanhw"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 10105
    assert type(a["random_seed"]) is int and a["random_seed"] == 10105
    assert a["reproducibility_checksum"] == "sha256:" + digest(a["deterministic_work"])
    assert len(a["reproducibility_checksum"]) == 71
    assert a["victris_v52_ready_score"] == 1 and a["verdict_class"] == "null"
    assert a["honest_verdict"].startswith("complete_null")
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["generation"] == 52 and len(a["rows"]) == len(a["per_unit_rows"]) == 52
    assert a["archive_versions"][-1] == "v52_exp10105"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert len(a["conformal_elo_summary"]["matchups"]) == 1326
    assert (
        a["conformal_elo_summary"]["calibration_seed"]
        != a["conformal_elo_summary"]["evaluation_seed"]
    )
    assert a["heldout_matches_played"] == 0 and not a["arena_strength_established"]
    assert a["arena_sim_installed"] is False
    assert a["target_model"] == "not_applicable_no_model_load"
    assert a["MODEL_SPECS"] == [] and not a["verifier_is_oracle"]
    assert a["inference_substrate_class"] == "no_model_load"
    assert a["external_1000ms_budget_passed"] is True
    assert a["owned_statement_coverage"]["percent"] == 100.0
    assert len(json.dumps(a).encode()) < 10_000_000
    for name in (
        "compcrc_guard_summary",
        "rank_gap_guard_summary",
        "rag_coverage_guard_summary",
        "kan_hw_guard_summary",
    ):
        assert a[name]["trace"]
    assert runner.build(work, [], coverage(), health)["victris_v52_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v52_ready_score"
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
                "victris_v52_ready_score"
            ]
            == 0
        )
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[0.1]])


def test_verifier_unified_predicate(tmp_path):
    """SCENARIO-V851-VICTRIS-6: clean/info pass, warning/critical fail closed."""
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
    """REQ-V851-VICTRIS-5/6: reject invented history and rehashed reductions."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    prior = tmp_path / runner.PRIOR_PATH
    prior.parent.mkdir(parents=True)
    atomic_json(prior, dict(archive_versions=[]))
    monkeypatch.setattr(runner, "PRIOR_SHA", sha(prior))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_consumer.py").write_text(
        "from carnot.games import victris_compcrc_rankgap_ragcov_kanhw_10105\n"
    )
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
    """SCENARIO-V851-VICTRIS-6: completed owned gates precede bounded health."""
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
    assert runner.main(["--date", "20261211"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    a = json.loads(path.read_bytes())
    assert a["victris_v52_ready_score"] == 1 and a["health_run"]["failed"]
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
    import carnot.games.victris_compcrc_rankgap_ragcov_kanhw_10105 as real_op

    monkeypatch.setattr(
        real_op, "conformal_elo", lambda *args: work["deterministic_work"]["conformal_elo_summary"]
    )
    # Run the real entrypoint in a fresh module namespace.
    monkeypatch.setattr(sys, "argv", [str(real), "--help"])
    with pytest.raises(SystemExit) as ended:
        runpy.run_path(str(real), run_name="__main__")
    assert ended.value.code == 0
    original_build = runner.build
    monkeypatch.setattr(
        runner, "build", lambda *a: {**original_build(*a), "padding": " " * 10_000_000}
    )
    with pytest.raises(ValueError, match="primary_json_too_large"):
        runner.main([])


def test_optional_arena_absence_heldout_completion_safety_and_budget(monkeypatch):
    """REQ-V851-VICTRIS-5: only completed heldout games count; no training."""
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
    """SCENARIO-V851-VICTRIS-6: a cold child recomputes work without checkout path hints."""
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


def test_strict_types_and_dispatch_geometry():
    """REQ-V851-VICTRIS-1/6: reject unbounded replay and require strict owned types."""
    runner.progress("test_strict_mypy_before")
    result = subprocess.run(
        [
            str(runner.ROOT / ".venv/bin/mypy"),
            "--config-file=/dev/null",
            "--strict",
            "--follow-imports=silent",
            "--ignore-missing-imports",
            *runner.OWNED,
        ],
        cwd=runner.ROOT,
        capture_output=True,
        timeout=60,
    )
    runner.progress("test_strict_mypy_after")
    assert result.returncode == 0, result.stdout.decode() + result.stderr.decode()


def test_command_receipts_and_timeout(tmp_path):
    """REQ-V851-VICTRIS-6: preserve failed output and stop a child at its safety cap."""
    for code, timeout, expected in [
        ('print("ok")', 10, 0),
        ("raise SystemExit(3)", 10, 3),
        ("import time; time.sleep(10)", 0.01, -9),
    ]:
        receipt = runner.run_command(
            [sys.executable, "-c", code], "probe", tmp_path, timeout=timeout, cwd=tmp_path
        )
        assert receipt["exit_code"] == expected
        assert receipt["timed_out"] is (expected == -9)
        assert receipt["log"]["sha256"] == sha(Path(receipt["log"]["path"]))


def test_compcrc_full_population_stage_risk():
    """SCENARIO-V851-VICTRIS-1: stage risk uses the full sample denominator."""
    guard = op.CompCRCGuard()
    assert not guard.assess()["accepted"]
    guard.observe(None, 0)
    assert guard.records == []
    for _ in range(100):
        guard.observe(0.0, 0)
    guard.observe(1.0, 1)
    report = guard.assess()
    assert report["accepted"]
    assert report["stage_risk_upper"][1] == pytest.approx(2 / 102)
    assert sum(report["local_budgets"]) == pytest.approx(report["global_budget"])
    for _ in range(600):
        guard.observe(1.0, 2)
    assert len(guard.records) == 512 and not guard.assess()["accepted"]
    for loss, stage in [(math.nan, 0), (0.0, -1), (0.0, 3)]:
        with pytest.raises(ValueError):
            guard.observe(loss, stage)


def test_rank_gap_tail_and_invalid_traces():
    """SCENARIO-V851-VICTRIS-2: equal top margins do not hide lower rank changes."""
    guard = op.RankGapGuard()
    a = guard.assess([-0.1, -0.2, -0.3, -0.4])
    b = guard.assess([-0.1, -0.2, -8.0, -9.0])
    assert a["top_margin"] == b["top_margin"]
    assert a["tail_risk"] < b["tail_risk"]
    assert a["accepted"] and not b["accepted"]
    assert len(a["rank_gaps"]) == 3
    assert not a["feature_necessity_claim"]
    assert guard.assess([0.0] * 3)["accepted"]
    for values in [
        [],
        [-1.0] * 2,
        [0.0] * 21,
        [0.0, math.nan, -1.0],
        [0.1] * 3,
        [-0.2, -0.1, -0.3],
    ]:
        with pytest.raises(ValueError):
            guard.assess(values)


def test_rag_coverage_before_confidence():
    """SCENARIO-V851-VICTRIS-3: missing support defeats high confidence."""
    guard = op.RAGCoverageGuard()
    assert not guard.assess({"board", "queue"}, {"board"}, 0.0)["accepted"]
    assert guard.assess({"board"}, {"board"}, 0.1)["accepted"]
    assert not guard.assess({"board"}, {"board"}, 0.9)["accepted"]
    assert guard.assess({"board"}, set(), 0.0)["missing"] == ["board"]
    for required, support, uncertainty in [(set(), set(), 0.0), ({"x"}, set(), math.nan)]:
        with pytest.raises(ValueError):
            guard.assess(required, support, uncertainty)


def test_kan_external_complexity_components():
    """SCENARIO-V851-VICTRIS-4: external estimates cannot claim local speedup."""
    guard = op.KANHardwareGuard()
    report = guard.assess(4, 2, 3, 8)
    assert report["real_multiplications"] == 128
    assert report["bit_operations"] > report["real_multiplications"]
    assert report["nabs"] > 0 and report["accepted"]
    assert report["local_hardware_speedup_claim"] == 0
    assert not guard.assess(1024, 1024, 8, 32)["accepted"]
    for values in [
        (0, 2, 3, 8),
        (4, 0, 3, 8),
        (4, 2, 0, 8),
        (4, 2, 3, 0),
        (4, 2, 3, 65),
        (4.5, 2, 3, 8),
        (True, 2, 3, 8),
    ]:
        with pytest.raises(ValueError):
            guard.assess(*values)


def test_policy_controls_and_feedback(monkeypatch):
    """SCENARIO-V851-VICTRIS-1: guard failure changes the turn before feedback."""
    policy = op.Policy()
    obs = synthetic_tactical_observations()[0]["obs"]
    with pytest.raises(ValueError, match="no_pending"):
        policy.observe(None)
    turn = policy.decide(obs, {})
    assert turn in generate_candidate_turns(sanitize_observation(obs))
    assert policy.trace[-1]["v52_fallback_used"]
    with pytest.raises(ValueError, match="pending_feedback"):
        policy.decide(obs, {})
    before = copy.deepcopy(policy.compcrc.records)
    with pytest.raises(ValueError):
        policy.observe(0.0, math.nan)
    assert policy.compcrc.records == before
    policy.observe(None)
    assert not policy.compcrc.records
    policy.decide(obs, {})
    policy.observe(0.1, 0.2)
    assert len(policy.compcrc.records) == 1
    for control in (policy.compcrc, policy.rank_gap, policy.rag_coverage, policy.kan_hw):
        monkeypatch.setattr(control, "assess", lambda *a, **k: dict(accepted=True))
    policy.decide(obs, {})
    assert not policy.trace[-1]["v52_fallback_used"]
    policy.observe(None, 0.0)
    assert len(policy.compcrc.records) == 1
    monkeypatch.setattr(policy.rag_coverage, "assess", lambda *a: dict(accepted=False))
    monkeypatch.setattr(policy.kan_hw, "assess", lambda *a: dict(accepted=False))
    policy.decide(obs, {})
    assert policy.trace[-1]["v52_fallback_used"]
    assert not policy.trace[-1]["v52_escalation_used"]
    policy.observe(1.0, 1.0)
