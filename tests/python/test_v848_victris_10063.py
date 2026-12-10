"""REQ-V848-VICTRIS-1 through REQ-V848-VICTRIS-6: owned controller checks."""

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

import experiment_10063_v848_victris_scrc_ctrc_tbik as runner
import carnot.games.victris_v49_10063 as op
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
    """REQ-V848-VICTRIS-6: strict imports avoid implicit helper exports."""
    assert op.V48Policy.__module__ == "carnot.games.victris_v48_10049"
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
    assert "1000" not in inspect.getsource(test_policy_new_controls)


def test_identity_archive_and_current_gates(work):
    """REQ-V848-VICTRIS-5/6: health and historical readiness never gate."""
    health = dict(failed=["old failure"], timeouts=["old timeout"])
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.848"
    assert a["task_id"] == "exp10063-victris-scrc-ctrc-tbik"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 10063
    assert type(a["random_seed"]) is int and a["random_seed"] == 10063
    assert a["reproducibility_checksum"] == "sha256:" + digest(a["deterministic_work"])
    assert len(a["reproducibility_checksum"]) == 71
    assert a["victris_v49_ready_score"] == 1 and a["verdict_class"] == "null"
    assert a["honest_verdict"].startswith("complete_null")
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["generation"] == 49 and len(a["rows"]) == len(a["per_unit_rows"]) == 49
    assert a["archive_versions"][-1] == "v49_exp10063"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert len(a["conformal_elo_summary"]["matchups"]) == 1176
    assert (
        a["conformal_elo_summary"]["calibration_seed"]
        != a["conformal_elo_summary"]["evaluation_seed"]
    )
    assert a["heldout_matches_played"] == 0 and not a["arena_strength_established"]
    assert a["target_model"] == "not_applicable_no_model_load"
    assert a["MODEL_SPECS"] == [] and not a["verifier_is_oracle"]
    assert a["inference_substrate_class"] == "no_model_load"
    assert a["external_1000ms_budget_passed"] is True
    assert a["owned_statement_coverage"]["percent"] == 100.0
    assert len(json.dumps(a).encode()) < 10_000_000
    for name in (
        "scrc_i_summary",
        "ctrc_tail_risk_summary",
        "tbik_invariance_summary",
        "csa_eprocess_summary",
    ):
        assert a[name]["trace"]
    assert runner.build(work, [], coverage(), health)["victris_v49_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v49_ready_score"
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
                "victris_v49_ready_score"
            ]
            == 0
        )
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[0.1]])


def test_verifier_unified_predicate(tmp_path):
    """SCENARIO-V848-VICTRIS-6: clean/info pass, warning/critical fail closed."""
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
    """REQ-V848-VICTRIS-5/6: reject invented history and rehashed reductions."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    prior = tmp_path / runner.PRIOR_PATH
    prior.parent.mkdir(parents=True)
    atomic_json(prior, dict(archive_versions=[]))
    monkeypatch.setattr(runner, "PRIOR_SHA", sha(prior))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_consumer.py").write_text("from carnot.games import victris_v49_10063\n")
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
    """SCENARIO-V848-VICTRIS-6: completed owned gates precede bounded health."""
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
    assert a["victris_v49_ready_score"] == 1 and a["health_run"]["failed"]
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
    import carnot.games.victris_v49_10063 as real_op

    monkeypatch.setattr(
        real_op, "conformal_elo", lambda *args: work["deterministic_work"]["conformal_elo_summary"]
    )
    # Run the real entrypoint in a fresh module namespace.
    monkeypatch.setattr(sys, "argv", [str(real), "--help"])
    with pytest.raises(SystemExit) as ended:
        runpy.run_path(str(real), run_name="__main__")
    assert ended.value.code == 0


def test_optional_arena_absence_heldout_completion_safety_and_budget(monkeypatch):
    """REQ-V848-VICTRIS-5: only completed heldout games count; no training."""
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
    """SCENARIO-V848-VICTRIS-6: a cold child recomputes work without checkout path hints."""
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


def test_scrc_two_stage_pac_and_validation():
    """REQ-V848-VICTRIS-1: certify actionable risk after calibration-only selection."""
    controller = op.SCRCIController()
    assert controller.stabilize()["threshold"] > 1
    for _ in range(512):
        controller.observe(0.9, 0.0)
    summary = controller.stabilize()
    assert summary == controller.stabilize()
    assert summary["certified"] and summary["threshold"] == 0.0
    assert summary["selection_threshold"] == 0.75
    assert summary["selection_lcb"] > 0
    assert summary["numerator_ucb"] <= summary["alpha"] * summary["selection_lcb"]
    assert summary["grid_pairs"] == 25 and summary["calibration_n"] == 512
    assert "actionable" in summary["risk_denominator"]
    before = list(controller.records)
    for score, loss in [(math.nan, 0), (-1, 0), (1, 2)]:
        with pytest.raises(ValueError):
            controller.observe(score, loss)
    assert controller.records == before
    for _ in range(512):
        controller.observe(0.9, 1.0)
    assert controller.stabilize()["threshold"] >= 0.75


def test_ctrc_fractional_cvar_tail_and_monotone_bounds():
    """REQ-V848-VICTRIS-2: exact tail weights include the fractional boundary."""
    tail = op.CTRCController(beta=0.625)
    assert tail.summarize([])["upper_bound"] == 1
    result = tail.summarize([0.0, 0.2, 0.4, 1.0])
    assert result["empirical_cvar"] == pytest.approx((0.5 * 0.4 + 1.0) / 1.5)
    assert sum(result["l_weights"]) == pytest.approx(1)
    assert result["upper_bound"] >= result["empirical_cvar"]
    assert tail.summarize([0.0] * 512)["upper_bound"] < 0.5
    assert tail.summarize([1.0] * 512)["upper_bound"] == 1
    assert tail.stabilize()["threshold"] > 1
    for _ in range(512):
        tail.observe(0.9, 0.0)
    assert tail.stabilize()["threshold"] == 0.0
    for _ in range(512):
        tail.observe(0.9, 1.0)
    assert tail.stabilize()["threshold"] > 0.9
    for value in (0, 1, math.nan):
        with pytest.raises(ValueError):
            op.CTRCController(beta=value)
    with pytest.raises(ValueError):
        tail.summarize([math.inf])


def test_tbik_chunk_and_batch_invariance_and_blocklock():
    """REQ-V848-VICTRIS-3: every partition keeps the same binary tree and score bits."""
    guard = op.TBIKGuard()
    parts = [[1e16, 1.0, -1e16, 1.0], [0.1, 0.2]]
    canonical = guard.reduce(parts[0], 1)
    for chunk in (1, 2, 3, 4, 7, 16):
        assert guard.reduce(parts[0], chunk).hex() == canonical.hex()
        result = guard.verify(parts, [math.fsum(parts[0]), 0.3], [True, True], chunk)
        assert result["invariant"] and result["rollback"]
        assert result["index"] == 0 and result["fixed_width"] == 16
        batched = [guard.verify([row], [sum(row)], [True], chunk)["score_bits"][0] for row in parts]
        assert batched == result["score_bits"]
    assert not guard.verify([[0.0]], [0.0], [True])["rollback"]
    for values, chunk in [([], 1), ([0.0] * 17, 1), ([math.inf], 1), ([0.0], 0), ([0.0], True)]:
        with pytest.raises(ValueError):
            guard.reduce(values, chunk)
    with pytest.raises(ValueError):
        guard.verify([[0.0]], [0.0], [False])
    with pytest.raises(ValueError):
        guard.reduce([1e308, 1e308], 1)


def test_csa_ville_predictable_capital_and_current_certificates():
    """REQ-V848-VICTRIS-4: fixed bets precede labels and unsafe evidence removes certification."""
    monitor = op.CSAEProcess()
    assert monitor.snapshot()["threshold"] > 1
    initial = monitor.snapshot()
    monitor.observe(0.1, None)
    assert monitor.snapshot() == initial
    for _ in range(100):
        monitor.observe(0.9, 0.0)
    good = monitor.snapshot()
    assert good["threshold"] == 0 and good["certified"]
    assert good["ville_boundary"] == len(op.GRID) / good["delta"]
    assert good["rows"][-1]["log_e"] == 0
    for _ in range(100):
        monitor.observe(0.9, 1.0)
    assert not monitor.snapshot()["certified"]
    assert monitor.snapshot()["rows"][0]["log_e"] < good["rows"][0]["log_e"]
    alpha = monitor.alpha
    assert (1 - alpha) * (1 + 0.5 * alpha) + alpha * (1 + 0.5 * (alpha - 1)) == pytest.approx(1)
    with pytest.raises(ValueError):
        monitor.observe(0.9, math.nan)


def test_policy_new_controls(monkeypatch):
    """REQ-V848-VICTRIS-1/2/3/4: legal moves use current certificates and released paired labels."""
    policy = op.Policy()
    obs = synthetic_tactical_observations()[0]["obs"]
    with pytest.raises(ValueError, match="no_pending"):
        policy.observe(None)
    turn = policy.decide(obs, {})
    assert turn in generate_candidate_turns(sanitize_observation(obs))
    assert policy.trace[-1]["fallback_used"]
    assert not policy.trace[-1]["action_certified"]
    assert policy.trace[-1]["tbik"]["invariant"]
    with pytest.raises(ValueError, match="pending_feedback"):
        policy.decide(obs, {})
    for loss, omission in [(math.nan, None), (0, math.inf)]:
        with pytest.raises(ValueError):
            policy.observe(loss, omission)
    policy.observe(None)
    assert not policy.scrc.records and not policy.ctrc.records
    policy.decide(obs, {})
    policy.observe(0.0, 0.0)
    assert len(policy.scrc.records) == len(policy.ctrc.records) == 1
    assert policy.csa.snapshot()["released_n"] == 1
    for control in (policy.scrc, policy.ctrc):
        monkeypatch.setattr(control, "stabilize", lambda: dict(threshold=0.0))
    monkeypatch.setattr(policy.csa, "snapshot", lambda: dict(threshold=0.0))
    policy.decide(obs, {})
    assert not policy.trace[-1]["fallback_used"] and policy.trace[-1]["action_certified"]
    policy.observe(None)
