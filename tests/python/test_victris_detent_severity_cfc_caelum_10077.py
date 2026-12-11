"""REQ-V849-VICTRIS-1 through REQ-V849-VICTRIS-6: owned controller checks."""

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

import experiment_10077_v849_victris_detent_severity_cfc_caelum as runner
import carnot.games.victris_detent_severity_cfc_caelum_10077 as op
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
    """REQ-V849-VICTRIS-6: strict imports avoid implicit helper exports."""
    assert op.V49Policy.__module__ == "carnot.games.victris_v49_10063"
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
    """REQ-V849-VICTRIS-5/6: health and historical readiness never gate."""
    health = dict(failed=["old failure"], timeouts=["old timeout"])
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.849"
    assert a["task_id"] == "exp10077-victris-detent-severity-cfc-caelum"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 10077
    assert type(a["random_seed"]) is int and a["random_seed"] == 10077
    assert a["reproducibility_checksum"] == "sha256:" + digest(a["deterministic_work"])
    assert len(a["reproducibility_checksum"]) == 71
    assert a["victris_v50_ready_score"] == 1 and a["verdict_class"] == "null"
    assert a["honest_verdict"].startswith("complete_null")
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["generation"] == 50 and len(a["rows"]) == len(a["per_unit_rows"]) == 50
    assert a["archive_versions"][-1] == "v50_exp10077"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert len(a["conformal_elo_summary"]["matchups"]) == 1225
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
        "detent_summary",
        "severity_summary",
        "cfc_pac_summary",
        "caelum_summary",
    ):
        assert a[name]["trace"]
    assert runner.build(work, [], coverage(), health)["victris_v50_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v50_ready_score"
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
                "victris_v50_ready_score"
            ]
            == 0
        )
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[0.1]])


def test_verifier_unified_predicate(tmp_path):
    """SCENARIO-V849-VICTRIS-6: clean/info pass, warning/critical fail closed."""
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
    """REQ-V849-VICTRIS-5/6: reject invented history and rehashed reductions."""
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
        "from carnot.games import victris_detent_severity_cfc_caelum_10077\n"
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
    """SCENARIO-V849-VICTRIS-6: completed owned gates precede bounded health."""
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
    assert a["victris_v50_ready_score"] == 1 and a["health_run"]["failed"]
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
    import carnot.games.victris_detent_severity_cfc_caelum_10077 as real_op

    monkeypatch.setattr(
        real_op, "conformal_elo", lambda *args: work["deterministic_work"]["conformal_elo_summary"]
    )
    # Run the real entrypoint in a fresh module namespace.
    monkeypatch.setattr(sys, "argv", [str(real), "--help"])
    with pytest.raises(SystemExit) as ended:
        runpy.run_path(str(real), run_name="__main__")
    assert ended.value.code == 0


def test_optional_arena_absence_heldout_completion_safety_and_budget(monkeypatch):
    """REQ-V849-VICTRIS-5: only completed heldout games count; no training."""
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
    """SCENARIO-V849-VICTRIS-6: a cold child recomputes work without checkout path hints."""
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


def test_detent_pins_and_replay():
    """REQ-V849-VICTRIS-1: changed dispatch or score bits cannot train."""
    guard = op.DetentGuard()
    parts = [[1e16, 1.0, -1e16, 1.0], [0.1, 0.2]]
    receipt = guard.verify(parts, dict(op.PINS))
    assert receipt["accepted"]
    assert receipt == guard.verify(parts, dict(op.PINS), receipt["score_bits"])
    for pins, bits in [({**op.PINS, "chunk_size": 2}, None), (op.PINS, ["bad"])]:
        with pytest.raises(ValueError, match="detent"):
            guard.verify(parts, pins, bits)
    assert not op.DetentGuard().verify([[0.0]], op.PINS)["rollback"]


def test_severity_weighting_and_bounds():
    """REQ-V849-VICTRIS-2: a severe error outweighs benign slips."""
    controller = op.SeverityController()
    assert not controller.snapshot()["certified"]
    assert controller.weight(1, 1) > 20 * controller.weight(0.1, 0.1)
    for _ in range(600):
        controller.observe(0.1, 0.1)
    assert len(controller.losses) == 512 and controller.snapshot()["certified"]
    for _ in range(512):
        controller.observe(1.0, 1.0)
    assert not controller.snapshot()["certified"]
    for bad in [-1, 2, math.inf, math.nan]:
        with pytest.raises(ValueError):
            controller.observe(bad, 0.1)


def test_feature_conditional_pac_quantiles():
    """REQ-V849-VICTRIS-3: sample correction and fixed cells govern thresholds."""
    controller = op.CFCPACController()
    assert not controller.threshold(0.1)["certified"]
    for _ in range(600):
        controller.observe(0.1, 0.1, 0.0)
        controller.observe(0.9, 0.1, 1.0)
    easy, hard = controller.threshold(0.1), controller.threshold(0.9)
    assert easy["certified"] and easy["threshold"] > hard["threshold"]
    assert easy["shrunk_alpha"] < 0.2 and easy["rank"] <= easy["calibration_n"] == 512
    assert len(controller.cells[0]) == 512
    assert controller.threshold(0.5)["threshold"] < 0
    assert controller.cell(1.0) == 3
    with pytest.raises(ValueError):
        controller.observe(math.nan, 0.0, 0.0)


def test_caelum_risk_decomposition():
    """REQ-V849-VICTRIS-4: ambiguity clarifies; disagreement abstains."""
    controller = op.CAELUMController()
    safe = controller.assess([[1.0, 0.0], [1.0, 0.0]], 0.9)
    ambiguous = controller.assess([[0.5, 0.5], [0.5, 0.5]], 0.9)
    uncertain = controller.assess([[1.0, 0.0], [0.0, 1.0]], 0.9)
    assert safe["decision"] == "act"
    assert ambiguous["decision"] == "clarify" and ambiguous["aleatoric"] == pytest.approx(1)
    assert uncertain["decision"] == "abstain" and uncertain["epistemic"] == pytest.approx(1)
    assert controller.assess([[1.0]], 0.1)["decision"] == "abstain"
    for ensemble in [[], [[]], [[0.2, 0.2]], [[1.0], [0.5, 0.5]], [[math.nan]]]:
        with pytest.raises(ValueError):
            controller.assess(ensemble, 0.9)


def test_policy_new_controls(monkeypatch):
    """REQ-V849-VICTRIS-1/2/3/4: act only after all current controls accept."""
    policy = op.Policy()
    obs = synthetic_tactical_observations()[0]["obs"]
    with pytest.raises(ValueError, match="no_pending"):
        policy.observe(None)
    turn = policy.decide(obs, {})
    assert turn in generate_candidate_turns(sanitize_observation(obs))
    assert policy.trace[-1]["fallback_used"]
    assert policy.trace[-1]["detent"]["accepted"]
    with pytest.raises(ValueError, match="pending_feedback"):
        policy.decide(obs, {})
    for loss, omission in [(math.nan, None), (0, math.inf)]:
        with pytest.raises(ValueError):
            policy.observe(loss, omission)
    policy.observe(None)
    assert not policy.severity.losses
    policy.decide(obs, {})
    policy.observe(0.0, 0.0)
    assert len(policy.severity.losses) == 1
    monkeypatch.setattr(policy.severity, "snapshot", lambda: dict(certified=True))
    monkeypatch.setattr(policy.cfc, "threshold", lambda x: dict(threshold=1.0, certified=True))
    monkeypatch.setattr(policy.caelum, "assess", lambda *args: dict(decision="act"))
    policy.decide(obs, {})
    assert not policy.trace[-1]["fallback_used"] and policy.trace[-1]["action_certified"]
    policy.observe(None, 0.0)


def test_strict_types_and_dispatch_geometry():
    """REQ-V849-VICTRIS-1/6: reject unbounded replay and require strict owned types."""
    for parts in ([], [[0.0]] * 65):
        with pytest.raises(ValueError, match="geometry"):
            op.DetentGuard().verify(parts, op.PINS)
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
    """REQ-V849-VICTRIS-6: preserve failed output and stop a child at its safety cap."""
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
