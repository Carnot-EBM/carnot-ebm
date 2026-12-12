"""REQ-V855-VICTRIS-1 through REQ-V855-VICTRIS-5: owned controller checks."""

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

import experiment_10156_v855_victris_cic_kanforget_thermo_decouple as runner
import carnot.reporting.victris_v56_10156 as op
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
    """REQ-V855-VICTRIS-5: strict imports avoid implicit helper exports."""
    assert op.V55Policy.__module__ == "carnot.reporting.victris_v55_10144"
    assert runner.digest.__module__ == "experiment_9811_v829_victris_scrc_ocpq_tecp"
    assert runner.code_importers.__module__ == "carnot.testing.code_importers"
    tree = ast.parse(Path(__file__).read_text())
    timing_names = {
        "tick_ms",
        "max_tick_ms",
        "wall_time_s",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            assert not any(
                isinstance(x, ast.Constant) and x.value in timing_names
                for x in ast.walk(node.test)
                if isinstance(x, ast.Constant) and isinstance(x.value, str)
            )


def test_identity_archive_and_current_gates(work):
    """REQ-V855-VICTRIS-5/6: health and historical readiness never gate."""
    health = dict(failed=["old failure"], timeouts=["old timeout"])
    a = runner.build(work, checks(work), coverage(), health)
    assert type(a["duration_s"]) is float and math.isfinite(a["duration_s"]) and a["duration_s"] > 0
    assert a["milestone"] == "2026.12.854"
    assert a["task_id"] == "exp10156-victris-cic-kanforget-thermo-decouple"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 10156
    assert type(a["random_seed"]) is int and a["random_seed"] == 10156
    assert a["reproducibility_checksum"] == "sha256:" + digest(a["deterministic_work"])
    assert len(a["reproducibility_checksum"]) == 71
    assert a["victris_v56_ready_score"] == 1 and a["verdict_class"] == "null"
    assert a["honest_verdict"].startswith("complete_null")
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["generation"] == 56 and len(a["rows"]) == len(a["per_unit_rows"]) == 56
    assert a["generation_count"] == 56 and a["archive_versions"][0] == "v1_exp9258"
    assert a["archive_versions"][-1] == "v56_exp10156"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert len(a["conformal_elo_summary"]["matchups"]) == 1540
    assert (
        a["conformal_elo_summary"]["calibration_seed"]
        != a["conformal_elo_summary"]["evaluation_seed"]
    )
    assert a["heldout_matches_played"] == 0 and not a["arena_strength_established"]
    assert a["arena_sim_installed"] is False
    assert a["target_model"] == "not_applicable_no_model_load"
    assert a["MODEL_SPECS"] == [] and not a["verifier_is_oracle"]
    assert a["inference_substrate"] == "no_model_load_victris_v56"
    assert a["generated_tokens"] == 0
    assert a["inference_substrate_class"] == "no_model_load"
    assert a["external_1000ms_budget_passed"] is True
    assert a["owned_statement_coverage"]["percent"] == 100.0
    assert len(json.dumps(a).encode()) < 10_000_000
    for name in (
        "cic_guard_summary",
        "kan_forgetting_guard_summary",
        "thermo_decoupling_guard_summary",
        "equilibrium_budget_guard_summary",
    ):
        assert a[name]["trace"]
    assert runner.build(work, [], coverage(), health)["victris_v56_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v56_ready_score"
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
                "victris_v56_ready_score"
            ]
            == 0
        )
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[0.1]])


def test_verifier_unified_predicate(tmp_path):
    """SCENARIO-V855-VICTRIS-5: clean/info pass, warning/critical fail closed."""
    path = tmp_path / "verifier.json"
    receipt = dict(log=dict(path=str(path)), exit_code=0, timed_out=False)
    for severity, flags, expected in [
        (-1, [], True),
        (0, [dict(severity="info")], True),
        (1, [dict(severity="warning")], False),
        (2, [dict(severity="critical")], False),
    ]:
        atomic_json(
            path,
            dict(
                reports=[
                    dict(loaded=True, max_severity=severity, flags=flags, flag_count=len(flags))
                ]
            ),
        )
        checked = {**receipt, "exit_code": int(bool(flags))}
        assert runner.verifier_check(checked)["passed"] is expected
        if severity == 0:
            assert len(flags) >= 1 and checked["exit_code"] == 1
            assert runner.verifier_check(checked)["passed"] is True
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
    """REQ-V855-VICTRIS-5/6: reject invented history and rehashed reductions."""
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
        "from carnot.reporting import victris_v56_10156\n"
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
    """SCENARIO-V855-VICTRIS-5: completed owned gates precede bounded health."""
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
            assert all(n in seen for n in runner.CHECKS)
            assert timeout <= (30 if name == "health_e2e" else 85)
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
    assert runner.main(["--date", "20261212"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    a = json.loads(path.read_bytes())
    assert a["victris_v56_ready_score"] == 1 and a["health_run"]["failed"]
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
    import carnot.reporting.victris_v56_10156 as real_op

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
    """REQ-V855-VICTRIS-5: only completed heldout games count; no training."""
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
    """SCENARIO-V855-VICTRIS-5: a cold child recomputes work without checkout path hints."""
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
    """REQ-V855-VICTRIS-1/6: reject unbounded replay and require strict owned types."""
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
    """REQ-V855-VICTRIS-5: preserve failed output and stop a child at its safety cap."""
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


def test_final_schema_strict_row_lint(work, tmp_path):
    """SCENARIO-V855-VICTRIS-5: the final schema passes strict row lint."""
    path = tmp_path / "final.json"
    artifact = runner.build(work, checks(work), coverage(), {})
    atomic_json(path, artifact)
    assert path.stat().st_size < 10_000_000
    runner.progress("test_row_lint_before")
    result = subprocess.run(
        [
            sys.executable,
            str(runner.ROOT / "scripts/verdict_row_consistency_lint.py"),
            "--strict",
            str(path),
        ],
        capture_output=True,
        timeout=60,
    )
    runner.progress("test_row_lint_after")
    assert result.returncode == 0, result.stdout.decode() + result.stderr.decode()


def test_duration_missing_is_rejected(work, tmp_path):
    """REQ-V855-VICTRIS-5: missing measured duration must fail closed."""
    artifact = runner.build(work, checks(work), coverage(), {})
    assert type(artifact["duration_s"]) is float
    assert math.isfinite(artifact["duration_s"]) and artifact["duration_s"] > 0
    # A synthetic model claim exercises the verifier's duration rule without loading a model.
    artifact.update(
        inference_substrate="live_llm_inference",
        inference_substrate_class="model_load_no_generation",
        target_model="synthetic_duration_fixture",
        preconditions_checked=dict(synthetic_fixture=True),
    )
    del artifact["duration_s"]
    path = tmp_path / "missing_duration.json"
    atomic_json(path, artifact)
    receipt = runner.run_command(
        [sys.executable, "scripts/adversarial_verify.py", str(path), "--json"],
        "missing_duration",
        tmp_path,
        timeout=60,
    )
    report = json.loads(Path(receipt["log"]["path"]).read_bytes())
    assert receipt["exit_code"] != 0
    assert any("duration_s" in flag["detail"] for r in report["reports"] for flag in r["flags"])
    assert not runner.verifier_check(receipt)["passed"]


def test_cic_released_risk_and_kan_retention():
    """SCENARIO-V855-VICTRIS-1/2: released losses control acceptance and retention."""
    cic, kan = op.CICGuard(), op.KANForgettingGuard()
    assert not cic.assess(0.0)["accepted"]
    assert not kan.assess(0.0)["accepted"]
    cic.observe(None)
    kan.observe(0.0, None)
    assert cic.records == kan.records == []
    for _ in range(16):
        cic.observe(0.0)
        kan.observe(0.0, 0.0)
    assert cic.assess(0.0)["accepted"]
    assert not cic.assess(1.0)["accepted"]
    assert not cic.assess(0.0)["formal_risk_guarantee"]
    assert kan.assess(0.0)["accepted"]
    assert not kan.assess(1.0)["accepted"]
    for _ in range(8):
        kan.observe(0.0, 1.0)
    assert not kan.assess(0.0)["accepted"]
    assert kan.assess(0.0)["forgetting_gap"] == 1.0
    assert not kan.assess(0.0)["spline_model_trained"]
    for _ in range(520):
        kan.observe(1.0, 0.25)
    assert len(kan.records) == 512 and kan.assess(1.0)["accepted"]
    for feature, loss in [(math.nan, 0.0), (0.0, math.inf), (True, None)]:
        before = list(kan.records)
        with pytest.raises(ValueError):
            kan.observe(feature, loss)
        assert before == kan.records
    for invalid in [math.nan, math.inf, True, -0.1, 1.1]:
        with pytest.raises(ValueError):
            cic.assess(invalid)
        with pytest.raises(ValueError):
            kan.assess(invalid)


def test_thermodynamic_proxies():
    """SCENARIO-V855-VICTRIS-3/4: entropy and operation budgets cannot certify accuracy."""
    decouple, equilibrium = op.ThermoDecouplingGuard(), op.EquilibriumBudgetGuard()
    assert decouple.assess(0.5, 0.5)["accepted"]
    assert not decouple.assess(0.5, 0.0)["accepted"]
    assert not decouple.assess(0.5, 0.5)["accuracy_certified"]
    first = equilibrium.assess([0.0, 0.5], 0, 0.0)
    assert first["accepted"] and first["operations"] == 8
    assert not first["hardware_speedup_claimed"]
    assert not equilibrium.assess([0.0, 0.5], 1, 0.0)["accepted"]
    assert not equilibrium.assess([0.0, 0.5], 0, 1.0)["accepted"]
    assert not equilibrium.assess([0.0, 0.5], 0, 0.0, 4)["accepted"]
    assert equilibrium.assess([0.0], 0, 0.0)["best_index"] == 0
    for args in [
        ([], 0, 0.0),
        ([math.nan], 0, 0.0),
        ([0.0], -1, 0.0),
        ([0.0], True, 0.0),
        ([0.0], 0, math.inf),
        ([0.0] * 65, 0, 0.0),
        ([0.0], 0, 0.0, True),
        ([0.0], 0, 0.0, 0),
        ([0.0], 0, 0.0, 257),
    ]:
        with pytest.raises(ValueError):
            equilibrium.assess(*args)
    with pytest.raises(ValueError):
        decouple.assess(math.nan, 0.0)
    with pytest.raises(ValueError):
        decouple.assess(0.0, True)


def test_policy_legal_actions_and_feedback(monkeypatch):
    """SCENARIO-V855-VICTRIS-4: bind released labels to the final legal action."""
    policy = op.Policy()
    obs = synthetic_tactical_observations()[0]["obs"]
    with pytest.raises(ValueError, match="no_pending"):
        policy.observe(None)
    turn = policy.decide(obs, {})
    assert turn in generate_candidate_turns(sanitize_observation(obs))
    assert policy.pending["key"] == json.dumps(turn, sort_keys=True)
    assert policy.trace[-1]["v56_fallback_used"]
    for loss, critical in [(math.nan, 0.0), (0.0, math.nan)]:
        before = list(policy.kan_forgetting.records)
        with pytest.raises(ValueError):
            policy.observe(loss, critical)
        assert policy.kan_forgetting.records == before
    with pytest.raises(ValueError, match="pending_feedback"):
        policy.decide(obs, {})
    policy.observe(None)
    assert not policy.cic.records and not policy.kan_forgetting.records
    policy.decide(obs, {})
    policy.observe(0.0, 0.0)
    assert policy.cic.records and policy.kan_forgetting.records
    for guard in (policy.cic, policy.kan_forgetting, policy.thermo_decoupling):
        monkeypatch.setattr(guard, "assess", lambda *a: dict(accepted=True))
    original = policy.equilibrium_budget.assess
    monkeypatch.setattr(
        policy.equilibrium_budget, "assess", lambda *a: {**original(*a), "accepted": True}
    )
    policy.decide(obs, {})
    assert not policy.trace[-1]["v56_fallback_used"]
    policy.observe(0.0)
