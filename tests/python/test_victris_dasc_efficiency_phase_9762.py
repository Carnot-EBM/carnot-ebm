"""Local fixtures for REQ-VICTRIS-9762-DASC/-EFFICIENCY/-PHASE/-ARCHIVE/-PUBLICATION."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import zipfile

import pytest

from carnot.victris import dasc_efficiency_phase_9762 as op

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts/experiments/experiment_9762_v825_victris_dasc_efficiency_phase.py"
spec = importlib.util.spec_from_file_location("v825_9762_runner", CLI)
assert spec is not None and spec.loader is not None
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_spectral_and_weighted_quantile():
    """SCENARIO-VICTRIS-9762-DASC: known Fourier bins and weighted ranks."""
    assert op.spectral([1.0] * 16) == (0.0,) * 4
    feature = op.spectral([math.sin(2 * math.pi * t / 16) for t in range(16)])
    assert sum(feature) == pytest.approx(1)
    assert feature[0] > 0.99
    assert op.quantile([0.1, 0.4, 0.9], [0.2, 0.5, 0.3], 0.7) == 0.4
    assert op.quantile([], [], 0.9) == 1
    for args in [([0.1], [], 0.9), ([float("nan")], [1.0], 0.9), ([0.1], [-1.0], 0.9)]:
        with pytest.raises(ValueError):
            op.quantile(*args)
    with pytest.raises(ValueError):
        op.spectral([float("inf")] * 8)
    with pytest.raises(ValueError):
        op.spectral([0.0])


def test_dasc_causality_transport_and_recursion():
    """REQ-VICTRIS-9762-DASC: matching past spectra receive most residual weight."""
    a = [math.sin(2 * math.pi * t / 16) for t in range(16)]
    b = [math.sin(6 * math.pi * t / 16) for t in range(16)]
    model = op.DASC(window=40, min_window=20, bandwidth=0.2)
    with pytest.raises(ValueError):
        model.observe(0.2)
    for i in range(40):
        model.issue(a if i < 20 else b)
        model.observe(0.2 if i < 20 else 0.8)
    before = model.alpha_t
    issued = model.issue(a)
    assert issued["transport_distance"] >= 0
    assert issued["drift"] <= issued["transport_triangle_bound"] + 1e-12
    assert sum(issued["weights"]) == pytest.approx(1)
    assert issued["n_eff"] >= 1 - 1e-12
    with pytest.raises(ValueError):
        model.issue(b)
    with pytest.raises(ValueError):
        model.observe(float("nan"))
    miss = model.observe(0.9)
    assert model.alpha_t == pytest.approx(before + 0.015 * (0.1 - miss))
    # Freeze a separate full pool to isolate recurrence weighting from drift gating.
    recurring = op.DASC(window=40, min_window=40, bandwidth=0.2)
    for i in range(40):
        recurring.issue(a if i < 20 else b)
        recurring.observe(0.2 if i < 20 else 0.8)
    row = recurring.issue(a)
    assert sum(row["weights"][:20]) > 0.99
    recurring.observe(0.4)
    for alpha, expected in [(-0.1, 1.0), (1.1, -1.0)]:
        model.alpha_t = alpha
        assert model.issue(a)["radius"] == expected
        model.observe(0.5)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: op.DASC(alpha=0),
        lambda: op.DASC(gamma=-1),
        lambda: op.DASC(bandwidth=0),
        lambda: op.DASC(window=2),
        lambda: op.Efficiency(window=0),
        lambda: op.Efficiency(alpha=1),
        lambda: op.PhaseGuard(beta=0.51),
        lambda: op.PhaseGuard(beta=-0.1),
        lambda: op.PhaseGuard(gamma=0),
        lambda: op.PhaseGuard(alpha=float("nan")),
    ],
)
def test_invalid_parameters(factory):
    """REQ-VICTRIS-9762-PHASE: invalid state cannot be admitted."""
    with pytest.raises(ValueError):
        factory()


def test_efficiency_non_cancelling_and_sliding_window():
    """REQ-VICTRIS-9762-EFFICIENCY: CDF deviations cannot cancel in the absolute sum."""
    metrics = op.metrics([0.8, 1.0], [0.2, 0.4], [1.0, 1.0])
    assert metrics["signed_conditional_error"] == pytest.approx(0)
    assert metrics["absolute_conditional_error"] == pytest.approx(0.1)
    assert op.metrics([1.0] * 2, [0.2] * 2, [1.0] * 2)["mean_width"] > metrics["mean_width"]
    learner = op.Efficiency(window=3)
    with pytest.raises(ValueError):
        learner.observe(0.2)
    assert learner.issue() == 1.0
    with pytest.raises(ValueError):
        learner.issue()
    learner.observe(0.8)
    for value in [0.8] * 3 + [0.2] * 3:
        learner.issue()
        learner.observe(value)
    assert learner.issue() == 0.2
    learner.observe(0.2)


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_phase_recurrence_and_pathwise_bound(beta):
    """REQ-VICTRIS-9762-PHASE: independent eta=c*t**(beta-1) reference."""
    model = op.PhaseGuard(beta=beta, allow_unstable=True)
    q, errors = 0.9, 0
    with pytest.raises(ValueError):
        model.observe(0.2)
    for t in range(1, 101):
        assert model.issue() == pytest.approx(q)
        with pytest.raises(ValueError):
            model.issue()
        score = (t % 17) / 17
        miss = score > q
        errors += miss
        q += 0.3 * t ** (beta - 1) * (miss - 0.1)
        model.observe(score)
    assert abs(errors - 10) <= (1.3 / 0.3) * 100 ** (1 - beta)


def test_streams_determinism_and_controller_diagnostics():
    """REQ-VICTRIS-9762-DASC/-EFFICIENCY/-PHASE: nontrivial deterministic streams."""
    first = op.controls()
    assert first == op.controls()
    assert len(first["dasc_rows"]) == 9
    assert len(first["efficiency_rows"]) == 9
    assert len(first["phase_transition_rows"]) == 12
    for rows in first.values():
        assert rows and all(row["passed"] for row in rows)
    stationary = {
        r["beta"]: r for r in first["phase_transition_rows"] if r["stream"] == "stationary"
    }
    assert stationary[0.5]["tail_oscillation"] < stationary[1.0]["tail_oscillation"]
    with pytest.raises(ValueError):
        op.stream("unknown", 1, 2)


def test_archive_and_measurement(tmp_path, monkeypatch):
    """REQ-VICTRIS-9762-ARCHIVE: authenticated continuity and actual current decisions."""
    with pytest.raises(ValueError):
        runner.load_prior(tmp_path)
    prior = runner.load_prior()
    assert len(prior["archive_versions"]) == 25
    monkeypatch.setattr(runner, "PRIOR_SHA", "wrong")
    with pytest.raises(ValueError):
        runner.load_prior()
    monkeypatch.undo()
    measured = runner.measure()
    data = measured["deterministic_work"]
    assert len(data["archive_versions"]) == 26
    assert data["archive_versions"][-1] == "v26_exp9762"
    assert data["conformal_elo_rows"][:25] == prior["conformal_elo_rows"]
    assert measured["within_1000ms_budget"]
    assert len(data["fixture_utility_rows"]) == 26
    path = tmp_path / "work.json"
    runner.atomic_json(path, measured)
    assert runner.replay(path)
    measured["deterministic_work"]["archive_versions"][-1] = "forged"
    runner.atomic_json(path, measured)
    with pytest.raises(ValueError):
        runner.replay(path)
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(runner.ROOT / runner.PRIOR_PATH))
    monkeypatch.setattr(runner, "PRIOR_PATH", str(tmp_path / "prior.json"))
    runner.atomic_json(tmp_path / "prior.json", {"archive_versions": []})
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(tmp_path / "prior.json"))
    with pytest.raises(ValueError):
        runner.load_prior()


def test_wheel_absence_authentication_and_tamper(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9762-ARCHIVE: wheel bytes and installed bytes both authenticate."""
    monkeypatch.delenv("CARNOT_ARENA_SIM_WHEEL", raising=False)
    monkeypatch.setattr(runner.importlib.util, "find_spec", lambda name: None)
    assert not runner.inspect_sim(tmp_path)["arena_sim_installed"]
    package = tmp_path / "arena_sim"
    package.mkdir()
    (package / "__init__.py").write_text("authenticated = True\n")
    wheel = tmp_path / "arena_sim-0.83.0.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("arena_sim/__init__.py", (package / "__init__.py").read_bytes())
    monkeypatch.setattr(runner, "WHEEL_SHA", runner.sha(wheel))
    monkeypatch.setattr(
        runner.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(package / "__init__.py")),
    )
    assert runner.inspect_sim(tmp_path)["authenticated"]
    (package / "__init__.py").write_text("tampered = True\n")
    assert not runner.inspect_sim(tmp_path)["authenticated"]
    monkeypatch.setattr(runner, "WHEEL_SHA", "bad")
    assert not runner.inspect_sim(tmp_path)["authenticated"]


def test_arena_branch_budget_and_cleanup(monkeypatch):
    """REQ-VICTRIS-9762-ARCHIVE: fixtures exercise the adapter, never establish real strength."""
    closed = []

    class Env:
        def __init__(self, opponent):
            self._hello = {}

        def reset(self, seed):
            self.tick = 0
            return {"tick": 0}, {}

        def step(self, turn):
            self.tick += 1
            return {"tick": self.tick}, 0, self.tick == 2, False, {"end": {"result": "win"}}

        def close(self):
            closed.append(True)

    monkeypatch.setitem(sys.modules, "arena_sim", SimpleNamespace(ArenaEnv=Env))
    monkeypatch.setattr(op, "Policy", lambda: SimpleNamespace(decide=lambda obs, hello: {}))
    assert (
        runner.arena_matches({"arena_sim_installed": False, "authenticated": False})[
            "heldout_matches_played"
        ]
        == 0
    )
    real = runner.arena_matches({"arena_sim_installed": True, "authenticated": True})
    assert real["heldout_matches_played"] == 20 and len(closed) == 20
    monkeypatch.setattr(runner.time, "perf_counter_ns", iter([0, 1_001_000_000]).__next__)
    slow = runner.arena_matches({"arena_sim_installed": True, "authenticated": True})
    assert not slow["within_1000ms_budget"]
    assert slow["heldout_matches_played"] == 0


def test_import_scan_subprocess_and_atomic_guards(tmp_path):
    """REQ-VICTRIS-9762-PUBLICATION: actual exit failures, deadlines, AST and size bound."""
    for folder in ["python", "tests", "scripts"]:
        (tmp_path / folder).mkdir()
    source = tmp_path / "tests/test_old.py"
    source.write_text("from carnot.victris import dasc_efficiency_phase_9762\n")
    assert runner.importers(tmp_path) == ["tests/test_old.py"]
    source.write_text("# dasc_efficiency_phase_9762 is only a comment\n")
    assert runner.importers(tmp_path) == []
    ok = runner.run_command([sys.executable, "-c", 'print("ran")'], "ok", tmp_path)
    assert ok["exit_code"] == 0 and not ok["timed_out"]
    bad = runner.run_command([sys.executable, "-c", "raise SystemExit(3)"], "bad", tmp_path)
    assert bad["exit_code"] == 3
    deadline = runner.run_command(
        [sys.executable, "-c", "import time; time.sleep(10)"], "deadline", tmp_path, timeout=0.01
    )
    assert deadline["timed_out"]
    with pytest.raises(ValueError):
        runner.atomic_json(tmp_path / "large.json", {"x": "a" * 10_000_000})


def fixture_work():
    return dict(
        deterministic_work=dict(
            archive_versions=["v1_exp9258"] * 25 + ["v26_exp9762"],
            dasc_rows=[{"passed": True}],
            efficiency_rows=[{"passed": True}],
            phase_transition_rows=[{"passed": True}],
            conformal_elo_rows=[],
            fixture_utility_rows=[],
        ),
        reproducibility_checksum="fixture",
        source_hashes=[],
        direct_importers=[],
        simulator_receipt={
            "arena_sim_installed": False,
            "authenticated": False,
            "wheel_observed_sha256": None,
        },
        arena={
            "heldout_matches_played": 0,
            "arena_strength_established": False,
            "within_1000ms_budget": True,
            "max_tick_ms": 0.0,
            "matches": [],
        },
        within_1000ms_budget=True,
        max_tick_ms=0.1,
        current_work_receipts=[],
    )


def test_gate_policy_isolation_and_replay(tmp_path, monkeypatch):
    """REQ-VICTRIS-9762-PUBLICATION: all current checks matter; health never gates."""
    work = fixture_work()
    checks = [dict(name=n, exit_code=0, timed_out=False) for n in runner.CHECKS]
    cov = dict(percent=100.0, missing=[], excluded=[])
    health = dict(
        ran=["historical"],
        passed=[],
        failed=["failure"],
        timeouts=["timeout"],
        wall_time_s=1,
        affects_gate=False,
    )
    good = runner.build(work, checks, cov, health)
    assert good["victris_v26_ready_score"] == 1 and good["verdict_class"] == "null"
    assert runner.build(work, [], cov, health)["victris_v26_ready_score"] == 0
    assert (
        runner.build(work, checks, dict(percent=99.0, missing=[1], excluded=[]), health)[
            "victris_v26_ready_score"
        ]
        == 0
    )
    work["direct_importers"] = ["tests/test_old.py"]
    assert runner.build(work, checks, cov, health)["victris_v26_ready_score"] == 0
    work["direct_importers"] = []
    work["arena"]["arena_strength_established"] = True
    assert runner.build(work, checks, cov, health)["verdict_class"] == "positive"
    work["arena"]["arena_strength_established"] = False
    work["reproducibility_checksum"] = runner.digest(work["deterministic_work"])
    good = runner.build(work, checks, cov, health)
    monkeypatch.setattr(runner, "measure", lambda: work)
    path = tmp_path / "replay.json"
    runner.atomic_json(path, good)
    assert runner.replay(path)
    good["victris_v26_ready_score"] = 0
    runner.atomic_json(path, good)
    with pytest.raises(ValueError):
        runner.replay(path)


def test_main_publication_and_replay_entrypoint(tmp_path, monkeypatch):
    """REQ-VICTRIS-9762-PUBLICATION: complete runner with external tools replaced locally."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    work = fixture_work()
    work["reproducibility_checksum"] = runner.digest(work["deterministic_work"])
    monkeypatch.setattr(runner, "measure", lambda: work)

    def command(argv, name, raw, timeout=300):
        if name == "adversarial":
            candidate = json.loads((raw / "candidate.json").read_bytes())
            assert candidate["runner_identity"]["executable"] == sys.executable
            assert candidate["phase_timings_s"]
        if name == "owned_pytest":
            runner.atomic_json(
                raw / "coverage.json",
                dict(
                    totals={"percent_covered": 100.0},
                    files={p: {"missing_lines": [], "excluded_lines": []} for p in runner.OWNED},
                ),
            )
        log = raw / f"{name}.log"
        log.write_text(
            "FAILED tests/python/test_historical.py::test_bad\n" if name == "health" else "passed\n"
        )
        return dict(
            name=name,
            command=argv,
            exit_code=1 if name == "health" else 0,
            timed_out=name == "health",
            wall_time_s=0.01,
            log=runner.reference(log),
        )

    monkeypatch.setattr(runner, "run_command", command)
    assert runner.main(["--date", "20261203"]) == 0
    output = tmp_path / "results" / f"{runner.NAME}.json"
    artifact = json.loads(output.read_bytes())
    assert artifact["victris_v26_ready_score"] == 1
    assert artifact["health_run"]["failed"] and artifact["health_run"]["timeouts"]
    assert artifact["health_run"]["affects_gate"] is False
    assert artifact["phase_timings_s"] and artifact["runner_identity"]
    assert runner.main(["--replay", str(output)]) == 0
    cov = runner.coverage_summary(tmp_path / "missing.json")
    assert cov["percent"] == 0
    monkeypatch.setattr(
        runner,
        "run_command",
        lambda argv, name, raw, timeout=300: dict(
            command=argv,
            name=name,
            exit_code=2,
            timed_out=False,
            wall_time_s=0,
            log=runner.reference(output),
        ),
    )
    assert runner.main(["--date", "20261203"]) == 1


def test_script_main_guard(monkeypatch):
    """REQ-VICTRIS-9762-PUBLICATION: executable entry point is exercised without a live run."""
    monkeypatch.setattr(sys, "argv", [str(CLI), "--help"])
    with pytest.raises(SystemExit) as done:
        runpy.run_path(str(CLI), run_name="__main__")
    assert done.value.code == 0
