"""REQ-VICTRIS-9837: independent arithmetic, label custody and honest evidence."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

from carnot.victris import victris_laci_cop_retro_9837 as op

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts/experiments/experiment_9837_v831_victris_laci_cop_retro.py"
SPEC = importlib.util.spec_from_file_location("v831_runner", CLI)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_laci_local_burst_and_exact_weighting():
    """SCENARIO-VICTRIS-9837-LACI: local collapse cannot hide in global means."""
    model = op.LACI(window=4)
    numerator = denominator = 0.0
    errors = []
    level = 0.1
    for covered in [True] * 100 + [False] * 4 + [True] * 8:
        errors.append(int(not covered))
        local = sum(errors[-4:]) / len(errors[-4:])
        excess = max(0.0, local - 0.1)
        numerator = 0.95 * numerator + excess * errors[-1]
        denominator = 0.95 * denominator + excess
        expected = numerator / denominator if denominator else errors[-1]
        level += 0.02 * (0.1 - expected)
        result = model.record(covered)
        assert result["weighted_error"] == pytest.approx(expected)
        assert model.level == pytest.approx(level)
        assert result["local_miscoverage"] == local
        if len(errors) == 104:
            assert local == 1 and result["global_miscoverage"] < 0.04
    assert len(model.errors) == 4
    with pytest.raises(ValueError):
        model.record(1)
    assert op.quantile([], 0.1) == math.inf
    assert op.quantile([1, 2, 3], 0.5) == 2
    assert op.quantile([1], 0) == math.inf
    assert op.quantile([1], 1) == -math.inf


def test_cop_equations_and_adversarial_fallback():
    """SCENARIO-VICTRIS-9837-COP: actual issued errors drive the primary update."""
    model = op.COP(window=4)
    assert model.predict() == 0.5
    with pytest.raises(ValueError, match="pending"):
        model.predict()
    assert model.release(0.2) == 0
    assert model.primary == pytest.approx(0.49)
    assert model.predict() == pytest.approx(0.48)
    assert model.release(1) == 1
    assert model.predict(alarm=True) == model.primary
    model.release(0)
    with pytest.raises(ValueError, match="pending"):
        model.release(0)
    model.primary = -0.1
    assert model.predict() < 0
    model.release(0)
    model = op.COP()
    initial, misses = model.primary, 0
    for i in range(1000):
        radius = model.predict(alarm=i % 3 == 0)
        value = float(i % 2)
        misses += int(value > radius)
        model.release(value)
    assert model.primary - initial == pytest.approx(0.1 * (misses - 100), abs=1e-11)
    assert len(model.scores) == 32


def test_retro_matches_independent_refits_and_realigns():
    """SCENARIO-VICTRIS-9837-RETRO: LOO never predicts a point from its own label."""
    model = op.RetrospectiveOCP(window=5, alpha=0.5)
    assert model.predict() == (-math.inf, math.inf)
    with pytest.raises(ValueError, match="pending"):
        model.predict()
    model.release(0.1)
    assert model.residuals == []
    for y in [0.2, 0.4, 0.9, 0.8, 0.7]:
        before = list(model.residuals)
        interval = model.predict()
        values = list(model.values)
        if len(values) > 1 and 0 < model.level < 1:
            loo = [
                sum(values[:i] + values[i + 1 :]) / (len(values) - 1) for i in range(len(values))
            ]
            residuals = [abs(y0 - prediction) for y0, prediction in zip(values, loo, strict=True)]
            assert model.residuals == pytest.approx(residuals)
            rank = math.ceil((len(values) + 1) * (1 - model.level))
            if rank <= len(values):
                lower = -sorted([-p + r for p, r in zip(loo, residuals, strict=True)])[rank - 1]
                upper = sorted([p + r for p, r in zip(loo, residuals, strict=True)])[rank - 1]
                assert interval == pytest.approx((lower, upper))
        model.release(y)
        assert before != model.residuals
    assert len(model.values) == 5
    model.level = 1.1
    assert model.predict() == (math.inf, -math.inf)
    model.release(0.5)
    with pytest.raises(ValueError, match="pending"):
        model.release(0.3)


@pytest.mark.parametrize(
    "call",
    [
        lambda: op.LACI(window=0),
        lambda: op.LACI(alpha=1),
        lambda: op.LACI(gamma=0),
        lambda: op.COP(scale=2),
        lambda: op.COP(eta=math.nan),
        lambda: op.COP(window=True),
        lambda: op.RetrospectiveOCP(window=1),
        lambda: op.quantile([math.nan], 0.1),
        lambda: op.finite(math.inf),
        lambda: op.COP().release(math.nan),
        lambda: op.conformal_elo(["v"], [[1.0]]),
    ],
)
def test_invalid_inputs(call):
    """REQ-VICTRIS-9837-QUALIFY: reject invalid math before state changes."""
    with pytest.raises(ValueError):
        call()
    model = op.COP()
    model.predict()
    with pytest.raises(ValueError):
        model.release(2)
    assert model.pending is not None
    model.release(0)
    retro = op.RetrospectiveOCP()
    retro.predict()
    with pytest.raises(ValueError):
        retro.release(math.inf)
    assert retro.pending is not None


@pytest.fixture(scope="module")
def work():
    return runner.measure()


def test_shift_fixtures_archive_and_legal_policy(work):
    """SCENARIO-VICTRIS-9837-QUALIFY: 32 generations with independent Elo folds."""
    data = work["deterministic_work"]
    assert data["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert len(data["archive_versions"]) == 32
    assert len(data["conformal_elo_summary"]["matchups"]) == 496
    assert len(data["shift_rows"]) == 128
    assert all(row["passed"] for row in data["shift_rows"])
    elo = data["conformal_elo_summary"]
    assert elo["calibration_seed"] != elo["evaluation_seed"]
    assert len(
        {r["case_id"] for r in elo["calibration_traces"] + elo["evaluation_traces"]}
    ) == 32 * (63 + 128)
    policy = op.Policy()
    for fixture in runner.eb.synthetic_tactical_observations():
        obs = fixture["obs"]
        assert policy.decide(obs, {}) in runner.eb.generate_candidate_turns(
            runner.eb.sanitize_observation(obs)
        )
        policy.observe(0.2)
    assert "fallback" in policy.routes
    policy.laci.errors.clear()
    policy.laci.errors.extend([0] * 16)
    policy.decide({"calibration_regime": "solo"}, {})
    policy.observe(0.2)


def test_authentication_ast_importers_and_coverage(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9837-QUALIFY: executable imports determine gate scope."""
    path = tmp_path / runner.PRIOR_PATH
    path.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    path.write_bytes((ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 31
    path.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(path))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    test = tmp_path / "tests/python/test_unrelated_name.py"
    test.parent.mkdir(parents=True)
    test.write_text("from carnot.victris import victris_laci_cop_retro_9837\n")
    assert runner.importers(tmp_path) == ["tests/python/test_unrelated_name.py"]
    test.write_text("# victris_laci_cop_retro_9837\n")
    assert runner.importers(tmp_path) == []
    report = tmp_path / "coverage.json"
    assert not runner.coverage_summary(report)["files_present"]
    runner.atomic_json(
        report,
        {
            "files": {p: {"missing_lines": [], "excluded_lines": []} for p in runner.OWNED},
            "totals": {"percent_covered": 100.0},
        },
    )
    assert runner.coverage_summary(report)["files_present"]


def passing_checks():
    return [{"name": n, "exit_code": 0, "timed_out": False, "passed": True} for n in runner.CHECKS]


def test_readiness_health_independence_and_replay(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9837-QUALIFY: health never influences owned gates."""
    cov = {"percent": 100.0, "missing": [], "excluded": [], "files_present": True}
    health = dict(
        ran=[],
        passed=[],
        failed=["historical"],
        timeouts=["old"],
        wall_time_s=60,
        affects_gate=False,
    )
    artifact = runner.build(work, passing_checks(), cov, health)
    assert artifact["victris_v32_ready_score"] == 1
    assert artifact["verdict_class"] == "null"
    assert artifact["heldout_matches_played"] == 0 and not artifact["arena_strength_established"]
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert runner.build(work, [], cov, health)["victris_v32_ready_score"] == 0
    assert (
        runner.build(work, passing_checks(), {**cov, "percent": 99}, health)[
            "victris_v32_ready_score"
        ]
        == 0
    )
    assert (
        runner.build(
            {**work, "external_1000ms_budget_passed": False}, passing_checks(), cov, health
        )["victris_v32_ready_score"]
        == 0
    )
    live = copy.deepcopy(work)
    live.update(
        arena_sim_installed=True,
        heldout_rows=[dict(opponent="random", seed=10000, result="win")],
        heldout_matches_played=1,
    )
    assert runner.build(live, passing_checks(), cov, health)["verdict_class"] == "positive"
    live["heldout_matches_played"] = 0
    assert runner.build(live, passing_checks(), cov, health)["victris_v32_ready_score"] == 0
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    monkeypatch.setattr(runner, "measure", lambda: work)
    assert runner.replay(path)
    runner.atomic_json(path, artifact)
    assert runner.replay(path)
    changed = copy.deepcopy(artifact)
    changed["rows"][0]["passed"] = False
    runner.atomic_json(path, changed)
    with pytest.raises(ValueError, match="artifact"):
        runner.replay(path)
    runner.atomic_json(path, {**work, "reproducibility_checksum": "bad"})
    with pytest.raises(ValueError, match="work"):
        runner.replay(path)
    bad = [{"path": str(tmp_path / "absent"), "sha256": "0"}]
    runner.atomic_json(path, {**work, "source_hashes": bad})
    with pytest.raises(ValueError, match="source"):
        runner.replay(path)
    assert (
        runner.build({**work, "source_hashes": bad}, passing_checks(), cov, health)[
            "victris_v32_ready_score"
        ]
        == 0
    )


def test_installed_simulator_uses_actual_env(monkeypatch):
    """SCENARIO-VICTRIS-9837-QUALIFY: installed branch steps actual API rows."""

    class Env:
        closed = 0

        def __init__(self, opponent):
            self._hello = {}

        def reset(self, seed):
            return {"tick": 0}, {}

        def step(self, turn):
            assert turn["tick"] == 0
            return {}, 1.0, True, False, {"end": {"result": "win"}}

        def close(self):
            Env.closed += 1

    monkeypatch.setattr(op.importlib, "import_module", lambda name: SimpleNamespace(ArenaEnv=Env))
    with monkeypatch.context() as context:
        ticks = iter(range(0, 10000, 31))
        context.setattr(
            op,
            "time",
            SimpleNamespace(perf_counter_ns=op.time.perf_counter_ns, monotonic=lambda: next(ticks)),
        )
        result = op.live_matches()
    assert len(result["heldout_rows"]) == result["heldout_matches_played"] == Env.closed == 16
    assert {row["result"] for row in result["heldout_rows"]} == {"win"}
    monkeypatch.setattr(runner.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(runner.op, "live_matches", lambda: result)
    assert runner.measure()["heldout_matches_played"] == 16


def test_main_publication_gates_health_and_cli(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9837-QUALIFY: real reductions, failure exits and sidecars."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda: work)
    failed_gate, failed_health = False, True

    def command(command, name, raw, timeout=300, cwd=None):
        if name == "owned_pytest":
            runner.atomic_json(
                raw / "coverage.json",
                {
                    "files": {p: {"missing_lines": [], "excluded_lines": []} for p in runner.OWNED},
                    "totals": {"percent_covered": 100.0},
                },
            )
        if name == "cold_replay":
            assert cwd == Path("/tmp")
        log = raw / f"{name}.log"
        log.write_text(
            json.dumps({"max_severity": 0, "flags": []})
            if name == "adversarial"
            else "FAILED old::case\nERROR old::other\n"
            if failed_health and name.startswith("health")
            else "ok\n"
        )
        return dict(
            name=name,
            command=command,
            exit_code=int(
                name.startswith("health") and failed_health or name == "ruff" and failed_gate
            ),
            timed_out=name.startswith("health") and failed_health,
            wall_time_s=0.01,
            log=runner.reference(log),
        )

    monkeypatch.setattr(runner, "run_command", command)
    assert runner.main(["--date", "20261205"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    artifact = json.loads(path.read_text())
    assert artifact["health_run"]["failed"] and artifact["health_run"]["timeouts"]
    assert artifact["victris_v32_ready_score"] == 1
    assert artifact["runner_identity"]["pid"] > 0
    assert runner.sha(Path(artifact["work_sidecar"]["path"])) == artifact["work_sidecar"]["sha256"]
    assert runner.replay(path)
    failed_health = False
    assert runner.main([]) == 0
    assert json.loads(path.read_text())["health_run"]["passed"]
    failed_gate = True
    assert runner.main([]) == 1
    with pytest.raises(ValueError, match="date"):
        runner.main(["--date", "invalid"])
    runner.atomic_json(tmp_path / "work.json", work)
    assert runner.main(["--replay", str(tmp_path / "work.json")]) == 0
    blob = json.loads(path.read_text())
    Path(blob["work_sidecar"]["path"]).write_text("{}")
    runner.atomic_json(path, blob)
    with pytest.raises(ValueError, match="sidecar"):
        runner.replay(path)


def test_real_cli_replay(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9837-QUALIFY: the actual CLI supports foreign-CWD replay."""
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    monkeypatch.setattr(sys, "argv", [str(CLI), "--replay", str(path)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(CLI), run_name="__main__")
    assert result.value.code == 0
    receipt = runner.run_command(
        [sys.executable, "-u", str(CLI), "--replay", str(path)], "cold", tmp_path, cwd=Path("/tmp")
    )
    assert receipt["exit_code"] == 0
