"""Local fixtures for REQ-VICTRIS-9787-SHIFTJEV/-PAUSE/-D2D/-ARCHIVE/-QUALIFY."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

from carnot.victris import shiftjev_pause_d2d_9787 as op

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "scripts/experiments/experiment_9787_v827_victris_shiftjev_pause_d2d.py"
SPEC = importlib.util.spec_from_file_location("v827_runner", CLI)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def test_shift_certification_detectors_and_gain():
    """SCENARIO-VICTRIS-9787-SHIFTJEV: independently calculate bounds and memory."""
    model = op.ShiftJevGainGatedAdapter([0.1, 0.2] * 256, [0, 1] * 256)
    cert = model.certify([0.1] * 512 + [0.9] * 512, [0] * 512 + [1] * 512)
    assert cert["threshold"] == 0.5
    assert cert["risk_upper_bound"] == pytest.approx(math.sqrt(math.log(3 / 0.05) / 1024))
    assert model.certify([0.9], [1])["threshold"] == -1
    same = model.detect([0.1, 0.2] * 256, [0, 1] * 256)
    assert not same["drift_detected"] and not same["label_prior_detected"]
    shift = model.detect([0.8] * 512, [1] * 512)
    assert shift["drift_detected"] and shift["label_prior_detected"]
    good = [(0.0, 0.5)] * 2048
    memory = [[(0.5, 0.5)] * 2048, [(0.2, 0.2)] * 2048]
    result = model.consider(0.3, good, memory)
    bound = math.sqrt(2 * math.log(3 / 0.05) / 2048)
    assert result["gain_lower_bound"] == pytest.approx(0.5 - bound)
    assert result["accepted"] and model.parameter == 0.3
    bad = model.consider(0.9, good, [memory[0], [(0.9, 0)] * 2048])
    assert not bad["accepted"] and model.parameter == 0.3
    assert not model.consider(0.7, [(0.5, 0.5)] * 2048, memory)["accepted"]
    assert not model.consider(0.7, [(0.5, 0.51)], memory)["accepted"]


def test_pause_weighted_vote_crc_and_separability():
    """SCENARIO-VICTRIS-9787-PAUSE: exact aggregation, CRC loss and ties."""
    agg = op.PauseReflectConformalAggregator(alpha=0.2)
    assert agg.vote([0, 0, 1], [0.1, 0.1, 0.8]) == (1, 0.8)
    assert agg.vote([1, 0], [0.5, 0.5]) == (0, 0.5)
    samples = [(0.9, False)] * 5 + [(0.6, False)] * 20 + [(0.8, True)] * 75
    assert agg.calibrate(samples) == 0.6
    assert agg.threshold == 0.6
    audit = agg.audit(samples)
    assert audit["confident_error_rate"] == pytest.approx(0.05)
    assert audit["selective_error_rate"] == pytest.approx(5 / 80)
    assert audit["score_separability"] == pytest.approx(0.8)
    assert agg.calibrate([(0.9, False)]) == 1
    assert agg.audit([(0.9, True)])["selective_error_rate"] is None
    assert agg.audit([(0.9, False)])["score_separability"] == 0


def test_d2d_rank_causality_and_regime_memory():
    """SCENARIO-VICTRIS-9787-D2D: fixed distribution predictor and held-out ranks."""
    cp = op.DistributionToDistributionConformal([([0, 0.2], [0.1, 0.3])], window=16)
    pred, radius = cp.issue([0, 0.2], "old")
    assert pred == pytest.approx([0.1] * 8 + [0.3] * 8)
    assert radius == 1
    with pytest.raises(ValueError):
        cp.issue([0.1], "new")
    with pytest.raises(ValueError):
        cp.observe([math.nan])
    assert cp.observe([0.1, 0.3]) == 0
    for _ in range(19):
        cp.issue([0, 0.2], "old")
        cp.observe([0.2, 0.4])
    _, radius = cp.issue([0, 0.2], "old")
    assert radius == pytest.approx(0.1)
    cp.observe([0.2, 0.4])
    assert len(cp.history["old"]) == 16
    assert cp.issue([0, 0.2], "new")[1] == 1
    cp.observe([0.1, 0.3])
    with pytest.raises(ValueError):
        cp.observe([0.1])
    assert op.split_radius([0.1] * 9, 0.1, 1) == 0.1
    assert op.split_radius([], 0.1, 1) == 1
    assert op.coordinates([0.1, 0.9]) == [0.1] * 8 + [0.9] * 8


@pytest.mark.parametrize(
    "factory",
    [
        lambda: op.ShiftJevGainGatedAdapter([], []),
        lambda: op.ShiftJevGainGatedAdapter([0.2], [2]),
        lambda: op.ShiftJevGainGatedAdapter([0.2], [0], alpha=0),
        lambda: op.PauseReflectConformalAggregator(alpha=1),
        lambda: op.DistributionToDistributionConformal([]),
        lambda: op.DistributionToDistributionConformal([([0.1], [0.2])], window=0),
        lambda: op.coordinates([]),
        lambda: op.coordinates([math.inf]),
        lambda: op.split_radius([math.nan], 0.1, 1),
    ],
)
def test_invalid_parameters(factory):
    """REQ-VICTRIS-9787-QUALIFY: invalid inputs cannot create calibrated state."""
    with pytest.raises(ValueError):
        factory()


def test_invalid_releases_and_scores():
    """REQ-VICTRIS-9787-QUALIFY: malformed feedback preserves deployed state."""
    model = op.ShiftJevGainGatedAdapter([0.2], [0])
    for call in [
        lambda: model.certify([0.1], []),
        lambda: model.detect([], []),
        lambda: model.consider(0.2, [], []),
        lambda: model.consider(math.nan, [(0, 1)], [[(0, 0)]]),
        lambda: model.consider(0.2, [(0, 2)], [[(0, 0)]]),
        lambda: model.consider(0.2, [(0, 1)], [[]]),
    ]:
        with pytest.raises(ValueError):
            call()
    agg = op.PauseReflectConformalAggregator()
    for answers, weights in [([], []), ([0], []), ([0], [0]), ([0], [-1]), ([0], [math.nan])]:
        with pytest.raises(ValueError):
            agg.vote(answers, weights)
    for samples in ([], [(math.nan, True)]):
        with pytest.raises(ValueError):
            agg.calibrate(samples)


def test_cpu_controls_policy_and_synthetic_elo():
    """REQ-VICTRIS-9787-ARCHIVE: local full-policy E2E and all 378 pairings."""
    data = op.controls()
    assert all(row["passed"] for rows in data.values() for row in rows)
    assert len(data["shiftjev_rows"]) == 12
    assert len(data["pause_reflect_rows"]) == 9
    assert len(data["d2d_rows"]) == 12
    assert any(r["accepted"] for r in data["shiftjev_rows"])
    assert any(not r["accepted"] for r in data["shiftjev_rows"])
    policy, utilities = op.Policy(), []
    for fixture in runner.eb.synthetic_tactical_observations() * 3:
        clean = runner.eb.sanitize_observation(fixture["obs"])
        assert policy.decide(fixture["obs"], {}) in runner.eb.generate_candidate_turns(clean)
        utilities.append(policy.last_utility)
    prior = runner.load_prior()
    versions = [*prior["archive_versions"], "v28_exp9787"]
    elo = op.conformal_elo(versions, [*prior["fixture_utility_rows"], utilities[:24]])
    assert len(elo["ratings"]) == 28 and len(elo["matchups"]) == 378
    assert elo["evidence_scope"] == "offline_synthetic_elo_not_arena_strength"
    assert 0 < elo["heldout_interval_coverage"] <= 1
    with pytest.raises(ValueError):
        op.conformal_elo(["a"], [[1]])


def test_authentication_importers_and_atomic_publication(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9787-ARCHIVE/-QUALIFY: byte custody and AST consumers."""
    path = tmp_path / runner.PRIOR_PATH
    path.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    path.write_bytes((ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 27
    path.write_text("{}")
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(path))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    source = tmp_path / "tests/python/test_old.py"
    source.parent.mkdir(parents=True)
    source.write_text("from carnot.victris import shiftjev_pause_d2d_9787\n")
    assert runner.importers(tmp_path) == ["tests/python/test_old.py"]
    source.write_text("# shiftjev_pause_d2d_9787 is just a note\n")
    assert runner.importers(tmp_path) == []
    output = tmp_path / "atomic.json"
    runner.atomic_json(output, {"ok": True})
    assert json.loads(output.read_text()) == {"ok": True}
    with pytest.raises(ValueError):
        runner.atomic_json(output, {"bad": math.nan})
    assert json.loads(output.read_text()) == {"ok": True}


def test_subprocess_receipts_and_timeout(tmp_path, monkeypatch):
    """REQ-VICTRIS-9787-QUALIFY: actual child exits and bounded process safety."""
    receipt = runner.run_command([sys.executable, "-c", "print('receipt')"], "tiny", tmp_path)
    assert receipt["exit_code"] == 0 and not receipt["timed_out"]
    assert Path(receipt["log"]["path"]).read_text().strip() == "receipt"
    receipt = runner.run_command([sys.executable, "-c", "raise SystemExit(3)"], "failure", tmp_path)
    assert receipt["exit_code"] == 3
    receipt = runner.run_command(
        [sys.executable, "-c", "import time; time.sleep(30)"], "timeout", tmp_path, timeout=0.02
    )
    assert receipt["timed_out"]


def test_coverage_missing_incomplete_and_excluded(tmp_path):
    """REQ-VICTRIS-9787-QUALIFY: both owned implementation files are mandatory."""
    path = tmp_path / "coverage.json"
    assert runner.coverage_summary(path)["percent"] == 0
    path.write_text(
        json.dumps(
            {
                "files": {runner.OWNED[0]: {"missing_lines": [1], "excluded_lines": [2]}},
                "totals": {"percent_covered": 50.0},
            }
        )
    )
    coverage = runner.coverage_summary(path)
    assert coverage["missing"] and coverage["excluded"] and not coverage["files_present"]


def test_gate_policy_null_and_tamper_replay(tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9787-QUALIFY: health is informational; missing gates fail."""
    work = runner.measure()
    checks = [{"name": name, "exit_code": 0, "timed_out": False} for name in runner.CHECKS]
    coverage = {"percent": 100.0, "missing": [], "excluded": [], "files_present": True}
    health = {
        "ran": [],
        "passed": [],
        "failed": ["historical"],
        "timeouts": ["health"],
        "wall_time_s": 120,
        "affects_gate": False,
    }
    artifact = runner.build(work, checks, coverage, health)
    assert artifact["victris_v28_ready_score"] == 1
    assert artifact["verdict_class"] == "null"
    assert artifact["arena_strength_established"] is False
    assert artifact["heldout_matches_played"] == 0
    assert artifact["gate_policy"] == "current_milestone_only_v1"
    assert artifact["task_id"] == "exp9787-victris-shiftjev-pause-d2d"
    boundary = {**work, "max_tick_ms": 1000.0, "within_1000ms_budget": True}
    assert runner.build(boundary, checks, coverage, health)["victris_v28_ready_score"] == 1
    assert (
        runner.build({**boundary, "max_tick_ms": 1000.1}, checks, coverage, health)[
            "victris_v28_ready_score"
        ]
        == 0
    )
    assert runner.build(work, [], coverage, health)["victris_v28_ready_score"] == 0
    for field, value in [("within_1000ms_budget", False), ("direct_importers", ["old.py"])]:
        assert (
            runner.build({**work, field: value}, checks, coverage, health)[
                "victris_v28_ready_score"
            ]
            == 0
        )
    bad_sources = [{"path": str(tmp_path / "absent"), "sha256": "0"}]
    assert (
        runner.build({**work, "source_hashes": bad_sources}, checks, coverage, health)[
            "victris_v28_ready_score"
        ]
        == 0
    )
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    monkeypatch.setattr(runner, "measure", lambda: work)
    assert runner.replay(path)
    runner.atomic_json(path, artifact)
    assert runner.replay(path)
    artifact["rows"][0]["n"] += 1
    runner.atomic_json(path, artifact)
    with pytest.raises(ValueError, match="artifact"):
        runner.replay(path)
    altered = {**work, "reproducibility_checksum": "wrong"}
    runner.atomic_json(path, altered)
    with pytest.raises(ValueError, match="work"):
        runner.replay(path)
    runner.atomic_json(path, {**work, "source_hashes": bad_sources})
    with pytest.raises(ValueError, match="source"):
        runner.replay(path)


def test_main_local_publication_and_health_receipts(tmp_path, monkeypatch):
    """REQ-VICTRIS-9787-QUALIFY: local fixtures cover CLI orchestration and exit."""
    work = runner.measure()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda: work)
    failed_health = True
    fail_gate = False

    def command(command, name, raw, timeout=300, cwd=None):
        if name == "owned_pytest":
            report = {
                "files": {p: {"missing_lines": [], "excluded_lines": []} for p in runner.OWNED},
                "totals": {"percent_covered": 100.0},
            }
            runner.atomic_json(raw / "coverage.json", report)
        log = raw / f"{name}.log"
        log.write_text(
            "FAILED test_old.py::test_old\nERROR test_other.py\n"
            if name == "health" and failed_health
            else "ok\n"
        )
        return {
            "name": name,
            "command": command,
            "exit_code": int(name == "health" and failed_health or name == "ruff" and fail_gate),
            "timed_out": name == "health" and failed_health,
            "wall_time_s": 0.1,
            "log": runner.reference(log),
        }

    monkeypatch.setattr(runner, "run_command", command)
    assert runner.main(["--date", "20261204"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    artifact = json.loads(path.read_text())
    assert len(artifact["health_run"]["failed"]) == 2
    assert artifact["health_run"]["timeouts"]
    failed_health = False
    assert runner.main([]) == 0
    assert json.loads(path.read_text())["health_run"]["passed"]
    fail_gate = True
    assert runner.main([]) == 1
    runner.atomic_json(tmp_path / "work.json", work)
    assert runner.main(["--replay", str(tmp_path / "work.json")]) == 0


def test_real_cli_replay_entrypoint(tmp_path, monkeypatch):
    """REQ-VICTRIS-9787-QUALIFY: real CLI dispatch runs deterministic replay."""
    work = runner.measure()
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    monkeypatch.setattr(sys, "argv", [str(CLI), "--replay", str(path)])
    with pytest.raises(SystemExit) as exit_code:
        runpy.run_path(str(CLI), run_name="__main__")
    assert exit_code.value.code == 0
