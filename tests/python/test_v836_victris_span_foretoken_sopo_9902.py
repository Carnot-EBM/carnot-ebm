"""REQ-VICTRIS-9902-1 through REQ-VICTRIS-9902-9: owned offline qualification."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

import experiment_9902_v836_victris_span_foretoken_sopo as runner
from carnot.reporting import victris_span_foretoken_sopo_9902 as op


def test_span_calibration():
    """SCENARIO-VICTRIS-9902-1: maxima expose spikes and finite ranks abstain."""
    assert op.span_control([[0.1, 0.2]] * 19, [0.1, 0.9], 0.1) == {
        "score": 0.9,
        "mean": 0.5,
        "threshold": 0.2,
        "passed": False,
    }
    assert op.span_control([[0.1]], [0.1], 0.01)["threshold"] == 1.0
    assert op.span_control([[0.2]] * 19, [0.1], 0.1)["passed"]
    for cal, spans, alpha in [
        ([], [0.1], 0.1),
        ([[]], [0.1], 0.1),
        ([[0.1]], [], 0.1),
        ([[math.nan]], [0.1], 0.1),
        ([[0.1]], [1.1], 0.1),
        ([[0.1]], [0.1], 0),
    ]:
        with pytest.raises(ValueError):
            op.span_control(cal, spans, alpha)


def test_stream_prefix_budget_and_latched_alarm():
    """SCENARIO-VICTRIS-9902-2: no prefix can overspend the fixed risk budget."""
    s = op.StreamRisk()
    assert s.release(0.05)
    assert not s.release(0.9)
    assert s.release(0)
    assert s.spent == 0.05
    assert all(r["spent"] <= s.alpha for r in s.trace)
    for _ in range(20):
        s.observe(1)
    assert s.tripped and not s.release(0)
    s.observe(0)
    assert s.tripped
    for value in [math.nan, -0.1, 1.1]:
        with pytest.raises(ValueError):
            s.release(value)
        with pytest.raises(ValueError):
            s.observe(value)
    for alpha, delta in [(0, 0.05), (0.1, 1), (math.nan, 0.05)]:
        with pytest.raises(ValueError):
            op.StreamRisk(alpha, delta)


def test_sopo_sparse_and_length_bias():
    """REQ-VICTRIS-9902-4: average turns, scale before group normalization."""
    assert op.turn_advantages([[0], [0]]) == [0, 0]
    a = op.turn_advantages([[1], [1, 1], [0]])
    assert a[0] > a[1] > 0 > a[2]
    assert all(math.isfinite(x) for x in op.turn_advantages([[0, 0, 1], [0]]))
    for groups in [[], [[]], [[math.inf]], [[-0.1]]]:
        with pytest.raises(ValueError):
            op.turn_advantages(groups)


def test_kac_local_stability():
    """SCENARIO-VICTRIS-9902-3: shifted updates preserve old spline anchors."""
    head = op.SplineGuard()
    before = [head.score(x) for x in [0, 0.25, 0.5]]
    head.update(0.9, 0.3)
    assert head.score(0.9) > 0
    assert [head.score(x) for x in [0, 0.25, 0.5]] == before
    assert sum(head.basis(0.6)) == pytest.approx(1)
    for value in [math.nan, -1, 1.1]:
        with pytest.raises(ValueError):
            head.score(value)
        with pytest.raises(ValueError):
            head.update(0.7, value if value != -1 else -1.1)


def test_policy_feedback_and_legal_turns():
    """REQ-VICTRIS-9902-6: all controllers run before feedback can update them."""
    p = op.Policy()
    with pytest.raises(ValueError):
        p.observe(0.8)
    for f in runner.eb.synthetic_tactical_observations():
        turn = p.decide(f["obs"], {})
        assert turn in runner.eb.generate_candidate_turns(runner.eb.sanitize_observation(f["obs"]))
        with pytest.raises(ValueError):
            p.decide(f["obs"], {})
        with pytest.raises(ValueError):
            p.observe(math.nan)
        p.observe(0.8)
    assert p.trace and p.head.weights[3] != 0
    assert all(r["passed"] for r in op.controller_checks())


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


def test_artifact_identity_and_gate_isolation(work):
    """REQ-VICTRIS-9902-8: exact identity is tested before canonical publication."""
    health = dict(
        ran=[], passed=[], failed=["legacy"], timeouts=["legacy"], wall_time_s=1, affects_gate=False
    )
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.836"
    assert a["task_id"] == "exp9902-victris-span-foretoken-sopo"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9902
    assert a["victris_v37_ready_score"] == 1
    assert a["honest_verdict"] == "complete_null_victris_v37_span_foretoken_sopo"
    assert a["verdict_class"] == "null" and a["heldout_matches_played"] == 0
    assert a["generation_count"] == len(a["rows"]) == len(a["per_unit_rows"]) == 37
    assert a["archive_versions"][-1] == "v37_exp9902"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["MODEL_SPECS"] == [] and a["generated_tokens"] == 0
    assert len(a["conformal_elo_summary"]["matchups"]) == 666
    assert (
        a["conformal_elo_summary"]["calibration_seed"]
        != a["conformal_elo_summary"]["evaluation_seed"]
    )
    assert runner.build(work, [], coverage(), health)["victris_v37_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v37_ready_score"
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
                "victris_v37_ready_score"
            ]
            == 0
        )
    assert (
        runner.build({**work, "max_tick_ms": 1000.0}, checks(work), coverage(), health)[
            "victris_v37_ready_score"
        ]
        == 1
    )
    assert (
        runner.build({**work, "arena_sim_installed": True}, checks(work), coverage(), health)[
            "verdict_class"
        ]
        == "null"
    )
    bad = copy.deepcopy(work)
    bad["deterministic_work"]["controller_rows"][0]["passed"] = False
    assert runner.build(bad, checks(work), coverage(), health)["victris_v37_ready_score"] == 0
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[0.1]])


def test_authentication_importers_and_coverage(tmp_path, monkeypatch):
    """REQ-VICTRIS-9902-1/7: missing bytes and non-test consumers fail closed."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    p = tmp_path / runner.PRIOR_PATH
    p.parent.mkdir(parents=True)
    p.write_bytes((runner.ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 36
    p.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(p))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    p = tmp_path / "tests/python/test_other.py"
    p.parent.mkdir(parents=True)
    p.write_text("from carnot.reporting import victris_span_foretoken_sopo_9902\n")
    assert runner.importers(tmp_path) == ["tests/python/test_other.py"]
    p.write_text("# victris_span_foretoken_sopo_9902\n")
    assert runner.importers(tmp_path) == []
    assert not runner.coverage_summary(tmp_path / "absent")["files_present"]
    runner.atomic_json(
        p,
        {
            "files": {n: {"missing_lines": [], "excluded_lines": []} for n in runner.OWNED},
            "totals": {"percent_covered": 100.0},
        },
    )
    assert runner.coverage_summary(p)["files_present"]


def test_replay_rejects_work_sources_and_reductions(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9902-4: a matching checksum cannot hide altered aggregates."""
    monkeypatch.setattr(runner, "measure", lambda: work)
    path = tmp_path / "work.json"
    a = runner.build(work, checks(work), coverage(), {})
    for blob in [work, a]:
        runner.atomic_json(path, blob)
        assert runner.replay(path)
    for blob, error in [
        ({**work, "reproducibility_checksum": "bad"}, "work"),
        ({**work, "source_hashes": [{"path": "/absent", "sha256": "bad"}]}, "source"),
        ({**a, "milestone": "bad"}, "artifact"),
        ({**a, "per_unit_rows": []}, "artifact"),
    ]:
        runner.atomic_json(path, blob)
        with pytest.raises(ValueError, match=error):
            runner.replay(path)
    runner.atomic_json(path, {**a, "work_sidecar": {"path": "/absent", "sha256": "bad"}})
    with pytest.raises(ValueError, match="sidecar"):
        runner.replay(path)


def test_main_publication_and_failures(work, tmp_path, monkeypatch):
    """REQ-VICTRIS-9902-9: bounded health cannot overturn current-code gates."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda: work)
    failed_gate, failed_health = False, True

    def command(command, name, raw, timeout=300, cwd=None):
        if name == "owned_pytest":
            config = (raw / "coverage.ini").read_text()
            assert all("*/" + Path(p).name in config for p in runner.OWNED)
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
    assert runner.main(["--date", "20261207"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    a = json.loads(path.read_bytes())
    assert a["milestone"] == "2026.12.836"
    assert a["task_id"] == "exp9902-victris-span-foretoken-sopo"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9902
    assert a["victris_v37_ready_score"] == 1
    assert a["health_run"]["failed"] and a["health_run"]["timeouts"]
    assert a["started_at_utc"] < a["ended_at_utc"]
    assert sum(a["phase_timings_s"].values()) == pytest.approx(a["duration_s"])
    spans = a["phase_monotonic_spans"]
    assert all(x["end_s"] == y["start_s"] for x, y in zip(spans, spans[1:]))
    assert runner.replay(path)
    failed_health = False
    assert runner.main([]) == 0
    assert json.loads(path.read_bytes())["health_run"]["passed"]
    failed_gate = True
    assert runner.main([]) == 1
    with pytest.raises(ValueError, match="date"):
        runner.main(["--date", "invalid"])
    runner.atomic_json(tmp_path / "work.json", work)
    assert runner.main(["--replay", str(tmp_path / "work.json")]) == 0


def test_actual_cli_cold_replay(work, tmp_path, monkeypatch):
    """REQ-VICTRIS-9902-9: execute the CLI entrypoint and a foreign-CWD child."""
    path = tmp_path / "work.json"
    runner.atomic_json(path, work)
    cli = runner.ROOT / runner.OWNED[1]
    monkeypatch.setattr(sys, "argv", [str(cli), "--replay", str(path)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(cli), run_name="__main__")
    assert result.value.code == 0
    receipt = runner.run_command(
        [sys.executable, "-u", str(cli), "--replay", str(path)], "cold", tmp_path, cwd=Path("/tmp")
    )
    assert receipt["exit_code"] == 0
