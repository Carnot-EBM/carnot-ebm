"""REQ-VICTRIS-9953-1 through REQ-VICTRIS-9953-10: owned v41 qualification."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

import experiment_9953_v840_victris_monotone_corrupted_ocp as runner
from carnot.victris import victris_monotone_corrupted_ocp_9953 as op


def test_monotone_projected_online_sets():
    """REQ-VICTRIS-9953-2: thresholds stay separated even after crossing updates."""
    c = op.MonotoneOCP()
    assert c.project([0.1, 0.8, 0.9])[0] > c.project([0.1, 0.8, 0.9])[1]
    for score in [i / 100 for i in range(101)] * 3:
        before = c.thresholds[:]
        sets = c.sets([i / 100 for i in range(101)])
        assert set(sets[2]) <= set(sets[1]) <= set(sets[0])
        assert before == c.thresholds
        c.update([float(score > q) for q in before])
        assert 1 >= c.thresholds[0] > c.thresholds[1] > c.thresholds[2] >= 0
    assert set(op.MonotoneOCP().sets([0.3, 0.7, 0.85])[0]) > set(
        op.MonotoneOCP().sets([0.3, 0.7, 0.85])[2]
    )
    for value in [[], [math.nan, 0, 0]]:
        with pytest.raises(ValueError):
            c.project(value)
        with pytest.raises(ValueError):
            c.update(value)
    with pytest.raises(ValueError):
        c.sets([math.nan])


def test_guard_unbiased_channel_and_quarantine():
    """REQ-VICTRIS-9953-3: expected corrected feedback equals the clean bit."""
    guard = op.FeedbackGuard(0.1, 0.2)
    zero, one = guard.filter(0), guard.filter(1)
    assert 0.9 * zero + 0.1 * one == pytest.approx(0)
    assert 0.2 * zero + 0.8 * one == pytest.approx(1)
    assert zero < 0 and one > 1
    assert guard.filter(None) is None and guard.filter(1, trusted=False) is None
    assert guard.rejected == 2 and guard.accepted == 2
    for args in [(-1, 0), (0.5, 0.5), (math.nan, 0)]:
        with pytest.raises(ValueError):
            op.FeedbackGuard(*args)
    with pytest.raises(ValueError):
        guard.filter(2)


def test_stability_and_dcf_gradient():
    """REQ-VICTRIS-9953-4/5: aligned symmetry and coherent differentiable gates."""
    assert op.stability([{"a": 0.1, "b": 0.2}, {"b": 0.2, "a": 0.1}])["stable"]
    assert not op.stability([{"a": 0.1}, {"a": 0.2}])["stable"]
    for variants in [[], [{"a": 0.1}, {"b": 0.1}], [{"a": math.nan}]]:
        with pytest.raises(ValueError):
            op.stability(variants)
    d = op.DCF()
    risks, parents = [0.8, 0.1, 0.2], [[], [0], [0, 1]]
    assert d.hard(risks, parents) == []
    assert d.hard([0.1, 0.2, 0.3], parents) == [0, 1, 2]
    soft, gradient = d.soft(risks, parents)
    epsilon = 1e-6
    d.threshold += epsilon
    above = d.soft(risks, parents)[0]
    d.threshold -= 2 * epsilon
    below = d.soft(risks, parents)[0]
    d.threshold += epsilon
    assert gradient == pytest.approx([(a - b) / (2 * epsilon) for a, b in zip(above, below)])
    assert 0 < soft[2] <= soft[1] <= soft[0] < 1
    before = d.threshold
    d.update(risks, parents, [0, 0, 0])
    assert d.threshold < before
    for r, p in [([], []), ([math.nan], [[]]), ([0.1], [[0]]), ([0.1], [])]:
        with pytest.raises(ValueError):
            d.hard(r, p)
    with pytest.raises(ValueError):
        d.update([0.1], [[]], [math.nan])


def test_policy_legal_release_and_rejected_feedback():
    """REQ-VICTRIS-9953-6: all mechanisms participate without feedback leakage."""
    p = op.Policy()
    with pytest.raises(ValueError):
        p.observe(0)
    for fixture in runner.eb.synthetic_tactical_observations():
        before = (p.ocp.thresholds[:], p.dcf.threshold)
        turn = p.decide(fixture["obs"], {})
        assert turn in runner.eb.generate_candidate_turns(
            runner.eb.sanitize_observation(fixture["obs"])
        )
        assert (p.ocp.thresholds, p.dcf.threshold) == before
        with pytest.raises(ValueError):
            p.decide(fixture["obs"], {})
        p.observe(None)
        assert (p.ocp.thresholds, p.dcf.threshold) == before
        p.decide(fixture["obs"], {})
        p.observe(1)
    assert all(row["passed"] for row in op.controller_checks())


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


def test_unified_verifier_receipts(tmp_path):
    """SCENARIO-VICTRIS-9953-5: accept clean/info; reject warning/critical/crash."""
    p = tmp_path / "verify.json"
    receipt = dict(exit_code=0, timed_out=False, log=dict(path=str(p)))
    for severity, flags, code, passed in [
        (-1, [], 0, True),
        (
            0,
            [{"severity": "info", "kind": "BIT_EXACT", "spot_check_max_abs_logit_error": 0.0}],
            1,
            True,
        ),
        (1, [{"severity": "warning"}], 1, False),
        (2, [{"severity": "critical"}], 2, False),
        (0, [{"severity": "warning"}], 1, False),
    ]:
        p.write_text(
            json.dumps({"reports": [dict(loaded=True, max_severity=severity, flags=flags)]})
        )
        assert runner.verifier_check({**receipt, "exit_code": code})["passed"] is passed
    for payload in [
        {"reports": []},
        {"reports": [{"loaded": False}]},
        [],
        {"reports": [{"loaded": True, "max_severity": "bad"}]},
    ]:
        p.write_text(json.dumps(payload))
        assert not runner.verifier_check(receipt)["passed"]
    p.write_text(json.dumps({"reports": [dict(loaded=True, max_severity=-1, flags=[])]}))
    assert not runner.verifier_check({**receipt, "exit_code": 2})["passed"]
    assert not runner.verifier_check({**receipt, "timed_out": True})["passed"]
    p.write_text("invalid")
    assert not runner.verifier_check(receipt)["passed"]
    p.unlink()
    assert not runner.verifier_check(receipt)["passed"]


def test_artifact_identity_and_gate_isolation(work):
    """REQ-VICTRIS-9953-8/9: exact identity is asserted before canonical publication."""
    health = dict(
        ran=[],
        passed=[],
        failed=["old failure"],
        timeouts=["old timeout"],
        wall_time_s=1,
        affects_gate=False,
    )
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.840"
    assert a["task_id"] == "exp9953-victris-monotone-corrupted-ocp"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9953
    assert a["victris_v41_ready_score"] == 1 and a["verdict_class"] == "null"
    assert a["honest_verdict"] == "complete_null_victris_v41_monotone_corrupted_ocp"
    assert not a["arena_strength_established"] and a["heldout_matches_played"] == 0
    assert len(a["rows"]) == len(a["per_unit_rows"]) == a["generation_count"] == 41
    assert a["archive_versions"][-1] == "v41_exp9953"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    elo = a["conformal_elo_summary"]
    assert len(elo["matchups"]) == 820 and elo["calibration_seed"] != elo["evaluation_seed"]
    assert a["gate_policy"] == "current_milestone_only_v1" and a["MODEL_SPECS"] == []
    assert a["generated_tokens"] == 0 and not a["verifier_is_oracle"]
    assert runner.build(work, [], coverage(), health)["victris_v41_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v41_ready_score"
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
                "victris_v41_ready_score"
            ]
            == 0
        )
    assert (
        runner.build({**work, "max_tick_ms": 1000.0}, checks(work), coverage(), health)[
            "victris_v41_ready_score"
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
    assert runner.build(bad, checks(work), coverage(), health)["victris_v41_ready_score"] == 0
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[0.1]])
    with pytest.raises(ValueError):
        op.conformal_elo([str(i) for i in range(41)], [[math.nan]] * 40)


def test_authentication_importers_and_coverage(tmp_path, monkeypatch):
    """REQ-VICTRIS-9953-1/8: missing bytes and missing coverage fail closed."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    p = tmp_path / runner.PRIOR_PATH
    p.parent.mkdir(parents=True)
    p.write_bytes((runner.ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 40
    p.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(p))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    p = tmp_path / "tests/python/test_other.py"
    p.parent.mkdir(parents=True)
    p.write_text("from carnot.victris import victris_monotone_corrupted_ocp_9953\n")
    assert runner.importers(tmp_path) == ["tests/python/test_other.py"]
    p.write_text("# victris_monotone_corrupted_ocp_9953\n")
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


def test_replay_rejects_tampering(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9953-4: recomputed reductions reject checksum laundering."""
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
    """REQ-VICTRIS-9953-10: failed/timed-out health never changes qualification."""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "measure", lambda: work)
    failed_gate, failed_health = False, True

    def command(command, name, raw, timeout=300, cwd=None):
        if name == "owned_pytest":
            assert all(
                "*/" + Path(p).name in (raw / "coverage.ini").read_text() for p in runner.OWNED
            )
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
            json.dumps(
                {"flagged_count": 0, "reports": [{"loaded": True, "max_severity": -1, "flags": []}]}
            )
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
    assert runner.main(["--date", "20261208"]) == 0
    path = tmp_path / "results" / f"{runner.NAME}.json"
    a = json.loads(path.read_bytes())
    assert (
        a["milestone"] == "2026.12.840" and a["task_id"] == "exp9953-victris-monotone-corrupted-ocp"
    )
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9953
    assert (
        a["victris_v41_ready_score"] == 1
        and a["health_run"]["failed"]
        and a["health_run"]["timeouts"]
    )
    assert sum(a["phase_timings_s"].values()) == pytest.approx(a["duration_s"])
    spans = a["phase_monotonic_spans"]
    assert all(x["end_s"] == y["start_s"] for x, y in zip(spans, spans[1:]))
    assert spans[0]["start_s"] == a["runner_identity"]["monotonic_start_s"]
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
    """REQ-VICTRIS-9953-9: real CLI entrypoint and foreign working directory replay."""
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
