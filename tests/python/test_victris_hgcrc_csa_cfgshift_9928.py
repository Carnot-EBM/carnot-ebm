"""REQ-VICTRIS-9928-1 through REQ-VICTRIS-9928-10: owned v39 checks."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

import experiment_9928_v838_victris_hgcrc_csa_cfgshift as runner
from carnot.victris import victris_hgcrc_csa_cfgshift_9928 as op


def calibration(loss=0.0):
    return [
        dict(board=b, phase=p, score=0.1, loss=loss)
        for b in ("open", "hazard")
        for p in ("early", "late")
        for _ in range(512)
    ]


def test_hierarchical_simultaneous_risk():
    """SCENARIO-VICTRIS-9928-1: leaf risk cannot hide behind a safe root."""
    h = op.HGCRC(calibration())
    assert h.decide("open", "early", 0.2)["accepted"]
    assert not h.decide("unknown", "early", 0.2)["accepted"]
    bad = calibration()
    for r in bad:
        if r["board"] == "hazard" and r["phase"] == "late":
            r["loss"] = 0.8
    h = op.HGCRC(bad)
    assert not h.decide("hazard", "late", 0.1)["accepted"]
    assert h.decide("open", "early", 0.1)["accepted"]
    assert not op.HGCRC(calibration(), grid=(0.01,)).decide("open", "early", 0.1)["accepted"]
    for records in [[], [dict(board="x", phase="y", score=math.nan, loss=0.0)]]:
        with pytest.raises(ValueError):
            op.HGCRC(records)
    for params in [dict(alpha=0), dict(delta=1), dict(grid=())]:
        with pytest.raises(ValueError):
            op.HGCRC(calibration(), **params)
    with pytest.raises(ValueError):
        h.decide("open", "early", math.nan)


def test_anytime_eprocess_selection_and_drift():
    """SCENARIO-VICTRIS-9928-2: safe evidence certifies; drift alarms latch."""
    c = op.CSAEProcess()
    assert c.threshold() is None
    for _ in range(256):
        c.update(0.1, 0.0)
    assert c.threshold() == 0.75
    before = c.summary()
    c.update(0.1, 1.0, selected=False)
    assert c.summary() == before
    for _ in range(1024):
        c.update(0.1, 1.0)
    assert c.threshold() is None and all(c.alarmed)
    for _ in range(1024):
        c.update(0.1, 0.0)
    assert all(c.alarmed)
    for params in [dict(alpha=0), dict(delta=1), dict(grid=())]:
        with pytest.raises(ValueError):
            op.CSAEProcess(**params)
    with pytest.raises(ValueError):
        c.update(math.nan, 0.0)


def test_configuration_coverage_diagnostic():
    """REQ-VICTRIS-9928-4: upward score shift erodes the coverage lower bound."""
    stable = op.config_shift([0.1] * 1000, [0.1] * 1000, "a", "a")
    shift = op.config_shift([0.1] * 1000, [0.9] * 1000, "a", "b")
    assert stable["plug_in_lower_bound"] == 0.9 and not stable["eroded"]
    assert shift["eroded"] and shift["configuration_changed"]
    assert shift["coverage_lower_bound"] <= stable["coverage_lower_bound"]
    for a, b in [([], [0.1]), ([0.1], []), ([math.nan], [0.1])]:
        with pytest.raises(ValueError):
            op.config_shift(a, b, "a", "b")


def test_entropy_production_guard():
    """REQ-VICTRIS-9928-5: matching distributions pass; KL spikes refuse."""
    a = op.entropy_guard([0.5, 0.5], [0.5, 0.5])
    assert a["entropy_production"] == 0.0 and not a["flagged"]
    b = op.entropy_guard([0.99, 0.01], [0.01, 0.99], a["joint"])
    assert b["flagged"] and b["temporal_kl"] > 0
    for p, q in [([], []), ([0, 1], [0.5, 0.5]), ([math.nan, 1], [1, 1]), ([1], [1, 1])]:
        with pytest.raises(ValueError):
            op.entropy_guard(p, q)
    with pytest.raises(ValueError):
        op.entropy_guard([1], [1], [0.0])


def test_policy_legal_feedback_and_refusals():
    """REQ-VICTRIS-9928-6: integrated gates retain legal fallback and learning."""
    p = op.Policy()
    with pytest.raises(ValueError):
        p.observe(0.5)
    for f in runner.eb.synthetic_tactical_observations():
        turn = p.decide(f["obs"], {})
        assert turn in runner.eb.generate_candidate_turns(runner.eb.sanitize_observation(f["obs"]))
        with pytest.raises(ValueError):
            p.decide(f["obs"], {})
        with pytest.raises(ValueError):
            p.observe(math.nan)
        p.observe(0.8)
    assert all(r["passed"] for r in op.controller_checks())
    for hello in [{"policy_config": "changed"}, {}]:
        p = op.Policy()
        p.csa = op.CSAEProcess()
        p.decide(runner.eb.synthetic_tactical_observations()[0]["obs"], hello)
        assert p.trace[-1]["fallback"]
        p.observe(0.5)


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
    """REQ-VICTRIS-9928-8: exact identity is tested before canonical publication."""
    health = dict(
        ran=[], passed=[], failed=["legacy"], timeouts=["legacy"], wall_time_s=1, affects_gate=False
    )
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.838"
    assert a["task_id"] == "exp9928-victris-hgcrc-csa-cfgshift"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9928
    assert a["victris_v39_ready_score"] == 1
    assert a["honest_verdict"] == "complete_null_victris_v39_hgcrc_csa_cfgshift"
    assert a["verdict_class"] == "null" and a["heldout_matches_played"] == 0
    assert a["generation_count"] == len(a["rows"]) == len(a["per_unit_rows"]) == 39
    assert a["archive_versions"][-1] == "v39_exp9928"
    assert len(a["per_game_results"]) >= 912
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    assert a["gate_policy"] == "current_milestone_only_v1"
    assert a["MODEL_SPECS"] == [] and a["generated_tokens"] == 0
    assert len(a["conformal_elo_summary"]["matchups"]) == 741
    assert (
        a["conformal_elo_summary"]["calibration_seed"]
        != a["conformal_elo_summary"]["evaluation_seed"]
    )
    assert runner.build(work, [], coverage(), health)["victris_v39_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v39_ready_score"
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
                "victris_v39_ready_score"
            ]
            == 0
        )
    assert (
        runner.build({**work, "max_tick_ms": 1000.0}, checks(work), coverage(), health)[
            "victris_v39_ready_score"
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
    assert runner.build(bad, checks(work), coverage(), health)["victris_v39_ready_score"] == 0
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[0.1]])


def test_authentication_importers_and_coverage(tmp_path, monkeypatch):
    """REQ-VICTRIS-9928-1/7: missing bytes and non-test consumers fail closed."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    p = tmp_path / runner.PRIOR_PATH
    p.parent.mkdir(parents=True)
    p.write_bytes((runner.ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 38
    p.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(p))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    p = tmp_path / "tests/python/test_other.py"
    p.parent.mkdir(parents=True)
    p.write_text("from carnot.victris import victris_hgcrc_csa_cfgshift_9928\n")
    assert runner.importers(tmp_path) == ["tests/python/test_other.py"]
    p.write_text("# victris_hgcrc_csa_cfgshift_9928\n")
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
    """SCENARIO-VICTRIS-9928-4: a matching checksum cannot hide altered aggregates."""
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
    """REQ-VICTRIS-9928-9: bounded health cannot overturn current-code gates."""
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
    assert a["milestone"] == "2026.12.838"
    assert a["task_id"] == "exp9928-victris-hgcrc-csa-cfgshift"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9928
    assert a["victris_v39_ready_score"] == 1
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
    """REQ-VICTRIS-9928-9: execute the CLI entrypoint and a foreign-CWD child."""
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
