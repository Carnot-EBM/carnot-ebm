"""REQ-VICTRIS-9941-1 through REQ-VICTRIS-9941-10: owned v40 qualification."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest

import experiment_9941_v839_victris_clift_crc_routing as runner
from carnot.victris import victris_clift_crc_routing_9941 as op


def bank_rows():
    return [
        dict(domain=d, question=q, polarity=p, answer=a, judge=float(a if p == 1 else 1 - a))
        for d in ("open", "hazard")
        for q, p in [("safe", 1), ("hazard", -1)]
        for a in (0, 1)
        for _ in range(32)
    ]


def test_clift_signed_composition():
    """REQ-VICTRIS-9941-2: useful negative questions carry negative trust."""
    bank = op.CLIFT(bank_rows())
    assert bank.weights["open:safe"] > 0 > bank.weights["open:hazard"]
    assert bank.verify("open", {"safe": 1, "hazard": 0}) > 0
    assert bank.verify("open", {"safe": 0, "hazard": 1}) < 0
    assert bank.verify("unknown", {"safe": 1}) == 0
    assert op.blend(0.4, -1) == 0.4 < op.blend(0.4, 1) <= 1
    for polarity in [0, -1]:
        rows = [{**r, "polarity": polarity} for r in bank_rows() if r["question"] == "safe"]
        assert all(w == 0 for w in op.CLIFT(rows).weights.values())
    noisy = [{**r, "judge": 0.5} for r in bank_rows()]
    assert all(w == 0 for w in op.CLIFT(noisy).weights.values())
    for rows in [[], [{**bank_rows()[0], "judge": math.nan}]]:
        with pytest.raises(ValueError):
            op.CLIFT(rows)
    with pytest.raises(ValueError):
        bank.verify("open", {"safe": math.nan})
    with pytest.raises(ValueError):
        op.blend(-1, 0)


def test_crc_nested_routing():
    """REQ-VICTRIS-9941-3: corrected marginal acceptance risk gates cheap search."""
    good = op.CRCRouter([(0.1, 0.0)] * 64)
    assert good.route(0.1) == "cheap" and good.route(0.9) == "deep"
    assert op.CRCRouter([(0.1, 1.0)] * 64).route(0.1) == "deep"
    assert op.CRCRouter([(0.1, 0.0)], alpha=0.01).threshold is None
    assert all(b["corrected_risk"] == pytest.approx(1 / 65) for b in good.bounds)
    for kwargs in [dict(alpha=0), dict(grid=()), dict(grid=(0.5, 0.1))]:
        with pytest.raises(ValueError):
            op.CRCRouter([(0.1, 0)], **kwargs)
    for rows in [[], [(math.nan, 0)], [(0, 2)]]:
        with pytest.raises(ValueError):
            op.CRCRouter(rows)
    with pytest.raises(ValueError):
        good.route(math.nan)


def test_filtration_nested_contiguous_sets():
    """REQ-VICTRIS-9941-4: calibration labels determine thresholds, never test labels."""
    f = op.Filtration([([0.1, 0.8, 0.1], 1)] * 31)
    assert f.locate([0.1, 0.8, 0.1]) == [1]
    previous = set()
    for q in (0.0, 0.1, 0.5, 0.9, 1.0):
        indices = f.locate([0.1, 0.8, 0.1], threshold=q)
        assert previous <= set(indices)
        assert not indices or indices == list(range(indices[0], indices[-1] + 1))
        previous = set(indices)
    assert previous == {0, 1, 2}
    assert op.quantile([0.0], 0.01) == 1
    for scores, alpha in [([], 0.1), ([math.nan], 0.1), ([0.1], 1)]:
        with pytest.raises(ValueError):
            op.quantile(scores, alpha)
    for rows in [[], [([0.1], 3)], [([0.1], -1)]]:
        with pytest.raises(ValueError):
            op.Filtration(rows)
    for trace in [[], [0, 0], [math.nan, 1], [-1, 1]]:
        with pytest.raises(ValueError):
            f.locate(trace)
    with pytest.raises(ValueError):
        f.locate([1], threshold=-1)


def test_polynomial_fit_exact_moments_and_release():
    """REQ-VICTRIS-9941-5: known degree-two outer polynomial has exact product-law moments."""
    rows = [([x, y], 0.1 + 0.4 * ((x * x + y * y) / 2)) for x in (0, 0.5, 1) for y in (0, 1)]
    k = op.PolynomialKAN(rows)
    assert k.predict([1, 1]) == pytest.approx(0.5)
    assert k.moments()["mean"] == pytest.approx(0.1 + 0.4 / 3)
    assert k.moments()["variance"] == pytest.approx(0.4**2 * 2 / 45)
    before = k.coefficients[:]
    k.update([1, 1], 0.0)
    assert k.coefficients != before
    assert 0 <= k.predict([1, 1]) <= 1
    for rows in [[], [([1], 0)], [([0, math.nan], 0)], [([0, 0], 2)]]:
        with pytest.raises(ValueError):
            op.PolynomialKAN(rows)
    with pytest.raises(ValueError):
        k.update([0, 0], math.nan)
    for features in [[0], [0, math.nan]]:
        with pytest.raises(ValueError):
            k.predict(features)


def test_policy_routes_and_delayed_learning():
    """REQ-VICTRIS-9941-6: both tiers return legal turns and learn only after release."""
    p = op.Policy()
    with pytest.raises(ValueError):
        p.observe(0.5)
    for tier in ("cheap", "deep"):
        p.router.threshold = 1.0 if tier == "cheap" else None
        for fixture in runner.eb.synthetic_tactical_observations():
            before = p.kan.coefficients[:]
            turn = p.decide(fixture["obs"], {})
            assert turn in runner.eb.generate_candidate_turns(
                runner.eb.sanitize_observation(fixture["obs"])
            )
            assert p.trace[-1]["route"] == tier
            assert p.kan.coefficients == before
            with pytest.raises(ValueError):
                p.decide(fixture["obs"], {})
            with pytest.raises(ValueError):
                p.observe(math.nan)
            assert p.kan.coefficients == before
            p.observe(0.8)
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


def test_artifact_identity_and_gate_isolation(work):
    """REQ-VICTRIS-9941-8/9: exact identity is asserted before canonical publication."""
    health = dict(
        ran=[],
        passed=[],
        failed=["old failure"],
        timeouts=["old timeout"],
        wall_time_s=1,
        affects_gate=False,
    )
    a = runner.build(work, checks(work), coverage(), health)
    assert a["milestone"] == "2026.12.839"
    assert a["task_id"] == "exp9941-victris-clift-crc-routing"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9941
    assert a["victris_v40_ready_score"] == 1 and a["verdict_class"] == "null"
    assert a["honest_verdict"] == "complete_null_victris_v40_clift_crc_routing"
    assert not a["arena_strength_established"] and a["heldout_matches_played"] == 0
    assert len(a["rows"]) == len(a["per_unit_rows"]) == a["generation_count"] == 40
    assert a["archive_versions"][-1] == "v40_exp9941"
    assert a["fixture_utility_rows"][:-1] == runner.load_prior()["fixture_utility_rows"]
    elo = a["conformal_elo_summary"]
    assert len(elo["matchups"]) == 780 and elo["calibration_seed"] != elo["evaluation_seed"]
    assert a["gate_policy"] == "current_milestone_only_v1" and a["MODEL_SPECS"] == []
    assert a["generated_tokens"] == 0 and not a["verifier_is_oracle"]
    assert runner.build(work, [], coverage(), health)["victris_v40_ready_score"] == 0
    assert (
        runner.build(work, checks(work), {**coverage(), "percent": 99}, health)[
            "victris_v40_ready_score"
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
                "victris_v40_ready_score"
            ]
            == 0
        )
    assert (
        runner.build({**work, "max_tick_ms": 1000.0}, checks(work), coverage(), health)[
            "victris_v40_ready_score"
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
    assert runner.build(bad, checks(work), coverage(), health)["victris_v40_ready_score"] == 0
    with pytest.raises(ValueError):
        op.conformal_elo(["x"], [[0.1]])
    with pytest.raises(ValueError):
        op.conformal_elo([str(i) for i in range(40)], [[math.nan]] * 40)


def test_authentication_importers_and_coverage(tmp_path, monkeypatch):
    """REQ-VICTRIS-9941-1/8: missing bytes and missing coverage fail closed."""
    with pytest.raises(ValueError, match="unauthenticated"):
        runner.load_prior(tmp_path)
    p = tmp_path / runner.PRIOR_PATH
    p.parent.mkdir(parents=True)
    p.write_bytes((runner.ROOT / runner.PRIOR_PATH).read_bytes())
    assert len(runner.load_prior(tmp_path)["archive_versions"]) == 39
    p.write_text("{}")
    monkeypatch.setattr(runner, "PRIOR_SHA", runner.sha(p))
    with pytest.raises(ValueError, match="archive"):
        runner.load_prior(tmp_path)
    p = tmp_path / "tests/python/test_other.py"
    p.parent.mkdir(parents=True)
    p.write_text("from carnot.victris import victris_clift_crc_routing_9941\n")
    assert runner.importers(tmp_path) == ["tests/python/test_other.py"]
    p.write_text("# victris_clift_crc_routing_9941\n")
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


def test_strict_adversarial_receipt(tmp_path):
    """SCENARIO-VICTRIS-9941-5: clean severity -1 passes; any flag or nonzero exit fails."""
    p = tmp_path / "verify.json"
    receipt = dict(exit_code=0, timed_out=False, log=dict(path=str(p)))
    valid = {"flagged_count": 0, "reports": [{"max_severity": -1, "flags": []}]}
    for payload, passed in [
        (valid, True),
        ({**valid, "flagged_count": 1}, False),
        ({**valid, "reports": []}, False),
        ({**valid, "reports": [{"max_severity": 1, "flags": []}]}, False),
        ({**valid, "reports": [{"max_severity": 0, "flags": [{}]}]}, False),
        ([], False),
    ]:
        p.write_text(json.dumps(payload))
        assert runner.verifier_check(receipt)["passed"] is passed
    p.write_text(json.dumps(valid))
    assert not runner.verifier_check({**receipt, "exit_code": 1})["passed"]
    p.write_text("invalid")
    assert not runner.verifier_check(receipt)["passed"]


def test_replay_rejects_tampering(work, tmp_path, monkeypatch):
    """SCENARIO-VICTRIS-9941-4: recomputed reductions reject checksum laundering."""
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
    """REQ-VICTRIS-9941-10: failed/timed-out health never changes qualification."""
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
            json.dumps({"flagged_count": 0, "reports": [{"max_severity": -1, "flags": []}]})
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
    assert a["milestone"] == "2026.12.839" and a["task_id"] == "exp9941-victris-clift-crc-routing"
    assert type(a["experiment_id"]) is int and a["experiment_id"] == 9941
    assert (
        a["victris_v40_ready_score"] == 1
        and a["health_run"]["failed"]
        and a["health_run"]["timeouts"]
    )
    assert a["started_at_utc"] < a["ended_at_utc"]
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
    """REQ-VICTRIS-9941-9: real CLI entrypoint and foreign working directory replay."""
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
