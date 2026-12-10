"""REQ-V848-SYNTH16-1..6: check science, custody, and owned publication gates."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
from typing import Any

import pytest

import carnot.reporting.sixteen_benchmark_regime_synthesis_10073 as s
from carnot.reporting.eleven_benchmark_regime_synthesis_9963 import (
    CONTROL,
    METRICS,
    PRIMARY,
    checksum,
    pooled,
    random_effects,
)


@pytest.fixture(scope="module")
def science() -> dict[str, Any]:
    return s.synthesize(*s.load_inputs(s.ROOT))


def checks() -> list[dict[str, Any]]:
    return [dict(name=n, passed=True) for n in sorted(s.REQUIRED)]


def coverage() -> dict[str, Any]:
    return dict(statements=1, missing=0, excluded=0, percent_covered=100.0)


def health() -> dict[str, Any]:
    return dict(ran=[], failed=["old_failure"], timeouts=[], affects_gate=False)


def test_roster_and_pools(science: dict[str, Any]) -> None:
    """SCENARIO-V848-SYNTH16-2: compare all primary and secondary pools."""
    audits, refs, _ = s.load_inputs(s.ROOT)
    assert len(audits) == len(refs) == science["benchmark_count"] == 16
    assert science["total_sealed_test_items"] == 4580
    assert science["label_access_count"] == 0
    assert science["evaluator_vault_opened"] is False
    assert science["singleton_mycelium_strata_count"] == 0
    assert all(
        len(g["benchmarks"]) >= 2 for g in science["mycelium_regime_stratification"].values()
    )
    assert science["rows"] == science["per_unit_rows"]
    assert all(r["authenticated"] for r in refs)
    for metric in METRICS:
        assert science["primary_pooled_summary"][metric] == pooled(science["rows"])[metric]
        assert science["primary_pooled_summary"][metric]["k"] == 16
        for field, treatment, control, k in [
            ("combined_rich_fusion_meta_summary", "combined_rich", CONTROL, 14),
            ("secondary_cgm_pooled_summary", "cgm_semantic_energy", "cgm_prob_control", 5),
        ]:
            contrasts = [s.contrast(a, treatment, control) for a in audits]
            expected = random_effects([c[metric] for c in contrasts if c is not None])
            assert science[field]["pooled"][metric] == expected
            assert science[field]["available_k"] == k
    for omission in science["leave_one_benchmark_out_summary"]:
        retained = [r for r in science["rows"] if r["benchmark"] != omission["omitted"]]
        assert omission["pooled"] == pooled(retained)
    matrix = science["transfer_matrix_16x16_summary"]["matrix"]
    assert len(matrix) == 16 and all(len(row) == 16 for row in matrix.values())
    assert matrix["ai2science"]["general"] == []
    assert matrix["codeagent"]["ai2science"]
    assert len(science["online_learning_regime_summary"]) == 4


def test_frontiers_and_causal(science: dict[str, Any]) -> None:
    """SCENARIO-V848-SYNTH16-3: preserve each observed risk scope and null."""
    span = science["span_and_ebh_fdr_synthesis"]
    assert [c["benchmark"] for c in span["corpora"]] == ["readme", "acl", "wiki", "codeagent"]
    assert [c["smoothed_available"] for c in span["corpora"]] == [False, False, True, True]
    assert [c["betting_ebh_available"] for c in span["corpora"]] == [False, False, False, True]
    cert = science["conformal_scrc_ctrc_bbcrc_ecrc_bcea_certification_summary"]
    assert cert["target_certificate_claimed"] is False
    assert all(cert["method_available_k"][m] > 0 for m in s.LANES)
    assert cert["kotte_feasibility"][PRIMARY]["abstention_floor"]
    causal = science["length_regime_and_4cell_causal_factorial_summary"]
    assert set(causal["factorial"]["qualified_runtime_configs"]) == {"C0", "C1", "C2", "C3"}
    assert causal["factorial"]["zero_shift_chunked_1024_summary"]["max_abs_probability_diff"] == 0
    assert (
        causal["factorial"]["causal_factorial_2x2_summary"]["factorial_interaction"][
            "max_abs_probability_diff"
        ]
        > 0
    )
    assert causal["native_codeagent_cost"]["qualified_runtime_config"]["pad_length"] == 1024
    assert causal["causal_evidence_adds_independent_test_items"] is False
    assert causal["regimes"]["1024"]["sample_size"] == 780
    assert len(science["evidence"]["certification"]) == 16
    assert "crc_feasibility_phase_2606_29054" in science["evidence"]["certification"][0]["panels"]
    assert "lane_a_certification_test300" in science["evidence"]["certification"][7]["panels"]
    audits, _, _ = s.load_inputs(s.ROOT)
    audits[0]["conformal_note"] = {"scope": "ctrc bb_crc bcea are not measured"}
    _, cells = s.frontier_panels(audits)
    assert not cells[0]["methods"]["ctrc"]


@pytest.mark.parametrize("severity,expected", [(-1, True), (0, True), (1, False), (2, False)])
def test_verifier_branches(severity: int, expected: bool) -> None:
    """SCENARIO-V848-SYNTH16-5: use the unified verifier in every severity branch."""
    flags = (
        [] if severity == -1 else [{"severity": {0: "info", 1: "warning", 2: "critical"}[severity]}]
    )
    receipt = dict(
        stdout=json.dumps(dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)])),
        exit_code=int(severity >= 0),
        timed_out=False,
    )
    assert s.verifier_check(receipt)["passed"] is expected
    assert not s.verifier_check(dict(receipt, timed_out=True))["passed"]
    assert not s.verifier_check(dict(receipt, stdout="bad json"))["passed"]


def test_authentication_and_bad_contrasts(tmp_path: Path) -> None:
    """SCENARIO-V848-SYNTH16-1: reject changed sources and ambiguous contrasts."""
    pin = s.ROSTER[-1]
    target = tmp_path / pin["path"]
    target.parent.mkdir(parents=True)
    target.write_text("not json")
    with pytest.raises(ValueError, match="sha256"):
        s.pinned_json(tmp_path, pin)
    audits, _, _ = s.load_inputs(s.ROOT)
    assert s.contrast(audits[0], "missing", CONTROL) is None
    bad = deepcopy(audits[-1])
    bad["paired_bootstrap_contrasts"].append(bad["paired_bootstrap_contrasts"][0])
    with pytest.raises(ValueError, match="ambiguous"):
        s.contrast(bad, PRIMARY, CONTROL)


def test_identity_and_gate_authority(science: dict[str, Any]) -> None:
    """SCENARIO-V848-SYNTH16-6: enforce exact metadata and owned coverage."""
    timer = s.new_clock(1, "2026-12-10T00:00:00+00:00")
    s.finish(timer, "launch")
    value = s.build(science, checks(), coverage(), health(), "20261210", timer)
    assert value["milestone"] == "2026.12.848"
    assert value["task_id"] == "exp10073-sixteen-benchmark-regime-synthesis"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10073
    assert type(value["random_seed"]) is int and value["random_seed"] == 10073
    assert value["reproducibility_checksum"] == checksum(science)
    assert len(value["reproducibility_checksum"]) == 71
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["verifier_is_oracle"] is False
    assert value["sixteen_benchmark_synthesis_ready_score"] == 1
    assert value["verdict_class"] == "null"
    changed = deepcopy(science)
    changed["primary_pooled_summary"]["auroc"]["ci95"][0] = 0.01
    assert (
        s.build(changed, checks(), coverage(), health(), "20261210", timer)["verdict_class"]
        == "positive"
    )
    for cov in [
        dict(coverage(), missing=1),
        dict(coverage(), excluded=1),
        dict(coverage(), statements=0),
        dict(coverage(), percent_covered=99.9),
    ]:
        assert (
            s.build(science, checks(), cov, health(), "20261210", timer)["verdict_class"]
            == "disqualified"
        )
    assert (
        s.build(science, [], coverage(), health(), "20261210", timer)[
            "sixteen_benchmark_synthesis_ready_score"
        ]
        == 0
    )
    with pytest.raises(ValueError, match="duplicate"):
        s.finish(timer, "launch")


def test_qualification_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V848-SYNTH16-5: require import consumers and keep health nonblocking."""

    def fake(name: str, argv: list[str], raw: Path, timeout: float = 200) -> dict[str, Any]:
        return dict(
            name=name,
            passed=True,
            timed_out=False,
            exit_code=0,
            stdout=json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])),
            stderr="",
        )

    monkeypatch.setattr(s, "command", fake)
    monkeypatch.setattr(s, "code_importers", lambda *a: ["tests/python/test_existing_consumer.py"])
    monkeypatch.setattr(s, "coverage_result", lambda *a: coverage())
    gates, cov = s.qualify(tmp_path)
    assert cov["percent_covered"] == 100.0
    assert all(c["passed"] for c in gates)
    assert "tests/python/test_existing_consumer.py" in gates[0]["importer_tests"]
    assert all(c["passed"] for c in s.artifact_checks(tmp_path / "candidate.json", tmp_path))
    result = s.health_run(tmp_path)
    assert result["affects_gate"] is False and len(result["ran"]) == 2
    monkeypatch.setattr(
        s,
        "command",
        lambda name, *a, **k: dict(
            name=name,
            passed=False,
            timed_out=name == "repository_health",
            stdout="FAILED old.py::test_old\n",
            stderr="",
            exit_code=1,
        ),
    )
    result = s.health_run(tmp_path)
    assert result["timeouts"] == ["repository_health"]
    assert result["failed"] == ["historical_e2e"]
    assert len(result["observed_test_failures"]) == 2


def test_coverage_and_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V848-SYNTH16-5: derive exact coverage from an executed database."""

    class Tracer:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def set_option(self, *args: Any) -> None:
            pass

        def load(self) -> None:
            pass

        def analysis2(self, path: str) -> tuple[str, list[int], list[int], list[int], str]:
            return path, [1, 2], [], [], ""

    monkeypatch.setattr(s, "Coverage", Tracer)
    result = s.coverage_result(tmp_path)
    assert result["percent_covered"] == 100.0 and result["statements"] == 4
    monkeypatch.setattr(Tracer, "analysis2", lambda *a: ("", [1], [2], [1], "1"))
    assert s.coverage_result(tmp_path)["missing"] == 2
    receipt = s.command(
        "small_command", [str(s.ROOT / ".venv/bin/python"), "-c", "print('ok')"], tmp_path, 20
    )
    assert receipt["passed"] and receipt["stdout"].strip() == "ok"


def test_private_publication_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, science: dict[str, Any]
) -> None:
    """SCENARIO-V848-SYNTH16-6: reject changed science, metadata, and sidecars."""
    monkeypatch.setattr(s, "qualify", lambda *a: (checks(), coverage()))
    monkeypatch.setattr(
        s,
        "artifact_checks",
        lambda *a: [
            dict(name=n, passed=True) for n in ("cold_replay", "verifier_check", "row_lint")
        ],
    )
    monkeypatch.setattr(s, "health_run", lambda *a: health())
    output = tmp_path / "result.json"
    assert s.main(["--date", "20261210", "--output", str(output)]) == 0
    clean = json.loads(output.read_text())
    assert output.stat().st_size < 10_000_000
    assert s.replay(output)["passed"]
    assert s.main(["--cold-replay", str(output)]) == 0
    for key, value in [
        ("random_seed", 10073.0),
        ("experiment_id", 10073.0),
        ("task_id", "wrong"),
        ("milestone", "wrong"),
        ("rows", []),
        ("reproducibility_checksum", "wrong"),
        ("gate_policy", "wrong"),
        ("verdict_class", "positive"),
        ("health_run", dict(health(), affects_gate=True)),
        ("phase_timings_s", {}),
        ("task_timestamps", {}),
    ]:
        output.write_text(json.dumps(dict(clean, **{key: value})))
        assert not s.replay(output)["passed"], key
    output.write_text(json.dumps(clean))
    sidecar = output.parent / clean["sidecar_references"][0]["path"]
    sidecar.write_text("{}")
    assert not s.replay(output)["passed"]
    s.write_evidence(output, science)
    result = subprocess.run(
        [str(s.ROOT / ".venv/bin/python"), str(s.ROOT / s.CLI), "--cold-replay", str(output)],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output.write_text("bad json")
    assert s.main(["--cold-replay", str(output)]) == 1
    monkeypatch.setattr(s, "qualify", lambda *a: ([], coverage()))
    with pytest.raises(ValueError, match="owned_gates"):
        s.main(["--output", str(output)])
    with pytest.raises(ValueError, match="date"):
        s.main(["--date", "bad", "--output", str(output)])


def test_cli_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V848-SYNTH16-6: execute both CLI entry branches under coverage."""
    monkeypatch.setattr(s, "main", lambda **kwargs: 0)
    runpy.run_path(str(s.ROOT / s.CLI), run_name="imported_cli")
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(s.ROOT / s.CLI), run_name="__main__")
    assert result.value.code == 0
