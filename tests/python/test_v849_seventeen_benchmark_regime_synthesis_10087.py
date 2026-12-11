"""REQ-V849-SYNTH17-1..6: check science, custody, and owned publication gates."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
from typing import Any

import pytest

import carnot.reporting.seventeen_benchmark_regime_synthesis_10087 as s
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
    """SCENARIO-V849-SYNTH17-2: keep all paired pools and directed cells."""
    audits, refs, _ = s.load_inputs(s.ROOT)
    assert len(audits) == len(refs) == science["benchmark_count"] == 17
    assert science["total_sealed_test_items"] == 4760
    assert science["label_access_count"] == 0
    assert science["evaluator_vault_opened"] is False
    assert science["singleton_mycelium_strata_count"] == 0
    assert all(
        len(g["benchmarks"]) >= 2 for g in science["mycelium_regime_stratification"].values()
    )
    families = science["independent_provenance_family_stratification"]
    assert families["RAGTruth"]["benchmarks"] == ["ragtruth"]
    assert sum(g["k"] for g in families.values()) == 17
    assert families["lettucedetect"]["k"] == 5
    assert science["rows"] == science["per_unit_rows"]
    assert all(r["authenticated"] for r in refs)
    for metric in METRICS:
        assert science["primary_pooled_summary"][metric] == pooled(science["rows"])[metric]
        assert science["primary_pooled_summary"][metric]["k"] == 17
        for field, treatment, control, k in [
            ("combined_rich_fusion_meta_summary", "combined_rich", CONTROL, 15),
            ("secondary_cgm_pooled_summary", "cgm_semantic_energy", "cgm_prob_control", 6),
        ]:
            cells = [s.contrast(a, treatment, control) for a in audits]
            assert science[field]["pooled"][metric] == random_effects(
                [c[metric] for c in cells if c is not None]
            )
            assert science[field]["available_k"] == k
    for omission in science["leave_one_benchmark_out_summary"]:
        retained = [r for r in science["rows"] if r["benchmark"] != omission["omitted"]]
        assert omission["pooled"] == pooled(retained)
    matrix = science["transfer_matrix_17x17_summary"]["matrix"]
    assert len(matrix) == 17 and all(len(row) == 17 for row in matrix.values())
    assert all(matrix["ragtruth"][name] == [] for name in matrix)
    assert all(matrix[name]["ragtruth"] for name in matrix if name != "ragtruth")
    assert science["transfer_matrix_17x17_summary"]["target_calibration_or_refitting"] is False


def test_frontiers_and_causal(science: dict[str, Any]) -> None:
    """SCENARIO-V849-SYNTH17-3: keep all five span families and severity scopes."""
    span = science["span_and_severity_synthesis"]
    assert span["corpus_count"] == 5
    assert [c["benchmark"] for c in span["corpora"]] == [
        "readme",
        "acl",
        "wiki",
        "codeagent",
        "ragtruth",
    ]
    assert span["target_certificate_claimed"] is False
    assert set(span["severity_evident_vs_subtle_summary"]["strata"]) == {"Evident", "Subtle"}
    assert span["severity_groups_share_faithful_controls"] is True
    cert = span["frontier_summary"]
    assert all(cert["method_available_k"][m] > 0 for m in s.LANES)
    panels = science["evidence"]["certification"][-1]["panels"]
    ctrc = panels["conformal_certification_summary"]["arms"][PRIMARY]["lanes"]["ctrc"]["0.1"]
    assert ctrc["severity_weights"] == {"Evident": 2.0, "Subtle": 1.0}
    assert ctrc["accepted_count"] == 0 and ctrc["accepted_error"] == "undefined_no_accepted_items"
    runtime = science["cross_runtime_c0_c2_c3_summary"]
    assert {k: v["k"] for k, v in runtime["regimes"].items()} == {"C0": 13, "C3": 3, "C2": 1}
    assert sum(v["sample_size"] for v in runtime["regimes"].values()) == 4760
    assert set(runtime["factorial"]["qualified_runtime_configs"]) == {"C0", "C1", "C2", "C3"}
    assert runtime["factorial"]["zero_shift_chunked_1024_summary"]["max_abs_probability_diff"] == 0
    audit = runtime["cpu_fp32_reference_c2_vs_c3_summary"]
    assert audit["C2"]["max_abs_logit_diff"] > 0
    assert audit["C3"]["full_logits_bit_exact"] is False
    assert runtime["c2_more_accurate_than_c3_claimed"] is False
    assert runtime["causal_evidence_adds_independent_test_items"] is False
    assert len(science["evidence"]["certification"]) == 17
    assert len(science["evidence"]["span"]) == 5
    audits, _, _ = s.load_inputs(s.ROOT)
    audits[0]["conformal_note"] = {"scope": "ctrc cfc_pac caelum are not measured"}
    _, cells = s.frontier_panels(audits)
    assert not cells[0]["methods"]["ctrc"]


@pytest.mark.parametrize("severity,expected", [(-1, True), (0, True), (1, False), (2, False)])
def test_verifier_branches(severity: int, expected: bool) -> None:
    """SCENARIO-V849-SYNTH17-5: use the unified verifier in every severity branch."""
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
    """SCENARIO-V849-SYNTH17-1: reject changed sources and ambiguous contrasts."""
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
    """SCENARIO-V849-SYNTH17-6: enforce exact metadata and owned coverage."""
    timer = s.new_clock(1, "2026-12-11T00:00:00+00:00")
    s.finish(timer, "launch")
    value = s.build(science, checks(), coverage(), health(), "20261211", timer)
    assert value["milestone"] == "2026.12.849"
    assert value["task_id"] == "exp10087-seventeen-benchmark-regime-synthesis"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10087
    assert type(value["random_seed"]) is int and value["random_seed"] == 10087
    assert value["reproducibility_checksum"] == checksum(science)
    assert len(value["reproducibility_checksum"]) == 71
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["verifier_is_oracle"] is False
    assert value["seventeen_benchmark_synthesis_ready_score"] == 1
    assert value["verdict_class"] == "null"
    changed = deepcopy(science)
    changed["primary_pooled_summary"]["auroc"]["ci95"][0] = 0.01
    assert (
        s.build(changed, checks(), coverage(), health(), "20261211", timer)["verdict_class"]
        == "positive"
    )
    for cov in [
        dict(coverage(), missing=1),
        dict(coverage(), excluded=1),
        dict(coverage(), statements=0),
        dict(coverage(), percent_covered=99.9),
    ]:
        assert (
            s.build(science, checks(), cov, health(), "20261211", timer)["verdict_class"]
            == "disqualified"
        )
    assert (
        s.build(science, [], coverage(), health(), "20261211", timer)[
            "seventeen_benchmark_synthesis_ready_score"
        ]
        == 0
    )
    with pytest.raises(ValueError, match="duplicate"):
        s.finish(timer, "launch")


def test_qualification_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V849-SYNTH17-5: require import consumers and keep health nonblocking."""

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
    """REQ-V849-SYNTH17-5: derive exact coverage from an executed database."""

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
    """SCENARIO-V849-SYNTH17-6: reject changed science, metadata, and sidecars."""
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
    assert s.main(["--date", "20261211", "--output", str(output)]) == 0
    clean = json.loads(output.read_text())
    assert output.stat().st_size < 10_000_000
    assert s.replay(output)["passed"]
    assert s.main(["--cold-replay", str(output)]) == 0
    for key, value in [
        ("random_seed", 10087.0),
        ("experiment_id", 10087.0),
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
    """REQ-V849-SYNTH17-6: execute both CLI entry branches under coverage."""
    monkeypatch.setattr(s, "main", lambda **kwargs: 0)
    runpy.run_path(str(s.ROOT / s.CLI), run_name="imported_cli")
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(s.ROOT / s.CLI), run_name="__main__")
    assert result.value.code == 0


def test_read_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V849-SYNTH17-1: read only fixed published inputs and summary tables."""
    observed = []
    original = Path.read_bytes

    def tracked(path: Path) -> bytes:
        observed.append(path.resolve())
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", tracked)
    s.load_inputs(s.ROOT)
    allowed = [s.ROOT / p["path"] for p in [*s.ROSTER, *s.EXTRAS, s.REFERENCE, *s.SUMMARY_PINS]]
    assert set(observed) == {p.resolve() for p in allowed}
    assert len(observed) == 24


def test_source_contract_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V849-SYNTH17-1: reject wrong source identity and sample counts."""
    original = s.pinned_json
    for field, value, reason in [
        ("experiment_id", 0, "identity"),
        ("test_sample_size", 0, "sample"),
        ("verdict_class", "blocked", "qualification"),
    ]:

        def bad(root: Path, pin: dict[str, Any]) -> dict[str, Any]:
            data = original(root, pin)
            if pin == s.ROSTER[0]:
                data[field] = value
            return data

        monkeypatch.setattr(s, "pinned_json", bad)
        with pytest.raises(ValueError, match=reason):
            s.load_inputs(s.ROOT)
    monkeypatch.setattr(s, "pinned_json", original)


def test_small_pool_formula() -> None:
    """REQ-V849-SYNTH17-2: verify the shared DL formula with a known fixed pool."""
    cell = dict(point=0.1, lower=0.0, upper=0.2)
    pool = random_effects([cell, cell])
    assert pool["point"] == pytest.approx(0.1)
    assert pool["tau2"] == pool["I2"] == 0
    assert pool["variance"] == pytest.approx((0.2 / (2 * s.Z95)) ** 2 / 2)


def test_strict_types() -> None:
    """REQ-V849-SYNTH17-5: owned sources must pass real strict mypy."""
    result = subprocess.run(
        [
            str(s.ROOT / ".venv/bin/python"),
            "-m",
            "mypy",
            "--config-file=/dev/null",
            "--strict",
            "--follow-imports=silent",
            *s.OWNED,
        ],
        cwd=s.ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
