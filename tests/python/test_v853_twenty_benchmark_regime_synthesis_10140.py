"""REQ-V853-SYNTH20-1..6: protect sealed science and current milestone gates."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
from typing import Any

import pytest

import carnot.reporting.twenty_benchmark_regime_synthesis_10140 as s
from carnot.reporting.eleven_benchmark_regime_synthesis_9963 import (
    CONTROL,
    METRICS,
    Z95,
    checksum,
    pooled,
    random_effects,
)
from carnot.reporting.sixteen_benchmark_regime_synthesis_10073 import contrast, pinned_json


@pytest.fixture(scope="module")
def science() -> dict[str, Any]:
    return s.synthesize(*s.load_inputs(s.ROOT))


def checks() -> list[dict[str, Any]]:
    return [dict(name=n, passed=True) for n in sorted(s.REQUIRED)]


def coverage() -> dict[str, Any]:
    return dict(statements=1, missing=0, excluded=0, percent_covered=100.0)


def health() -> dict[str, Any]:
    return dict(ran=[], failed=["old_failure"], timeouts=[], affects_gate=False)


def test_science(science: dict[str, Any]) -> None:
    """SCENARIO-V853-SYNTH20-2: retain exact rosters and paired meta-analysis inputs."""
    audits, refs, _ = s.load_inputs(s.ROOT)
    assert len(audits) == len(refs) == science["benchmark_count"] == 20
    assert science["total_sealed_test_items"] == 5420
    assert science["label_access_count"] == 0
    assert science["evaluator_vault_opened"] is False
    assert science["aggregation_only"] is True
    assert science["runtime_stratum_counts"] == dict(C0=13, C3=3, C2=4)
    assert science["runtime_count_discrepancy"] is None
    assert science["singleton_mycelium_strata_count"] == 0
    assert science["singleton_runtime_strata_count"] == 0
    assert science["c2_dataset_family_count"] == 2
    assert science["c2_dataset_families"] == ["RAGTruth", "cais/mmlu"]
    assert science["rows"] == science["per_unit_rows"]
    assert all(r["authenticated"] for r in refs)
    for metric in METRICS:
        assert science["standalone_meta_summary"][metric] == pooled(science["rows"])[metric]
        assert science["standalone_meta_summary"][metric]["k"] == 20
        for field, treatment, control, k in [
            ("combined_rich_meta_summary", "combined_rich", CONTROL, 18),
            ("cgm_meta_summary", "cgm_semantic_energy", "cgm_prob_control", 9),
        ]:
            cells = [contrast(a, treatment, control) for a in audits]
            assert science[field]["pooled"][metric] == random_effects(
                [c[metric] for c in cells if c is not None]
            )
            assert science[field]["available_k"] == k
    for omission in science["evidence"]["leave_one_out"]:
        retained = [r for r in science["rows"] if r["benchmark"] != omission["omitted"]]
        assert omission["pooled"] == pooled(retained)
    matrix = science["evidence"]["transfer_matrix"]
    assert len(matrix["matrix"]) == 20
    assert all(len(row) == 20 for row in matrix["matrix"].values())
    assert sum(bool(targets["mmlu"]) for targets in matrix["matrix"].values()) == 19
    assert all(not cell for cell in matrix["matrix"]["mmlu"].values())
    assert matrix["target_calibration_or_refitting"] is False


def test_secondary_and_runtime(science: dict[str, Any]) -> None:
    """SCENARIO-V853-SYNTH20-3: preserve source effects, cost scope, and parity scope."""
    span = science["span_localization_meta_summary"]
    assert span["available_k"] == 7 and span["fdr_pooling_performed"] is False
    for metric in ("token_auroc", "span_auroc"):
        assert span["pooled"][metric] == random_effects(
            [c["effects"][metric] for c in span["cells"]]
        )
    assert science["severity_meta_summary"]["available_k"] == 3
    for label in ("Evident", "Subtle"):
        assert science["severity_meta_summary"]["strata"][label]["auroc"]["k"] == 3
    runtime = science["cross_runtime_c0_c2_c3_summary"]
    assert sum(v["sample_size"] for v in runtime["regimes"].values()) == 5420
    assert runtime["c2_more_accurate_than_c3_claimed"] is False
    cost = science["native_c2_cost_comparison_summary"]
    assert [b["experiment_id"] for b in cost["benchmarks"]] == [10106, 10138]
    assert cost["dataset_family_count"] == 2 and cost["affects_gate"] is False
    assert all(b["latency"]["complete_service_mean_s"] > 0 for b in cost["benchmarks"])
    parity = science["rust_parity_integration_summary"]
    assert [b["experiment_id"] for b in parity["binaries"]] == [10093, 10120, 10121, 10139]
    assert parity["binaries"][-1]["head_count"] == 30
    assert all(b["decision_agreement_exact"] for b in parity["binaries"])
    assert all(b["max_abs_parity_diff_overall"] < 1e-10 for b in parity["binaries"])
    assert parity["historical_disqualified_receipts"][0]["experiment_id"] == 10107
    assert all(not r["local_speedup_claim"] for r in science["external_hw_rust_map"])
    assert all(r["checked_on"] == "2026-12-12" for r in science["external_hw_rust_map"])


@pytest.mark.parametrize("severity,expected", [(-1, True), (0, True), (1, False), (2, False)])
def test_verifier_branches(severity: int, expected: bool) -> None:
    """SCENARIO-V853-SYNTH20-5: information flags pass even with exit code one."""
    flags = (
        []
        if severity == -1
        else [dict(severity={0: "info", 1: "warning", 2: "critical"}[severity])]
    )
    report = dict(loaded=True, max_severity=severity, flag_count=len(flags), flags=flags)
    receipt = dict(
        stdout=json.dumps(dict(reports=[report])), exit_code=int(severity >= 0), timed_out=False
    )
    assert s.verifier_check(receipt)["passed"] is expected
    if severity == 0:
        assert report["flag_count"] >= 1 and receipt["exit_code"] == 1
    assert not s.verifier_check(dict(receipt, timed_out=True))["passed"]
    assert not s.verifier_check(dict(receipt, stdout="bad json"))["passed"]


def test_source_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-V853-SYNTH20-1: reject source and label boundary drift."""
    pin = s.MMLU
    target = tmp_path / pin["path"]
    target.parent.mkdir(parents=True)
    target.write_text("not json")
    with pytest.raises(ValueError, match="sha256"):
        pinned_json(tmp_path, pin)
    original = s.pinned_json
    for field, value, reason in [
        ("experiment_id", 0, "identity"),
        ("test_item_count", 0, "sample"),
        ("verdict_class", "blocked", "qualification"),
    ]:

        def bad(root: Path, ref: dict[str, Any]) -> dict[str, Any]:
            data = original(root, ref)
            if ref == s.MMLU:
                data[field] = value
            return data

        monkeypatch.setattr(s, "pinned_json", bad)
        with pytest.raises(ValueError, match=reason):
            s.load_inputs(s.ROOT)

    def labels(root: Path, ref: dict[str, Any]) -> dict[str, Any]:
        data = original(root, ref)
        if ref == s.NEW_EXTRAS[0]:
            data["label_access_count"] = 1
        return data

    monkeypatch.setattr(s, "pinned_json", labels)
    with pytest.raises(ValueError, match="label boundary"):
        s.load_inputs(s.ROOT)


def test_identity_and_gate_authority(science: dict[str, Any]) -> None:
    """SCENARIO-V853-SYNTH20-6: enforce exact metadata and owned coverage."""
    timer = s.new_clock(1, "2026-12-11T00:00:00+00:00")
    s.finish(timer, "launch")
    value = s.build(science, checks(), coverage(), health(), "20261211", timer)
    assert value["milestone"] == "2026.12.853"
    assert value["task_id"] == "exp10140-twenty-benchmark-regime-synthesis"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10140
    assert type(value["random_seed"]) is int and value["random_seed"] == 10140
    assert value["reproducibility_checksum"] == checksum(science)
    assert len(value["reproducibility_checksum"]) == 71
    assert value["reproducibility_checksum"].startswith("sha256:")
    assert value["owned_statement_coverage"]["percent_covered"] == 100.0
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["verifier_is_oracle"] is False
    assert value["twenty_benchmark_synthesis_ready_score"] == 1
    assert value["verdict_class"] == "null"
    changed = deepcopy(science)
    changed["standalone_meta_summary"]["auroc"]["ci95"][0] = 0.01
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
            "twenty_benchmark_synthesis_ready_score"
        ]
        == 0
    )
    with pytest.raises(ValueError, match="duplicate"):
        s.finish(timer, "launch")


def test_qualification_and_health(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V853-SYNTH20-5: require import consumers and keep health nonblocking."""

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
    """REQ-V853-SYNTH20-5: derive exact coverage from an executed database."""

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
    assert result["percent_covered"] == 100.0 and result["statements"] == len(s.OWNED) * 2
    monkeypatch.setattr(Tracer, "analysis2", lambda *a: ("", [1], [2], [1], "1"))
    assert s.coverage_result(tmp_path)["missing"] == 2
    receipt = s.command(
        "small_command", [str(s.ROOT / ".venv/bin/python"), "-c", "print('ok')"], tmp_path, 20
    )
    assert receipt["passed"] and receipt["stdout"].strip() == "ok"


def test_private_publication_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, science: dict[str, Any]
) -> None:
    """SCENARIO-V853-SYNTH20-6: reject changed science, metadata, and sidecars."""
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
    lint = s.command(
        "final_schema_lint",
        [
            str(s.ROOT / ".venv/bin/python"),
            "scripts/verdict_row_consistency_lint.py",
            "--strict",
            str(output),
        ],
        tmp_path,
        30,
    )
    assert lint["exit_code"] == 0, lint["stdout"] + lint["stderr"]
    assert s.replay(output)["passed"]
    assert s.main(["--cold-replay", str(output)]) == 0
    for key, value in [
        ("random_seed", 10140.0),
        ("experiment_id", 10140.0),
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
    """REQ-V853-SYNTH20-6: execute both CLI entry branches under coverage."""
    monkeypatch.setattr(s, "main", lambda **kwargs: 0)
    runpy.run_path(str(s.ROOT / s.CLI), run_name="imported_cli")
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(s.ROOT / s.CLI), run_name="__main__")
    assert result.value.code == 0


def test_read_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-V853-SYNTH20-1: read only fixed audits and aggregate summary tables."""
    observed = []
    original = Path.read_bytes

    def tracked(path: Path) -> bytes:
        observed.append(path.resolve())
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", tracked)
    s.load_inputs(s.ROOT)
    allowed = [s.ROOT / p["path"] for p in s.INPUT_PINS]
    assert set(observed) == {p.resolve() for p in allowed}
    assert len(observed) == len(allowed)


def test_small_pool_formula() -> None:
    """REQ-V853-SYNTH20-2: verify the DL formula with a known fixed pool."""
    cell = dict(point=0.1, lower=0.0, upper=0.2)
    pool = random_effects([cell, cell])
    assert pool["point"] == pytest.approx(0.1)
    assert pool["tau2"] == pool["I2"] == 0
    assert pool["variance"] == pytest.approx((0.2 / (2 * Z95)) ** 2 / 2)


def test_strict_types() -> None:
    """REQ-V853-SYNTH20-5: owned sources must pass real strict mypy."""
    result = s.command(
        "strict_types",
        [
            str(s.ROOT / ".venv/bin/python"),
            "-m",
            "mypy",
            "--config-file=/dev/null",
            "--strict",
            "--follow-imports=silent",
            *s.OWNED,
        ],
        Path(__import__("tempfile").mkdtemp(prefix="exp10140-types-")),
        60,
    )
    assert result["exit_code"] == 0, result["stdout"] + result["stderr"]
