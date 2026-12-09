"""REQ-REPORT-10031-1..4: verify evidence, complete reductions and publication gates."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from typing import Any

import pytest

from carnot.reporting import fourteen_benchmark_regime_synthesis_10031 as s


@pytest.fixture(scope="module")
def science() -> dict[str, Any]:
    return s.synthesize(*s.load_inputs(s.ROOT))


def checks() -> list[dict[str, Any]]:
    return [dict(name=n, passed=True) for n in sorted(s.REQUIRED)]


def coverage() -> dict[str, Any]:
    return dict(percent_covered=100.0, statements=1, missing=0, excluded=0)


def health() -> dict[str, Any]:
    return dict(
        ran=[],
        passed=[],
        failed=["historical_failure"],
        timeouts=[],
        wall_time_s=0.0,
        affects_gate=False,
    )


def clock() -> dict[str, Any]:
    return s.new_clock(1, "2026-12-09T00:00:00+00:00")


def test_all_sources_and_statistics(science: dict[str, Any]) -> None:
    """SCENARIO-REPORT-10031-2: every primary contrast and omission stays exact."""
    assert science["benchmark_count"] == 14
    assert science["total_sealed_test_items"] == 4100
    assert science["label_access_count"] == 0
    assert science["aggregation_only"] is True
    assert len(science["rows"]) == len(science["authenticated_audit_references"]) == 14
    assert science["rows"] == science["per_unit_rows"]
    audits, refs, _ = s.load_inputs(s.ROOT)
    for audit, row, ref in zip(audits, science["rows"], refs, strict=True):
        assert ref["authenticated"]
        assert row["energy"]["auroc"] == audit["static_arm_metrics"][s.PRIMARY]["auroc"]
        assert row["control"]["brier"] == audit["static_arm_metrics"][s.CONTROL]["brier"]
        assert row["answer_length_rank_proxy_auroc"] == audit["static_arm_metrics"].get(
            "length_only", {}
        ).get("auroc")
        assert row["source_experiment_id"] == ref["experiment_id"]
    for metric in s.METRICS:
        pooled = science["pooled_random_effects_summary"][metric]
        assert pooled == s.pooled(science["rows"])[metric]
        assert pooled["k"] == 14 and sum(pooled["weights"]) == pytest.approx(1)
        assert {"tau2", "I2", "Q", "ci95"} <= pooled.keys()
    for omission in science["leave_one_benchmark_out_summary"]:
        retained = [r for r in science["rows"] if r["benchmark"] != omission["omitted"]]
        assert omission["pooled"] == s.pooled(retained)
        assert len(retained) == 13
    assert (
        sum(len(g["benchmarks"]) for g in science["mycelium_regime_stratification"].values()) == 14
    )
    assert len(science["mycelium_regime_stratification"]) == 4
    groups = science["length_regime_and_causal_pad_shift_summary"]["regimes"]
    assert (groups["512"]["k"], groups["512"]["sample_size"]) == (12, 3500)
    assert (groups["1024"]["k"], groups["1024"]["sample_size"]) == (2, 600)
    assert not science["length_regime_and_causal_pad_shift_summary"][
        "causal_padding_effect_identified"
    ]
    assert science["length_invariance_meta_check"]["cohort_count"] == 14
    diagnostic = science["length_invariance_meta_check"]
    assert diagnostic["pearson_r"] is None
    available = [r for r in science["rows"] if r["answer_length_rank_proxy_auroc"] is not None]
    assert diagnostic["available_proxy_cohort_count"] == len(available) == 10
    assert diagnostic["available_proxy_pearson_r"] == pytest.approx(
        s.pearson(
            [r["answer_length_rank_proxy_auroc"] for r in available],
            [r["auroc_delta"] for r in available],
        )
    )
    assert s.pearson([1.0, 1.0], [0.0, 1.0]) is None
    assert s.pearson([0.0, 1.0], [0.0, 1.0]) == pytest.approx(1)
    with pytest.raises(ValueError):
        s.pearson([0.0], [0.0, 1.0])


def test_secondary_span_transfer_and_online(science: dict[str, Any]) -> None:
    """REQ-REPORT-10031-2: no dropped losses, missing cells or transfer heads."""
    audits, _, _ = s.load_inputs(s.ROOT)
    secondary = science["secondary_energy_signal_summary"]
    assert len(secondary) == 14
    for audit, cell in zip(audits, secondary, strict=True):
        expected_cgm = [
            c
            for c in audit["paired_bootstrap_contrasts"]
            if c["treatment"] == "cgm_semantic_energy" and c["control"] == "cgm_prob_control"
        ]
        if (
            audit.get("cgm_secondary_contrast")
            and audit["cgm_secondary_contrast"] not in expected_cgm
        ):
            expected_cgm.append(audit["cgm_secondary_contrast"])
        assert cell["cgm_contrasts"] == expected_cgm
        assert cell["touckan_available"] == ("touckan_energy" in audit["static_arm_metrics"])
    span = science["span_and_smoothed_ct_synthesis"]
    assert [r["benchmark"] for r in span["corpora"]] == ["readme", "acl", "wiki"]
    assert [r["smoothed_available"] for r in span["corpora"]] == [False, False, True]
    assert span["smoothed_measured_corpus_count"] == 1
    assert all(r["discrete_available"] for r in span["corpora"])
    assert (
        span["corpora"][-1]["smoothed_evidence"]
        == audits[-2]["smoothed_ct_vs_citeguard_span_fdr_summary"]
    )
    matrix = science["transfer_matrix_summary"]
    assert len(matrix["matrix"]) == 14
    assert all(len(targets) == 14 for targets in matrix["matrix"].values())
    assert matrix["observed_arm_count"] == sum(
        len(r["zero_shot_transfer_scores"]) for r in science["rows"]
    )
    assert matrix["matrix"]["wiki"]["general"] == []
    assert matrix["matrix"]["acl"]["wiki"]
    assert len(matrix["matrix"]["tool"]["mmlupro"]) == 2
    wiki = science["rows"][-2]
    assert len(wiki["zero_shot_transfer_scores"]) == 13
    assert len(science["rows"][-1]["zero_shot_transfer_scores"]) == 14
    online = [r for group in science["online_learning_regime_summary"].values() for r in group]
    assert len(online) == 14
    assert online[-1]["matched_energy_probability"]
    assert online[-1]["shifted_learning_summary"] == audits[-1]["shifted_learning_summary"]
    certs = [
        r for group in science["conformal_certification_regime_summary"].values() for r in group
    ]
    assert len(certs) == 14
    assert secondary[-2]["touckan_pure_cal240_alpha01"]["calibration_certified"] is False
    assert secondary[-3]["touckan_pure_cal240_alpha01"]["calibration_certified"] is True


def test_authentication_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-10031-1: hash drift is rejected before JSON parsing."""
    for pin in [s.REFERENCE, s.PAD_SHIFT, s.ROSTER[-1]]:
        target = tmp_path / pin["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("not json")
        with pytest.raises(ValueError, match="sha256"):
            s.pinned_json(tmp_path, pin)
    pin = dict(s.PAD_SHIFT, sha256=s.file_hash(target))
    with pytest.raises(ValueError):
        s.pinned_json(tmp_path, dict(pin, path=str(target)))


@pytest.mark.parametrize(
    "severity,exit_code,flags,expected",
    [
        (-1, 0, [], True),
        (0, 1, [{"severity": "info"}], True),
        (1, 1, [{"severity": "warning"}], False),
        (2, 1, [{"severity": "critical"}], False),
        (-1, 2, [], False),
        (-1, -9, [], False),
    ],
)
def test_unified_verifier(
    severity: int, exit_code: int, flags: list[dict[str, str]], expected: bool
) -> None:
    """SCENARIO-REPORT-10031-3: enforce clean/info acceptance and fail closed."""
    report = dict(loaded=True, max_severity=severity, flags=flags)
    receipt = dict(stdout=json.dumps(dict(reports=[report])), exit_code=exit_code, timed_out=False)
    assert s.verifier_check(receipt)["passed"] is expected
    assert not s.verifier_check(dict(receipt, timed_out=True))["passed"]
    report["warning_count"] = 1
    receipt["stdout"] = json.dumps(dict(reports=[report]))
    assert not s.verifier_check(receipt)["passed"]


@pytest.mark.parametrize(
    "payload",
    [
        "bad json",
        "{}",
        '{"reports":[]}',
        '{"reports":[{}]}',
        '{"reports":[null]}',
        '{"reports":[{"loaded":true,"max_severity":null}]}',
    ],
)
def test_malformed_verifier(payload: str) -> None:
    """REQ-REPORT-10031-4: malformed verifier evidence never qualifies."""
    assert not s.verifier_check(dict(stdout=payload, timed_out=False, exit_code=0))["passed"]


def test_identity_verdict_and_clock(science: dict[str, Any]) -> None:
    """REQ-REPORT-10031-4: exact metadata, science-only verdict and append-only phases."""
    timer = clock()
    s.finish(timer, "launch")
    s.finish(timer, "input_load")
    assert list(timer["phases"]) == ["launch", "input_load"]
    with pytest.raises(ValueError, match="duplicate"):
        s.finish(timer, "launch")
    value = s.build(science, checks(), coverage(), health(), "20261209", timer)
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 10031
    assert type(value["random_seed"]) is int and value["random_seed"] == 10031
    assert value["task_id"] == "exp10031-fourteen-benchmark-regime-synthesis"
    assert value["milestone"] == "2026.12.845"
    assert value["reproducibility_checksum"] == s.checksum(science)
    assert len(value["reproducibility_checksum"]) == 71
    assert value["fourteen_benchmark_synthesis_ready_score"] == 1
    assert value["verdict_class"] == "null"
    assert value["honest_verdict"] == "complete_null_v845_fourteen_benchmark_regime_synthesis"
    assert value["gate_policy"] == "current_milestone_only_v1"
    assert value["task_clock_reference"]["scope"] == "runner_entry"
    assert isinstance(value["phase_timings_s"], dict)
    positive = deepcopy(science)
    for m in s.METRICS:
        positive["pooled_random_effects_summary"][m]["ci95"][0] = 0.001
    assert (
        s.build(positive, checks(), coverage(), health(), "20261209", timer)["verdict_class"]
        == "positive"
    )
    positive["pooled_random_effects_summary"]["auroc"]["ci95"][0] = 0
    assert (
        s.build(positive, checks(), coverage(), health(), "20261209", timer)["verdict_class"]
        == "null"
    )
    for gates, cov in [
        ([], coverage()),
        (checks(), dict(coverage(), missing=1)),
        (checks(), dict(coverage(), excluded=1)),
        (checks(), dict(coverage(), percent_covered=99.9)),
        (checks(), dict(coverage(), statements=0)),
        ([dict(name=n, passed=False) for n in s.REQUIRED], coverage()),
    ]:
        assert (
            s.build(science, gates, cov, health(), "20261209", timer)[
                "fourteen_benchmark_synthesis_ready_score"
            ]
            == 0
        )


def test_qualification_and_artifact_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SCENARIO-REPORT-10031-5: import consumers are gates and health stays separate."""

    def fake_command(name: str, argv: list[str], raw: Path, timeout: float = 200) -> dict[str, Any]:
        return dict(
            name=name,
            passed=True,
            exit_code=0,
            timed_out=False,
            stdout=json.dumps(dict(reports=[dict(loaded=True, max_severity=-1, flags=[])])),
            stderr="",
        )

    monkeypatch.setattr(s, "command", fake_command)
    monkeypatch.setattr(s, "code_importers", lambda *a: ["tests/python/test_existing_consumer.py"])
    monkeypatch.setattr(s, "coverage_result", lambda *a: coverage())
    gates, cov = s.qualify(tmp_path)
    assert all(c["passed"] for c in gates) and cov == coverage()
    assert "tests/python/test_existing_consumer.py" in gates[0]["importer_tests"]
    assert all(c["passed"] for c in s.artifact_checks(tmp_path / "candidate.json", tmp_path))
    assert all(
        c["passed"]
        for c in s.artifact_checks(tmp_path / "candidate.json", tmp_path, cold_only=True)
    )
    healthy = s.health_run(tmp_path)
    assert len(healthy["ran"]) == 2 and not healthy["affects_gate"]
    monkeypatch.setattr(
        s,
        "command",
        lambda name, *a, **k: dict(
            name=name,
            passed=False,
            timed_out=name == "repository_health",
            stdout="FAILED tests/python/test_old.py::test_fail\n",
            stderr="",
            exit_code=1,
        ),
    )
    unhealthy = s.health_run(tmp_path)
    assert unhealthy["failed"] == ["historical_e2e"]
    assert unhealthy["timeouts"] == ["repository_health"]
    assert unhealthy["observed_test_failures"]


def test_real_coverage_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-10031-4: derive coverage from executed statements without exclusions."""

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
    cov = s.coverage_result(tmp_path)
    assert cov["statements"] == 4 and cov["percent_covered"] == 100
    monkeypatch.setattr(Tracer, "analysis2", lambda *a: ("", [1], [2], [1], "1"))
    cov = s.coverage_result(tmp_path)
    assert cov["missing"] == cov["excluded"] == 2 and cov["percent_covered"] == 0


def test_private_runner_replay_and_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, science: dict[str, Any]
) -> None:
    """SCENARIO-REPORT-10031-4: real synthesis and all metadata reject altered replay."""
    monkeypatch.setattr(s, "qualify", lambda *a: (checks(), coverage()))
    monkeypatch.setattr(
        s,
        "artifact_checks",
        lambda *a, **k: [
            dict(name=n, passed=True) for n in ["cold_replay", "verifier_check", "row_lint"]
        ],
    )
    monkeypatch.setattr(s, "health_run", lambda *a: health())
    output = tmp_path / "result.json"
    assert s.main(["--date", "20261209", "--output", str(output)]) == 0
    clean = json.loads(output.read_text())
    assert s.main(["--cold-replay", str(output)]) == 0
    assert s.replay(output)["passed"]
    for key, value in [
        ("experiment_id", 10031.0),
        ("random_seed", 10031.0),
        ("task_id", "wrong"),
        ("milestone", "wrong"),
        ("rows", []),
        ("reproducibility_checksum", "wrong"),
        ("verdict_class", "positive"),
        ("gate_policy", "wrong"),
        ("health_run", dict(health(), affects_gate=True)),
        ("owned_statement_coverage", dict(coverage(), excluded=1)),
        ("phase_timings_s", {}),
        ("task_timestamps", {}),
    ]:
        output.write_text(json.dumps(dict(clean, **{key: value})))
        assert not s.replay(output)["passed"], key
    damaged = deepcopy(clean)
    damaged["phase_timings_s"]["launch"]["start_s"] = 999
    output.write_text(json.dumps(damaged))
    assert s.main(["--cold-replay", str(output)]) == 1
    output.write_text("bad json")
    assert not s.replay(output)["passed"]
    monkeypatch.setattr(s, "qualify", lambda *a: ([], coverage()))
    with pytest.raises(ValueError, match="owned_gates"):
        s.main(["--output", str(output)])
    with pytest.raises(ValueError, match="date"):
        s.main(["--date", "nonsense", "--output", str(output)])


def test_cli_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-REPORT-10031-4: the real entrypoint initializes its own execution clock."""
    monkeypatch.setattr(s, "main", lambda **kwargs: 0)
    runpy.run_path(str(s.ROOT / s.CLI), run_name="imported_cli")
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(s.ROOT / s.CLI), run_name="__main__")
    assert result.value.code == 0


def test_secondary_pooled_statistics(science: dict[str, Any]) -> None:
    """REQ-REPORT-10031-2: secondary pools include every compatible contrast."""
    result = science["secondary_pooled_summary"]
    assert result["cgm_semantic_vs_probability"]["auroc"]["k"] == 3
    assert result["cgm_semantic_vs_probability"]["brier"]["k"] == 3
    assert result["token_energy_vs_entropy"]["token_auroc"]["k"] == 3
    assert result["token_energy_vs_entropy"]["span_auroc"]["k"] == 3
    assert result["touckan_pure_cal240_alpha01"]["measured_k"] == 3
    assert result["touckan_pure_cal240_alpha01"]["certified_k"] == 1
    assert result["touckan_pure_cal240_alpha01"]["uncertified_k"] == 2


def test_fusion_causal_and_certification(science: dict[str, Any]) -> None:
    """REQ-REPORT-10031-2/3: missing effects and matched intervention stay distinct."""
    audits, _, shift = s.load_inputs(s.ROOT)
    fusion = science["combined_rich_fusion_meta_summary"]
    assert fusion["missing_benchmarks"] == ["general", "dialogue"]
    assert fusion["available_k"] == 12
    assert fusion["available_n"] == 3500
    for metric in s.METRICS:
        effects = [
            c[metric]
            for audit in audits
            for c in audit["paired_bootstrap_contrasts"]
            if c["treatment"] == "combined_rich" and c["control"] == s.CONTROL
        ]
        assert fusion["pooled"][metric] == s.random_effects(effects)
    assert len(fusion["cells"]) == 14
    assert fusion["cells"][0]["contrast"] is None
    assert science["mycelium_regime_stratification"]["open-domain ungrounded"]["benchmarks"] == [
        "general",
        "truthfulqa",
    ]
    config = science["length_regime_and_causal_pad_shift_summary"]
    causal = config["causal_same_cohort"]
    assert causal["matched_item_count"] == 100
    assert causal["causal_padding_effect_identified"] is True
    assert causal["padding_only_effect_identified"] is False
    assert "per_item_rows" not in causal
    assert causal["decision_rows"] == shift["causal_same_cohort_pad_shift_summary"]["decision_rows"]
    assert config["causal_padding_effect_identified"] is False
    assert config["causal_evidence_adds_independent_test_items"] is False
    cert = science["conformal_and_ecrc_certification_summary"]
    assert len(cert["cells"]) == 14
    assert cert["ecrc_available_k"] == 1
    assert cert["pure_cal_fst_available_k"] == 11
    assert cert["cells"][-1]["arms"][s.PRIMARY]["ecrc"]["calibration_certified"] is False
    assert cert["cells"][-1]["arms"][s.PRIMARY]["fst_cp"]["calibration_certified"] is False
    assert cert["target_certificate_claimed"] is False
    matched = science["length_invariance_meta_check"]["truthfulqa_length_matched"]
    assert matched["pair_count"] == 102 and "pairs" not in matched
    assert science["secondary_pooled_summary"]["token_energy_vs_entropy"]["span_auroc"][
        "point"
    ] == pytest.approx(-0.1816, abs=0.0001)


def test_auroc_only_verdict_and_missing_fusion(science: dict[str, Any]) -> None:
    """REQ-REPORT-10031-4: secondary wins never promote a primary null."""
    changed = deepcopy(science)
    changed["pooled_random_effects_summary"]["auroc"]["ci95"][0] = 0.001
    changed["pooled_random_effects_summary"]["brier"]["ci95"][0] = -1
    assert (
        s.build(changed, checks(), coverage(), health(), "20261209", clock())["verdict_class"]
        == "positive"
    )
    audits, _, _ = s.load_inputs(s.ROOT)
    empty = deepcopy(audits)
    for audit in empty:
        audit["paired_bootstrap_contrasts"] = []
    missing = s.fusion_summary(empty)
    assert missing["available_k"] == 0 and missing["pooled"] is None
    ambiguous = deepcopy(audits)
    ambiguous[-1]["paired_bootstrap_contrasts"].append(
        ambiguous[-1]["combined_rich_fusion_contrast"]
    )
    with pytest.raises(ValueError, match="ambiguous fusion"):
        s.fusion_summary(ambiguous)
