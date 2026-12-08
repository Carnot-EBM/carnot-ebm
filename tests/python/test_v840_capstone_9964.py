"""REQ-REPORT-9964-AUTHORITY/OUTCOMES/SCIENCE/GATES/PROFILE/CONTINUATION.

Small authenticated fixtures keep historical producers out of current validation.
"""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys

import pytest

from carnot.reporting import v840_capstone as c
from carnot.reporting import v840_capstone_evidence as e


@pytest.fixture
def authority(tmp_path, monkeypatch):
    """Keep receipts real while replacing expensive historical evidence with tiny files."""
    monkeypatch.setattr(e, "PINNED", {})
    monkeypatch.setattr(e, "CONFIG_PIN", None)

    def save(name, value):
        path = tmp_path / name
        c.atomic_json(path, value)
        return c.ref(path)

    historical = save("historical.json", {"retained": True})
    tasks = []
    for number, task_id in enumerate(c.TASK_IDS, 9952):
        reference = dict(path=str(tmp_path / f"{number}.json"), sha256=None)
        if number < 9964:
            reference = save(
                f"{number}.json",
                dict(
                    experiment_id=number,
                    task_id=task_id,
                    milestone=c.MILESTONE,
                    gate_policy=c.POLICY,
                    verdict_class="null" if number in (9953, 9959, 9960, 9963) else "positive",
                    honest_verdict="complete_null_fixture",
                    fixture_ready_score=1,
                ),
            )
        tasks.append(dict(experiment_id=number, task_id=task_id, reference=reference))
    config = dict(
        milestone=c.MILESTONE,
        gate_policy=c.POLICY,
        seed=9964,
        tasks=tasks,
        history=[dict(generation=n, sources={"receipt": historical}) for n in range(789, 840)],
        prior=save(
            "prior.json", dict(outcome_rows=[{"retained": "null"}], compact_table_references={})
        ),
        prior_manifest=historical,
        contract_manifest=historical,
        historical_module=historical,
        contracts=dict(design=historical, queue=historical),
    )
    path = tmp_path / "config.json"
    c.atomic_json(path, config)
    return path, config


@pytest.fixture
def work(authority, tmp_path):
    return c.inspect(authority[0], tmp_path / "raw")


@pytest.fixture
def checks():
    return [dict(name=n, passed=True, exit_code=0, timed_out=False) for n in c.REQUIRED]


@pytest.fixture
def coverage():
    return dict(
        percent=100.0,
        complete=True,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in c.OWNED],
    )


@pytest.fixture
def publication():
    return dict(
        gates={f"G{i}": {"pass": i != 2} for i in range(1, 5)},
        paper_ready=False,
        unmet_gates=["G2"],
    )


def build(work, checks, coverage, publication, **kwargs):
    return c.build(
        work,
        checks,
        coverage,
        kwargs.get("health", {}),
        publication,
        "20261208",
        0.0,
        {},
        kwargs.get("identity", {}),
    )


def test_exact_identity_and_unconditional_reconciliation(work, checks, coverage, publication):
    """REQ-REPORT-9964-OUTCOMES: self identity is verified before canonical publication."""
    value = build(
        work, checks, coverage, publication, health=dict(failed=["old"], timeouts=["old"])
    )
    assert value["milestone"] == "2026.12.840"
    assert value["task_id"] == "exp9964-capstone"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9964
    assert len(value["outcome_rows"]) == 13
    assert [row["task_id"] for row in value["rows"]] == c.TASK_IDS
    assert [row["experiment_id"] for row in value["rows"]] == list(range(9952, 9965))
    assert all(
        type(row["experiment_id"]) is int and row["milestone"] == "2026.12.840"
        for row in value["rows"]
    )
    assert value["reconciliation_ready_score"] == 1
    assert value["honest_verdict"] == "complete_positive_v840_reconciliation"
    assert value["health_run"]["affects_gate"] is False
    assert value["unmet_gates"] == ["G2"]
    assert value["current_science_paper_ready"] is False
    assert value["MODEL_SPECS"] == [] and value["generated_tokens"] == 0
    assert all(
        x["target_milestone"] == "2026.12.841" for x in value["continuation_decisions"].values()
    )
    assert c.checksum(value) == value["reproducibility_checksum"]


@pytest.mark.parametrize(
    "field,observed",
    [
        ("experiment_id", 9952.0),
        ("experiment_id", True),
        ("task_id", "other"),
        ("milestone", "2026.12.838"),
        ("gate_policy", "legacy"),
    ],
)
def test_present_identity_mismatch(authority, tmp_path, field, observed):
    """REQ-REPORT-9964-OUTCOMES: equal-looking floats and booleans are not integer identities."""
    task = authority[1]["tasks"][0]
    value = c.read(task["reference"])
    value[field] = observed
    c.atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = c.ref(Path(task["reference"]["path"]))
    row, _ = c.outcome(task, c.ManifestCache())
    assert field in row["identity_issues"]
    assert row["disposition"] == "disqualified"


@pytest.mark.parametrize(
    "value,expected",
    [
        (dict(verdict_class="positive"), "passed"),
        (dict(verdict_class="blocked"), "blocked"),
        (dict(verdict_class="partial"), "blocked"),
        (dict(status="blocked"), "blocked"),
        (dict(flagged_adversarial=True), "disqualified"),
        (dict(corrigendum_pending=True), "disqualified"),
        (dict(verdict_class="positive", gate_check_summary={"complete": True}), "passed"),
        (dict(verdict_class="positive", gate_check_summary={"complete": False}), "blocked"),
        (dict(verdict_class="null"), "null"),
        (dict(verdict_class="disqualified"), "disqualified"),
        (
            dict(verdict_class="disqualified", gate_check_summary={"complete": False}),
            "disqualified",
        ),
        (dict(verdict_class="unknown"), "disqualified"),
    ],
)
def test_producer_dispositions(authority, value, expected):
    """REQ-REPORT-9964-OUTCOMES: external blocks never become partial reconciliation."""
    task = authority[1]["tasks"][0]
    c.atomic_json(
        Path(task["reference"]["path"]),
        dict(
            experiment_id=9952,
            task_id=c.TASK_IDS[0],
            milestone=c.MILESTONE,
            gate_policy=c.POLICY,
            **value,
        ),
    )
    task["reference"] = c.ref(Path(task["reference"]["path"]))
    row, _ = c.outcome(task, c.ManifestCache())
    assert row["disposition"] == expected
    assert row["verdict_class"] != "partial"


def test_missing_malformed_and_tampered_inputs(authority):
    """REQ-REPORT-9964-AUTHORITY: neither absent evidence nor edited bytes become wins."""
    task = authority[1]["tasks"][0]
    task["reference"]["sha256"] = None
    row, _ = c.outcome(task, c.ManifestCache())
    assert row["identity_issues"]
    Path(task["reference"]["path"]).unlink()
    assert c.outcome(task, c.ManifestCache())[0]["disposition"] == "missing"
    for value in (None, [], "bad"):
        c.atomic_json(Path(task["reference"]["path"]), value)
        task["reference"] = c.ref(Path(task["reference"]["path"]))
        assert c.outcome(task, c.ManifestCache())[0]["identity_issues"]
    Path(task["reference"]["path"]).write_text("tampered")
    assert c.outcome(task, c.ManifestCache())[0]["disposition"] == "disqualified"


@pytest.mark.parametrize(
    "defect",
    ["checks", "coverage", "missing", "excluded", "timeout", "unrun", "publication", "identity"],
)
def test_fail_closed_current_gates(work, checks, coverage, publication, defect):
    """REQ-REPORT-9964-GATES: only executed current checks can establish readiness."""
    if defect == "checks":
        checks = []
    elif defect == "coverage":
        coverage["percent"] = 99.9
    elif defect in ("missing", "excluded"):
        coverage["files"][0][defect] = [1]
    elif defect == "timeout":
        checks[0]["timed_out"] = True
    elif defect == "unrun":
        checks[0]["not_run"] = True
    elif defect == "publication":
        publication = {}
    else:
        work["identity_issues"] = [dict(experiment_id=9952, issues=["milestone"])]
    value = build(work, checks, coverage, publication)
    assert value["reconciliation_ready_score"] == 0
    assert value["verdict_class"] == "disqualified"


def test_manifest_contract_and_anchor_drift(authority, tmp_path, monkeypatch):
    """REQ-REPORT-9964-AUTHORITY: frozen authority cannot be silently repinned."""
    path, config = authority
    config["seed"] = 0
    c.atomic_json(path, config)
    with pytest.raises(ValueError, match="contract_drift"):
        c.inspect(path, tmp_path / "bad")
    config["seed"] = 9964
    c.atomic_json(path, config)
    monkeypatch.setattr(e, "PINNED", {"prior": "sha256:wrong"})
    with pytest.raises(ValueError, match="anchor_drift"):
        c.inspect(path, tmp_path / "bad")
    monkeypatch.setattr(e, "PINNED", {})
    Path(config["contracts"]["design"]["path"]).write_text("drift")
    task = config["tasks"][0]
    value = c.read(task["reference"])
    value["public_roster_reference"] = config["historical_module"]
    c.atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = c.ref(Path(task["reference"]["path"]))
    c.atomic_json(path, config)
    work = c.inspect(path, tmp_path / "bad")
    assert work["authentication_issues"]


def test_summaries_keep_full_slices_and_certification_limits(authority, tmp_path):
    """REQ-REPORT-9964-SCIENCE: sidecars preserve full tables and do not upgrade nulls."""
    path, config = authority
    audit_task = config["tasks"][8]
    audit = c.read(audit_task["reference"])
    audit.update(
        independent_generalization_score=0,
        span_localization_signal_score=0,
        pure_cal_primary_fst_certified_alpha01_score=0,
        evidence_length_tertile_slices={"category": {"subcategories": {"subcategory": {"n": 1}}}},
        transfer_10source_metrics={"tool": {"n": 1}},
        reasoning_vs_factual_transfer_contrast={"evidence": "x" * 9000},
    )
    c.atomic_json(Path(audit_task["reference"]["path"]), audit)
    audit_task["reference"] = c.ref(Path(audit_task["reference"]["path"]))
    cohort = c.read(config["tasks"][0]["reference"])
    cohort["public_roster_reference"] = config["historical_module"]
    c.atomic_json(Path(config["tasks"][0]["reference"]["path"]), cohort)
    config["tasks"][0]["reference"] = c.ref(Path(config["tasks"][0]["reference"]["path"]))
    c.atomic_json(path, config)
    work = c.inspect(path, tmp_path / "science")
    summary = work["summaries"]["mmlupro_science_summary"]
    assert c.read(summary["evidence_length_tertile_slices"])["category"]["subcategories"]
    assert c.read(summary["reasoning_vs_factual_transfer_contrast"])["evidence"] == "x" * 9000
    assert summary["independent_generalization_score"] == 0
    assert summary["sampling_assumptions_established"] is False
    assert work["summaries"]["mmlupro_cohort_and_shards_summary"]["authenticated_assets"]


def test_replay_rejects_rehashed_claims_and_receipt_edits(
    work, checks, coverage, publication, tmp_path
):
    """SCENARIO-REPORT-9964-REPLAY: a new checksum cannot bless fabricated claims."""
    artifact = tmp_path / "candidate.json"
    value = build(work, checks, coverage, publication)
    c.atomic_json(artifact, value)
    assert c.replay(artifact)["replay_passed"] is True
    value["outcome_rows"][0]["reported_task_id"] = "edited"
    value["reproducibility_checksum"] = c.checksum(value)
    c.atomic_json(artifact, value)
    with pytest.raises(ValueError, match="reduction_drift"):
        c.replay(artifact)
    value = build(work, checks, coverage, publication)
    clock = tmp_path / "clock.json"
    c.atomic_json(clock, {"started_at": "real"})
    value["runner_identity"].update(task_clock_reference=c.ref(clock), task_timestamps={})
    value["reproducibility_checksum"] = c.checksum(value)
    c.atomic_json(artifact, value)
    with pytest.raises(ValueError, match="task_clock_drift"):
        c.replay(artifact)


def test_replay_authenticates_validation_and_publication(
    work, checks, coverage, publication, tmp_path, monkeypatch
):
    """SCENARIO-REPORT-9964-REPLAY: logs, coverage and publication receipts remain evidence."""
    output = tmp_path / "publication.json"
    c.atomic_json(output, publication)
    publication["measurement_receipt"] = dict(stdout_reference=c.ref(output))
    checks[0]["stdout_reference"] = c.ref(output)
    data = tmp_path / ".coverage"
    data.write_bytes(b"coverage")
    coverage["data_reference"] = c.ref(data)
    monkeypatch.setattr(c, "coverage_result", lambda _: coverage)
    value = build(work, checks, coverage, publication)
    artifact = tmp_path / "replay.json"
    c.atomic_json(artifact, value)
    assert c.replay(artifact)["replay_passed"]
    monkeypatch.setattr(c, "coverage_result", lambda _: {})
    with pytest.raises(ValueError, match="coverage_drift"):
        c.replay(artifact)
    monkeypatch.setattr(c, "coverage_result", lambda _: coverage)
    publication["paper_ready"] = True
    c.atomic_json(artifact, build(work, checks, coverage, publication))
    with pytest.raises(ValueError, match="publication_drift"):
        c.replay(artifact)


def test_qualification_and_statement_accounting(tmp_path, monkeypatch):
    """REQ-REPORT-9964-GATES: AST importers join owned tests; exclusions cannot hide lines."""

    class Tracer:
        def __init__(self, **kwargs):
            pass

        def set_option(self, *args):
            pass

        def load(self):
            pass

        def analysis2(self, name):
            return name, [1], [], [], ""

    monkeypatch.setattr(c, "Coverage", Tracer)
    (tmp_path / ".coverage").write_bytes(b"data")
    assert c.coverage_result(tmp_path)["percent"] == 100.0
    monkeypatch.setattr(c, "code_importers", lambda *args: ["tests/python/test_extra.py"])

    def run(name, argv, logs, **kwargs):
        return dict(name=name, passed=True, exit_code=0, timed_out=False)

    monkeypatch.setattr(c, "run", run)
    checks, result = c.qualify(tmp_path)
    assert result["complete"]
    assert checks[1]["importers"] == ["tests/python/test_extra.py"]


def test_cli_entrypoint(monkeypatch):
    """REQ-REPORT-9964-GATES: exercise the actual CLI dispatch without recursive qualification."""
    monkeypatch.setattr(c, "main", lambda: 0)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert exc.value.code == 0


def test_main_qualification_publication_and_replay(
    work, checks, coverage, publication, tmp_path, monkeypatch
):
    """REQ-REPORT-9964-PROFILE: stage, verify, record bounded health, then publish atomically."""
    monkeypatch.setattr(c, "inspect", lambda *a, **k: deepcopy(work))
    monkeypatch.setattr(c, "qualify", lambda _: (deepcopy(checks[:-3]), coverage))

    fail_final = [False]

    def run(name, argv, logs, **kwargs):
        output = logs / (name + ".stdout")
        c.atomic_json(
            output,
            publication
            if name == "publication_gates"
            else dict(flagged_count=0, reports=[dict(loaded=True, max_severity=-1, flags=[])]),
        )
        return dict(
            name=name,
            argv=argv,
            passed=not (fail_final[0] and name == "publication_strict_rows"),
            exit_code=0,
            timed_out=False,
            wall_time_s=0.0,
            stdout_reference=c.ref(output),
        )

    monkeypatch.setattr(c, "run", run)
    output = tmp_path / "deliverable.json"
    assert c.main(["--output", str(output), "--date", "20261208"]) == 0
    value = json.loads(output.read_bytes())
    assert value["milestone"] == "2026.12.840"
    assert value["task_id"] == "exp9964-capstone"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9964
    assert value["task_timestamps"]["ended_at"]
    spans = value["phase_monotonic_spans"]
    assert [r["phase"] for r in spans] == [
        "launch",
        "input_load",
        "validation",
        "compute",
        "publication",
    ]
    assert spans[0]["start_monotonic"] == value["task_timestamps"]["started_monotonic"]
    assert all(a["end_monotonic"] == b["start_monotonic"] for a, b in zip(spans, spans[1:]))
    monkeypatch.setattr(c, "replay", lambda _: {})
    assert c.main(["--replay", str(output)]) == 0
    with pytest.raises(ValueError, match="run_date"):
        c.main(["--date", "wrong"])
    monkeypatch.setattr(c, "qualify", lambda _: ([], coverage))
    fail_final[0] = True
    assert c.main(["--output", str(tmp_path / "blocked.json")]) == 1


def test_manifest_pin_rejects_rewritten_authority(authority, tmp_path, monkeypatch):
    """REQ-REPORT-9964-AUTHORITY: rewriting JSON cannot replace the sealed manifest."""
    monkeypatch.setattr(e, "CONFIG_PIN", "sha256:wrong")
    with pytest.raises(ValueError, match="manifest_drift"):
        c.inspect(authority[0], tmp_path / "bad-pin")


def test_flags_are_checked_on_every_row(work, checks, coverage, publication):
    """REQ-REPORT-9964-OUTCOMES: even self has explicit flag and policy inspection."""
    value = build(work, checks, coverage, publication)
    assert all(r["gate_policy"] == c.POLICY for r in value["outcome_rows"])
    assert all(r["producer_flags_checked"] is True for r in value["outcome_rows"])
    assert value["outcome_rows"][7]["disposition"] == "null"
    assert value["outcome_rows"][8]["disposition"] == "null"
    assert value["outcome_rows"][1]["disposition"] == "null"
    assert len(value["mmlupro_cohort_and_shards_summary"]["shards"]) == 3
    assert all(not x["retry_honest_null_as_win"] for x in value["continuation_decisions"].values())


def test_checksum_tamper_and_phase_spans(work, checks, coverage, publication, tmp_path):
    """SCENARIO-REPORT-9964-REPLAY: checksum edits and overlap are rejected."""
    artifact = tmp_path / "bad-checksum.json"
    value = build(work, checks, coverage, publication)
    value["reproducibility_checksum"] = "sha256:invented"
    c.atomic_json(artifact, value)
    with pytest.raises(ValueError, match="checksum_drift"):
        c.replay(artifact)


def test_unchanged_pin_relocation_and_cache_isolation(tmp_path):
    """SCENARIO-REPORT-9964-AUTHORITY: relocated matching bytes remain authentic."""
    old = tmp_path / "old.json"
    new = tmp_path / "preserved.json"
    c.atomic_json(old, {"retained": ["null"]})
    reference = c.ref(old)
    old.rename(new)
    reference["relocations"] = [str(new)]
    cache = c.ManifestCache()
    first = cache.read(reference)
    first["retained"].append("edited")
    assert cache.read(reference) == {"retained": ["null"]}
    assert cache.profile()["hits"] == 1 and cache.profile()["misses"] == 1
    new.write_text("tampered")
    with pytest.raises(ValueError, match="input_drift"):
        cache.read(reference)


@pytest.mark.parametrize(
    "exit_code,flagged,severity,loaded,expected",
    [
        (0, 0, -1, True, True),
        (0, 0, 0, True, True),
        (1, 0, -1, True, True),
        (0, 1, 0, True, True),
        (0, 0, 1, True, False),
        (0, 0, -1, False, False),
    ],
)
def test_strict_verifier_predicate(tmp_path, exit_code, flagged, severity, loaded, expected):
    """SCENARIO-REPORT-9964-VERIFIER: accept clean and info-only reports, rejecting warnings and criticals."""
    path = tmp_path / "verifier.json"
    c.atomic_json(
        path,
        dict(flagged_count=flagged, reports=[dict(loaded=loaded, max_severity=severity, flags=[])]),
    )
    receipt = dict(exit_code=exit_code, timed_out=False, stdout_reference=c.ref(path))
    result = c.verifier_check(receipt)
    assert result["passed"] is expected
    assert result["verifier_report"]["reports"][0]["max_severity"] == severity


def test_verifier_malformed_fails_closed(tmp_path):
    """REQ-REPORT-9964-GATES: unreadable or empty verifier output cannot qualify."""
    path = tmp_path / "bad.json"
    for report in ({}, dict(flagged_count=0, reports=[])):
        c.atomic_json(path, report)
        assert not c.verifier_check(
            dict(exit_code=0, timed_out=False, stdout_reference=c.ref(path))
        )["passed"]


def test_pinned_absence_and_conductor_blocker(authority, tmp_path):
    """REQ-REPORT-9964-OUTCOMES: blockers authenticate separately from absent producers."""
    task = authority[1]["tasks"][5]
    Path(task["reference"]["path"]).unlink()
    task["reference"]["sha256"] = None
    diagnostic = tmp_path / "blocker.json"
    c.atomic_json(
        diagnostic,
        dict(
            experiment=9957,
            schema="blocked_gate_check_v1",
            status="blocked",
            blocked_reason="upstream disqualified",
            failed_upstream="exp9954-mmlupro-logits-a",
        ),
    )
    task["diagnostic_reference"] = c.ref(diagnostic)
    row, value = c.outcome(task, c.ManifestCache())
    assert row["disposition"] == "blocked"
    assert row["identity_issues"] == []
    assert row["producer_authenticated"] is False
    assert row["reported_milestone"] is None
    assert value == {}
    c.atomic_json(
        diagnostic, dict(experiment=9956, schema="blocked_gate_check_v1", status="blocked")
    )
    task["diagnostic_reference"] = c.ref(diagnostic)
    assert c.outcome(task, c.ManifestCache())[0]["identity_issues"]
    task["diagnostic_reference"] = None
    row, _ = c.outcome(task, c.ManifestCache())
    assert row["disposition"] == "missing"
    assert row["identity_issues"] == []


def test_publication_boolean_surface(work, checks, coverage, publication):
    """REQ-REPORT-9964-SCIENCE: stable publication gates do not establish MMLU science."""
    value = build(work, checks, coverage, publication)
    assert [value[f"g{i}"] for i in range(1, 5)] == [True, False, True, True]
    assert value["paper_ready"] is False
    publication["paper_ready"] = True
    publication["gates"]["G2"]["pass"] = True
    value = build(work, checks, coverage, publication)
    assert value["paper_ready"] is True
    assert value["current_science_paper_ready"] is False
    assert value["historical_lineage_count"] == 51
    assert all(row["identity_issues"] == [] for row in value["rows"])


@pytest.mark.parametrize(
    "exit_code,severity,flags,timed_out,expected",
    [
        (0, -1, [], False, True),
        (1, 0, [{"severity": "info", "check": "bit_exact"}], False, True),
        (1, 1, [{"severity": "warning"}], False, False),
        (1, 2, [{"severity": "critical"}], False, False),
        (0, 0, [{"severity": "warning"}], False, False),
        (2, -1, [], False, False),
        (0, -1, [], True, False),
        (0, "invalid", [], False, False),
    ],
)
def test_unified_verifier_boundary(tmp_path, exit_code, severity, flags, timed_out, expected):
    """SCENARIO-REPORT-9964-VERIFIER: flags and process status both constrain admission."""
    path = tmp_path / "unified.json"
    c.atomic_json(path, dict(reports=[dict(loaded=True, max_severity=severity, flags=flags)]))
    result = c.verifier_check(
        dict(exit_code=exit_code, timed_out=timed_out, stdout_reference=c.ref(path))
    )
    assert result["passed"] is expected


def test_eleven_benchmark_synthesis_and_retained_cohort(authority, tmp_path):
    """REQ-REPORT-9964-SYNTHESIS: retain descriptive pools and missing-cell limitations."""
    path, config = authority
    task = config["tasks"][11]
    synthesis = c.read(task["reference"])
    synthesis.update(
        benchmark_count=11,
        total_sealed_test_items=3300,
        pooled_random_effects_summary={"auroc": {"point": -0.01}},
        scientific_limitations=["Related benchmarks may be dependent"],
        conformal_certification_regime_summary={"missing": None},
    )
    c.atomic_json(Path(task["reference"]["path"]), synthesis)
    task["reference"] = c.ref(Path(task["reference"]["path"]))
    cohort = tmp_path / "cohort.json"
    c.atomic_json(cohort, dict(public_roster_reference=config["historical_module"]))
    first = config["tasks"][0]
    contract = c.read(first["reference"])
    contract["retained_exp9940_reference"] = c.ref(cohort)
    c.atomic_json(Path(first["reference"]["path"]), contract)
    first["reference"] = c.ref(Path(first["reference"]["path"]))
    c.atomic_json(path, config)
    work = c.inspect(path, tmp_path / "synthesis")
    summary = work["summaries"]["eleven_benchmark_synthesis_summary"]
    assert summary["benchmark_count"] == 11
    assert summary["scientific_success_inferred"] is False
    assert c.read(summary["conformal_certification_regime_summary"]) == {"missing": None}
    assert c.read(summary["pooled_random_effects_summary"])["auroc"]["point"] == -0.01
    assert summary["scientific_limitations"] == synthesis["scientific_limitations"]
    assert work["summaries"]["mmlupro_cohort_and_shards_summary"]["authenticated_assets"]


def test_retained_cohort_drift_is_reported(authority, tmp_path):
    """REQ-REPORT-9964-AUTHORITY: a retained cohort hash failure remains an auth issue."""
    path, config = authority
    task = config["tasks"][0]
    contract = c.read(task["reference"])
    contract["retained_exp9940_reference"] = dict(path=str(tmp_path / "absent"), sha256="bad")
    c.atomic_json(Path(task["reference"]["path"]), contract)
    task["reference"] = c.ref(Path(task["reference"]["path"]))
    c.atomic_json(path, config)
    assert c.inspect(path, tmp_path / "cohort-drift")["authentication_issues"]
