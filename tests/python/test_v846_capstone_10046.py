"""REQ-REPORT-10046: V846 identity, science, local gates and replay controls."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import re

import pytest

from carnot.reporting import v846_capstone as c
from carnot.reporting.v836_capstone import atomic_json, checksum, guard, read, ref


@pytest.fixture
def authority(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "PINS", {})
    monkeypatch.setattr(c, "CONFIG_PIN", None)
    old = tmp_path / "old.json"
    atomic_json(old, dict(pad1024_runtime_summary={"qualification_observed": True}))
    tasks = []
    for n, task in enumerate(c.TASK_IDS, 10033):
        p = tmp_path / f"{n}.json"
        value = dict(
            experiment_id=n,
            task_id=task,
            milestone=c.MILESTONE,
            gate_policy=c.POLICY,
            random_seed=n,
            target_model="fixture_no_load",
            verdict_class="null" if n == 10035 else "positive",
            honest_verdict="complete_fixture",
        )
        value["reproducibility_checksum"] = checksum(value)
        atomic_json(p, value)
        tasks.append(dict(experiment_id=n, task_id=task, reference=ref(p)))
    config = dict(
        milestone=c.MILESTONE,
        gate_policy=c.POLICY,
        random_seed=10046,
        tasks=tasks,
        anchors={"prior": ref(old), "prior_manifest": ref(old)},
        history=[dict(generation=n, sources={"old": ref(old)}) for n in range(789, 846)],
    )
    path = tmp_path / "inputs.json"
    atomic_json(path, config)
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
        complete=True,
        percent=100.0,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in c.OWNED],
    )


@pytest.fixture
def publication():
    return dict(
        gates={f"G{i}": {"pass": i != 2} for i in range(1, 5)},
        paper_ready=False,
        unmet_gates=["G2"],
    )


def build(work, checks, coverage, publication, health=None, identity=None):
    return c.build(
        work, checks, coverage, health or {}, publication, "20261210", 0.0, {}, identity or {}
    )


def test_identity_and_health_isolation(work, checks, coverage, publication):
    """REQ-REPORT-10046-OUTCOMES: exact fourteen identities and seed provenance."""
    v = build(work, checks, coverage, publication, dict(failed=["legacy"], timeouts=["legacy"]))
    assert v["milestone"] == "2026.12.846"
    assert v["task_id"] == "exp10046-capstone"
    assert type(v["experiment_id"]) is int and v["experiment_id"] == 10046
    assert type(v["random_seed"]) is int and v["random_seed"] == 10046
    assert v["reproducibility_checksum"].startswith("sha256:")
    assert checksum(v) == v["reproducibility_checksum"]
    assert len(v["rows"]) == 14 and v["rows"] == v["outcome_rows"] == v["per_unit_rows"]
    for n, row in enumerate(v["rows"], 10033):
        assert row["milestone"] == "2026.12.846"
        assert row["task_id"] == c.TASK_IDS[n - 10033]
        assert type(row["experiment_id"]) is int and row["experiment_id"] == n
        assert type(row["random_seed"]) is int
        assert row["scientific_success_inferred"] is False
        assert row["gate_policy"] == c.POLICY
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", row["reproducibility_checksum"])
    assert v["rows"][2]["verdict_class"] == "null"
    assert v["verdict_class"] == "positive" and v["reconciliation_ready_score"] == 1
    assert not v["health_run"]["affects_gate"]
    assert [v[f"g{i}"] for i in range(1, 5)] == [True, False, True, True]
    assert not v["paper_ready"] and v["unmet_gates"] == ["G2"]
    assert "publication_blocker_count" not in v
    assert v["historical_lineage_count"] == 57
    assert v["MODEL_SPECS"] == [] and v["inference_substrate_class"] == "no_model_load"
    assert v["target_model"] == "not_applicable_no_model_load" and not v["verifier_is_oracle"]
    assert all(x["target_milestone"] == "2026.12.847" for x in v["continuation_decisions"].values())
    assert v["fifteen_benchmark_synthesis_summary"]["intended_total_sealed_test_items"] == 4280
    assert v["codeagent_rust_parity_summary"]["intended_head_count"] == 25


@pytest.mark.parametrize(
    "field,value",
    [
        ("experiment_id", 10033.0),
        ("experiment_id", True),
        ("task_id", "wrong"),
        ("milestone", "2026.12.842"),
        ("random_seed", None),
        ("random_seed", True),
        ("gate_policy", "legacy"),
        ("reproducibility_checksum", "bad"),
    ],
)
def test_identity_rejected(authority, field, value):
    """REQ-REPORT-10046-AUTHORITY: reject equal-looking IDs and missing method fields."""
    task = authority[1]["tasks"][0]
    p = Path(task["reference"]["path"])
    v = read(task["reference"])
    v[field] = value
    atomic_json(p, v)
    task["reference"] = ref(p)
    row, _ = c.outcome(task)
    assert field in row["authentication_issues"]
    assert field in row["identity_issues"] and row["disposition"] == "disqualified"


@pytest.mark.parametrize(
    "reported,expected",
    [
        ("positive", "passed"),
        ("circular_positive", "passed"),
        ("null", "null"),
        ("blocked", "blocked"),
        ("partial", "blocked"),
        ("disqualified", "disqualified"),
        ("unknown", "disqualified"),
    ],
)
def test_dispositions(authority, reported, expected):
    """REQ-REPORT-10046-OUTCOMES: preserve all producer classes without upgrades."""
    task = authority[1]["tasks"][0]
    p = Path(task["reference"]["path"])
    v = read(task["reference"])
    v["verdict_class"] = reported
    atomic_json(p, v)
    task["reference"] = ref(p)
    assert c.outcome(task)[0]["disposition"] == expected


@pytest.mark.parametrize(
    "severity,flags,exit_code,timeout,loaded,counts,expected",
    [
        (-1, [], 0, False, True, {}, True),
        (0, [{"severity": "info"}], 1, False, True, {}, True),
        (1, [{"severity": "warning"}], 1, False, True, {}, False),
        (2, [{"severity": "critical"}], 1, False, True, {}, False),
        (-1, [], 0, True, True, {}, False),
        (-1, [], 2, False, True, {}, False),
        (-1, [], 0, False, False, {}, False),
        (0, [], 0, False, True, {"warning_count": 1}, False),
        (0, [], 0, False, True, {"critical_count": 1}, False),
        (0, [{"severity": "warning"}], 0, False, True, {}, False),
    ],
)
def test_verifier(tmp_path, severity, flags, exit_code, timeout, loaded, counts, expected):
    """SCENARIO-REPORT-10046-VERIFIER: one predicate for all four severity levels."""
    p = tmp_path / "verify.json"
    atomic_json(
        p, dict(reports=[dict(loaded=loaded, max_severity=severity, flags=flags, **counts)])
    )
    result = c.verifier_check(dict(stdout_reference=ref(p), exit_code=exit_code, timed_out=timeout))
    assert result["passed"] is expected and result["verifier_validated"] is expected


def test_missing_and_tamper(authority, tmp_path):
    """SCENARIO-REPORT-10046-REPLAY: diagnostics cannot masquerade as producers."""
    task = authority[1]["tasks"][0]
    p = Path(task["reference"]["path"])
    p.write_text("tampered")
    assert c.outcome(task)[0]["authentication_issues"]
    task["reference"]["sha256"] = None
    assert c.outcome(task)[0]["disposition"] == "disqualified"
    p.unlink()
    assert c.outcome(task)[0]["disposition"] == "missing"
    diagnostic = tmp_path / "block.json"
    atomic_json(
        diagnostic, dict(experiment=10033, schema="blocked_gate_check_v1", status="blocked")
    )
    task["diagnostic_reference"] = ref(diagnostic)
    assert c.outcome(task)[0]["disposition"] == "blocked"
    atomic_json(diagnostic, dict(experiment=1))
    task["diagnostic_reference"] = ref(diagnostic)
    assert c.outcome(task)[0]["authentication_issues"]


@pytest.mark.parametrize(
    "defect",
    [
        "checks",
        "coverage",
        "snapshot",
        "identity",
        "authentication",
        "blocked",
        "missing",
        "disqualified",
    ],
)
def test_gates_and_upstream(work, checks, coverage, publication, defect):
    """REQ-REPORT-10046-GATES: current failures fail closed; upstream blocks stay blocked."""
    if defect == "checks":
        checks[0]["passed"] = False
    elif defect == "coverage":
        coverage["files"][0]["missing"] = [1]
    elif defect == "snapshot":
        publication["gates"]["G1"]["pass"] = "true"
    elif defect in ("identity", "authentication"):
        work[defect + "_issues"] = ["bad"]
    else:
        work["outcomes"][0]["disposition"] = defect
    v = build(work, checks, coverage, publication)
    assert v["verdict_class"] == (
        "blocked"
        if defect in ("blocked", "missing", "disqualified", "identity", "authentication")
        else "disqualified"
    )
    assert v["reconciliation_ready_score"] == int(defect not in ("checks", "coverage", "snapshot"))


def test_manifest_pins_lineage(authority, tmp_path, monkeypatch):
    """REQ-REPORT-10046-AUTHORITY: reject contract and historical byte drift."""
    path, config = authority
    monkeypatch.setattr(c, "CONFIG_PIN", "sha256:wrong")
    with pytest.raises(ValueError, match="manifest_drift"):
        c.inspect(path, tmp_path / "raw")
    monkeypatch.setattr(c, "CONFIG_PIN", None)
    monkeypatch.setattr(c, "PINS", {"prior": "sha256:wrong"})
    with pytest.raises(ValueError, match="anchor_drift"):
        c.inspect(path, tmp_path / "raw")
    monkeypatch.setattr(c, "PINS", {})
    config["tasks"][0]["experiment_id"] = 10033.0
    atomic_json(path, config)
    with pytest.raises(ValueError, match="contract_drift"):
        c.inspect(path, tmp_path / "raw")
    config["tasks"][0]["experiment_id"] = 10033
    Path(config["anchors"]["prior"]["path"]).write_text("changed")
    atomic_json(path, config)
    assert c.inspect(path, tmp_path / "raw")["authentication_issues"]


def test_replay_and_primary_guard(work, checks, coverage, publication, tmp_path):
    """SCENARIO-REPORT-10046-REPLAY: even rehashed aggregate claims fail replay."""
    p = tmp_path / "artifact.json"
    value = build(work, checks, coverage, publication)
    atomic_json(p, value)
    assert c.replay(p)["replay_passed"]
    value["rows"][0]["disposition"] = "invented"
    atomic_json(p, value)
    with pytest.raises(ValueError, match="checksum_drift"):
        c.replay(p)
    value["reproducibility_checksum"] = checksum(value)
    atomic_json(p, value)
    with pytest.raises(ValueError, match="reduction_drift"):
        c.replay(p)
    guard({"small": True})
    with pytest.raises(ValueError, match="primary_size"):
        guard({"large": "x" * 10_000_000})


def test_qualification(tmp_path, monkeypatch):
    """REQ-REPORT-10046-GATES: current AST consumers and zero-exclusion coverage."""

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
    monkeypatch.setattr(c, "code_importers", lambda *a: ["tests/python/test_consumer.py"])
    monkeypatch.setattr(
        c, "run", lambda name, *a, **kw: dict(name=name, passed=True, exit_code=0, timed_out=False)
    )
    (tmp_path / ".coverage").write_bytes(b"coverage")
    checks, cov = c.qualify(tmp_path)
    assert cov["complete"] and cov["percent"] == 100.0
    assert checks[1]["importers"] == ["tests/python/test_consumer.py"]


def test_cli(monkeypatch):
    """REQ-REPORT-10046-PROFILE: real runner-entry startup and dispatch are traced."""
    monkeypatch.setattr(c, "main", lambda **kw: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert result.value.code == 0


def test_main_order_health_and_clock(work, checks, coverage, publication, tmp_path, monkeypatch):
    """REQ-REPORT-10046-PROFILE: gates precede bounded health and append-only clock publication."""
    monkeypatch.setattr(c, "inspect", lambda *a: deepcopy(work))
    monkeypatch.setattr(c, "qualify", lambda _: (deepcopy(checks[:-3]), coverage))
    calls = []
    reject = [False]

    def run(name, argv, raw, **kw):
        calls.append((name, kw))
        p = raw / (name + ".stdout")
        atomic_json(
            p,
            publication
            if name == "publication_gates"
            else dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]),
        )
        return dict(
            name=name,
            passed=not (reject[0] and name == "publication_strict_rows"),
            exit_code=0,
            timed_out=False,
            stdout_reference=ref(p),
        )

    monkeypatch.setattr(c, "run", run)
    p = tmp_path / "final.json"
    assert c.main(["--output", str(p)]) == 0
    v = json.loads(p.read_text())
    assert read(v["task_clock_reference"]) == v["task_timestamps"]
    spans = v["phase_monotonic_spans"]
    assert [s["phase"] for s in spans] == list(c.PHASES)
    assert all(a["end_monotonic"] == b["start_monotonic"] for a, b in zip(spans, spans[1:]))
    assert len(Path(v["phase_log_reference"]["path"]).read_text().splitlines()) == 8
    names = [n for n, _ in calls]
    assert (
        names.index("publication_strict_rows")
        < names.index("historical_e2e")
        < names.index("repository_health")
    )
    assert (
        sum(kw["deadline"] for n, kw in calls if n in ("historical_e2e", "repository_health"))
        <= 600
    )
    assert v["phase_timings_s"].keys() == set(c.PHASES)
    clock = v["task_clock_reference"]
    Path(clock["path"]).write_text("changed")
    with pytest.raises(ValueError):
        c.replay(p)
    monkeypatch.setattr(c, "replay", lambda _: {})
    assert c.main(["--replay", str(p)]) == 0
    with pytest.raises(ValueError, match="run_date"):
        c.main(["--date", "wrong"])
    reject[0] = True
    assert c.main(["--output", str(tmp_path / "rejected.json")]) == 1
    assert not (tmp_path / "rejected.json").exists()


def test_measured_summaries(work, checks, coverage, publication):
    """REQ-REPORT-10046-SCIENCE: dedicated synthesis and measured audit stay source bound."""
    assert c.SUMMARY_SOURCES["fifteen_benchmark_synthesis_summary"] == 10045
    summary = build(work, checks, coverage, publication)["fifteen_benchmark_synthesis_summary"]
    assert summary["source_experiment"] == 10045
    assert summary["intended_total_sealed_test_items"] == 4280
    assert not summary["scientific_success_inferred"]


def test_retained_cohort_and_untrusted_measurements(authority, tmp_path):
    """REQ-REPORT-10046-SCIENCE: rejected producers cannot contribute measured values."""
    path, config = authority
    cohort = tmp_path / "cohort.json"
    atomic_json(cohort, dict(cohort_size=900, split_counts={"TEST300": 300}))
    config["retained_cohort"] = ref(cohort)
    task = config["tasks"][9]
    value = read(task["reference"])
    value.update(test_sample_size=300, official_test_in_test300_count=300)
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    atomic_json(path, config)
    work = c.inspect(path, tmp_path / "raw")
    assert work["summaries"]["codeagent_cohort_and_shards_summary"]["cohort_size"] == 900
    assert work["summaries"]["codeagent_science_summary"]["test_sample_size"] == 300
    value["milestone"] = "wrong"
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    atomic_json(path, config)
    work = c.inspect(path, tmp_path / "raw")
    assert work["summaries"]["codeagent_science_summary"]["test_sample_size"] is None


@pytest.mark.parametrize("bad", [[], None, "not an object"])
def test_non_object_producers(authority, bad):
    """REQ-REPORT-10046-AUTHORITY: JSON values cannot impersonate identity objects."""
    task = authority[1]["tasks"][0]
    path = Path(task["reference"]["path"])
    atomic_json(path, bad)
    task["reference"] = ref(path)
    row, _ = c.outcome(task)
    assert row["disposition"] == "disqualified"
    assert not row["producer_authenticated"]


def test_frozen_v846_slot_names():
    """SCENARIO-REPORT-10046-IDENTITY: names are the actual V846 task contract."""
    assert c.TASK_IDS == [
        "exp10033-contract",
        "exp10034-codeagent-cohort-authority",
        "exp10035-victris-ebh-care-bandit-shift",
        "exp10036-codeagent-logits-a",
        "exp10037-codeagent-logits-b",
        "exp10038-codeagent-logits-c",
        "exp10039-codeagent-admission",
        "exp10040-codeagent-prospective-energy",
        "exp10041-codeagent-shifted-self-learning",
        "exp10042-codeagent-decision-audit",
        "exp10043-codeagent-cost-and-factorial-shift",
        "exp10044-codeagent-rust-parity",
        "exp10045-fifteen-benchmark-regime-synthesis",
        "exp10046-capstone",
    ]


def test_v846_cohort_and_pad_boundaries(work, checks, coverage, publication):
    """REQ-REPORT-10046-SCIENCE: current domains and pad contrast remain explicit."""
    v = build(work, checks, coverage, publication)
    assert v["codeagent_cohort_and_shards_summary"]["dataset"] == "Code-Agent"
    assert v["causal_factorial_and_cost_summary"]["causal_L_pad_contrast"] == [512, 1024]
    assert v["victris_summary"]["generation"] == 47
    assert v["shifted_learning_summary"]["contrasts"] == [
        "pad512 to pad1024 configuration shift",
        "TruthfulQA to Code-Agent cross-domain",
    ]
    assert all(not d["retry_honest_null_as_win"] for d in v["continuation_decisions"].values())


@pytest.mark.parametrize("reported", ["missing", "blocked", "disqualified"])
def test_upstream_block_has_priority(work, checks, coverage, publication, reported):
    """REQ-REPORT-10046-OUTCOMES: an upstream block is terminal even with local failure."""
    work["outcomes"][0]["disposition"] = reported
    checks[0]["passed"] = False
    v = build(work, checks, coverage, publication)
    assert v["verdict_class"] == "blocked" and v["reconciliation_ready_score"] == 0


@pytest.mark.parametrize("indicator", ["status", "honest_verdict"])
def test_explicit_producer_block(authority, indicator):
    """REQ-REPORT-10046-OUTCOMES: external blocking overrides a nominal positive."""
    task = authority[1]["tasks"][0]
    value = read(task["reference"])
    value[indicator] = "blocked" if indicator == "status" else "blocked_external_dependency"
    path = Path(task["reference"]["path"])
    atomic_json(path, value)
    task["reference"] = ref(path)
    row, _ = c.outcome(task)
    assert row["producer_authenticated"] and row["disposition"] == "blocked"


def test_factorial_claim_boundary(work, checks, coverage, publication):
    """REQ-REPORT-10046-SCIENCE: a factorial needs all four independent cells."""
    value = build(work, checks, coverage, publication)
    factorial = value["causal_factorial_and_cost_summary"]
    assert factorial["native_L_pad"] == 1024
    assert factorial["design"] == "2x2 L_pad vs n_batch/n_ubatch"
    assert factorial["factorial_closure_inferred"] is False
    assert value["codeagent_cohort_and_shards_summary"]["dataset"] == "Code-Agent"
    assert value["codeagent_rust_parity_summary"]["intended_head_count"] == 25


def test_stable_gate_reduction(work, checks, coverage, publication):
    """REQ-REPORT-10046-GATES: derive paper readiness from four stable booleans."""
    publication.update(paper_ready=True, unmet_gates=[])
    value = build(work, checks, coverage, publication)
    assert value["paper_ready"] is False and value["unmet_gates"] == ["G2"]
    for gate in publication["gates"].values():
        gate["pass"] = True
    publication.update(paper_ready=False, unmet_gates=["G1"])
    assert build(work, checks, coverage, publication)["paper_ready"] is True


def test_rejected_diagnostics_retained(authority, tmp_path):
    """REQ-REPORT-10046-SCIENCE: rejected cost evidence stays visible without admission."""
    path, config = authority
    task = config["tasks"][10]
    value = read(task["reference"])
    value.update(
        verdict_class="blocked",
        flagged_adversarial=True,
        causal_factorial_pad_vs_batch_summary={"measured": False, "reason": "C2 incomplete"},
        scientific_limitations=["no factorial closure"],
    )
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    atomic_json(path, config)
    work = c.inspect(path, tmp_path / "raw")
    summary = work["summaries"]["causal_factorial_and_cost_summary"]
    retained = read(summary["reported_summary_reference"])
    assert retained["scientific_limitations"] == ["no factorial closure"]
    assert not retained["causal_factorial_pad_vs_batch_summary"]["measured"]
    assert not summary["qualification_observed"]
    assert not summary["measured_outcome_available"]


def test_missing_identity_is_explicit(authority):
    """REQ-REPORT-10046-AUTHORITY: a contract slot cannot supply producer identity."""
    task = authority[1]["tasks"][0]
    Path(task["reference"]["path"]).unlink()
    task["reference"]["sha256"] = None
    row, _ = c.outcome(task)
    assert set(row["identity_issues"]) == {
        "milestone",
        "task_id",
        "experiment_id",
        "random_seed",
        "reproducibility_checksum",
        "gate_policy",
    }
    assert row["identity_basis"] == "contract_slot_only_no_producer_identity"
