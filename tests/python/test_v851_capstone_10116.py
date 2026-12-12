"""REQ-V851-CAPSTONE-1: V851 identity, science, local gates, and replay controls."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import re

import pytest

from carnot.reporting import v851_capstone as c
from carnot.reporting.v836_capstone import atomic_json, checksum, guard, read, ref


@pytest.fixture
def authority(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "PINS", {})
    monkeypatch.setattr(c, "CONFIG_PIN", None)
    old = tmp_path / "old.json"
    atomic_json(old, dict(pad1024_runtime_summary={"qualification_observed": True}))
    tasks = []
    for n, task in enumerate(c.TASK_IDS, 10103):
        p = tmp_path / f"{n}.json"
        value = dict(
            experiment_id=n,
            task_id=task,
            milestone=c.MILESTONE,
            gate_policy=c.POLICY,
            random_seed=n,
            target_model="fixture_no_load",
            verdict_class="null" if n == 10105 else "positive",
            honest_verdict="complete_fixture",
        )
        value["reproducibility_checksum"] = checksum(value)
        atomic_json(p, value)
        tasks.append(dict(experiment_id=n, task_id=task, reference=ref(p)))
    config = dict(
        milestone=c.MILESTONE,
        gate_policy=c.POLICY,
        random_seed=10116,
        historical_lineage_count=62,
        tasks=tasks,
        anchors={"prior": ref(old), "prior_manifest": ref(old)},
        history=[dict(generation=n, sources={"old": ref(old)}) for n in range(789, 851)],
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
        work, checks, coverage, health or {}, publication, "20261211", 0.0, {}, identity or {}
    )


def test_identity_and_health_isolation(work, checks, coverage, publication):
    """REQ-V851-CAPSTONE-1: exact fourteen identities and seed provenance."""
    v = build(work, checks, coverage, publication, dict(failed=["legacy"], timeouts=["legacy"]))
    assert v["milestone"] == "2026.12.851"
    assert v["task_id"] == "exp10116-capstone"
    assert type(v["experiment_id"]) is int and v["experiment_id"] == 10116
    assert type(v["random_seed"]) is int and v["random_seed"] == 10116
    assert v["reproducibility_checksum"].startswith("sha256:")
    assert checksum(v) == v["reproducibility_checksum"]
    assert len(v["rows"]) == 14 and v["rows"] == v["outcome_rows"] == v["per_unit_rows"]
    for n, row in enumerate(v["rows"], 10103):
        assert row["milestone"] == "2026.12.851"
        assert row["task_id"] == c.TASK_IDS[n - 10103]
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
    assert v["historical_lineage_count"] == 62
    assert v["MODEL_SPECS"] == [] and v["inference_substrate_class"] == "no_model_load"
    assert v["target_model"] == "not_applicable_no_model_load" and not v["verifier_is_oracle"]
    assert all(x["target_milestone"] == "2026.12.852" for x in v["continuation_decisions"].values())
    assert v["nineteen_benchmark_synthesis_summary"]["intended_total_sealed_test_items"] == 5120
    assert v["ragtruth_summary_rust_parity_summary"]["intended_head_count"] == 28


@pytest.mark.parametrize(
    "field,value",
    [
        ("experiment_id", 10103.0),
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
    """REQ-V851-CAPSTONE-2: reject equal-looking IDs and missing method fields."""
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
    """REQ-V851-CAPSTONE-1: preserve all producer classes without upgrades."""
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
    """SCENARIO-V851-CAPSTONE-4: one predicate for all four severity levels."""
    p = tmp_path / "verify.json"
    atomic_json(
        p, dict(reports=[dict(loaded=loaded, max_severity=severity, flags=flags, **counts)])
    )
    result = c.verifier_check(dict(stdout_reference=ref(p), exit_code=exit_code, timed_out=timeout))
    assert result["passed"] is expected and result["verifier_validated"] is expected


def test_missing_and_tamper(authority, tmp_path):
    """SCENARIO-V851-CAPSTONE-3: diagnostics cannot masquerade as producers."""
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
        diagnostic, dict(experiment=10103, schema="blocked_gate_check_v1", status="blocked")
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
    """REQ-V851-CAPSTONE-4: current failures fail closed; upstream blocks stay blocked."""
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
        else "positive"
        if defect == "snapshot"
        else "disqualified"
    )
    assert v["reconciliation_ready_score"] == int(defect not in ("checks", "coverage"))


def test_manifest_pins_lineage(authority, tmp_path, monkeypatch):
    """REQ-V851-CAPSTONE-2: reject contract and historical byte drift."""
    path, config = authority
    monkeypatch.setattr(c, "CONFIG_PIN", "sha256:wrong")
    with pytest.raises(ValueError, match="manifest_drift"):
        c.inspect(path, tmp_path / "raw")
    monkeypatch.setattr(c, "CONFIG_PIN", None)
    monkeypatch.setattr(c, "PINS", {"prior": "sha256:wrong"})
    with pytest.raises(ValueError, match="anchor_drift"):
        c.inspect(path, tmp_path / "raw")
    monkeypatch.setattr(c, "PINS", {})
    config["tasks"][0]["experiment_id"] = 10103.0
    atomic_json(path, config)
    with pytest.raises(ValueError, match="contract_drift"):
        c.inspect(path, tmp_path / "raw")
    config["tasks"][0]["experiment_id"] = 10103
    Path(config["anchors"]["prior"]["path"]).write_text("changed")
    atomic_json(path, config)
    assert c.inspect(path, tmp_path / "raw")["authentication_issues"]


def test_replay_and_primary_guard(work, checks, coverage, publication, tmp_path):
    """SCENARIO-V851-CAPSTONE-3: even rehashed aggregate claims fail replay."""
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
    """REQ-V851-CAPSTONE-4: current AST consumers and zero-exclusion coverage."""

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
    """REQ-V851-CAPSTONE-6: real runner-entry startup and dispatch are traced."""
    monkeypatch.setattr(c, "main", lambda **kw: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert result.value.code == 0


def test_main_order_health_and_clock(work, checks, coverage, publication, tmp_path, monkeypatch):
    """REQ-V851-CAPSTONE-6: gates precede bounded health and append-only clock publication."""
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
        <= 180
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
    assert (tmp_path / "rejected.json").exists()


@pytest.mark.parametrize("bad", [[], None, "not an object"])
def test_non_object_producers(authority, bad):
    """REQ-V851-CAPSTONE-2: JSON values cannot impersonate identity objects."""
    task = authority[1]["tasks"][0]
    path = Path(task["reference"]["path"])
    atomic_json(path, bad)
    task["reference"] = ref(path)
    row, _ = c.outcome(task)
    assert row["disposition"] == "disqualified"
    assert not row["producer_authenticated"]


def test_frozen_v851_slot_names():
    """SCENARIO-V851-CAPSTONE-1: use the sealed task contract."""
    assert c.TASK_IDS == [
        "exp10103-contract",
        "exp10104-ragtruth-qa-cohort-authority",
        "exp10105-victris-compcrc-rankgap-ragcov-kanhw",
        "exp10106-ragtruth-data2txt-c2-complete-cost",
        "exp10107-ragtruth-summary-rust-parity",
        "exp10108-ragtruth-qa-logits-a",
        "exp10109-ragtruth-qa-logits-b",
        "exp10110-ragtruth-qa-logits-c",
        "exp10111-ragtruth-qa-admission",
        "exp10112-ragtruth-qa-prospective-energy",
        "exp10113-ragtruth-qa-shifted-self-learning",
        "exp10114-ragtruth-qa-decision-audit",
        "exp10115-nineteen-benchmark-regime-synthesis",
        "exp10116-capstone",
    ]


@pytest.mark.parametrize("reported", ["missing", "blocked", "disqualified"])
def test_upstream_block_has_priority(work, checks, coverage, publication, reported):
    """REQ-V851-CAPSTONE-1: an upstream block is terminal even with local failure."""
    work["outcomes"][0]["disposition"] = reported
    checks[0]["passed"] = False
    v = build(work, checks, coverage, publication)
    assert v["verdict_class"] == "blocked" and v["reconciliation_ready_score"] == 0


@pytest.mark.parametrize("indicator", ["status", "honest_verdict"])
def test_explicit_producer_block(authority, indicator):
    """REQ-V851-CAPSTONE-1: external blocking overrides a nominal positive."""
    task = authority[1]["tasks"][0]
    value = read(task["reference"])
    value[indicator] = "blocked" if indicator == "status" else "blocked_external_dependency"
    path = Path(task["reference"]["path"])
    atomic_json(path, value)
    task["reference"] = ref(path)
    row, _ = c.outcome(task)
    assert row["producer_authenticated"] and row["disposition"] == "blocked"


def test_stable_gate_reduction(work, checks, coverage, publication):
    """REQ-V851-CAPSTONE-4: derive paper readiness from four stable booleans."""
    publication.update(paper_ready=True, unmet_gates=[])
    value = build(work, checks, coverage, publication)
    assert value["paper_ready"] is False and value["unmet_gates"] == ["G2"]
    for gate in publication["gates"].values():
        gate["pass"] = True
    publication.update(paper_ready=False, unmet_gates=["G1"])
    assert build(work, checks, coverage, publication)["paper_ready"] is True


def test_rejected_diagnostics_retained(authority, tmp_path):
    """REQ-V851-CAPSTONE-5: rejected cost evidence stays visible without admission."""
    path, config = authority
    task = config["tasks"][3]
    value = read(task["reference"])
    value.update(
        verdict_class="blocked",
        flagged_adversarial=True,
        parity_summary={"measured": False, "reason": "C2 incomplete"},
        scientific_limitations=["no C2 closure"],
    )
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    atomic_json(path, config)
    work = c.inspect(path, tmp_path / "raw")
    summary = work["summaries"]["c2_complete_cost_summary"]
    retained = read(summary["reported_summary_reference"])
    assert retained["scientific_limitations"] == ["no C2 closure"]
    assert not retained["parity_summary"]["measured"]
    assert not summary["qualification_observed"]
    assert not summary["measured_outcome_available"]


def test_missing_identity_is_explicit(authority):
    """REQ-V851-CAPSTONE-2: a contract slot cannot supply producer identity."""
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


def test_direct_defining_module_imports():
    """REQ-V851-CAPSTONE-4: helpers come from their defining modules."""
    import ast
    import importlib

    tree = ast.parse(Path(c.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("carnot."):
            module = importlib.import_module(node.module)
            for alias in node.names:
                helper = getattr(module, alias.name)
                if callable(helper):
                    assert helper.__module__ == node.module


def test_real_outside_checkout_replay(work, checks, coverage, publication, tmp_path):
    """SCENARIO-V851-CAPSTONE-3: the real CLI replays outside the checkout."""
    import os
    import subprocess
    import sys

    path = tmp_path / "artifact.json"
    work = c.inspect(c.ROOT / c.CONFIG, tmp_path / "real_raw")
    atomic_json(path, build(work, checks, coverage, publication))
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(c.ROOT / c.CLI), "--replay", str(path)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_subprocess_receipts_and_timeout(tmp_path):
    """REQ-V851-CAPSTONE-6: commands retain output and report process timeouts."""
    import sys

    result = c.run("short", [sys.executable, "-c", "print('receipt')"], tmp_path)
    assert result["passed"] and not result["timed_out"]
    result = c.run(
        "timeout", [sys.executable, "-c", "import time; time.sleep(2)"], tmp_path, deadline=0
    )
    assert result["timed_out"] and not result["passed"]


def test_subprocess_heartbeat(tmp_path, monkeypatch, capsys):
    """REQ-V851-CAPSTONE-6: a waiting child emits a progress heartbeat."""
    import subprocess

    class Child:
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, **kwargs):
            self.returncode = 0
            raise subprocess.TimeoutExpired("fixture", 30)

    monkeypatch.setattr(c.subprocess, "Popen", lambda *a, **kw: Child())
    assert c.run("waiting", ["fixture"], tmp_path)["passed"]
    assert "waiting_heartbeat" in capsys.readouterr().out


def test_frozen_v850_lineage():
    """REQ-V851-CAPSTONE-2: retain every historical receipt without changing its bytes."""
    config = json.loads((c.ROOT / c.CONFIG).read_text())
    prior = read(config["anchors"]["prior_manifest"])
    assert config["historical_lineage_count"] == 62
    assert config["history"][:-1] == prior["history"]
    assert config["history"][-1] == dict(generation=850, sources=config["anchors"])
    assert config["anchors"]["prior"]["sha256"] == (
        "sha256:f9fb918ea24de4d081d1672ffe5d847a57e0f1d39bcdb69280ac854a45eaf931"
    )
    assert config["anchors"]["prior_manifest"]["sha256"] == (
        "sha256:b76553657a6fff1f559d9f62679c31c8e940bb8ce0664315833c7c88028690e8"
    )


def test_manifest_count_rejected(authority, tmp_path):
    """SCENARIO-V851-CAPSTONE-2: the declared lineage count must match the retained range."""
    path, config = authority
    config["historical_lineage_count"] = 58
    atomic_json(path, config)
    with pytest.raises(ValueError, match="contract_drift"):
        c.inspect(path, tmp_path / "raw")


def test_v852_boundaries(work, checks, coverage, publication):
    """REQ-V851-CAPSTONE-5: cost and parity work must retain honest nulls."""
    value = build(work, checks, coverage, publication)
    assert value["victris_summary"]["generation"] == 52
    assert value["ragtruth_qa_science_summary"]["intended_test_sample_size"] == 180
    decisions = value["continuation_decisions"]
    assert "complete service" in decisions["native_cost"]["reopen_conditions"][0]
    assert "29-head" in decisions["parity"]["reopen_conditions"][0]
    assert "5-token-head" in decisions["parity"]["reopen_conditions"][0]
    assert all(not d["retry_honest_null_as_win"] for d in decisions.values())


def test_exact_upstream_blockers(work, checks, coverage, publication):
    """REQ-V851-CAPSTONE-1: blocked producers do not change owned readiness."""
    work["outcomes"][3].update(disposition="blocked", upstream_blocker={"reason": "C2 unavailable"})
    value = build(work, checks, coverage, publication)
    assert value["verdict_class"] == "blocked"
    assert value["reconciliation_ready_score"] == 1
    blocker = value["gate_check_summary"]["upstream_blockers"][0]
    assert blocker["experiment_id"] == 10106
    assert blocker["upstream_blocker"] == {"reason": "C2 unavailable"}


def test_actual_strict_types():
    """REQ-V851-CAPSTONE-4: the owned modules pass actual strict mypy."""
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "--config-file=/dev/null",
            "--strict",
            "--follow-imports=silent",
            "--ignore-missing-imports",
            *c.OWNED,
        ],
        cwd=c.ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_primary_size_and_coverage_claim(work, checks, coverage, publication, tmp_path):
    """REQ-V851-CAPSTONE-3: keep compact JSON and require every owned statement."""
    value = build(work, checks, coverage, publication)
    path = tmp_path / "primary.json"
    atomic_json(path, value)
    assert path.stat().st_size < 10_000_000
    assert value["owned_statement_coverage"]["percent"] == 100.0
    assert value["owned_statement_coverage"]["complete"] is True
    coverage["files"][0]["missing"] = [1]
    assert build(work, checks, coverage, publication)["reconciliation_ready_score"] == 0


def test_unreadable_verifier_fails_closed(tmp_path):
    """SCENARIO-V851-CAPSTONE-4: invalid verifier output cannot pass a gate."""
    path = tmp_path / "invalid.json"
    path.write_text("not json")
    receipt = dict(stdout_reference=ref(path), timed_out=False, exit_code=0)
    assert c.verifier_check(receipt)["passed"] is False


@pytest.mark.parametrize("as_dict", [False, True])
def test_failed_producer_checks_are_exact_blockers(authority, as_dict):
    """REQ-V851-CAPSTONE-1: retain a failed producer check even with a positive label."""
    task = authority[1]["tasks"][0]
    value = read(task["reference"])
    failures = [dict(name="runtime", passed=False, detail="C2 unavailable")]
    value["gate_check_summary"] = dict(checks=failures) if as_dict else failures
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    row, _ = c.outcome(task)
    assert row["producer_authenticated"] and row["disposition"] == "blocked"
    assert row["upstream_blocker"]["failed_checks"] == failures


def test_v852_unexposed_authority(work, checks, coverage, publication):
    """SCENARIO-V851-CAPSTONE-5: exposed tests cannot supply new authority."""
    value = build(work, checks, coverage, publication)
    conditions = value["continuation_decisions"]["authority"]["reopen_conditions"][0]
    assert "non-RAGTruth" in conditions and "Qwen/ProcessBench" in conditions
    summary = value["ragtruth_qa_science_summary"]
    assert summary["intended_item_head_count"] == 29
    assert summary["intended_token_head_count"] == 5
    assert value["ragtruth_summary_rust_parity_summary"]["intended_head_count"] == 28
    assert value["ragtruth_summary_rust_parity_summary"]["intended_token_head_count"] == 4


def test_diagnostic_keeps_identity_gaps(authority):
    """SCENARIO-V851-CAPSTONE-2: gate diagnostics cannot supply missing identities."""
    task = authority[1]["tasks"][12]
    value = dict(
        experiment=10115,
        schema="blocked_gate_check_v1",
        status="blocked",
        gate_check_summary="cost gate failed",
        failed_upstream="exp10106-ragtruth-data2txt-c2-complete-cost",
    )
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    row, reported = c.outcome(task)
    assert row["disposition"] == "disqualified" and not row["producer_authenticated"]
    assert set(row["identity_issues"]) == {
        "experiment_id",
        "task_id",
        "milestone",
        "gate_policy",
        "random_seed",
        "reproducibility_checksum",
    }
    assert row["upstream_blocker"]["failed_upstream"] == value["failed_upstream"]
    assert reported == value


def test_external_victris_budget_is_exact_blocker(authority):
    """REQ-V851-CAPSTONE-4: the external reply budget remains a gate."""
    task = authority[1]["tasks"][2]
    value = read(task["reference"])
    value["external_1000ms_budget_passed"] = False
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    row, _ = c.outcome(task)
    assert row["producer_authenticated"]
    assert row["verdict_class"] == "blocked"
    assert row["upstream_blocker"]["failed_checks"] == [
        dict(name="external_reply_budget", passed=False, limit_ms=1000)
    ]


def test_missing_or_unrun_owned_checks_fail(work, checks, coverage, publication):
    """REQ-V851-CAPSTONE-4: absent checks and empty coverage fail closed."""
    assert build(work, [], coverage, publication)["reconciliation_ready_score"] == 0
    checks[0]["not_run"] = True
    assert build(work, checks, coverage, publication)["reconciliation_ready_score"] == 0
    checks[0].pop("not_run")
    coverage["files"][0]["statements"] = 0
    assert build(work, checks, coverage, publication)["reconciliation_ready_score"] == 0
