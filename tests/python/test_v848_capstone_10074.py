"""REQ-V848-CAPSTONE-1: V848 identity, science, local gates, and replay controls."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import re

import pytest

from carnot.reporting import v848_capstone as c
from carnot.reporting.v836_capstone import atomic_json, checksum, guard, read, ref


@pytest.fixture
def authority(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "PINS", {})
    monkeypatch.setattr(c, "CONFIG_PIN", None)
    old = tmp_path / "old.json"
    atomic_json(old, dict(pad1024_runtime_summary={"qualification_observed": True}))
    tasks = []
    for n, task in enumerate(c.TASK_IDS, 10061):
        p = tmp_path / f"{n}.json"
        value = dict(
            experiment_id=n,
            task_id=task,
            milestone=c.MILESTONE,
            gate_policy=c.POLICY,
            random_seed=n,
            target_model="fixture_no_load",
            verdict_class="null" if n == 10063 else "positive",
            honest_verdict="complete_fixture",
        )
        value["reproducibility_checksum"] = checksum(value)
        atomic_json(p, value)
        tasks.append(dict(experiment_id=n, task_id=task, reference=ref(p)))
    config = dict(
        milestone=c.MILESTONE,
        gate_policy=c.POLICY,
        random_seed=10074,
        historical_lineage_count=59,
        tasks=tasks,
        anchors={"prior": ref(old), "prior_manifest": ref(old)},
        history=[dict(generation=n, sources={"old": ref(old)}) for n in range(789, 848)],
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
    """REQ-V848-CAPSTONE-1: exact fourteen identities and seed provenance."""
    v = build(work, checks, coverage, publication, dict(failed=["legacy"], timeouts=["legacy"]))
    assert v["milestone"] == "2026.12.848"
    assert v["task_id"] == "exp10074-capstone"
    assert type(v["experiment_id"]) is int and v["experiment_id"] == 10074
    assert type(v["random_seed"]) is int and v["random_seed"] == 10074
    assert v["reproducibility_checksum"].startswith("sha256:")
    assert checksum(v) == v["reproducibility_checksum"]
    assert len(v["rows"]) == 14 and v["rows"] == v["outcome_rows"] == v["per_unit_rows"]
    for n, row in enumerate(v["rows"], 10061):
        assert row["milestone"] == "2026.12.848"
        assert row["task_id"] == c.TASK_IDS[n - 10061]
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
    assert v["historical_lineage_count"] == 59
    assert v["MODEL_SPECS"] == [] and v["inference_substrate_class"] == "no_model_load"
    assert v["target_model"] == "not_applicable_no_model_load" and not v["verifier_is_oracle"]
    assert all(x["target_milestone"] == "2026.12.849" for x in v["continuation_decisions"].values())
    assert v["sixteen_benchmark_synthesis_summary"]["intended_total_sealed_test_items"] == 4580
    assert v["ai2science_rust_parity_summary"]["intended_head_count"] == 26


@pytest.mark.parametrize(
    "field,value",
    [
        ("experiment_id", 10061.0),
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
    """REQ-V848-CAPSTONE-2: reject equal-looking IDs and missing method fields."""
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
    """REQ-V848-CAPSTONE-1: preserve all producer classes without upgrades."""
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
    """SCENARIO-V848-CAPSTONE-4: one predicate for all four severity levels."""
    p = tmp_path / "verify.json"
    atomic_json(
        p, dict(reports=[dict(loaded=loaded, max_severity=severity, flags=flags, **counts)])
    )
    result = c.verifier_check(dict(stdout_reference=ref(p), exit_code=exit_code, timed_out=timeout))
    assert result["passed"] is expected and result["verifier_validated"] is expected


def test_missing_and_tamper(authority, tmp_path):
    """SCENARIO-V848-CAPSTONE-3: diagnostics cannot masquerade as producers."""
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
        diagnostic, dict(experiment=10061, schema="blocked_gate_check_v1", status="blocked")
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
    """REQ-V848-CAPSTONE-4: current failures fail closed; upstream blocks stay blocked."""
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
    """REQ-V848-CAPSTONE-2: reject contract and historical byte drift."""
    path, config = authority
    monkeypatch.setattr(c, "CONFIG_PIN", "sha256:wrong")
    with pytest.raises(ValueError, match="manifest_drift"):
        c.inspect(path, tmp_path / "raw")
    monkeypatch.setattr(c, "CONFIG_PIN", None)
    monkeypatch.setattr(c, "PINS", {"prior": "sha256:wrong"})
    with pytest.raises(ValueError, match="anchor_drift"):
        c.inspect(path, tmp_path / "raw")
    monkeypatch.setattr(c, "PINS", {})
    config["tasks"][0]["experiment_id"] = 10061.0
    atomic_json(path, config)
    with pytest.raises(ValueError, match="contract_drift"):
        c.inspect(path, tmp_path / "raw")
    config["tasks"][0]["experiment_id"] = 10061
    Path(config["anchors"]["prior"]["path"]).write_text("changed")
    atomic_json(path, config)
    assert c.inspect(path, tmp_path / "raw")["authentication_issues"]


def test_replay_and_primary_guard(work, checks, coverage, publication, tmp_path):
    """SCENARIO-V848-CAPSTONE-3: even rehashed aggregate claims fail replay."""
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
    """REQ-V848-CAPSTONE-4: current AST consumers and zero-exclusion coverage."""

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
    """REQ-V848-CAPSTONE-6: real runner-entry startup and dispatch are traced."""
    monkeypatch.setattr(c, "main", lambda **kw: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(c.ROOT / c.CLI), run_name="__main__")
    assert result.value.code == 0


def test_main_order_health_and_clock(work, checks, coverage, publication, tmp_path, monkeypatch):
    """REQ-V848-CAPSTONE-6: gates precede bounded health and append-only clock publication."""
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
    assert not (tmp_path / "rejected.json").exists()


def test_measured_summaries(work, checks, coverage, publication):
    """REQ-V848-CAPSTONE-5: dedicated synthesis and measured audit stay source bound."""
    assert c.SUMMARY_SOURCES["sixteen_benchmark_synthesis_summary"] == 10073
    summary = build(work, checks, coverage, publication)["sixteen_benchmark_synthesis_summary"]
    assert summary["source_experiment"] == 10073
    assert summary["intended_total_sealed_test_items"] == 4580
    assert not summary["scientific_success_inferred"]


def test_retained_cohort_and_untrusted_measurements(authority, tmp_path):
    """REQ-V848-CAPSTONE-5: rejected producers cannot contribute measured values."""
    path, config = authority
    cohort = tmp_path / "cohort.json"
    atomic_json(cohort, dict(cohort_size=900, split_counts={"TEST300": 300}))
    config["retained_cohort"] = ref(cohort)
    task = config["tasks"][10]
    value = read(task["reference"])
    value.update(test_sample_size=300, official_test_in_test300_count=300)
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    atomic_json(path, config)
    work = c.inspect(path, tmp_path / "raw")
    assert work["summaries"]["ai2science_cohort_and_shards_summary"]["cohort_size"] == 900
    assert work["summaries"]["ai2science_science_summary"]["test_sample_size"] == 300
    value["milestone"] = "wrong"
    atomic_json(Path(task["reference"]["path"]), value)
    task["reference"] = ref(Path(task["reference"]["path"]))
    atomic_json(path, config)
    work = c.inspect(path, tmp_path / "raw")
    assert work["summaries"]["ai2science_science_summary"]["test_sample_size"] is None


@pytest.mark.parametrize("bad", [[], None, "not an object"])
def test_non_object_producers(authority, bad):
    """REQ-V848-CAPSTONE-2: JSON values cannot impersonate identity objects."""
    task = authority[1]["tasks"][0]
    path = Path(task["reference"]["path"])
    atomic_json(path, bad)
    task["reference"] = ref(path)
    row, _ = c.outcome(task)
    assert row["disposition"] == "disqualified"
    assert not row["producer_authenticated"]


def test_frozen_v848_slot_names():
    """SCENARIO-V848-CAPSTONE-1: names are the actual V848 task contract."""
    assert c.TASK_IDS == [
        "exp10061-contract",
        "exp10062-ai2science-cohort-authority",
        "exp10063-victris-scrc-ctrc-tbik",
        "exp10064-causal-factorial-pad-vs-batch",
        "exp10065-codeagent-native-service-cost",
        "exp10066-ai2science-logits-a",
        "exp10067-ai2science-logits-b",
        "exp10068-ai2science-admission",
        "exp10069-ai2science-prospective-energy",
        "exp10070-ai2science-shifted-self-learning",
        "exp10071-ai2science-decision-audit",
        "exp10072-ai2science-rust-parity",
        "exp10073-sixteen-benchmark-regime-synthesis",
        "exp10074-capstone",
    ]


def test_v848_cohort_and_pad_boundaries(work, checks, coverage, publication):
    """REQ-V848-CAPSTONE-5: current domains and pad contrast remain explicit."""
    v = build(work, checks, coverage, publication)
    assert v["ai2science_cohort_and_shards_summary"]["dataset"] == "ARC-Challenge"
    assert v["causal_factorial_4cell_summary"]["causal_L_pad_contrast"] == [512, 1024]
    assert v["victris_summary"]["generation"] == 49
    assert v["shifted_learning_summary"]["contrasts"] == [
        "pad512 to pad1024 configuration shift",
        "Code-Agent to ARC-Challenge cross-domain",
    ]
    assert all(not d["retry_honest_null_as_win"] for d in v["continuation_decisions"].values())


@pytest.mark.parametrize("reported", ["missing", "blocked", "disqualified"])
def test_upstream_block_has_priority(work, checks, coverage, publication, reported):
    """REQ-V848-CAPSTONE-1: an upstream block is terminal even with local failure."""
    work["outcomes"][0]["disposition"] = reported
    checks[0]["passed"] = False
    v = build(work, checks, coverage, publication)
    assert v["verdict_class"] == "blocked" and v["reconciliation_ready_score"] == 0


@pytest.mark.parametrize("indicator", ["status", "honest_verdict"])
def test_explicit_producer_block(authority, indicator):
    """REQ-V848-CAPSTONE-1: external blocking overrides a nominal positive."""
    task = authority[1]["tasks"][0]
    value = read(task["reference"])
    value[indicator] = "blocked" if indicator == "status" else "blocked_external_dependency"
    path = Path(task["reference"]["path"])
    atomic_json(path, value)
    task["reference"] = ref(path)
    row, _ = c.outcome(task)
    assert row["producer_authenticated"] and row["disposition"] == "blocked"


def test_factorial_claim_boundary(work, checks, coverage, publication):
    """REQ-V848-CAPSTONE-5: a factorial needs all four independent cells."""
    value = build(work, checks, coverage, publication)
    factorial = value["causal_factorial_4cell_summary"]
    assert factorial["native_L_pad"] == 1024
    assert factorial["design"] == "2x2 L_pad vs n_batch/n_ubatch"
    assert factorial["factorial_closure_inferred"] is False
    assert value["ai2science_cohort_and_shards_summary"]["dataset"] == "ARC-Challenge"
    assert value["ai2science_rust_parity_summary"]["intended_head_count"] == 26


def test_stable_gate_reduction(work, checks, coverage, publication):
    """REQ-V848-CAPSTONE-4: derive paper readiness from four stable booleans."""
    publication.update(paper_ready=True, unmet_gates=[])
    value = build(work, checks, coverage, publication)
    assert value["paper_ready"] is False and value["unmet_gates"] == ["G2"]
    for gate in publication["gates"].values():
        gate["pass"] = True
    publication.update(paper_ready=False, unmet_gates=["G1"])
    assert build(work, checks, coverage, publication)["paper_ready"] is True


def test_rejected_diagnostics_retained(authority, tmp_path):
    """REQ-V848-CAPSTONE-5: rejected cost evidence stays visible without admission."""
    path, config = authority
    task = config["tasks"][3]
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
    summary = work["summaries"]["causal_factorial_4cell_summary"]
    retained = read(summary["reported_summary_reference"])
    assert retained["scientific_limitations"] == ["no factorial closure"]
    assert not retained["causal_factorial_pad_vs_batch_summary"]["measured"]
    assert not summary["qualification_observed"]
    assert not summary["measured_outcome_available"]


def test_missing_identity_is_explicit(authority):
    """REQ-V848-CAPSTONE-2: a contract slot cannot supply producer identity."""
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
    """REQ-V848-CAPSTONE-4: helpers come from their defining modules."""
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
    """SCENARIO-V848-CAPSTONE-3: the real CLI replays outside the checkout."""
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
    """REQ-V848-CAPSTONE-6: commands retain output and report process timeouts."""
    import sys

    result = c.run("short", [sys.executable, "-c", "print('receipt')"], tmp_path)
    assert result["passed"] and not result["timed_out"]
    result = c.run(
        "timeout", [sys.executable, "-c", "import time; time.sleep(2)"], tmp_path, deadline=0
    )
    assert result["timed_out"] and not result["passed"]


def test_subprocess_heartbeat(tmp_path, monkeypatch, capsys):
    """REQ-V848-CAPSTONE-6: a waiting child emits a progress heartbeat."""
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


def test_frozen_v847_lineage():
    """REQ-V848-CAPSTONE-2: retain every historical receipt without changing its bytes."""
    config = json.loads((c.ROOT / c.CONFIG).read_text())
    prior = read(config["anchors"]["prior_manifest"])
    assert config["historical_lineage_count"] == 59
    assert config["history"][:-1] == prior["history"]
    assert config["history"][-1] == dict(generation=847, sources=config["anchors"])
    assert config["anchors"]["prior"]["sha256"] == (
        "sha256:c65cce10e396f44183fa4e0cb9994c8fb564ffb78e32a57157e164749a7c29e9"
    )
    assert config["anchors"]["prior_manifest"]["sha256"] == (
        "sha256:838d459fbbc1cf9db1719604b96073b385333f3a7e9eb24958bbdb892273590f"
    )


def test_source_measurements_and_rejected_parity(authority, tmp_path):
    """REQ-V848-CAPSTONE-5: admit measured cells and nulls while rejecting flagged parity."""
    path, config = authority
    changes = {
        10064: dict(completed_cells=["C0", "C1", "C2", "C3"]),
        10071: dict(verdict_class="null", test_item_count=300),
        10072: dict(verdict_class="disqualified", flagged_adversarial=True, head_count=26),
        10073: dict(verdict_class="null", benchmark_count=16, total_sealed_test_items=4580),
    }
    for number, fields in changes.items():
        task = config["tasks"][number - 10061]
        value = read(task["reference"])
        value.update(fields)
        value["reproducibility_checksum"] = checksum(value)
        source = Path(task["reference"]["path"])
        atomic_json(source, value)
        task["reference"] = ref(source)
    atomic_json(path, config)
    work = c.inspect(path, tmp_path / "measured")
    summaries = work["summaries"]
    assert summaries["causal_factorial_4cell_summary"]["measured_cell_count"] == 4
    assert summaries["ai2science_science_summary"]["test_sample_size"] == 300
    assert summaries["ai2science_science_summary"]["verdict_class"] == "null"
    assert summaries["sixteen_benchmark_synthesis_summary"]["benchmark_count"] == 16
    assert summaries["sixteen_benchmark_synthesis_summary"]["total_sealed_test_items"] == 4580
    parity = summaries["ai2science_rust_parity_summary"]
    assert parity["disposition"] == "disqualified"
    assert not parity["measured_outcome_available"]
    assert not parity["qualification_observed"]
    assert read(parity["reported_summary_reference"])["head_count"] == 26


def test_manifest_count_rejected(authority, tmp_path):
    """SCENARIO-V848-CAPSTONE-2: the declared lineage count must match the retained range."""
    path, config = authority
    config["historical_lineage_count"] = 58
    atomic_json(path, config)
    with pytest.raises(ValueError, match="contract_drift"):
        c.inspect(path, tmp_path / "raw")
