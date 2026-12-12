"""REQ-V854-CAPSTONE-1..6: retain identities, gate receipts, and honest claim limits."""

import ast
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys

import pytest

from carnot.reporting import v854_capstone as c
from carnot.reporting import v854_capstone_evidence as e
from carnot.reporting.v836_capstone import atomic_json, checksum, guard, read, ref


@pytest.fixture
def authority(tmp_path, monkeypatch):
    monkeypatch.setattr(e, "CONFIG_PIN", None)
    monkeypatch.setattr(e, "PINS", {})
    old = tmp_path / "old.json"
    atomic_json(old, {"retained": True})
    tasks = []
    for n, task_id in enumerate(e.TASK_IDS[:-1], 10143):
        p = tmp_path / f"{n}.json"
        value = dict(
            experiment_id=n,
            task_id=task_id,
            milestone=e.MILESTONE,
            gate_policy=e.POLICY,
            random_seed=n,
            verdict_class="null",
            honest_verdict="complete_null_fixture",
            target_model="fixture_no_load",
        )
        value["reproducibility_checksum"] = checksum(value)
        atomic_json(p, value)
        tasks.append(dict(experiment_id=n, task_id=task_id, random_seed=n, reference=ref(p)))
    tasks.append(
        dict(experiment_id=10154, task_id="exp10154-capstone", random_seed=10154, reference=None)
    )
    config = dict(
        milestone=e.MILESTONE,
        gate_policy=e.POLICY,
        random_seed=10154,
        historical_inputs_read_only=True,
        historical_lineage_count=65,
        tasks=tasks,
        anchors={"prior": ref(old), "prior_manifest": ref(old)},
        history=[dict(generation=n, sources={"old": ref(old)}) for n in range(789, 854)],
    )
    p = tmp_path / "inputs.json"
    atomic_json(p, config)
    return p, config


@pytest.fixture
def work(authority, tmp_path):
    return e.inspect(authority[0], tmp_path / "raw")


@pytest.fixture
def checks():
    return [dict(name=n, passed=True, exit_code=0, timed_out=False) for n in c.REQUIRED]


@pytest.fixture
def coverage():
    return dict(
        complete=True,
        percent=100.0,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in e.OWNED],
    )


@pytest.fixture
def publication():
    return dict(gates={f"G{i}": {"pass": i != 2} for i in range(1, 5)})


def build(work, checks, coverage, publication, health=None):
    return c.build(
        work,
        checks,
        coverage,
        health or {},
        publication,
        dict(
            run_date="20261212",
            duration_s=0.0,
            phase_timings_s={},
            runner_identity={},
            task_timestamps={},
            task_clock_reference=None,
        ),
    )


def replace(task, **fields):
    p = Path(task["reference"]["path"])
    v = read(task["reference"])
    v.update(fields)
    atomic_json(p, v)
    task["reference"] = ref(p)


def test_identity_and_schema(work, checks, coverage, publication, tmp_path):
    """REQ-V854-CAPSTONE-1: every row retains exact typed producer identity."""
    v = build(work, checks, coverage, publication, dict(failed=["old"], timeouts=["old"]))
    assert v["milestone"] == "2026.12.854" and v["task_id"] == "exp10154-capstone"
    assert type(v["experiment_id"]) is int and v["experiment_id"] == 10154
    assert type(v["random_seed"]) is int and v["random_seed"] == 10154
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", v["reproducibility_checksum"])
    assert checksum(v) == v["reproducibility_checksum"]
    assert v["outcome_rows"] == v["rows"] == v["per_unit_rows"] and len(v["rows"]) == 12
    for n, row in enumerate(v["rows"], 10143):
        assert row["milestone"] == "2026.12.854"
        assert type(row["experiment_id"]) is int and row["experiment_id"] == n
        assert row["task_id"] == e.TASK_IDS[n - 10143]
        assert type(row["random_seed"]) is int
        assert row["producer_authenticated"] and not row["scientific_success_inferred"]
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", row["reproducibility_checksum"])
    assert v["verdict_class"] == "positive" and v["reconciliation_ready_score"] == 1
    assert v["owned_statement_coverage"]["percent"] == 100.0
    assert v["health_run"]["affects_gate"] is False and v["gate_policy"] == e.POLICY
    assert v["MODEL_SPECS"] == [] and v["generated_tokens"] == 0
    assert v["inference_substrate_class"] == "no_model_load" and v["verifier_is_oracle"] is False
    assert v["historical_lineage_count"] == 65
    assert v["identity_issues"] == [] and v["authentication_issues"] == []
    assert v["victris_summary"]["generation"] == 55
    assert v["musr_science_summary"]["intended_test_sample_size"] == 90
    assert v["musr_c2_cost_summary"]["third_dataset_family"] is True
    assert v["musr_rust_parity_summary"]["intended_head_count"] == 31
    assert [v[f"g{i}"] for i in range(1, 5)] == [True, False, True, True]
    assert not v["paper_ready"] and v["unmet_gates"] == ["G2"]
    assert set(v["continuation_decisions"]) >= {"parity", "native_cost", "authority"}
    assert all(d["target_milestone"] == "2026.12.855" for d in v["continuation_decisions"].values())
    assert "31" in str(v["continuation_decisions"]["parity"])
    assert v["twenty_one_benchmark_synthesis_summary"]["intended_total_sealed_test_items"] == 5510
    p = tmp_path / "final.json"
    atomic_json(p, v)
    assert p.stat().st_size < 10_000_000
    result = subprocess.run(
        [sys.executable, "scripts/verdict_row_consistency_lint.py", "--strict", str(p)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "field,value",
    [
        ("experiment_id", True),
        ("experiment_id", 10143.0),
        ("task_id", "wrong"),
        ("milestone", "2026.12.853"),
        ("random_seed", None),
        ("random_seed", True),
        ("random_seed", 999),
        ("gate_policy", "old"),
        ("reproducibility_checksum", "bad"),
    ],
)
def test_identity_rejection(authority, field, value):
    """SCENARIO-V854-CAPSTONE-1: equal-looking and missing identities fail closed."""
    task = authority[1]["tasks"][0]
    replace(task, **{field: value})
    row, _ = e.outcome(task)
    assert field in row["identity_issues"] and row["disposition"] == "disqualified"


@pytest.mark.parametrize(
    "kind", ["blocked", "partial", "disqualified", "missing", "failed_check", "flags", "budget"]
)
def test_upstream_blocks_stay_blocked(authority, tmp_path, checks, coverage, publication, kind):
    """REQ-V854-CAPSTONE-3: external failures cannot become partial wins or local failures."""
    task = authority[1]["tasks"][1]
    if kind == "missing":
        Path(task["reference"]["path"]).unlink()
        task["reference"]["sha256"] = None
    else:
        fields = {"verdict_class": kind}
        if kind == "failed_check":
            fields = {"gate_check_summary": {"checks": [{"name": "upstream", "passed": False}]}}
        if kind == "flags":
            fields = {"flagged_adversarial": True}
        if kind == "budget":
            fields = {"external_1000ms_budget_passed": False}
        replace(task, **fields)
    atomic_json(authority[0], authority[1])
    work = e.inspect(authority[0], tmp_path / "blocked")
    v = build(work, checks, coverage, publication)
    assert v["verdict_class"] == "blocked" and v["reconciliation_ready_score"] == 1
    assert not v["victris_summary"]["measured_outcome_available"]
    assert read(v["victris_summary"]["measured_summary_reference"]) == {}


@pytest.mark.parametrize(
    "severity,flags,expected",
    [
        (-1, [], True),
        (0, [{"severity": "info"}], True),
        (1, [{"severity": "warn"}], False),
        (2, [{"severity": "crit"}], False),
    ],
)
def test_unified_verifier(tmp_path, severity, flags, expected):
    """REQ-V854-CAPSTONE-4: one verifier admits clean and information reports only."""
    p = tmp_path / "verifier.json"
    atomic_json(
        p,
        dict(
            flag_count=len(flags),
            reports=[dict(loaded=True, max_severity=severity, flags=flags, flag_count=len(flags))],
        ),
    )
    result = c.verifier_check(
        dict(stdout_reference=ref(p), exit_code=int(severity >= 0), timed_out=False)
    )
    assert result["passed"] is expected and result["verifier_validated"] is expected
    if severity == 0:
        assert result["exit_code"] == 1
        assert result["verifier_report"]["flag_count"] >= 1
    p.write_text("invalid")
    assert not c.verifier_check(dict(stdout_reference=ref(p)))["passed"]


@pytest.mark.parametrize(
    "defect", ["missing", "not_run", "failed", "timeout", "coverage", "empty", "excluded"]
)
def test_local_gates(work, checks, coverage, publication, defect):
    """REQ-V854-CAPSTONE-4: every required owned check must run and pass."""
    if defect == "missing":
        checks.pop()
    elif defect in ("not_run", "failed", "timeout"):
        checks[0].update(
            {"not_run": True}
            if defect == "not_run"
            else {"passed": False}
            if defect == "failed"
            else {"timed_out": True}
        )
    elif defect == "coverage":
        coverage["percent"] = 99.9
    elif defect == "empty":
        coverage["files"] = []
    else:
        coverage["files"][0]["excluded"] = [1]
    v = build(work, checks, coverage, publication)
    assert v["reconciliation_ready_score"] == 0 and v["verdict_class"] == "disqualified"


@pytest.mark.parametrize(
    "defect", ["seed", "count", "tasks", "readonly", "generation", "pin", "anchor"]
)
def test_manifest_contract(authority, tmp_path, monkeypatch, defect):
    """REQ-V854-CAPSTONE-2: retain exact history and immutable manifest anchors."""
    p, config = authority
    if defect == "pin":
        monkeypatch.setattr(e, "CONFIG_PIN", "sha256:bad")
    elif defect == "anchor":
        monkeypatch.setattr(e, "PINS", {"prior": "sha256:bad"})
    elif defect == "seed":
        config["random_seed"] = True
    elif defect == "count":
        config["historical_lineage_count"] = 62
    elif defect == "tasks":
        config["tasks"][0]["task_id"] = "wrong"
    elif defect == "readonly":
        config["historical_inputs_read_only"] = False
    else:
        config["history"][0]["generation"] = 788
    atomic_json(p, config)
    with pytest.raises(ValueError):
        e.inspect(p, tmp_path / "bad")


def test_missing_diagnostic_and_bad_sources(authority, tmp_path):
    """REQ-V854-CAPSTONE-1: a blocker receipt supplies no producer identity."""
    p, config = authority
    task = config["tasks"][0]
    Path(task["reference"]["path"]).unlink()
    task["reference"]["sha256"] = None
    d = tmp_path / "diagnostic.json"
    atomic_json(d, dict(schema="blocked_gate_check_v1", experiment=10143, status="blocked"))
    task["diagnostic_reference"] = ref(d)
    row, _ = e.outcome(task)
    assert row["disposition"] == "blocked" and not row["producer_authenticated"]
    assert row["random_seed"] is None and row["identity_issues"]
    atomic_json(d, dict(experiment=0))
    task["diagnostic_reference"] = ref(d)
    assert e.outcome(task)[0]["disposition"] == "disqualified"
    atomic_json(Path(task["reference"]["path"]), {})
    assert e.outcome(task)[0]["authentication_issues"]
    task["reference"] = ref(Path(task["reference"]["path"]))
    atomic_json(Path(task["reference"]["path"]), [])
    task["reference"] = ref(Path(task["reference"]["path"]))
    assert e.outcome(task)[0]["disposition"] == "disqualified"
    Path(config["anchors"]["prior"]["path"]).write_text("drift")
    atomic_json(p, config)
    assert e.inspect(p, tmp_path / "raw_bad")["authentication_issues"]


def test_replay_tamper_and_size(work, checks, coverage, publication, tmp_path):
    """REQ-V854-CAPSTONE-5: replay rejects changed sources and rehashed invented claims."""
    p = tmp_path / "value.json"
    v = build(work, checks, coverage, publication)
    atomic_json(p, v)
    assert c.replay(p)["replay_passed"]
    v["paper_ready"] = True
    atomic_json(p, v)
    with pytest.raises(ValueError, match="checksum_drift"):
        c.replay(p)
    v["reproducibility_checksum"] = checksum(v)
    atomic_json(p, v)
    with pytest.raises(ValueError, match="reduction_drift"):
        c.replay(p)
    with pytest.raises(ValueError):
        guard({"oversized": "x" * 10_000_000})
    Path(work["sidecars"]["lineage"]["path"]).write_text("changed")
    with pytest.raises(ValueError):
        c.replay(p)


def test_real_manifest_and_cli(tmp_path):
    """SCENARIO-V854-CAPSTONE-5: the real script cold-replays outside the checkout."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    previous = json.loads(
        (e.ROOT / "openspec/change-proposals/v853-capstone-inputs.json").read_bytes()
    )
    assert config["history"][:-1] == previous["history"]
    assert [h["generation"] for h in config["history"]] == list(range(789, 854))
    work = e.inspect(e.ROOT / e.CONFIG, tmp_path / "actual")
    v = build(work, [], {}, {})
    p = tmp_path / "actual.json"
    atomic_json(p, v)
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, str(e.ROOT / e.CLI), "--replay", str(p)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_direct_defining_imports():
    """REQ-V854-CAPSTONE-4: each imported helper comes from its defining module."""
    for name in e.OWNED:
        for node in ast.walk(ast.parse((e.ROOT / name).read_text())):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("carnot."):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    helper = getattr(module, alias.name)
                    if callable(helper):
                        assert helper.__module__ == node.module


def test_subprocess_receipts(tmp_path, monkeypatch, capsys):
    """REQ-V854-CAPSTONE-6: child calls retain logs and heartbeat until their safety limit."""
    assert c.run("short", [sys.executable, "-c", "print('receipt')"], tmp_path)["passed"]
    result = c.run(
        "timeout", [sys.executable, "-c", "import time; time.sleep(2)"], tmp_path, deadline=0
    )
    assert result["timed_out"] and not result["passed"]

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


def test_coverage_and_qualification(tmp_path, monkeypatch):
    """REQ-V854-CAPSTONE-4: owned coverage has no exclusions or unmeasured files."""
    missing = []

    class Tracer:
        def __init__(self, **kwargs):
            pass

        def set_option(self, *args):
            assert args == ("report:exclude_lines", [])

        def load(self):
            pass

        def analysis2(self, name):
            return name, [1, 2], [], missing, ""

    monkeypatch.setattr(c, "Coverage", Tracer)
    atomic_json(tmp_path / ".coverage", {})
    assert c.coverage_result(tmp_path)["percent"] == 100.0
    missing.append(1)
    assert not c.coverage_result(tmp_path)["complete"]
    missing.clear()
    calls = []
    monkeypatch.setattr(c, "code_importers", lambda *args: ["tests/python/test_importer.py"])

    def fake_run(name, argv, logs, **kwargs):
        calls.append((name, argv))
        return dict(name=name, passed=True, exit_code=0, timed_out=False)

    monkeypatch.setattr(c, "run", fake_run)
    checks, coverage = c.qualify(tmp_path)
    assert coverage["percent"] == 100.0 and coverage["complete"]
    assert [r["name"] for r in checks] == list(c.REQUIRED[:-3])
    assert "tests/python/test_importer.py" in calls[0][1]
    assert "--strict" in dict(calls)["mypy"]


def test_runner_order_and_clock(work, checks, coverage, publication, tmp_path, monkeypatch):
    """SCENARIO-V854-CAPSTONE-6: owned gates precede bounded health and final publication."""
    monkeypatch.setattr(c, "inspect", lambda *args: deepcopy(work))
    monkeypatch.setattr(c, "qualify", lambda raw: (deepcopy(checks[:-3]), coverage))
    calls = []
    reject = [False]

    def fake_run(name, argv, logs, **kwargs):
        calls.append((name, kwargs))
        p = logs / (name + ".stdout")
        if name == "adversarial":
            result = subprocess.run(argv, capture_output=True, timeout=60)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(result.stdout)
            return dict(
                name=name,
                passed=result.returncode == 0,
                exit_code=result.returncode,
                timed_out=False,
                stdout_reference=ref(p),
            )
        atomic_json(
            p,
            publication
            if name == "publication_gates"
            else dict(reports=[dict(loaded=True, max_severity=-1, flags=[])]),
        )
        return dict(
            name=name,
            passed=not (reject[0] and name == "strict_rows"),
            exit_code=0,
            timed_out=False,
            stdout_reference=ref(p),
        )

    monkeypatch.setattr(c, "run", fake_run)
    p = tmp_path / "final.json"
    assert c.main(["--output", str(p)]) == 0
    v = json.loads(p.read_bytes())
    assert read(v["task_clock_reference"]) == v["task_timestamps"]
    assert set(v["phase_timings_s"]) == set(c.PHASES)
    names = [n for n, _ in calls]
    assert (
        names.index("strict_rows")
        < names.index("historical_e2e")
        < names.index("repository_health")
    )
    assert (
        sum(kw["deadline"] for n, kw in calls if n in ("historical_e2e", "repository_health"))
        <= 180
    )
    reject[0] = True
    assert c.main(["--output", str(tmp_path / "rejected.json")]) == 1
    monkeypatch.setattr(c, "replay", lambda p: {})
    assert c.main(["--replay", str(p)]) == 0
    with pytest.raises(ValueError, match="run_date"):
        c.main(["--date", "wrong"])
    monkeypatch.setattr(c, "main", lambda **kwargs: 0)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(e.ROOT / e.CLI), run_name="__main__")
    assert result.value.code == 0


def test_incomplete_producer_gate(authority):
    """REQ-V854-CAPSTONE-1: explicit incomplete producer gates retain their blocker."""
    task = authority[1]["tasks"][0]
    replace(task, gate_check_summary={"complete": False})
    row, _ = e.outcome(task)
    assert row["disposition"] == "blocked"
    assert row["upstream_blocker"]["failed_checks"] == [
        {"name": "producer_complete", "passed": False}
    ]
