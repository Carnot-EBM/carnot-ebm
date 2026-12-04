"""REQ-REPORT-9760-AUTHORITY/GATES/PUBLICATION: qualify only current code."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import os
import subprocess

import pytest

from carnot.reporting import v825_contract as c
from carnot.reporting import v825_contract_evidence as e


def reference(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return e.ref(path)


@pytest.fixture
def work(tmp_path):
    rows = [e.check("fixture", True, True)]
    table = e.table(tmp_path, "authority", {"checks": rows})
    return dict(
        inspection_root=str(tmp_path),
        inspection_raw=str(tmp_path),
        checks=rows,
        tasks=[{"id": f"exp{i}"} for i in range(9760, 9773)],
        compact_table_references=[table],
        sources=[],
        historical_input_roots=[],
        preserved_v817={"experiments_completed": 2},
        preserved_v818={"experiments_completed": 4},
        preserved_v819={"experiments_completed": 5},
        preserved_v820={"experiments_completed": 4},
        preserved_v821={"experiments_completed": 4},
        preserved_v822={"experiments_completed": 12},
        preserved_v823={"experiments_completed": 5},
        preserved_v824={"experiments_completed": 13},
        authority_scores={
            "replay_authority_ready_score": 1,
            "v815_validation_retained_score": 1,
            "v819_parity_retained_score": 1,
            "v822_lineage_retained_score": 1,
            "v823_lineage_retained_score": 1,
            "v824_lineage_retained_score": 1,
            "source_ready_score": 1,
            "static_methods_ready_score": 1,
            "online_methods_ready_score": 1,
        },
    )


@pytest.fixture
def coverage():
    return dict(
        percent=100.0,
        complete=True,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in e.OWNED],
    )


@pytest.fixture
def checks(tmp_path):
    return [
        dict(
            name=n,
            passed=True,
            exit_code=0,
            timed_out=False,
            stdout_reference=reference(tmp_path / f"{n}.out", {}),
            stderr_reference=reference(tmp_path / f"{n}.err", {}),
        )
        for n in c.REQUIRED
    ]


def test_strict_operands_and_private_custody(tmp_path):
    """SCENARIO-REPORT-9760-AUTHORITY: booleans and changed private bytes differ."""
    assert e.check("strict", 1, True)["passed"] is False
    src = tmp_path / "source"
    src.write_bytes(b"original")
    ref = e.ref(src)
    assert e.authenticated(ref) == src
    target = tmp_path / "private"
    assert e.retain(ref, target)["sha256"] == ref["sha256"]
    assert e.retain(ref, target)["sha256"] == ref["sha256"]
    target.write_text("changed")
    with pytest.raises(ValueError, match="input_drift"):
        e.retain(ref, target)
    assert src.read_bytes() == b"original"
    src.unlink()
    with pytest.raises(ValueError, match="input_drift"):
        e.authenticated(ref)


def test_compact_sidecars_fail_closed(tmp_path):
    """SCENARIO-REPORT-9760-PUBLICATION: hashes bind complete sidecars."""
    ref = e.table(tmp_path, "rows", [1, 2])
    assert e.read(ref) == [1, 2]
    assert e.table(tmp_path, "rows", [1, 2]) == ref
    Path(ref["path"]).write_text("[3]")
    with pytest.raises(ValueError, match="input_drift"):
        e.read(ref)
    with pytest.raises(ValueError, match="sidecar_drift"):
        e.table(tmp_path, "rows", [1, 2])


@pytest.mark.parametrize("mutation", ["none", "order", "field", "table", "count", "milestone"])
def test_exact_complete_contract(mutation):
    """SCENARIO-REPORT-9760-AUTHORITY: compare whole objects and human table."""
    config = json.loads((e.ROOT / e.CONFIG).read_text())
    text = (e.ROOT / e.DESIGN).read_text()
    queue = e.yaml.safe_load((e.ROOT / e.ACTIVE).read_text())
    if mutation == "order":
        queue["tasks"].reverse()
    elif mutation == "field":
        queue["tasks"][0]["max_turns"] = 1
    elif mutation == "table":
        text = text.replace("| 1 | 1 | exp9760-contract", "| 1 | 2 | exp9760-contract")
    elif mutation == "count":
        queue["tasks"].pop()
    elif mutation == "milestone":
        queue["milestone"] = "2026.11.814"
    result = e.authority(text, queue, config)
    assert all(row["passed"] for row in result) is (mutation == "none")


def test_live_inspection_and_reuse(tmp_path):
    """REQ-REPORT-9760-AUTHORITY: retain original authorities and all 41 roots."""
    result = e.inspect(e.ROOT, tmp_path)
    assert result["checks"] and all(r["passed"] for r in result["checks"])
    assert len(result["tasks"]) == 13
    assert [r["generation"] for r in result["historical_input_roots"]] == list(range(780, 825))
    assert result["preserved_v817"]["experiments_completed"] == 4
    assert result["preserved_v817"]["victris_v18_ready_score"] == 1
    assert result["preserved_v817"]["reconciliation_ready_score"] == 1
    assert e.inspect(e.ROOT, tmp_path) == result


def test_gate_reduction_ignores_health_and_duration(work, checks, coverage):
    """SCENARIO-REPORT-9760-GATES: neither health nor measured time is a gate."""
    for health in [{"failed": [], "timeouts": []}, {"failed": ["old"], "timeouts": ["old2"]}]:
        value = c.build(work, checks, coverage, health, "20261203", 999999)
        assert value["contract_ready_score"] == 1
        assert value["honest_verdict"] == "complete_positive_v825_contract"
        assert value["health_run"]["affects_gate"] is False
        assert value["gate_policy"] == e.POLICY


@pytest.mark.parametrize(
    "bad", ["empty", "missing", "failed", "duplicate", "coverage", "excluded", "paths", "authority"]
)
def test_incomplete_gates_disqualify(work, checks, coverage, bad):
    """SCENARIO-REPORT-9760-GATES: no absent check can be treated as a pass."""
    if bad == "empty":
        checks = []
    elif bad == "missing":
        checks.pop()
    elif bad == "failed":
        checks[0]["passed"] = False
    elif bad == "duplicate":
        checks.append(checks[0])
    elif bad == "coverage":
        coverage["files"][0]["missing"] = [1]
    elif bad == "excluded":
        coverage["files"][0]["excluded"] = [1]
    elif bad == "paths":
        coverage["files"].pop()
    else:
        work["checks"][0]["passed"] = False
    value = c.build(work, checks, coverage, {}, "20261203", 1)
    assert value["contract_ready_score"] == 0
    assert value["verdict_class"] == "disqualified"


def test_size_guard(work):
    """REQ-REPORT-9760-PUBLICATION: reject the strict primary boundary."""
    c.compact_guard(work)
    with pytest.raises(ValueError, match="primary_size"):
        c.compact_guard({"padding": "x" * e.MAX_BYTES})


def test_replay_reduces_again(tmp_path, work, checks, coverage, monkeypatch):
    """SCENARIO-REPORT-9760-PUBLICATION: rehashed headline changes still fail."""
    monkeypatch.setattr(c, "coverage_result", lambda _: coverage)
    monkeypatch.setattr(e, "inspect", lambda *_: work)
    artifact = c.build(work, checks, coverage, {}, "20261203", 1)
    work_ref = reference(tmp_path / "work.json", work)
    artifact["work_reference"] = work_ref
    path = tmp_path / "artifact.json"
    reference(path, artifact)
    assert c.replay(path)["passed"] is True
    changed = deepcopy(work)
    changed["preserved_v817"]["experiments_completed"] = 0
    monkeypatch.setattr(e, "inspect", lambda *_: changed)
    assert c.replay(path)["passed"] is False
    monkeypatch.setattr(e, "inspect", lambda *_: work)
    artifact["contract_ready_score"] = 0
    reference(path, artifact)
    assert c.replay(path)["passed"] is False
    artifact["contract_ready_score"] = 1
    reference(path, artifact)
    Path(work["compact_table_references"][0]["path"]).write_text("tampered")
    assert c.replay(path)["passed"] is False
    path.write_text("not json")
    assert c.replay(path)["passed"] is False


def test_dynamic_importer_discovery(tmp_path):
    """REQ-REPORT-9760-GATES: include direct importers before running gates."""
    tests = tmp_path / "tests/python"
    tests.mkdir(parents=True)
    (tests / "test_direct.py").write_text("from carnot.reporting import v825_contract\n")
    (tests / "test_other.py").write_text("import json\n")
    assert "tests/python/test_direct.py" in c.importers(tmp_path)
    assert "tests/python/test_other.py" not in c.importers(tmp_path)


def test_owned_isolation_and_data_driven_generations():
    """REQ-REPORT-9760-AUTHORITY: no shared loader edits or pre-existing importers."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    loader = "python/carnot/reporting/historical_contract_inputs.py"
    assert loader not in e.OWNED
    assert loader not in e.modified_modules(e.ROOT)
    assert set(e.modified_modules(e.ROOT)) == set(e.OWNED)
    assert c.importers(e.ROOT) == [e.TEST]
    assert [r["generation"] for r in config["history"]] == list(range(780, 825))
    assert config["pins"][loader] == e.ref(e.ROOT / loader)["sha256"]


@pytest.mark.parametrize("staged", [False, True])
def test_module_discovery_separates_new_tasks_from_shared_edits(tmp_path, staged):
    """SCENARIO-REPORT-9760-AUTHORITY: new tasks cannot hide shared edits."""

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    shared = [
        "python/carnot/reporting/shared.py",
        "python/carnot/reporting/staged.py",
        "python/carnot/reporting/deleted.py",
        "scripts/experiments/renamed.py",
    ]
    for name in shared:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original = True\n")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "baseline")
    later = [
        "python/carnot/reporting/later.py",
        "python/carnot/inference/later.py",
        "scripts/experiments/later.py",
        "python/carnot/reporting/later.txt",
    ]
    for name in [*e.OWNED, *later]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("new = True\n")
    if staged:
        git("add", *e.OWNED, *later)
    assert e.modified_modules(tmp_path) == sorted(e.OWNED)

    (tmp_path / shared[0]).write_text("original = False\n")
    (tmp_path / shared[1]).write_text("original = False\n")
    git("add", shared[1])
    (tmp_path / shared[2]).unlink()
    git("mv", shared[3], "scripts/experiments/renamed_elsewhere.py")
    assert e.modified_modules(tmp_path) == sorted([*e.OWNED, *shared])


def test_module_discovery_fails_on_git_errors(tmp_path):
    """SCENARIO-REPORT-9760-AUTHORITY: unavailable Git cannot certify isolation."""
    with pytest.raises(subprocess.CalledProcessError):
        e.modified_modules(tmp_path)


def test_shared_edit_disqualifies(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9760-AUTHORITY: a shared module edit fails closed."""
    monkeypatch.setattr(
        e, "modified_modules", lambda _: ["python/carnot/reporting/historical_contract_inputs.py"]
    )
    work = e.inspect(e.ROOT, tmp_path)
    assert work["authority_scores"]["replay_authority_ready_score"] == 0
    assert any(
        r["name"] == "forbidden_shared_module_changes" and not r["passed"] for r in work["checks"]
    )


def test_health_plan_includes_every_historical_generation():
    """REQ-REPORT-9760-PUBLICATION: health includes V780 through V820."""
    plan = dict(c.health_plan())
    for generation in range(780, 825):
        existing = sorted(
            str(p.relative_to(e.ROOT))
            for p in (e.ROOT / "tests/python").glob(f"test_v{generation}_*.py")
        )
        assert plan.get(f"historical_v{generation}", []) == existing


def test_health_budget_records_failures_without_gate(monkeypatch, tmp_path):
    """REQ-REPORT-9760-PUBLICATION: retain every timeout and unrun shard."""
    monkeypatch.setattr(
        c, "health_plan", lambda: [("old_pass", ["a"]), ("old_fail", ["b"]), ("old_timeout", ["c"])]
    )
    calls = []

    def run(name, argv, logs, **kwargs):
        calls.append((name, argv))
        return dict(
            name=name, passed=name == "old_pass", timed_out=name == "old_timeout", duration_s=0.1
        )

    monkeypatch.setattr(c, "run", run)
    result = c.health_run(tmp_path)
    assert result["passed"] == ["old_pass"]
    assert "old_fail" in result["failed"]
    assert result["timeouts"] == ["old_timeout"]
    assert result["affects_gate"] is False
    assert all("--no-cov" in argv for _, argv in calls)
    assert all("--unset=COVERAGE_FILE" in argv for _, argv in calls)
    result = c.health_run(tmp_path, budget=0)
    assert result["ran"] == [] and result["not_run"]


def test_runner_retains_stream_hashes(tmp_path, monkeypatch):
    """REQ-REPORT-9760-GATES: receipts authenticate actual subprocess logs."""
    from carnot.reporting import v812_contract as old

    def child(name, argv, logs, **kwargs):
        stdout = reference(logs / "out", {"ok": True})
        stderr = reference(logs / "err", {})
        return dict(
            name=name,
            argv=argv,
            passed=True,
            stdout_path=stdout["path"],
            stderr_path=stderr["path"],
        )

    monkeypatch.setattr(old.legacy.lifecycle, "child", child)
    result = c.run("test", ["true"], tmp_path)
    assert result["passed"] and e.authenticated(result["stdout_reference"])


def test_gate_plan_runs_in_order(tmp_path, checks, coverage, monkeypatch):
    """REQ-REPORT-9760-GATES: all required commands precede health work."""
    calls = []

    def run(name, argv, logs, **kwargs):
        calls.append(name)
        return next(deepcopy(r) for r in checks if r["name"] == name)

    monkeypatch.setattr(c, "run", run)
    monkeypatch.setattr(c, "coverage_result", lambda _: coverage)
    rows, measured = c.qualify(tmp_path)
    assert calls == list(c.REQUIRED[:-1])
    assert measured == coverage and len(rows) == len(c.REQUIRED) - 1


def test_coverage_reads_sqlite(tmp_path, monkeypatch):
    """REQ-REPORT-9760-GATES: line membership comes from Coverage.py data."""
    from coverage import Coverage

    source = tmp_path / "owned.py"
    source.write_text("x = 1\n")
    monkeypatch.setattr(e, "ROOT", tmp_path)
    monkeypatch.setattr(e, "OWNED", ["owned.py"])
    tracer = Coverage(data_file=str(tmp_path / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(source): {1}})
    tracer.save()
    result = c.coverage_result(tmp_path)
    assert result["complete"] and result["percent"] == 100.0
    tracer.get_data().erase()
    tracer.save()
    assert c.coverage_result(tmp_path)["complete"] is False


def test_cli_modes_and_publication(tmp_path, work, checks, coverage, monkeypatch):
    """SCENARIO-REPORT-9760-PUBLICATION: real orchestrator orders gate then health."""
    events = []
    for name in [*e.OWNED, e.TEST]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((e.ROOT / name).read_bytes())
    monkeypatch.setattr(e, "ROOT", tmp_path)
    monkeypatch.setattr(e, "inspect", lambda *_: work)
    monkeypatch.setattr(c, "qualify", lambda _: (deepcopy(checks[:-1]), coverage))
    monkeypatch.setattr(
        c, "health_run", lambda _: events.append("health") or {"failed": ["historical"]}
    )
    monkeypatch.setattr(
        c, "run", lambda name, *a, **k: events.append(name) or dict(checks[-1], name=name)
    )
    monkeypatch.setattr(c, "replay", lambda _: {"passed": True})

    def publish(path, value, validator):
        assert validator(path)["passed"]
        events.append("published")
        reference(path, value)
        return {"primary_path": str(path)}

    monkeypatch.setattr(c, "publish_primary", publish)
    assert c.main([]) == 0
    assert events.index("cold_replay") < events.index("health") < events.index("published")
    value = json.loads((tmp_path / "results" / f"{e.NAME}.json").read_text())
    assert value["contract_ready_score"] == 1 and value["health_run"]["failed"]
    assert c.main(["--replay", "anything"]) == 0
    monkeypatch.setattr(c, "replay", lambda _: {"passed": False})
    assert c.main(["--replay", "anything"]) == 1
    assert c.main(["--date", "bad"]) == 1
    monkeypatch.setattr(c, "run", lambda name, *a, **k: dict(checks[-1], name=name, passed=False))
    assert c.main([]) == 1
    monkeypatch.setattr(c, "main", lambda: 0)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(__file__).resolve().parents[2] / e.CLI), run_name="__main__")
    assert exc.value.code == 0


def test_outside_checkout_cold_replay(tmp_path, checks):
    """SCENARIO-REPORT-9760-PUBLICATION: E2E-018/021 cold and tampered CLI evidence."""
    raw = tmp_path / "evidence"
    work = e.inspect(e.ROOT, raw)
    tracer = c.Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(e.ROOT / e.OWNED[0]): {1}})
    tracer.save()
    measured = c.coverage_result(raw)
    artifact = c.build(work, checks, measured, {}, "20261203", 0)
    assert artifact["contract_ready_score"] == 0
    artifact["work_reference"] = reference(raw / "work.json", work)
    path = raw / "candidate.json"
    reference(path, artifact)
    env = {
        k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("COVERAGE_")
    }
    argv = [str(e.ROOT / ".venv/bin/python"), str(e.ROOT / e.CLI), "--replay", str(path)]
    for tampered in [False, True]:
        if tampered:
            artifact["contract_ready_score"] = 1
            reference(path, artifact)
        result = subprocess.run(
            argv, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
        )
        assert result.returncode == int(tampered), result.stdout + result.stderr


def test_v817_forensic_receipts_remain_historical(tmp_path):
    """REQ-REPORT-9760-AUTHORITY: measured failure is retained, never promoted."""
    result = e.inspect(e.ROOT, tmp_path)
    preserved = result["preserved_v817"]
    assert preserved["experiments_completed"] == 4
    assert preserved["diagnosis"]["comparison_count"] == 487
    assert preserved["diagnosis"]["repeat_count"] == 144
    assert preserved["diagnosis"]["cross_prompt_count"] == 144
    assert preserved["diagnosis"]["cpu_chunk_spill_delta"] == 0.17447783962229124
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    authorities = {a["experiment_id"]: a for a in config["authorities"]}
    assert authorities[9661]["expected"]["diagnosis_ready_score"] == 0
    assert authorities[9661]["expected"]["flagged_adversarial"] is True
    assert authorities[9660]["expected"]["contract_ready_score"] == 1
    assert authorities[9662]["expected"]["victris_v18_ready_score"] == 1
    assert authorities[9672]["expected"]["reconciliation_ready_score"] == 1
    assert all(r["passed"] for r in result["checks"])


def test_monotonic_phase_measurements(work, checks, coverage):
    """REQ-REPORT-9760-GATES: ordered monotonic boundaries give measured durations."""
    boundaries = [5.0, 5.0, 8.0, 10.0, 11.0, 13.0]
    timings = c.phase_timings(boundaries)
    assert list(timings) == list(c.PHASES)
    assert all(value >= 0 for value in timings.values())
    assert list(timings.values()) == [0.0, 3.0, 2.0, 1.0, 2.0]
    artifact = c.build(work, checks, coverage, {}, "20261203", 8, timings)
    assert artifact["phase_timings_s"] == timings
    assert artifact["task_classification"] == "synthesis_only"
    for invalid in [[], [0] * 5, [0, 1, 2, 3, 4, 3], [0, 1, 2, 3, 4, float("nan")]]:
        with pytest.raises(ValueError, match="phase_boundaries"):
            c.phase_timings(invalid)


def test_v818_receipts_and_single_pass_measurements(tmp_path):
    """REQ-REPORT-9760-AUTHORITY: retain the V818 null and measured successful controls."""
    result = e.inspect(e.ROOT, tmp_path)
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    authorities = {a["experiment_id"]: a for a in config["authorities"]}
    assert authorities[9673]["expected"]["contract_ready_score"] == 1
    assert authorities[9674]["expected"]["diagnosis_ready_score"] == 0
    assert authorities[9674]["expected"]["flagged_adversarial"] is False
    assert authorities[9675]["expected"]["victris_v19_ready_score"] == 1
    assert authorities[9676]["expected"]["honest_verdict"] == "blocked_gate_check_failed"
    assert authorities[9685]["expected"]["reconciliation_ready_score"] == 1
    preserved = result["preserved_v818"]
    assert preserved["single_pass"]["control_count"] == 12
    assert preserved["single_pass"]["control_max_abs_error"] == 0.0
    assert preserved["single_pass"]["cpu_top1"] == [1.0, 1.0]
    assert all(row["passed"] for row in result["checks"])


def test_v819_parity_retained_and_runtime_is_historical(tmp_path):
    """REQ-REPORT-9760-AUTHORITY: authenticate passed parity without promoting runtime."""
    result = e.inspect(e.ROOT, tmp_path)
    assert result["authority_scores"]["v819_parity_retained_score"] == 1
    assert result["preserved_v819"]["experiments_completed"] == 5
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    authorities = {a["experiment_id"]: a for a in config["authorities"]}
    assert authorities[9687]["expected"]["diagnosis_ready_score"] == 1
    assert authorities[9689]["expected"]["logit_runtime_ready_score"] == 0
    for number in [9690, 9691, 9692, 9697]:
        assert authorities[number]["expected"]["honest_verdict"] == "blocked_gate_check_failed"
    assert authorities[9698]["expected"]["reconciliation_ready_score"] == 1
    reference = authorities[9687]["reference"]
    assert e.read(reference)["diagnosis_ready_score"] == 1
    assert (
        reference["sha256"]
        == "sha256:2506948cfefcc72fd1c8eed57ae58551a603b6624f8502d8ee37a5da3c2484fc"
    )


def test_v820_preservation_and_forensic_null(tmp_path):
    """REQ-REPORT-9760-AUTHORITY: V820 null and gate blocks retain their exact bytes."""
    result = e.inspect(e.ROOT, tmp_path)
    assert result["preserved_v820"]["experiments_completed"] == 4
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    authorities = {a["experiment_id"]: a for a in config["authorities"]}
    assert authorities[9699]["expected"]["contract_ready_score"] == 1
    assert authorities[9700]["expected"]["logit_runtime_ready_score"] == 0
    assert authorities[9700]["expected"]["shard_feasible_score"] == 0
    assert authorities[9700]["expected"]["flagged_adversarial"] is False
    assert authorities[9701]["expected"]["victris_v21_ready_score"] == 1
    for number in [9702, 9703, 9704, 9709]:
        assert authorities[number]["expected"]["honest_verdict"] == "blocked_gate_check_failed"
    assert authorities[9710]["expected"]["reconciliation_ready_score"] == 1
    assert authorities[9700]["reference"]["sha256"] == (
        "sha256:a22e19455289542761597168d61419b27ea6c64608bd021c2561143b7c7a403d"
    )
    assert all(r["passed"] for r in result["checks"])


def test_v821_preservation_and_single_residual(tmp_path):
    """REQ-REPORT-9760-AUTHORITY: preserve forensic nulls without score promotion."""
    result = e.inspect(e.ROOT, tmp_path)
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    authorities = {a["experiment_id"]: a for a in config["authorities"]}
    assert authorities[9711]["expected"]["contract_ready_score"] == 1
    assert authorities[9712]["expected"]["logit_runtime_ready_score"] == 0
    assert authorities[9712]["expected"]["shard_feasible_score"] == 0
    assert authorities[9712]["expected"]["flagged_adversarial"] is False
    assert authorities[9713]["expected"]["victris_v22_ready_score"] == 1
    assert authorities[9713]["expected"]["within_1000ms_budget"] is True
    for number in [9714, 9715, 9716, 9721]:
        assert authorities[number]["expected"]["honest_verdict"] == "blocked_gate_check_failed"
    assert authorities[9722]["expected"]["reconciliation_ready_score"] == 1
    assert authorities[9712]["reference"]["sha256"] == (
        "sha256:6532f6f4ff196f38c9e101af5f9bf5efb9a2b0566f5869e05e1cc01fd980cfb8"
    )
    preserved = result["preserved_v821"]
    assert preserved["experiments_completed"] == 4
    assert preserved["passed_runtime_gates"] == 35
    assert preserved["total_runtime_gates"] == 36
    assert preserved["residual"] == "cpu_reference_rows"
    root = result["historical_input_roots"][-4]
    assert root["generation"] == 821
    original = config["history"][-4]["sources"]
    for name, reference in original.items():
        assert (Path(root["root"]) / name).read_bytes() == e.authenticated(reference).read_bytes()
    assert all(row["passed"] for row in result["checks"])


def test_preexisting_importers_fail_closed(work, checks, coverage):
    """SCENARIO-REPORT-9760-GATES: new isolated modules have no older consumers."""
    coverage["preexisting_importer_count"] = 1
    assert c.build(work, checks, coverage, {}, "20261203", 0)["contract_ready_score"] == 0


@pytest.mark.parametrize("number", range(9723, 9735))
def test_v822_lineage_retained_authenticates_every_receipt(tmp_path, monkeypatch, number):
    """REQ-REPORT-9760-AUTHORITY: each V822 receipt is necessary for retention."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    producers = {p["experiment_id"]: p for p in config["authorities"]}
    assert set(range(9723, 9735)) <= producers.keys()
    original = e.read
    producer = producers[number]
    key = next(iter(producer["expected"]))

    def changed(reference):
        value = original(reference)
        if reference == producer["reference"]:
            value[key] = "tampered"
        return value

    good = e.inspect(e.ROOT, tmp_path / "good")
    assert good["authority_scores"]["v822_lineage_retained_score"] == 1
    monkeypatch.setattr(e, "read", changed)
    bad = e.inspect(e.ROOT, tmp_path / "bad")
    assert bad["authority_scores"]["v822_lineage_retained_score"] == 0
    forensic = original(producers[9733]["reference"])
    assert forensic["service_cost_ready_score"] == 0
    assert forensic["flagged_adversarial"] is True
    assert good["preserved_v822"]["experiments_completed"] == 12
    root = good["historical_input_roots"][-3]
    assert root["generation"] == 822
    for name, reference in config["history"][-3]["sources"].items():
        assert (Path(root["root"]) / name).read_bytes() == e.authenticated(reference).read_bytes()


def test_all_readiness_requires_current_checks(work, checks, coverage):
    """REQ-REPORT-9760-GATES: no readiness survives absent current validation."""
    value = c.build(work, [], coverage, {}, "20261203", 0)
    assert all(value[k] == 0 for k in value if k.endswith("_ready_score"))
    assert value["v822_lineage_retained_score"] == 1


def test_zero_importer_gate_is_explicit(tmp_path, checks, coverage, monkeypatch):
    """SCENARIO-REPORT-9760-GATES: discover and record pre-existing consumers."""
    monkeypatch.setattr(
        c, "run", lambda name, *a, **k: next(r for r in checks if r["name"] == name)
    )
    monkeypatch.setattr(c, "coverage_result", lambda _: coverage)
    monkeypatch.setattr(c, "importers", lambda _: [e.TEST, "tests/python/test_older.py"])
    rows, _ = c.qualify(tmp_path)
    assert next(r for r in rows if r["name"] == "zero_preexisting_importers")["passed"] is False


@pytest.mark.parametrize("number", [9735, 9736, 9737, 9738, 9739, 9740, 9745, 9746])
def test_v823_receipts_are_required(tmp_path, monkeypatch, number):
    """REQ-REPORT-9760-AUTHORITY: retain passes and forensic nulls exactly."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    producers = {p["experiment_id"]: p for p in config["authorities"]}
    original = e.read
    producer = producers[number]
    key = next(iter(producer["expected"]))
    good = e.inspect(e.ROOT, tmp_path / "good")
    assert good["authority_scores"]["v823_lineage_retained_score"] == 1
    assert good["preserved_v823"]["experiments_completed"] == 5
    assert producers[9736]["expected"]["runtime_determinism_ready_score"] == 0
    assert producers[9738]["expected"]["cohort_authority_ready_score"] == 0
    assert producers[9737]["expected"]["victris_v24_ready_score"] == 1

    def changed(reference):
        value = original(reference)
        if reference == producer["reference"]:
            value[key] = "tampered"
        return value

    monkeypatch.setattr(e, "read", changed)
    bad = e.inspect(e.ROOT, tmp_path / "bad")
    assert bad["authority_scores"]["v823_lineage_retained_score"] == 0
    root = good["historical_input_roots"][-2]
    assert root["generation"] == 823
    for name, reference in config["history"][-2]["sources"].items():
        assert (Path(root["root"]) / name).read_bytes() == e.authenticated(reference).read_bytes()


@pytest.mark.parametrize("generation", [822, 823, 824])
def test_retrospective_is_required(tmp_path, monkeypatch, generation):
    """REQ-REPORT-9760-AUTHORITY: lineage requires authenticated retrospectives."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    original = e.read

    def changed(reference):
        value = original(reference)
        if reference == config[f"v{generation}"]["retro_reference"]:
            value["experiments_completed"] = -1
        return value

    monkeypatch.setattr(e, "read", changed)
    result = e.inspect(e.ROOT, tmp_path)
    assert result["authority_scores"][f"v{generation}_lineage_retained_score"] == 0


@pytest.mark.parametrize("number", range(9747, 9760))
def test_v824_receipts_are_required(tmp_path, monkeypatch, number):
    """SCENARIO-REPORT-9760-AUTHORITY: all thirteen V824 receipts are authenticated."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    producers = {p["experiment_id"]: p for p in config["authorities"]}
    assert set(range(9747, 9760)) <= producers.keys()
    original = e.read
    producer = producers[number]
    key = next(iter(producer["expected"]))

    def changed(reference):
        value = original(reference)
        if reference == producer["reference"]:
            value[key] = "tampered"
        return value

    monkeypatch.setattr(e, "read", changed)
    result = e.inspect(e.ROOT, tmp_path)
    assert result["authority_scores"]["v824_lineage_retained_score"] == 0


def test_v824_preservation_and_flash_attention(tmp_path):
    """REQ-REPORT-9760-AUTHORITY: preserve bytes and the exact qualified runtime."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    result = e.inspect(e.ROOT, tmp_path)
    assert result["authority_scores"]["v824_lineage_retained_score"] == 1
    assert result["preserved_v824"]["experiments_completed"] == 13
    runtime = next(p for p in config["authorities"] if p["experiment_id"] == 9748)
    value = e.read(runtime["reference"])
    assert value["execution_mode"] == "single_pass"
    assert value["qualified_runtime_config_pad256"]["llama_kwargs"]["flash_attn"] is True
    assert value["runtime_determinism_ready_score"] == value["pad1024_ready_score"] == 1
    original = json.loads((e.ROOT / config["previous_config"]).read_bytes())
    assert config["history"][:-1] == original["history"]
    root = result["historical_input_roots"][-1]
    assert root["generation"] == 824
    for name, reference in config["history"][-1]["sources"].items():
        assert (Path(root["root"]) / name).read_bytes() == e.authenticated(reference).read_bytes()


@pytest.mark.parametrize("kind", ["design", "queue"])
def test_v824_preserved_authorities_required(tmp_path, monkeypatch, kind):
    """REQ-REPORT-9760-AUTHORITY: archive hashes bind design and queue bytes."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    reference = config["v824"][kind + "_reference"]
    original = e.authenticated

    def changed(item):
        if item == reference:
            raise ValueError("input_drift:preserved_" + kind)
        return original(item)

    monkeypatch.setattr(e, "authenticated", changed)
    with pytest.raises(ValueError, match="input_drift"):
        e.inspect(e.ROOT, tmp_path)


def test_ast_importers_ignore_data_and_detect_dynamic_calls(tmp_path):
    """SCENARIO-REPORT-9760-GATES: importer inventory follows executable AST nodes."""
    folder = tmp_path / "tests/python"
    folder.mkdir(parents=True)
    cases = {
        "static": "import carnot.reporting.v825_contract as contract\n",
        "dynamic": "import importlib\nimportlib.import_module('carnot.reporting.v825_contract')\n",
        "builtin": "__import__('carnot.reporting.v825_contract_evidence')\n",
        "malformed": "from carnot.reporting import v825_contract (\n",
        "data": "path = 'results/raw/v825_contract_evidence/table.json'\n",
        "comment": "# from carnot.reporting import v825_contract\n",
    }
    for name, source in cases.items():
        (folder / f"test_{name}.py").write_text(source)
    consumers = c.importers(tmp_path)
    assert consumers == sorted(
        [
            e.TEST,
            *[f"tests/python/test_{name}.py" for name in cases if name not in {"data", "comment"}],
        ]
    )


@pytest.mark.parametrize("kind", ["design", "queue"])
def test_rollover_relocates_only_original_authority(tmp_path, monkeypatch, kind):
    """SCENARIO-REPORT-9760-ROLLOVER: archives cannot hide private evidence drift."""
    original, preserved = {
        "design": (
            "openspec/change-proposals/research-roadmap-vNEXT.md",
            "openspec/change-proposals/research-roadmap-v825-preserved-20261204.md",
        ),
        "queue": (
            "research-roadmap.yaml",
            "openspec/change-proposals/research-roadmap-v825-queue-preserved-20261204.yaml",
        ),
    }[kind]
    assert {"design": e.DESIGN, "queue": e.ACTIVE}[kind] == preserved
    archive = tmp_path / preserved
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text("original V826")
    pin = e.ref(archive)["sha256"]
    active = tmp_path / original
    active.write_text("successor V826")
    monkeypatch.setattr(e, "ROOT", tmp_path)
    reference = dict(path=str(active), sha256=pin)
    assert e.authenticated(reference) == archive
    target = tmp_path / "retained" / Path(original).name
    retained = e.retain(reference, target)
    assert target.read_bytes() == archive.read_bytes()
    target.write_text("changed private bytes")
    with pytest.raises(ValueError, match="input_drift"):
        e.authenticated(retained)
    archive.write_text("changed archive")
    with pytest.raises(ValueError, match="input_drift"):
        e.authenticated(reference)
    archive.unlink()
    with pytest.raises(ValueError, match="input_drift"):
        e.authenticated(reference)


def test_rollover_preserves_pinned_manifest_bytes():
    """SCENARIO-REPORT-9760-ROLLOVER: original pins bind the preserved authority."""
    config_path = e.ROOT / e.CONFIG
    capstone_path = e.ROOT / "openspec/change-proposals/v825-capstone-inputs.json"
    before = [config_path.read_bytes(), capstone_path.read_bytes()]
    config = json.loads(before[0])
    capstone = e.read(e.ref(capstone_path))
    for kind, original, preserved in [
        ("design", "openspec/change-proposals/research-roadmap-vNEXT.md", e.DESIGN),
        ("queue", "research-roadmap.yaml", e.ACTIVE),
    ]:
        reference = capstone["contracts"][kind]
        assert reference["sha256"] == config["pins"][original]
        assert e.authenticated(reference) == e.ROOT / preserved
        assert e.ref(e.ROOT / preserved)["sha256"] == reference["sha256"]
    assert [config_path.read_bytes(), capstone_path.read_bytes()] == before
