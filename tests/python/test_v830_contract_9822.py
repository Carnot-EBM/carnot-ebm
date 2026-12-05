"""REQ-REPORT-9822-AUTHORITY/GATES/PUBLICATION: qualify only current code."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import os
import subprocess

import pytest

from carnot.reporting import v830_contract as c
from carnot.reporting import v830_contract_evidence as e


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
        tasks=[{"id": f"exp{i}"} for i in range(9822, 9835)],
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
        preserved_v825={"experiments_completed": 5},
        preserved_v826={"experiments_completed": 7},
        preserved_v827={"experiments_completed": 6},
        preserved_v828={"experiments_completed": 13},
        preserved_v829={"experiments_completed": 13},
        retained_references={
            "preserved_v827_reference": {},
            "preserved_v828_reference": {},
            **{f"retained_exp{n}_reference": {} for n in [9799, 9804, 9805, 9806, 9807]},
            "retained_exp9763_reference": {},
            "retained_exp9774_reference": {},
            "retained_exp9786_reference": {},
            "retained_exp9777_reference": {},
            "retained_exp9778_reference": {},
        },
        historical_contract_inputs_unmodified=True,
        authority_scores={
            "replay_authority_ready_score": 1,
            "v815_validation_retained_score": 1,
            "v819_parity_retained_score": 1,
            "v822_lineage_retained_score": 1,
            "v823_lineage_retained_score": 1,
            "v824_lineage_retained_score": 1,
            "v825_lineage_retained_score": 1,
            "v825_cohort_retained_score": 1,
            "v826_lineage_retained_score": 1,
            "v827_lineage_retained_score": 1,
            "v828_lineage_retained_score": 1,
            "v829_lineage_retained_score": 1,
            "v829_qa_cohort_retained_score": 1,
            "v829_all_qa_shards_retained_score": 1,
            "v829_dialogue_heads_retained_score": 1,
            "v828_dialogue_cohort_retained_score": 1,
            "v828_all_dialogue_shards_retained_score": 1,
            "v828_general_heads_retained_score": 1,
            "v826_runtime_retained_score": 1,
            "v827_all_general_shards_retained_score": 1,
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
    """SCENARIO-REPORT-9822-AUTHORITY: booleans and changed private bytes differ."""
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
    """SCENARIO-REPORT-9822-PUBLICATION: hashes bind complete sidecars."""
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
    """SCENARIO-REPORT-9822-AUTHORITY: compare whole objects and human table."""
    config = json.loads((e.ROOT / e.CONFIG).read_text())
    text = e.authenticated(e.resolve_pin(e.ROOT, e.DESIGN, config["pins"][e.DESIGN])).read_text()
    queue = e.yaml.safe_load(
        e.authenticated(e.resolve_pin(e.ROOT, e.ACTIVE, config["pins"][e.ACTIVE])).read_text()
    )
    if mutation == "order":
        queue["tasks"].reverse()
    elif mutation == "field":
        queue["tasks"][0]["max_turns"] = 1
    elif mutation == "table":
        text = text.replace("| 1 | 1 | exp9822-contract", "| 1 | 2 | exp9822-contract")
    elif mutation == "count":
        queue["tasks"].pop()
    elif mutation == "milestone":
        queue["milestone"] = "2026.11.814"
    result = e.authority(text, queue, config)
    assert all(row["passed"] for row in result) is (mutation == "none")


def test_live_inspection_and_reuse(tmp_path):
    """REQ-REPORT-9822-AUTHORITY: retain original authorities and all 41 roots."""
    result = e.inspect(e.ROOT, tmp_path)
    assert result["checks"] and all(r["passed"] for r in result["checks"])
    assert len(result["tasks"]) == 13
    assert [r["generation"] for r in result["historical_input_roots"]] == list(range(780, 830))
    assert result["preserved_v817"]["experiments_completed"] == 4
    assert result["preserved_v817"]["victris_v18_ready_score"] == 1
    assert result["preserved_v817"]["reconciliation_ready_score"] == 1
    assert e.inspect(e.ROOT, tmp_path) == result


def test_gate_reduction_ignores_health_and_duration(work, checks, coverage):
    """SCENARIO-REPORT-9822-GATES: neither health nor measured time is a gate."""
    for health in [{"failed": [], "timeouts": []}, {"failed": ["old"], "timeouts": ["old2"]}]:
        value = c.build(work, checks, coverage, health, "20261205", 999999)
        assert value["contract_ready_score"] == 1
        assert value["MODEL_SPECS"] == []
        assert value["target_model"] == "not_applicable_no_model_load"
        assert value["honest_verdict"] == "complete_positive_v830_contract"
        assert value["health_run"]["affects_gate"] is False
        assert value["gate_policy"] == e.POLICY


@pytest.mark.parametrize(
    "bad", ["empty", "missing", "failed", "duplicate", "coverage", "excluded", "paths", "authority"]
)
def test_incomplete_gates_disqualify(work, checks, coverage, bad):
    """SCENARIO-REPORT-9822-GATES: no absent check can be treated as a pass."""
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
    value = c.build(work, checks, coverage, {}, "20261205", 1)
    assert value["contract_ready_score"] == 0
    assert value["verdict_class"] == "disqualified"


def test_size_guard(work):
    """REQ-REPORT-9822-PUBLICATION: reject the strict primary boundary."""
    c.compact_guard(work)
    with pytest.raises(ValueError, match="primary_size"):
        c.compact_guard({"padding": "x" * e.MAX_BYTES})


def test_replay_reduces_again(tmp_path, work, checks, coverage, monkeypatch):
    """SCENARIO-REPORT-9822-PUBLICATION: rehashed headline changes still fail."""
    monkeypatch.setattr(c, "coverage_result", lambda _: coverage)
    monkeypatch.setattr(e, "inspect", lambda *_: work)
    artifact = c.build(work, checks, coverage, {}, "20261205", 1)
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
    """REQ-REPORT-9822-GATES: include direct importers before running gates."""
    tests = tmp_path / "tests/python"
    tests.mkdir(parents=True)
    (tests / "test_direct.py").write_text("from carnot.reporting import v830_contract\n")
    (tests / "test_other.py").write_text("import json\n")
    assert "tests/python/test_direct.py" in c.importers(tmp_path)
    assert "tests/python/test_other.py" not in c.importers(tmp_path)


def test_owned_isolation_and_data_driven_generations():
    """REQ-REPORT-9822-AUTHORITY: no shared loader edits or pre-existing importers."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    loader = "python/carnot/reporting/historical_contract_inputs.py"
    assert loader not in e.OWNED
    assert loader not in e.modified_modules(e.ROOT)
    assert set(e.modified_modules(e.ROOT)) == set(e.OWNED)
    assert c.importers(e.ROOT) == [e.TEST]
    assert [r["generation"] for r in config["history"]] == list(range(780, 830))
    assert config["pins"][loader] == e.ref(e.ROOT / loader)["sha256"]


@pytest.mark.parametrize("staged", [False, True])
def test_module_discovery_separates_new_tasks_from_shared_edits(tmp_path, staged):
    """SCENARIO-REPORT-9822-AUTHORITY: new tasks cannot hide shared edits."""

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
    """SCENARIO-REPORT-9822-AUTHORITY: unavailable Git cannot certify isolation."""
    with pytest.raises(subprocess.CalledProcessError):
        e.modified_modules(tmp_path)


def test_shared_edit_disqualifies(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9822-AUTHORITY: a shared module edit fails closed."""
    monkeypatch.setattr(
        e, "modified_modules", lambda _: ["python/carnot/reporting/historical_contract_inputs.py"]
    )
    work = e.inspect(e.ROOT, tmp_path)
    assert work["authority_scores"]["replay_authority_ready_score"] == 0
    assert any(
        r["name"] == "forbidden_shared_module_changes" and not r["passed"] for r in work["checks"]
    )


def test_health_plan_includes_every_historical_generation():
    """REQ-REPORT-9822-PUBLICATION: health includes V780 through V820."""
    plan = dict(c.health_plan())
    for generation in range(780, 830):
        existing = sorted(
            str(p.relative_to(e.ROOT))
            for p in (e.ROOT / "tests/python").glob(f"test_v{generation}_*.py")
        )
        assert plan.get(f"historical_v{generation}", []) == existing


def test_health_budget_records_failures_without_gate(monkeypatch, tmp_path):
    """REQ-REPORT-9822-PUBLICATION: retain every timeout and unrun shard."""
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
    """REQ-REPORT-9822-GATES: receipts authenticate actual subprocess logs."""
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
    """REQ-REPORT-9822-GATES: all required commands precede health work."""
    calls = []

    def run(name, argv, logs, **kwargs):
        calls.append(name)
        return next(deepcopy(r) for r in checks if r["name"] == name)

    monkeypatch.setattr(c, "run", run)
    monkeypatch.setattr(c, "coverage_result", lambda _: coverage)
    rows, measured = c.qualify(tmp_path)
    assert calls == list(c.REQUIRED[:-3])
    assert measured == coverage and len(rows) == len(c.REQUIRED) - 3


def test_coverage_reads_sqlite(tmp_path, monkeypatch):
    """REQ-REPORT-9822-GATES: line membership comes from Coverage.py data."""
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
    """SCENARIO-REPORT-9822-PUBLICATION: real orchestrator orders gate then health."""
    events = []
    for name in [*e.OWNED, e.TEST]:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((e.ROOT / name).read_bytes())
    monkeypatch.setattr(e, "ROOT", tmp_path)
    monkeypatch.setattr(e, "inspect", lambda *_: work)
    monkeypatch.setattr(c, "qualify", lambda _: (deepcopy(checks[:-3]), coverage))
    monkeypatch.setattr(
        c, "health_run", lambda _: events.append("health") or {"failed": ["historical"]}
    )
    monkeypatch.setattr(
        c, "run", lambda name, *a, **k: events.append(name) or dict(checks[-1], name=name)
    )
    monkeypatch.setattr(c, "replay", lambda _: {"passed": True})
    monkeypatch.setattr(c, "verifier_check", lambda receipt: receipt)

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
    """SCENARIO-REPORT-9822-PUBLICATION: E2E-018/021 cold and tampered CLI evidence."""
    raw = tmp_path / "evidence"
    work = e.inspect(e.ROOT, raw)
    tracer = c.Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(e.ROOT / e.OWNED[0]): {1}})
    tracer.save()
    measured = c.coverage_result(raw)
    artifact = c.build(work, checks, measured, {}, "20261205", 0)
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
    """REQ-REPORT-9822-AUTHORITY: measured failure is retained, never promoted."""
    result = e.inspect(e.ROOT, tmp_path)
    preserved = result["preserved_v817"]
    assert preserved["experiments_completed"] == 4
    assert preserved["diagnosis"]["comparison_count"] == 487


def test_monotonic_phase_measurements(work, checks, coverage):
    """REQ-REPORT-9822-GATES: ordered monotonic boundaries give measured durations."""
    boundaries = [5.0, 5.0, 8.0, 10.0, 11.0, 13.0]
    timings = c.phase_timings(boundaries)
    assert list(timings) == list(c.PHASES)
    assert all(value >= 0 for value in timings.values())
    assert list(timings.values()) == [0.0, 3.0, 5.0, 6.0, 8.0]
    artifact = c.build(work, checks, coverage, {}, "20261205", 8, timings)
    assert artifact["phase_timings_s"] == timings
    assert artifact["task_classification"] == "synthesis_only"
    for invalid in [[], [0] * 5, [0, 1, 2, 3, 4, 3], [0, 1, 2, 3, 4, float("nan")]]:
        with pytest.raises(ValueError, match="phase_boundaries"):
            c.phase_timings(invalid)


def test_ast_importers_ignore_data_and_detect_dynamic_calls(tmp_path):
    """SCENARIO-REPORT-9822-GATES: importer inventory follows executable AST nodes."""
    folder = tmp_path / "tests/python"
    folder.mkdir(parents=True)
    cases = {
        "static": "import carnot.reporting.v830_contract as contract\n",
        "dynamic": "import importlib\nimportlib.import_module('carnot.reporting.v830_contract')\n",
        "builtin": "__import__('carnot.reporting.v830_contract_evidence')\n",
        "malformed": "from carnot.reporting import v830_contract (\n",
        "data": "path = 'results/raw/v830_contract_evidence/table.json'\n",
        "comment": "# from carnot.reporting import v830_contract\n",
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


def test_v826_data_driven_history_and_receipts(tmp_path):
    """SCENARIO-REPORT-9822-AUTHORITY: preserve V825 bytes and forensic nulls."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    prior = json.loads((e.ROOT / config["previous_config"]).read_bytes())
    assert config["history"][:-1] == prior["history"]
    result = e.inspect(e.ROOT, tmp_path)
    assert result["preserved_v826"]["experiments_completed"] == 7
    for generation in [822, 823, 824, 825, 826]:
        assert result["authority_scores"][f"v{generation}_lineage_retained_score"] == 1
    producers = {p["experiment_id"]: p for p in config["authorities"]}
    assert producers[9761]["expected"]["pad512_runtime_ready_score"] == 0
    assert producers[9762]["expected"]["victris_v26_ready_score"] == 1
    root = result["historical_input_roots"][-3]
    assert root["generation"] == 827
    for name, reference in config["history"][-3]["sources"].items():
        assert (Path(root["root"]) / name).read_bytes() == e.authenticated(reference).read_bytes()


def test_cohort_hashes_without_decoding_labels(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9822-RETENTION: labels remain opaque while seven hashes bind them."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    pins = config["cohort"]
    assert len(pins) == 7
    original = e.read

    def read_without_labels(reference):
        assert Path(reference["path"]).name != "evaluator_labels.json"
        return original(reference)

    monkeypatch.setattr(e, "read", read_without_labels)
    assert e.inspect(e.ROOT, tmp_path)["authority_scores"]["v825_cohort_retained_score"] == 1
    for name, pin in pins.items():
        assert e.authenticated(pin)
        with pytest.raises(ValueError, match="input_drift"):
            e.authenticated(dict(pin, sha256="sha256:" + "0" * 64))


def test_label_opening_audit_disqualifies_cohort(tmp_path):
    """SCENARIO-REPORT-9822-RETENTION: every blocked task must have no opening audit."""
    assert e.label_opening_audits(tmp_path) == []
    folder = tmp_path / "results/raw/experiment_9770_halueval/invocations/1"
    folder.mkdir(parents=True)
    audit = folder / "test300_label_opening_audit.json"
    audit.write_text("{}")
    assert e.label_opening_audits(tmp_path) == [str(audit.relative_to(tmp_path))]
    top = tmp_path / "results/experiment_9764_label_opening_audit.json"
    top.write_text("{}")
    assert e.label_opening_audits(tmp_path) == sorted(
        [str(audit.relative_to(tmp_path)), str(top.relative_to(tmp_path))]
    )


@pytest.mark.parametrize("number", [9774, 9777, 9778, 9786])
def test_direct_retained_assets(tmp_path, monkeypatch, number):
    """SCENARIO-REPORT-9822-RETENTION: bind exact metadata and nested sidecars."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    item = next(p for p in config["authorities"] if p["experiment_id"] == number)
    original = e.read
    value = original(item["reference"])
    assert all(e.check(k, v, value.get(k))["passed"] for k, v in item["expected"].items())
    for pin in item["references"]:
        assert value[pin["field"]] == {k: v for k, v in pin.items() if k != "field"}
        assert e.authenticated(pin)
    original_read = e.read

    def changed_read(pin):
        result = original_read(pin)
        if pin == item["reference"]:
            result[next(iter(item["expected"]))] = "invalid"
        return result

    monkeypatch.setattr(e, "read", changed_read)
    result = e.inspect(e.ROOT, tmp_path)
    key = (
        "v826_runtime_retained_score"
        if number == 9774
        else "v827_all_general_shards_retained_score"
    )
    assert result["authority_scores"][key] == 0


def test_retained_sidecar_binding(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9822-RETENTION: rehashed nested substitutions fail metadata binding."""
    original = e.read

    def changed_read(pin):
        value = original(pin)
        if Path(pin["path"]).name == "experiment_9774_v826_pad512_runtime_determinism.json":
            value["runtime_reference_sidecar"]["sha256"] = "sha256:" + "0" * 64
        return value

    monkeypatch.setattr(e, "read", changed_read)
    result = e.inspect(e.ROOT, tmp_path)
    assert result["authority_scores"]["v826_runtime_retained_score"] == 0


@pytest.mark.parametrize("number", [9764, 9770, 9780, 9781, 9782])
def test_all_blocked_opening_audits(tmp_path, number):
    """SCENARIO-REPORT-9822-RETENTION: both generations' blocked producers remain unopened."""
    path = tmp_path / f"results/raw/experiment_{number}_test/label_opening_audit.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    assert e.label_opening_audits(tmp_path) == [str(path.relative_to(tmp_path))]


@pytest.mark.parametrize("bad", [False, True])
def test_every_readiness_requires_current_gates(work, checks, coverage, bad):
    """SCENARIO-REPORT-9822-GATES: historical health cannot qualify any readiness field."""
    if bad:
        checks.pop()
    value = c.build(work, checks, coverage, {"failed": ["old"]}, "20261205", 0)
    assert all(score == int(not bad) for key, score in value.items() if key.endswith("_score"))


@pytest.mark.parametrize(
    "mode", ["info", "no_flags", "negative", "warning", "unloaded", "empty", "invalid", "timeout"]
)
def test_verifier_severity_receipt(tmp_path, mode):
    """SCENARIO-REPORT-9822-PUBLICATION: info-only exits pass; warnings fail closed."""
    reports = [
        dict(
            loaded=mode != "unloaded",
            max_severity=-1 if mode in {"no_flags", "negative"} else int(mode == "warning"),
            flags=[]
            if mode == "no_flags"
            else [{"severity": "warning" if mode == "warning" else "info"}],
        )
    ]
    pin = reference(tmp_path / "verifier.json", {"reports": [] if mode == "empty" else reports})
    if mode == "invalid":
        Path(pin["path"]).write_text("invalid")
    receipt = dict(stdout_reference=pin, timed_out=mode == "timeout", passed=False)
    assert c.verifier_check(receipt)["passed"] is (mode in {"info", "no_flags"})
    if mode == "no_flags":
        row = receipt["verifier_report"]["reports"][0]
        assert row["raw_max_severity"] == -1 and row["max_severity"] == 0


def test_health_repository_budget_path(monkeypatch, tmp_path):
    """SCENARIO-REPORT-9822-PUBLICATION: an exhausted shard budget records unrun suite."""
    monkeypatch.setattr(c, "health_plan", lambda: [])
    result = c.health_run(tmp_path, budget=0)
    assert result["not_run"] == ["repository_suite"]


def test_rollover_requires_exact_preserved_bytes(tmp_path):
    """SCENARIO-REPORT-9822-AUTHORITY: only byte-identical V828 archives may replace live names."""
    path = tmp_path / e.DESIGN
    path.parent.mkdir(parents=True)
    path.write_text("V829 original")
    pin = e.ref(path)["sha256"]
    assert e.resolve_pin(tmp_path, e.DESIGN, pin) == e.ref(path)
    archive = path.parent / "research-roadmap-v830-preserved-20261205.md"
    archive.write_bytes(path.read_bytes())
    path.write_text("V830")
    assert e.resolve_pin(tmp_path, e.DESIGN, pin) == e.ref(archive)
    archive.write_text("tampered")
    with pytest.raises(ValueError, match="input_drift"):
        e.resolve_pin(tmp_path, e.DESIGN, pin)
    with pytest.raises(ValueError, match="input_drift"):
        e.resolve_pin(tmp_path, "unrelated.json", pin)
    queue = tmp_path / e.ACTIVE
    queue.write_text("queue")
    queue_pin = e.ref(queue)["sha256"]
    saved_queue = path.parent / "research-roadmap-v830-queue-preserved-20261205.yaml"
    saved_queue.write_bytes(queue.read_bytes())
    queue.unlink()
    assert e.resolve_pin(tmp_path, e.ACTIVE, queue_pin) == e.ref(saved_queue)


def test_v827_historical_outcomes_and_five_assets(tmp_path):
    """SCENARIO-REPORT-9822-RETENTION: preserve byte lineage and forensic nulls without refitting."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    prior = json.loads((e.ROOT / config["previous_config"]).read_bytes())
    assert config["history"][:-1] == prior["history"]
    result = e.inspect(e.ROOT, tmp_path)
    assert result["preserved_v827"]["experiments_completed"] == 6
    assert result["authority_scores"]["v827_lineage_retained_score"] == 1
    assert result["authority_scores"]["v827_all_general_shards_retained_score"] == 1
    producers = {p["experiment_id"]: p for p in config["authorities"]}
    assert producers[9788]["expected"]["admission_ready_score"] == 0
    assert producers[9794]["expected"]["dialogue_cohort_authority_ready_score"] == 0
    assert {
        n
        for n in [9763, 9774, 9786, 9777, 9778]
        if f"retained_exp{n}_reference" in result["retained_references"]
    } == {9763, 9774, 9786, 9777, 9778}
    root = result["historical_input_roots"][-3]
    for name, pin in config["history"][-3]["sources"].items():
        assert (Path(root["root"]) / name).read_bytes() == e.authenticated(pin).read_bytes()


def test_replay_inventory_survives_authority_relocation(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9822-AUTHORITY: moving identical queue/design bytes preserves replay."""
    work = e.inspect(e.ROOT, tmp_path / "raw")
    resolve = e.resolve_pin

    def relocated(root, name, pin):
        original = resolve(root, name, pin)
        if name in {e.DESIGN, e.ACTIVE}:
            return e.retain(original, tmp_path / "archive" / Path(name).name)
        return original

    monkeypatch.setattr(e, "resolve_pin", relocated)
    assert e.inspect(e.ROOT, tmp_path / "raw") == work


def test_v828_lineage_and_six_retained_assets(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9822-RETENTION: retain passed assets without decoding labels."""
    original = e.read

    def opaque_labels(pin):
        assert Path(pin["path"]).name != "evaluator_labels.json"
        return original(pin)

    monkeypatch.setattr(e, "read", opaque_labels)
    work = e.inspect(e.ROOT, tmp_path)
    assert work["preserved_v828"]["experiments_completed"] == 13
    assert work["authority_scores"]["v828_lineage_retained_score"] == 1
    for key in ["dialogue_cohort", "all_dialogue_shards", "general_heads"]:
        assert work["authority_scores"][f"v828_{key}_retained_score"] == 1
    root = work["historical_input_roots"][-2]
    assert root["generation"] == 828
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    for name, pin in config["history"][-2]["sources"].items():
        assert (Path(root["root"]) / name).read_bytes() == e.authenticated(pin).read_bytes()
    for number in [9774, 9799, 9804, 9805, 9806, 9807]:
        assert e.authenticated(work["retained_references"][f"retained_exp{number}_reference"])


@pytest.mark.parametrize("number", [9799, 9804, 9805, 9806, 9807])
@pytest.mark.parametrize("mutation", ["readiness", "binding"])
def test_v828_retention_rejects_changed_operands(tmp_path, monkeypatch, number, mutation):
    """SCENARIO-REPORT-9822-RETENTION: every nested sidecar binds to its producer."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    producer = next(p for p in config["authorities"] if p["experiment_id"] == number)
    original = e.read

    def changed(pin):
        value = original(pin)
        if pin == producer["reference"]:
            if mutation == "readiness":
                value[next(k for k in producer["expected"] if k.endswith("_ready_score"))] = 0
            else:
                value[producer["references"][0]["field"]]["sha256"] = "sha256:" + "0" * 64
        return value

    monkeypatch.setattr(e, "read", changed)
    scores = e.inspect(e.ROOT, tmp_path)["authority_scores"]
    key = {9799: "general_heads", 9804: "dialogue_cohort"}.get(number, "all_dialogue_shards")
    assert scores[f"v828_{key}_retained_score"] == 0


def test_v829_history_and_seven_assets(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9822-RETENTION: retain QA and transfer authorities, labels opaque."""
    original = e.read

    def opaque(pin):
        assert Path(pin["path"]).name != "evaluator_labels.json"
        return original(pin)

    monkeypatch.setattr(e, "read", opaque)
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    prior = json.loads((e.ROOT / config["previous_config"]).read_bytes())
    assert config["history"][:-1] == prior["history"]
    assert config["authorities"][: len(prior["authorities"])] == prior["authorities"]
    work = e.inspect(e.ROOT, tmp_path)
    assert work["preserved_v829"]["experiments_completed"] == 13
    assert work["historical_input_roots"][-1]["generation"] == 829
    for key in ["lineage", "qa_cohort", "all_qa_shards", "dialogue_heads"]:
        assert work["authority_scores"][f"v829_{key}_retained_score"] == 1
    for number in [9774, 9799, 9812, 9817, 9818, 9819, 9820]:
        assert e.authenticated(work["retained_references"][f"retained_exp{number}_reference"])
    quarantined = next(p for p in config["authorities"] if p["experiment_id"] == 9816)
    assert quarantined["expected"]["dialogue_rust_parity_ready_score"] == 0
    assert quarantined["expected"]["flagged_adversarial"] is True
    for name, pin in config["history"][-1]["sources"].items():
        assert (
            Path(work["historical_input_roots"][-1]["root"]) / name
        ).read_bytes() == e.authenticated(pin).read_bytes()


@pytest.mark.parametrize("number", [9812, 9817, 9818, 9819, 9820])
@pytest.mark.parametrize("mutation", ["readiness", "binding"])
def test_v829_retention_tampering(tmp_path, monkeypatch, number, mutation):
    """SCENARIO-REPORT-9822-RETENTION: every direct asset binds metadata and sidecars."""
    config = json.loads((e.ROOT / e.CONFIG).read_bytes())
    producer = next(p for p in config["authorities"] if p["experiment_id"] == number)
    original = e.read

    def changed(pin):
        value = original(pin)
        if pin == producer["reference"]:
            if mutation == "readiness":
                value[next(k for k in producer["expected"] if k.endswith("_ready_score"))] = 0
            else:
                value[producer["references"][0]["field"]]["sha256"] = "sha256:" + "0" * 64
        return value

    monkeypatch.setattr(e, "read", changed)
    scores = e.inspect(e.ROOT, tmp_path)["authority_scores"]
    key = {9812: "dialogue_heads", 9817: "qa_cohort"}.get(number, "all_qa_shards")
    assert scores[f"v829_{key}_retained_score"] == 0


def test_v830_identity_and_required_retention(work, checks, coverage):
    """REQ-REPORT-9822-PUBLICATION: provenance identifies this exact no-model milestone."""
    value = c.build(work, checks, coverage, {}, "20261205", 0)
    assert value["experiment_id"] == 9822
    assert value["milestone"] == "2026.12.830"
    assert value["random_seed"] == 830822
    assert value["sample_size_budget"] == dict(tasks=13, historical_generations=50)
    assert value["inference_substrate"] == "cpu_v830_contract_qualification"
    assert value["inference_substrate_class"] == "no_model_load"
    assert value["generated_tokens"] == 0
