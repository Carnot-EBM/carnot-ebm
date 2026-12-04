"""REQ-REPORT-9647-AUTHORITY/GATES/PUBLICATION: qualify only current code."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import os
import subprocess

import pytest

from carnot.reporting import v816_contract as c
from carnot.reporting import v816_contract_evidence as e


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
        tasks=[{"id": f"exp{i}"} for i in range(9647, 9660)],
        compact_table_references=[table],
        sources=[],
        historical_input_roots=[],
        preserved_v815={"experiments_completed": 2},
        authority_scores={
            "replay_authority_ready_score": 1,
            "source_ready_score": 1,
            "static_methods_ready_score": 1,
            "online_methods_ready_score": 1,
            "v815_validation_retained_score": 1,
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
    """SCENARIO-REPORT-9647-AUTHORITY: booleans and changed private bytes differ."""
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
    """SCENARIO-REPORT-9647-PUBLICATION: hashes bind complete sidecars."""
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
    """SCENARIO-REPORT-9647-AUTHORITY: compare whole objects and human table."""
    config = json.loads((e.ROOT / e.CONFIG).read_text())
    text = (e.ROOT / e.DESIGN).read_text()
    queue = e.yaml.safe_load((e.ROOT / e.ACTIVE).read_text())
    if mutation == "order":
        queue["tasks"].reverse()
    elif mutation == "field":
        queue["tasks"][0]["max_turns"] = 1
    elif mutation == "table":
        text = text.replace("| 1 | 1 | exp9647-contract", "| 1 | 2 | exp9647-contract")
    elif mutation == "count":
        queue["tasks"].pop()
    elif mutation == "milestone":
        queue["milestone"] = "2026.11.814"
    result = e.authority(text, queue, config)
    assert all(row["passed"] for row in result) is (mutation == "none")


def test_live_inspection_and_reuse(tmp_path):
    """REQ-REPORT-9647-AUTHORITY: retain original authorities and all 36 roots."""
    result = e.inspect(e.ROOT, tmp_path)
    assert result["checks"] and all(r["passed"] for r in result["checks"])
    assert len(result["tasks"]) == 13
    assert [r["generation"] for r in result["historical_input_roots"]] == list(range(780, 816))
    assert result["authority_scores"]["v815_validation_retained_score"] == 1
    assert result["preserved_v815"]["victris_v16_ready_score"] == 1
    assert result["preserved_v815"]["reconciliation_ready_score"] == 1
    assert e.inspect(e.ROOT, tmp_path) == result


def test_gate_reduction_ignores_health_and_duration(work, checks, coverage):
    """SCENARIO-REPORT-9647-GATES: neither health nor measured time is a gate."""
    for health in [{"failed": [], "timeouts": []}, {"failed": ["old"], "timeouts": ["old2"]}]:
        value = c.build(work, checks, coverage, health, "20261201", 999999)
        assert value["contract_ready_score"] == 1
        assert value["honest_verdict"] == "complete_positive_v816_contract"
        assert value["health_run"]["affects_gate"] is False
        assert value["gate_policy"] == e.POLICY


@pytest.mark.parametrize(
    "bad", ["empty", "missing", "failed", "duplicate", "coverage", "excluded", "paths", "authority"]
)
def test_incomplete_gates_disqualify(work, checks, coverage, bad):
    """SCENARIO-REPORT-9647-GATES: no absent check can be treated as a pass."""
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
    value = c.build(work, checks, coverage, {}, "20261201", 1)
    assert value["contract_ready_score"] == 0
    assert value["verdict_class"] == "disqualified"


def test_size_guard(work):
    """REQ-REPORT-9647-PUBLICATION: reject the strict primary boundary."""
    c.compact_guard(work)
    with pytest.raises(ValueError, match="primary_size"):
        c.compact_guard({"padding": "x" * e.MAX_BYTES})


def test_replay_reduces_again(tmp_path, work, checks, coverage, monkeypatch):
    """SCENARIO-REPORT-9647-PUBLICATION: rehashed headline changes still fail."""
    monkeypatch.setattr(c, "coverage_result", lambda _: coverage)
    monkeypatch.setattr(e, "inspect", lambda *_: work)
    artifact = c.build(work, checks, coverage, {}, "20261201", 1)
    work_ref = reference(tmp_path / "work.json", work)
    artifact["work_reference"] = work_ref
    path = tmp_path / "artifact.json"
    reference(path, artifact)
    assert c.replay(path)["passed"] is True
    changed = deepcopy(work)
    changed["preserved_v815"]["experiments_completed"] = 0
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
    """REQ-REPORT-9647-GATES: include direct importers before running gates."""
    tests = tmp_path / "tests/python"
    tests.mkdir(parents=True)
    (tests / "test_direct.py").write_text("from carnot.reporting import v816_contract\n")
    (tests / "test_other.py").write_text("import json\n")
    assert "tests/python/test_direct.py" in c.importers(tmp_path)
    assert "tests/python/test_other.py" not in c.importers(tmp_path)


def test_health_budget_records_failures_without_gate(monkeypatch, tmp_path):
    """REQ-REPORT-9647-PUBLICATION: retain every timeout and unrun shard."""
    from carnot.reporting import v812_contract as old

    monkeypatch.setattr(
        old, "SHARDS", [("old_pass", ["a"]), ("old_fail", ["b"]), ("old_timeout", ["c"])]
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
    """REQ-REPORT-9647-GATES: receipts authenticate actual subprocess logs."""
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
    """REQ-REPORT-9647-GATES: all required commands precede health work."""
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
    """REQ-REPORT-9647-GATES: line membership comes from Coverage.py data."""
    from coverage import Coverage, CoverageData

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
    """SCENARIO-REPORT-9647-PUBLICATION: real orchestrator orders gate then health."""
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
    monkeypatch.setattr(c, "main", lambda: 0)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(Path(__file__).resolve().parents[2] / e.CLI), run_name="__main__")
    assert exc.value.code == 0


def test_outside_checkout_cold_replay(tmp_path, checks):
    """SCENARIO-REPORT-9647-PUBLICATION: E2E-018/021 cold and tampered CLI evidence."""
    raw = tmp_path / "evidence"
    work = e.inspect(e.ROOT, raw)
    tracer = c.Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.get_data().add_lines({str(e.ROOT / e.OWNED[0]): {1}})
    tracer.save()
    measured = c.coverage_result(raw)
    artifact = c.build(work, checks, measured, {}, "20261201", 0)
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


def test_v815_historical_loader_and_independent_roots(tmp_path):
    """SCENARIO-REPORT-9647-AUTHORITY: original roots never inherit V816 queues."""
    from carnot.reporting import historical_contract_inputs as h

    assert h.CAPSTONES[815][0] == "experiment_9646_v815_capstone.json"
    first = h.original_root(tmp_path / "first", 815)
    frozen = e.ROOT / "openspec/change-proposals/research-roadmap-v815-preserved-20261201.md"
    assert (
        first / "openspec/change-proposals/research-roadmap-vNEXT.md"
    ).read_bytes() == frozen.read_bytes()
    assert (
        e.yaml.safe_load((first / "research-roadmap.yaml").read_bytes())["milestone"]
        == "2026.12.815"
    )
    (first / "openspec/change-proposals/research-roadmap-vNEXT.md").write_text("private edit")
    assert frozen.read_bytes() != b"private edit"
    second = h.original_root(tmp_path / "second", 815)
    assert (
        second / "openspec/change-proposals/research-roadmap-vNEXT.md"
    ).read_bytes() == frozen.read_bytes()
    with pytest.raises(ValueError, match="historical_input_drift"):
        h.original_root(first, 815)


@pytest.mark.parametrize("number", [9633, 9634, 9635])
def test_v815_receipt_retention_requires_each_pass(tmp_path, monkeypatch, number):
    """SCENARIO-REPORT-9647-GATES: authenticate each Phase 1 score independently."""
    original = e.read

    def read(reference):
        value = original(reference)
        if Path(reference["path"]).name.startswith(f"experiment_{number}_"):
            value = deepcopy(value)
            field = {
                9633: "contract_ready_score",
                9634: "union_remediation_ready_score",
                9635: "forward_validation_ready_score",
            }[number]
            value[field] = 0
        return value

    monkeypatch.setattr(e, "read", read)
    result = e.inspect(e.ROOT, tmp_path)
    assert result["authority_scores"]["v815_validation_retained_score"] == 0
    assert not all(r["passed"] for r in result["checks"])


@pytest.mark.parametrize("kind", ["design", "queue"])
def test_rollover_relocates_only_original_authority(tmp_path, monkeypatch, kind):
    """SCENARIO-REPORT-9647-ROLLOVER: archives cannot hide private evidence drift."""
    original, preserved = {
        "design": (
            "openspec/change-proposals/research-roadmap-vNEXT.md",
            "openspec/change-proposals/research-roadmap-v816-preserved-20261201.md",
        ),
        "queue": (
            "research-roadmap.yaml",
            "openspec/change-proposals/research-roadmap-v816-queue-preserved-20261201.yaml",
        ),
    }[kind]
    assert {"design": e.DESIGN, "queue": e.ACTIVE}[kind] == preserved
    archive = tmp_path / preserved
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text("original V816")
    pin = e.ref(archive)["sha256"]
    active = tmp_path / original
    active.write_text("successor V817")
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
    """SCENARIO-REPORT-9647-ROLLOVER: original pins bind the preserved authority."""
    config_path = e.ROOT / e.CONFIG
    capstone_path = e.ROOT / "openspec/change-proposals/v816-capstone-inputs.json"
    before = [config_path.read_bytes(), capstone_path.read_bytes()]
    config = json.loads(before[0])
    capstone = e.read(e.ref(capstone_path))
    for original, preserved in [
        ("openspec/change-proposals/research-roadmap-vNEXT.md", e.DESIGN),
        ("research-roadmap.yaml", e.ACTIVE),
    ]:
        reference = capstone["contracts"][original]
        assert capstone["contracts"][preserved] is reference
        assert reference["sha256"] == config["pins"][original]
        assert e.authenticated(reference) == e.ROOT / preserved
        assert e.ref(e.ROOT / preserved)["sha256"] == reference["sha256"]
    assert [config_path.read_bytes(), capstone_path.read_bytes()] == before
