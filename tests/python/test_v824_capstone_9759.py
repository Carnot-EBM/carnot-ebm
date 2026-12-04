"""REQ-REPORT-9759-AUTHORITY/GATES/PUBLICATION: local authenticated reductions."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
import sys

from coverage import CoverageData
import pytest

from carnot.reporting import v824_capstone as c
from carnot.reporting import v824_capstone_evidence as e


@pytest.fixture
def authority(tmp_path):
    """Small byte-pinned authorities exercise blocked upstream reconciliation."""
    root = tmp_path / "root"
    root.mkdir()

    def save(name, value):
        path = root / name
        e.atomic_json(path, value)
        return e.ref(path)

    tasks = [dict(id=f"exp{i}-test", deliverable=f"{i}.json") for i in range(9747, 9760)]
    tasks[1]["gated_on"] = [dict(upstream=tasks[0]["id"], artifact_field="x_ready_score", value=1)]
    producers = []
    for i, task in enumerate(tasks[:-1], 9747):
        value = dict(
            experiment_id=i,
            task_id=task["id"],
            honest_verdict="complete_null_fixture",
            verdict_class="blocked" if i == 9752 else "null",
            x_ready_score=0,
        )
        producers.append(save(f"{i}.json", value))
    queue = dict(tasks=tasks)
    import yaml

    queue_path = root / "queue.yaml"
    queue_path.write_text(yaml.safe_dump(queue))
    design = root / "design.md"
    design.write_text(
        "## Full machine-readable contract\n```yaml\n" + yaml.safe_dump(queue) + "```\n"
    )
    historical = save("historical.json", {"preserved": "V789-V823"})
    old = dict(
        lineage=[historical],
        v822_lineage=[],
        historical_tables={"kept": historical},
        historical_relocations={},
        contracts={"design": e.ref(design)},
        roadmap_relocations={"design": []},
        historical_summary={"V789": "null"},
    )
    config = dict(
        seed=8249759,
        gate_policy=e.POLICY,
        prior=save("prior.json", {"outcome_rows": []}),
        v823_inputs=save("v823.json", old),
        historical_module=historical,
        contract_inputs=save("contract.json", {}),
        upstream=producers,
        task_hash=e.canonical_hash(tasks),
        task_ids=[t["id"] for t in tasks],
        contracts={"design": e.ref(design), "queue": e.ref(queue_path)},
    )
    save(e.CONFIG, config)
    for path in [*e.OWNED, e.TEST]:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((e.ROOT / path).read_bytes())
    return root, config


@pytest.fixture
def work(authority, tmp_path):
    return e.inspect(authority[0], tmp_path / "raw")


@pytest.fixture
def coverage():
    return dict(
        percent=100.0,
        complete=True,
        files=[dict(path=p, statements=1, missing=[], excluded=[]) for p in e.OWNED],
    )


@pytest.fixture
def checks():
    return [dict(name=n, passed=True, exit_code=0, timed_out=False) for n in c.REQUIRED]


def test_account_all_outcomes_and_blocked_operands(work, checks, coverage):
    """SCENARIO-REPORT-9759-AUTHORITY: blocked science never makes capstone partial."""
    assert len(work["outcomes"]) == 12
    assert work["outcomes"][1]["gate_operands"][0]["passed"] is False
    assert work["outcomes"][5]["verdict_class"] == "blocked"
    assert e.inspect(Path(work["inspection_root"]), Path(work["raw"])) == work
    value = c.build(work, checks, coverage, {}, {}, "20261203", 0, {})
    assert len(value["outcome_rows"]) == 13
    assert value["verdict_class"] == "positive"
    assert value["current_science_paper_ready"] is False
    assert value["milestone"] == "2026.12.824"
    assert value["honest_verdict"] == "complete_positive_v824_reconciliation"


def test_real_authorities_and_scientific_summaries(tmp_path):
    """REQ-REPORT-9759-PUBLICATION: retain measured nulls, recovery and offline bounds."""
    work = e.inspect(e.ROOT, tmp_path / "real")
    assert len(work["outcomes"]) == 12
    assert (
        work["prior_reference"]["sha256"]
        == "sha256:90d68e513d2ebe8907e9132d351de5d23aae36a09c2a1dcd12a78affb0aa0d87"
    )
    s = work["summaries"]
    assert s["runtime_determinism_summary"]["execution_mode"] == "single_pass"
    assert s["independent_ragtruth_science_summary"]["question_count"] == 300
    assert s["independent_ragtruth_science_summary"]["GAP-ORACLE-DISTINCT"] == "open"
    assert s["lowdim_learning_summary"]["recovery_exact"] is True
    assert len(s["victris_summary"]["archive_versions"]) == 25
    assert s["cost_summary"]["max_cross_process_prob_diff"] == 0.0
    assert work["historical_lineage_count"] >= 451


def test_relocation_and_identity_rejection(authority, tmp_path):
    """SCENARIO-REPORT-9759-AUTHORITY: changed/missing bytes and identities fail."""
    root, config = authority
    active, preserved = root / "active", root / "preserved"
    active.write_text("old")
    reference = e.ref(active)
    preserved.write_text("old")
    assert e.resolve(reference, [str(preserved)]) == active
    active.write_text("new")
    assert e.resolve(reference, [str(preserved)]) == preserved
    preserved.unlink()
    with pytest.raises(ValueError, match="input_drift"):
        e.resolve(reference, [str(preserved)])
    value = e.read(config["upstream"][0])
    value["experiment_id"] = 1
    path = Path(config["upstream"][0]["path"])
    e.atomic_json(path, value)
    config["upstream"][0] = e.ref(path)
    e.atomic_json(root / e.CONFIG, config)
    with pytest.raises(ValueError, match="outcome_identity"):
        e.inspect(root, tmp_path / "bad")


@pytest.mark.parametrize("field,value", [("task_hash", "bad"), ("task_ids", []), ("upstream", [])])
def test_manifest_contract_drift(authority, tmp_path, field, value):
    """REQ-REPORT-9759-AUTHORITY: incomplete reconciliation is rejected."""
    root, config = authority
    config[field] = value
    e.atomic_json(root / e.CONFIG, config)
    with pytest.raises(ValueError, match="contract_drift"):
        e.inspect(root, tmp_path / "bad")


def test_compactness_and_monotonic_boundaries(monkeypatch):
    """SCENARIO-REPORT-9759-PUBLICATION: validate structure without timing gates."""
    c.compact_guard({"ok": True})
    monkeypatch.setattr(e, "MAX_BYTES", 20)
    with pytest.raises(ValueError, match="primary_size"):
        c.compact_guard({"table": "x" * 20})
    assert list(c.phase_timings([0, 1, 3, 6, 10, 15]).values()) == [1, 3, 6, 10, 15]
    for values in [[0], [0, 1, 2, 3, 4, float("nan")], [0, 1, 2, 1, 4, 5]]:
        with pytest.raises(ValueError, match="phase_boundaries"):
            c.phase_timings(values)


def test_current_checks_only(work, checks, coverage):
    """SCENARIO-REPORT-9759-GATES: health never changes current readiness."""
    health = dict(ran=["old"], passed=[], failed=["old"], timeouts=["old"], wall_time_s=1)
    value = c.build(work, checks, coverage, health, {}, "20261203", 0, {})
    assert value["reconciliation_ready_score"] == 1
    assert value["health_run"]["affects_gate"] is False
    for altered, cov in [([], coverage), (checks, {}), (checks, dict(coverage, percent=99))]:
        assert (
            c.build(work, altered, cov, health, {}, "20261203", 0, {})["verdict_class"]
            == "disqualified"
        )
    checks[0]["timed_out"] = True
    assert (
        c.build(work, checks, coverage, {}, {}, "20261203", 0, {})["reconciliation_ready_score"]
        == 0
    )


def test_supervised_commands_and_health(tmp_path, monkeypatch):
    """REQ-REPORT-9759-GATES: failures and safety stops receive exact log receipts."""
    assert c.run("ok", [sys.executable, "-c", "print('ok')"], tmp_path)["passed"]
    assert not c.run("bad", [sys.executable, "-c", "raise SystemExit(2)"], tmp_path)["passed"]
    assert c.run(
        "timeout", [sys.executable, "-c", "import time; time.sleep(10)"], tmp_path, deadline=0.01
    )["timed_out"]
    monkeypatch.setattr(
        c,
        "run",
        lambda *a, **k: dict(name="repository_health", passed=False, timed_out=True, wall_time_s=1),
    )
    result = c.health_run(tmp_path)
    assert result["affects_gate"] is False and result["timeouts"] and result["failed"]
    monkeypatch.setattr(
        c,
        "run",
        lambda *a, **k: dict(name="repository_health", passed=True, timed_out=False, wall_time_s=1),
    )
    assert c.health_run(tmp_path)["passed"]


def test_owned_membership_importers_and_qualification(tmp_path, monkeypatch, coverage):
    """REQ-REPORT-9759-GATES: actual coverage data and source consumers are measured."""
    (tmp_path / "tests/python").mkdir(parents=True)
    (tmp_path / "tests/python/test_old.py").write_text("from carnot.reporting import v824_capstone")
    assert "tests/python/test_old.py" in c.importers(tmp_path)
    source = tmp_path / "tiny.py"
    source.write_text("value = 1\n")
    data = CoverageData(basename=str(tmp_path / ".coverage"))
    data.add_lines({str(source): {1}})
    data.write()
    monkeypatch.setattr(e, "OWNED", [str(source)])
    result = c.coverage_result(tmp_path)
    assert result["complete"] and result["percent"] == 100.0
    monkeypatch.setattr(c, "coverage_result", lambda raw: coverage)
    monkeypatch.setattr(c, "importers", lambda root: [e.TEST])
    monkeypatch.setattr(
        c, "run", lambda name, *a, **k: dict(name=name, passed=True, exit_code=0, timed_out=False)
    )
    receipts, measured = c.qualify(tmp_path)
    assert measured == coverage
    assert [r["name"] for r in receipts] == list(c.REQUIRED[:-3])


def test_replay_and_real_cli(work, checks, coverage, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9759-PUBLICATION: cold CLI rejects rehashed aggregate edits."""
    path = tmp_path / "candidate.json"
    checks[0]["stdout_reference"] = work["compact_table_references"]["historical_summary"]
    value = c.build(work, checks, coverage, {}, {}, "20261203", 0, {})
    e.atomic_json(path, value)
    assert c.replay(path)["replay_passed"]
    result = subprocess.run(
        [sys.executable, str(e.ROOT / e.CLI), "--replay", str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0 and "replay_passed" in result.stdout
    monkeypatch.setattr(sys, "argv", [e.CLI, "--replay", str(path)])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(e.ROOT / e.CLI), run_name="__main__")
    assert exit_info.value.code == 0
    value["cost_summary"]["max_cross_process_prob_diff"] = 1
    value["reproducibility_checksum"] = e.canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    e.atomic_json(path, value)
    with pytest.raises(ValueError, match="reduction_drift"):
        c.replay(path)


def test_main_private_scratch_and_check_order(work, checks, coverage, tmp_path, monkeypatch):
    """SCENARIO-REPORT-9759-GATES: private outputs keep scratch on their filesystem."""
    scratch = []

    def inspect(root, raw):
        scratch.append(raw)
        return work

    monkeypatch.setattr(e, "inspect", inspect)
    monkeypatch.setattr(c, "qualify", lambda raw: (deepcopy(checks[:-3]), coverage))
    called = []

    def child(name, argv, raw, **kwargs):
        called.append(name)
        output = raw / (name + ".json")
        e.atomic_json(output, {})
        return dict(
            name=name,
            passed=True,
            exit_code=0,
            timed_out=False,
            wall_time_s=0,
            stdout_reference=e.ref(output),
            stderr_reference=e.ref(output),
        )

    monkeypatch.setattr(c, "run", child)
    output = tmp_path / "result.json"
    assert c.main(["--output", str(output)]) == 0
    value = json.loads(output.read_bytes())
    assert value["reconciliation_ready_score"] == 1
    assert scratch[0].is_relative_to(output.parent)
    assert called.index("cold_replay") < called.index("repository_health")
    assert called.index("strict_rows") < called.index("repository_health")
    assert called[-3:] == [
        "publication_adversarial",
        "publication_strict_rows",
        "final_cold_replay",
    ]
    checks[0]["passed"] = False
    assert c.main(["--output", str(output)]) == 1
    with pytest.raises(ValueError, match="run_date"):
        c.main(["--date", "20261204"])
    monkeypatch.setattr(c, "run", lambda *a, **k: dict(passed=False))
    with pytest.raises(ValueError, match="publication_gate_unrun"):
        c.main(["--output", str(output)])


def test_pinned_upstream_identity_defect_is_preserved(authority, tmp_path):
    """SCENARIO-REPORT-9759-AUTHORITY: retain a declared pinned producer defect."""
    root, config = authority
    reference = config["upstream"][6]
    value = e.read(reference)
    value["task_id"] = "exp9753-ragtruth-logits-b"
    path = Path(reference["path"])
    e.atomic_json(path, value)
    config["upstream"][6] = dict(e.ref(path), reported_task_id=value["task_id"])
    e.atomic_json(root / e.CONFIG, config)
    row = e.inspect(root, tmp_path / "defect")["outcomes"][6]
    assert row["reported_task_id"] == value["task_id"]
    assert row["task_identity_matches"] is False


@pytest.mark.parametrize("kind", ["design", "queue"])
def test_rollover_resolves_preserved_checkout_authority(tmp_path, monkeypatch, kind):
    """SCENARIO-REPORT-9747-ROLLOVER: capstone retains strict original pins."""
    original, preserved = {
        "design": (
            "openspec/change-proposals/research-roadmap-vNEXT.md",
            "openspec/change-proposals/research-roadmap-v824-preserved-20261203.md",
        ),
        "queue": (
            "research-roadmap.yaml",
            "openspec/change-proposals/research-roadmap-v824-queue-preserved-20261203.yaml",
        ),
    }[kind]
    archive = tmp_path / preserved
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text("original V824")
    reference = dict(path=str(tmp_path / original), sha256=e.ref(archive)["sha256"])
    Path(reference["path"]).write_text("successor V825")
    monkeypatch.setattr(e.contract, "ROOT", tmp_path)
    assert e.resolve(reference, []) == archive
    private = tmp_path / "private.md"
    private.write_text("changed private bytes")
    with pytest.raises(ValueError, match="input_drift"):
        e.resolve(dict(reference, path=str(private)), [])
    archive.write_text("changed archive")
    with pytest.raises(ValueError, match="input_drift"):
        e.resolve(reference, [])
    archive.unlink()
    with pytest.raises(ValueError, match="input_drift"):
        e.resolve(reference, [])
