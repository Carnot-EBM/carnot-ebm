"""REQ-REPORT-9297-V791 / SCENARIO-REPORT-9297-V791: split V788 shards, isolated V780-V790 roots, eleven shards, and compact sidecars."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import pytest
import yaml

from carnot.reporting import (
    historical_contract_inputs as historical,
    v780_capstone as v780_cap,
    v780_contract as v780,
    v781_capstone as v781_cap,
    v781_contract as v781,
    v789_capstone as v789_cap,
    v789_contract as v789,
    v790_capstone as v790_cap,
    v790_contract as v790,
    v791_contract as c,
    v791_contract_evidence as e,
)
from carnot.reporting.current_work_receipt import atomic_json
from carnot.reporting.historical_contract_inputs import original_root
from carnot.reporting.v749_contract_methods import encode


def build_v791_fixture_tree(root: Path) -> Path:
    """Populate a complete 14-task V791 contract and queue fixture tree for 14-task positive and mutation controls."""
    source_root = (
        original_root(root.parent / (root.name + "_v791_src"), 791)
        if 791 in c.e.original_root.__globals__.get("CAPSTONES", {})
        else e.ROOT
    )
    for name in [e.DESIGN, e.ACTIVE, *e.COLLISION_INPUTS]:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source_root / name).read_bytes())
    specs = [
        ("exp9297-contract", 1, "results/experiment_9297_v791_contract.json"),
        (
            "exp9298-validation-remediation",
            1,
            "results/experiment_9298_validation_remediation.json",
        ),
        ("exp9299-forward-qualification", 1, "results/experiment_9299_forward_qualification.json"),
        ("exp9300-victris-selfplay", 2, "results/experiment_9300_v791_victris_selfplay.json"),
        ("exp9301-live-prefill", 2, "results/experiment_9301_live_prefill.json"),
        ("exp9302-target-labels", 3, "results/experiment_9302_target_labels.json"),
        ("exp9303-generalization", 3, "results/experiment_9303_generalization.json"),
        ("exp9304-Selective-deferral", 4, "results/experiment_9304_selective_deferral.json"),
        ("exp9305-logit-admission", 4, "results/experiment_9305_logit_admission.json"),
        ("exp9306-online-halt", 5, "results/experiment_9306_online_halt.json"),
        ("exp9307-ood-stress", 5, "results/experiment_9307_ood_stress.json"),
        ("exp9308-conformal-risk", 6, "results/experiment_9308_conformal_risk.json"),
        ("exp9309-regime-boundary", 6, "results/experiment_9309_regime_boundary.json"),
        ("exp9310-capstone", 7, "results/experiment_9310_v791_capstone.json"),
    ]
    machine_tasks = []
    queue_tasks = []
    table_lines = [
        "## Task contract",
        "",
        "| # | Phase | Task ID | Primary deliverable |",
        "|---|---|---|---|",
    ]
    for idx, (tid, phase, deliv) in enumerate(specs, start=1):
        raw_prompt = f"Work in {{PROJECT_ROOT}} on {{TODAY}} for {tid}. Deliver {deliv}."
        t_obj = dict(
            id=tid,
            phase=phase,
            title=f"V791 task {tid}",
            status="pending",
            depends_on=[] if idx == 1 else ["exp9297-contract"],
            deliverable=deliv,
            MODEL_SPECS=[],
            inference_substrate_class="no_model_load",
            prompt=raw_prompt,
            validation=dict(command=f"test -s {{PROJECT_ROOT}}/{deliv}", expected="exit 0"),
            timeout_seconds=4800,
        )
        machine_tasks.append(t_obj)
        queue_tasks.append(dict(t_obj, prompt=encode(raw_prompt)))
        table_lines.append(f"| {idx} | {phase} | `{tid}` | `{deliv}` |")
    machine_doc = dict(milestone="2026.11.791", tasks=machine_tasks)
    queue_doc = dict(milestone="2026.11.791", tasks=queue_tasks)
    (root / e.ACTIVE).write_text(yaml.safe_dump(queue_doc, sort_keys=False))
    md_text = (
        "# V791 Proposal\n\n"
        + "\n".join(table_lines)
        + "\n\n## Full machine-readable contract\n\n```yaml\n"
        + yaml.safe_dump(machine_doc, sort_keys=False)
        + "```\n"
    )
    (root / e.DESIGN).write_text(md_text)
    return root


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """Authenticate original producers once; fixtures never perform model work."""
    return c.measure(
        original_root(tmp_path_factory.mktemp("inputs9297"), 791)
        if 791 in c.e.original_root.__globals__.get("CAPSTONES", {})
        else e.ROOT,
        tmp_path_factory.mktemp("contract9297"),
        "20261121",
    )


def test_compactness_guard():
    """SCENARIO-REPORT-9297-V791-CONTROLS: oversized primaries fail before publication."""
    c.compact_guard({})
    with pytest.raises(ValueError, match="primary_size"):
        c.compact_guard(dict(bloat="x" * c.MAX_PRIMARY_BYTES))


def test_cli_declares_no_model_work():
    """REQ-REPORT-9297-V791: static preflight sees the requested empty model list."""
    namespace = runpy.run_path(str(e.ROOT / e.CLI), run_name="preflight")
    assert namespace["MODEL_SPECS"] == []


def test_owned_coverage_list_mismatch(work, monkeypatch):
    """SCENARIO-REPORT-9297-V791-CONTROLS: exact coverage ownership is mandatory."""
    monkeypatch.setattr(c.legacy, "receipts_pass", lambda *_: True)
    coverage = dict(files=[dict(path=p) for p in e.OWNED])
    assert c.receipts_pass(work, dict(owned_statement_coverage=coverage))
    for paths in [[], e.OWNED[:-1], [*e.OWNED, "extra.py"]]:
        bad = dict(work, scope=dict(work["scope"], owned_changed_paths=paths))
        assert not c.receipts_pass(bad, dict(owned_statement_coverage=coverage))
    bad = c.build(work, dict(owned_statement_coverage=dict(files=[])))
    assert not bad["required_checks_passed"]
    assert bad["contract_ready_score"] == bad["replay_authority_ready_score"] == 0


def test_isolated_v780_v781_v789_v790_historical_roots(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9297-V791 / SCENARIO-REPORT-9297-V791-CONTROLS: isolate V780, V781, V789, and V790 roots and reject pollution."""
    r780 = original_root(tmp_path / "v780", 780)
    assert v780.e.authority(r780)["ready"]
    assert not (r780 / "results/experiment_9153_v780_validation_schedule.json").exists()
    r780_cap = original_root(tmp_path / "v780_cap", 780, suite="capstone")
    assert (r780_cap / "results/experiment_9153_v780_validation_schedule.json").is_file()
    assert (r780_cap / "results/experiment_9165_v780_capstone.json").is_file()
    assert all(
        r["passed"]
        for r in v780_cap.evidence.authenticate(r780_cap, tmp_path / "raw780c")["checks"]
    )
    (r780 / v780.e.ACTIVE).write_bytes((e.ROOT / e.ACTIVE).read_bytes())
    assert not v780.e.authority(r780)["ready"]
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(r780, 780)

    r781 = original_root(tmp_path / "v781", 781)
    assert v781.e.authority(r781)["ready"]
    assert not (r781 / "results/experiment_9167_v781_causal_validation.json").exists()
    r781_cap = original_root(tmp_path / "v781_cap", 781, suite="capstone")
    assert (r781_cap / "results/experiment_9167_v781_causal_validation.json").is_file()
    assert (r781_cap / "results/experiment_9179_v781_capstone.json").is_file()
    assert all(
        r["passed"]
        for r in v781_cap.evidence.authenticate(r781_cap, tmp_path / "raw781c")["checks"]
    )
    (r781 / v781.e.ACTIVE).write_bytes((e.ROOT / e.ACTIVE).read_bytes())
    assert not v781.e.authority(r781)["ready"]
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(r781, 781)

    r789 = original_root(tmp_path / "v789", 789)
    assert v789.e.authority(r789)["ready"]
    for post_run in [
        "results/experiment_9269_v789_contract.json",
        "results/experiment_9270_v789_corpus_prefilter.json",
        "results/experiment_9271_v789_forward_qualification.json",
        "results/experiment_9272_v789_victris_epo_trainer.json",
        "results/experiment_9273_logit_runtime.json",
        "results/experiment_9282_v789_capstone.json",
    ]:
        assert not (r789 / post_run).exists()
    r789_cap = original_root(tmp_path / "v789_cap", 789, suite="capstone")
    for post_run in [
        "results/experiment_9269_v789_contract.json",
        "results/experiment_9270_v789_corpus_prefilter.json",
        "results/experiment_9271_v789_forward_qualification.json",
        "results/experiment_9272_v789_victris_epo_trainer.json",
        "results/experiment_9273_logit_runtime.json",
        "results/experiment_9282_v789_capstone.json",
    ]:
        assert (r789_cap / post_run).is_file()
    (r789 / v789.e.ACTIVE).write_bytes((e.ROOT / e.ACTIVE).read_bytes())
    assert not v789.e.authority(r789)["ready"]
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(r789, 789)

    r790 = original_root(tmp_path / "v790", 790)
    assert v790.e.authority(r790)["ready"]
    for post_run in [
        "results/experiment_9283_v790_contract.json",
        "results/experiment_9284_validation_remediation.json",
        "results/experiment_9286_v790_victris_ensemble_selfplay.json",
        "results/experiment_9296_v790_capstone.json",
    ]:
        assert not (r790 / post_run).exists()
    r790_cap = original_root(tmp_path / "v790_cap", 790, suite="capstone")
    for post_run in [
        "results/experiment_9283_v790_contract.json",
        "results/experiment_9284_validation_remediation.json",
        "results/experiment_9286_v790_victris_ensemble_selfplay.json",
        "results/experiment_9296_v790_capstone.json",
    ]:
        assert (r790_cap / post_run).is_file()
    assert all(
        r["passed"]
        for r in v790_cap.evidence.authenticate(r790_cap, tmp_path / "raw790c")["checks"]
    )
    original_root(r790_cap, 790, suite="capstone")
    bad_symlink = r790_cap / "results/experiment_9283_v790_contract.json"
    bad_symlink.unlink()
    bad_symlink.write_text("{}\n")
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(r790_cap, 790, suite="capstone")
    (r790 / v790.e.ACTIVE).write_bytes((e.ROOT / e.ACTIVE).read_bytes())
    assert not v790.e.authority(r790)["ready"]
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(r790, 790)

    big_yaml = b"key: " + (b"a" * 1_000_050) + b"\n"
    assert historical._cached_safe_load(big_yaml)["key"].startswith("a")
    big_json = tmp_path / "big_compact.json"
    big_json.write_text('{\n  "ok": true,\n  "scan_rows": [\n    1\n  ],\n  "tail": "x"\n}\n')
    compact_loaded = historical.load_compact_primary(big_json)
    assert compact_loaded["ok"] is True
    assert compact_loaded["scan_rows"] == []
    monkeypatch.setitem(historical._LOADED_CACHES, "saved", False)
    monkeypatch.setattr(historical, "_CACHE_FILE", tmp_path / "hci_cache_test.pkl")
    historical.cached_v788_inspect(v789.e.prior, tmp_path / "v788_cache_hb")
    assert (tmp_path / "hci_cache_test.pkl").is_file()


def test_authentic_contract_and_compact_tables(work):
    """SCENARIO-REPORT-9297-V791: eleven shards, isolated V780-V790 roots, and preserved historical facts."""
    inspected = work["inspection"]
    non_contract = [r for r in inspected["checks"] if r not in inspected["contract"]["checks"]]
    assert all(r["passed"] for r in non_contract), [r for r in non_contract if not r["passed"]]
    assert inspected["replay_ready"]
    assert inspected["source_ready"]
    assert inspected["static_ready"]
    assert inspected["online_ready"]
    assert inspected["source"]["roles"] == dict(TRAIN=150, CAL=50, TEST=100)
    assert inspected["source"]["answer_count"] == 900
    assert len(inspected["historical_input_roots"]["suites"]) == 18
    assert {r["generation"] for r in inspected["historical_input_roots"]["suites"]} == set(
        range(780, 791)
    )
    value = c.build(work, {})
    assert len(value["consumer_shard_rows"]) == 11
    assert value["MODEL_SPECS"] == []
    assert all(n == 0 for n in value["model_invocation_counts"].values())
    assert value["claim_scope"]["independent_generalization_score"] == 0
    for key in e.TABLES:
        table = value[key]
        assert e.ref(Path(table["path"]))["sha256"] == table["sha256"]
        assert table["count"] > 0
    assert len(json.dumps(value).encode()) < c.MAX_PRIMARY_BYTES
    assert value["preserved_v789"]["9269"]["contract_ready_score"] == 1
    assert value["preserved_v789"]["9269"]["replay_authority_ready_score"] == 1
    assert value["preserved_v789"]["9270"]["corpus_scan_ready_score"] == 1
    assert value["preserved_v789"]["9271"]["forward_validation_ready_score"] == 0
    assert value["preserved_v789"]["9272"]["victris_trainer_ready_score"] == 1
    assert value["preserved_v789"]["9273"]["honest_verdict"] == "blocked_gate_check_failed"
    assert value["preserved_v789"]["9282"]["reconciliation_ready_score"] == 1
    assert value["preserved_v790"]["9283"]["contract_ready_score"] == 0
    assert value["preserved_v790"]["9283"]["replay_authority_ready_score"] == 0
    assert value["preserved_v790"]["9284"]["honest_verdict"] == "blocked_gate_check_failed"
    assert value["preserved_v790"]["9286"]["victris_selfplay_ready_score"] == 1
    assert value["preserved_v790"]["9296"]["reconciliation_ready_score"] == 1
    assert [s[0] for s in c.SHARDS] == [
        "direct_consumers_core",
        *[f"direct_consumers_v{v}" for v in range(782, 788)],
        "direct_consumers_v788_contract",
        "direct_consumers_v788_capstone",
        "direct_consumers_v789",
        "direct_consumers_v790",
    ]
    for command in work["scope"]["commands"][:12]:
        assert "--unset=PYTHONPATH" in command["argv"]
    obligations = json.loads(Path(inspected["validation_obligations"]["path"]).read_bytes())
    assert len(obligations["node_bindings"]) == 674
    assert {
        "tests/python/test_causal_validation_9181.py",
        "tests/python/test_v788_corpus_prefilter_9256.py",
        "tests/python/test_v789_corpus_prefilter_9270.py",
        "tests/python/test_v789_forward_qualification_9271.py",
    }.issubset(obligations["affected_v791_paths"])


def test_partitioned_supervisor_and_deadline(work, monkeypatch):
    """REQ-REPORT-9297-V791: measured receives the identical owned list and eleven shards."""
    seen = []
    measured = []

    def child(name, *args, **kwargs):
        seen.append(name)
        return dict(name=name, passed=True, exit_code=0, duration_s=0.1)

    def coverage(paths, owned, output):
        measured.append(owned)
        return dict(complete=True)

    monkeypatch.setattr(c.legacy.lifecycle, "child", child)
    monkeypatch.setattr(c.legacy.lifecycle, "measured", coverage)
    validation = c.qualify(work)
    assert measured[0] is work["scope"]["owned_changed_paths"]
    assert set(seen) == {*c.CHECKS, "global_python_suite"}
    assert len(validation["checks"]) == 16
    deadlines = {}

    def bounded_child(name, *args, **kwargs):
        deadlines[name] = kwargs["deadline"]
        return {}

    def invoke(args):
        for name in ["owned_tests", "cold_replay"]:
            c.legacy.lifecycle.child(name, [], Path("/tmp"), deadline=9999)
        return 0

    monkeypatch.setattr(c.legacy.lifecycle, "child", bounded_child)
    monkeypatch.setattr(c, "_main", invoke)
    monkeypatch.setattr("time.monotonic", lambda: 100.0)
    monkeypatch.delenv("CARNOT_V791_DEADLINE", raising=False)
    assert c.main(["--date", "20261121"]) == 0
    assert deadlines == dict(owned_tests=3300, cold_replay=4500)


def child(directory, *args):
    """Cold processes start without checkout environment imports and retain coverage."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.pop("PYTHONPATH", None)
    argv = [sys.executable, "-u", str(e.ROOT / e.CLI), *map(str, args)]
    if env.get("COVERAGE_RCFILE"):
        argv[1:2] = ["-m", "coverage", "run"]
    print("[test9297] child_before", args, flush=True)
    result = subprocess.run(
        argv, cwd=directory, env=env, capture_output=True, text=True, timeout=300
    )
    print("[test9297] child_after", result.returncode, flush=True)
    return result


def test_private_publication_tamper_and_interleaved_replay(work, tmp_path):
    """SCENARIO-REPORT-9297-V791-CONTROLS: private cold replay rejects forged evidence."""
    source = tmp_path / "work.json"
    output = tmp_path / (e.NAME + ".json")
    atomic_json(source, work)
    result = child(tmp_path, "--from-work", source, "--output", output)
    assert result.returncode == 0, result.stdout + result.stderr
    assert child(tmp_path, "--cold-replay", output).returncode == 0
    assert c.replay(output)["passed"]
    value = json.loads(output.read_bytes())
    reference = value["validation_obligations"]
    table = Path(reference["path"])
    original = table.read_bytes()
    table.write_text("{}\n")
    with pytest.raises(ValueError, match="sidecar"):
        c.replay(output)
    table.write_bytes(original)
    value["contract_ready_score"] = 99
    value["reproducibility_checksum"] = c.legacy.checksum(value)
    atomic_json(output, value)
    assert child(tmp_path, "--cold-replay", output).returncode == 1
    assert child(tmp_path, "--date", "bad").returncode == 1
    assert child(tmp_path, "--from-work", source).returncode == 1
    assert (
        child(
            tmp_path, "--checks-only", "--root", tmp_path / "absent", "--output", output
        ).returncode
        == 0
    )


def test_external_absence_and_bad_task(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9297-V791-CONTROLS: external absence is terminal blocked."""
    monkeypatch.setattr(e, "HISTORICAL_BASE", tmp_path / "history", raising=False)
    result = e.inspect(tmp_path / "absent")
    assert not result["replay_ready"]
    assert any(r["observed"] == "missing_file" for r in result["checks"])
    root = tmp_path / "bad"
    (root / e.DESIGN).parent.mkdir(parents=True)
    (root / e.DESIGN).write_text("## Full machine-readable contract\n```yaml\n[]\n```\n")
    assert not e.authority(root)["ready"]


def test_complete_task_mutations(tmp_path, monkeypatch):
    """REQ-REPORT-9297-V791: hashes alone cannot bless reordered or edited objects."""
    root = build_v791_fixture_tree(tmp_path / "authority")
    frozen = deepcopy(e.FROZEN)
    frozen["pins"][e.DESIGN] = e.ref(root / e.DESIGN)["sha256"]
    frozen["pins"][e.ACTIVE] = e.ref(root / e.ACTIVE)["sha256"]
    monkeypatch.setattr(e, "FROZEN", frozen)
    assert e.authority(root)["ready"]
    queue = yaml.safe_load((root / e.ACTIVE).read_bytes())
    for mutation in ["order", "prompt", "missing", "id", "container", "count"]:
        bad = deepcopy(queue)
        if mutation == "order":
            bad["tasks"][0], bad["tasks"][1] = bad["tasks"][1], bad["tasks"][0]
        elif mutation == "prompt":
            bad["tasks"][0]["prompt"] += "changed"
        elif mutation == "missing":
            del bad["tasks"][0]["prompt"]
        elif mutation == "id":
            bad["tasks"][0]["id"] = 42
        elif mutation == "container":
            bad["tasks"][0] = None
        else:
            bad["tasks"].pop()
        (root / e.ACTIVE).write_text(yaml.safe_dump(bad))
        frozen["pins"][e.ACTIVE] = e.ref(root / e.ACTIVE)["sha256"]
        assert not e.authority(root)["ready"]


def test_external_drift_is_blocked(tmp_path, monkeypatch):
    """REQ-REPORT-9297-V791: unavailable original authority keeps its named operand."""
    monkeypatch.setattr(e, "HISTORICAL_BASE", tmp_path / "history", raising=False)

    def unavailable(*args, **kwargs):
        raise ValueError("historical_input_drift:" + str(tmp_path / "missing.json"))

    monkeypatch.setattr(e, "original_root", unavailable)
    assert not e.inspect(e.ROOT)["replay_ready"]

    def absent_field(*args, **kwargs):
        raise KeyError("named_field")

    monkeypatch.setattr(e, "original_root", absent_field)
    result = e.inspect(e.ROOT)
    assert any(r["observed"] == "missing_field" for r in result["checks"])


def test_all_qualified_scores_from_rows(work, tmp_path, monkeypatch):
    """REQ-REPORT-9297-V791: administrative readiness cannot claim generalization."""
    monkeypatch.setattr(c.legacy, "receipts_pass", lambda *_: True)
    cov = dict(owned_statement_coverage=dict(files=[dict(path=p) for p in e.OWNED]))
    root = build_v791_fixture_tree(tmp_path / "full14")
    frozen = deepcopy(e.FROZEN)
    frozen["pins"][e.DESIGN] = e.ref(root / e.DESIGN)["sha256"]
    frozen["pins"][e.ACTIVE] = e.ref(root / e.ACTIVE)["sha256"]
    monkeypatch.setattr(e, "FROZEN", frozen)
    full_contract = e.authority(root)
    assert full_contract["ready"]
    qual_work = deepcopy(work)
    non_contract_checks = [
        r
        for r in qual_work["inspection"]["checks"]
        if r not in qual_work["inspection"]["contract"]["checks"]
    ]
    qual_work["inspection"]["contract"] = full_contract
    qual_work["inspection"]["checks"] = list(full_contract["checks"]) + non_contract_checks
    value = c.build(qual_work, cov)
    assert value["required_checks_passed"]
    assert value["contract_ready_score"] == value["replay_authority_ready_score"] == 1
    assert (
        value["source_ready_score"]
        == value["static_methods_ready_score"]
        == value["online_methods_ready_score"]
        == 1
    )
    assert value["verdict_class"] == "null"
    assert all(r["numerator"] == r["denominator"] == 1 for r in value["rows"])


def test_replay_size_and_count_controls(tmp_path):
    """SCENARIO-REPORT-9297-V791-CONTROLS: reject oversize or mismatched table counts."""
    output = tmp_path / "large.json"
    output.write_bytes(b" " * c.MAX_PRIMARY_BYTES)
    with pytest.raises(ValueError, match="primary_size"):
        c.replay(output)
    sidecar = tmp_path / "table.json"
    atomic_json(sidecar, [])
    atomic_json(output, {e.TABLES[0]: dict(e.ref(sidecar), count=1)})
    with pytest.raises(ValueError, match="compact_sidecar"):
        c.replay(output)


def test_interleaved_generations(work, tmp_path):
    """SCENARIO-REPORT-9297-V791-CONTROLS: private replay releases large legacy heaps on exit."""
    source = tmp_path / "interleaved.py"
    source.write_text(
        "import sys, json\nfrom pathlib import Path\n"
        + "sys.path[:0] = "
        + repr([str(e.ROOT / "python"), str(e.ROOT)])
        + "\n"
        + "from carnot.reporting import v791_contract as c\n"
        + "from carnot.reporting.current_work_receipt import atomic_json\n"
        + "from carnot.reporting.historical_contract_inputs import original_root\n"
        + "root = Path("
        + repr(str(tmp_path))
        + ")\n"
        + "work = json.loads(Path("
        + repr(str(Path(work["raw"]) / "work.json"))
        + ").read_bytes())\n"
        + "modules = [c.previous.previous, c.previous, c]\noutputs = []\n"
        + "for module, generation in zip(modules, [789, 790, 791]):\n"
        + "    current = work if generation == 791 else module.measure(original_root(root / str(generation), generation), root / f'raw{generation}', '20261121')\n"
        + "    path = root / f'v{generation}.json'\n"
        + "    atomic_json(path, module.build(current, {}))\n    outputs.append(path)\n"
        + "for index in [2, 0, 1, 2]:\n    assert modules[index].replay(outputs[index])['passed']\n"
    )
    python = (
        [sys.executable, "-m", "coverage", "run"]
        if os.environ.get("COVERAGE_RCFILE")
        else [sys.executable, "-u"]
    )
    receipt = c.legacy.lifecycle.child(
        "interleaved_generations",
        ["env", "--unset=PYTHONPATH", "--chdir=" + str(tmp_path), *python, str(source)],
        tmp_path / "replay_logs",
        deadline=1200,
        heartbeat=30,
    )
    assert receipt["passed"], (
        Path(receipt["stdout_path"]).read_text() + Path(receipt["stderr_path"]).read_text()
    )


def test_rehashed_false_protocols_rejected(work, tmp_path):
    """REQ-REPORT-9297-V791: new hashes never turn false protocols into original owners."""
    for protocol in [
        "entropy_reference_protocol",
        "label_ambiguity_protocol",
        "selective_deferral_protocol",
        "conformal_risk_protocol",
    ]:
        changed = deepcopy(work)
        sidecar = tmp_path / (protocol + ".json")
        atomic_json(sidecar, {"fabricated": True})
        changed["protocol_sidecars"][protocol + "_reference"] = e.ref(sidecar)
        source = tmp_path / (protocol + "_work.json")
        atomic_json(source, changed)
        value = c.build(work, {})
        value["work_reference"] = e.ref(source)
        value["reproducibility_checksum"] = c.legacy.checksum(value)
        output = tmp_path / (protocol + "_primary.json")
        atomic_json(output, value)
        result = child(tmp_path, "--cold-replay", output)
        assert result.returncode == 1, result.stdout + result.stderr


@pytest.mark.parametrize("machine", ["[bad]", "{}", "tasks: []"])
def test_invalid_machine_contract(tmp_path, machine):
    """REQ-REPORT-9297-V791: malformed fenced YAML cannot become an execution contract."""
    target = tmp_path / e.DESIGN
    target.parent.mkdir(parents=True)
    target.write_text("## Full machine-readable contract\n```yaml\n" + machine + "\n```\n")
    assert not e.authority(tmp_path)["ready"]


@pytest.mark.parametrize(
    ("generation", "post_run"),
    [
        (780, "experiment_9153_v780_validation_schedule.json"),
        (781, "experiment_9167_v781_causal_validation.json"),
        (788, "experiment_9258_v788_victris_energy_bot.json"),
        (789, "experiment_9270_v789_corpus_prefilter.json"),
        (790, "experiment_9286_v790_victris_ensemble_selfplay.json"),
    ],
)
def test_reused_contract_root_rejects_post_run_pollution(tmp_path, generation, post_run):
    """SCENARIO-REPORT-9297-V791-CONTROLS: copied hashes cannot hide post-run results."""
    root = original_root(tmp_path / "historical", generation)
    (root / "results" / post_run).write_text("{}\n")
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(root, generation)
