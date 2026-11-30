"""REQ-REPORT-9591-V812 / SCENARIO-REPORT-9591-V812: LPT-scheduled 48-shard contract + 2 split owned shards (max_workers=12: 4 parallel_coverage + 34 parallel_no_trace; 12 serial_no_trace Victris), pre-flight 100% CLI coverage gate, isolated V780-V811 roots, and compact sidecars."""

from copy import deepcopy
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

import pytest
import yaml

from carnot.reporting import (
    historical_contract_inputs as historical,
    v788_contract as replay_owner,
    v780_capstone as v780_cap,
    v780_contract as v780,
    v781_capstone as v781_cap,
    v781_contract as v781,
    v783_contract_evidence as v783_e,
    v789_capstone as v789_cap,
    v789_contract as v789,
    v790_capstone as v790_cap,
    v790_contract as v790,
    v791_contract as v791,
    v792_contract as v792,
    v793_contract as v793,
    v805_capstone as v805_cap,
    v805_contract as v805,
    v806_capstone as v806_cap,
    v806_contract as v806,
    v807_capstone as v807_cap,
    v807_contract as v807,
    v808_capstone as v808_cap,
    v808_contract as v808,
    v809_capstone as v809_cap,
    v809_contract as v809,
    v810_capstone as v810_cap,
    v810_contract as v810,
    v811_capstone as v811_cap,
    v811_contract as v811,
    v812_contract as c,
    v812_contract_evidence as e,
)
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.historical_contract_inputs import original_root
from carnot.reporting.v749_contract_methods import encode


def build_v812_fixture_tree(root: Path) -> Path:
    """Populate a complete 14-task V812 contract and queue fixture tree for 14-task positive and mutation controls."""
    source_root = (
        original_root(root.parent / (root.name + "_v812_src"), 812)
        if 812 in c.e.original_root.__globals__.get("CAPSTONES", {})
        else e.ROOT
    )
    for name in [e.DESIGN, e.ACTIVE, *e.COLLISION_INPUTS]:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((source_root / name).read_bytes())
    specs = [
        ("exp9591-contract", 1, "results/experiment_9591_v812_contract.json"),
        (
            "exp9592-union-remediation",
            1,
            "results/experiment_9592_v812_union_remediation.json",
        ),
        (
            "exp9593-forward-qualification",
            1,
            "results/experiment_9593_v812_forward_qualification.json",
        ),
        (
            "exp9594-victris-conformal-regret-blackwell",
            1,
            "results/experiment_9594_v812_victris_conformal_regret_blackwell.json",
        ),
        ("exp9595-logit-runtime", 2, "results/experiment_9595_v812_logit_runtime.json"),
        ("exp9596-logits-a", 2, "results/experiment_9596_v812_logits_a.json"),
        ("exp9597-logits-b", 2, "results/experiment_9597_v812_logits_b.json"),
        ("exp9598-logits-c", 2, "results/experiment_9598_v812_logits_c.json"),
        ("exp9599-logit-admission", 2, "results/experiment_9599_v812_logit_admission.json"),
        ("exp9600-static-energy", 3, "results/experiment_9600_v812_static_energy.json"),
        ("exp9601-delayed-learning", 3, "results/experiment_9601_v812_delayed_learning.json"),
        ("exp9602-decision-audit", 3, "results/experiment_9602_v812_decision_audit.json"),
        ("exp9603-complete-cost", 4, "results/experiment_9603_v812_complete_cost.json"),
        ("exp9604-capstone", 4, "results/experiment_9604_v812_capstone.json"),
    ]
    machine_tasks = []
    queue_tasks = []
    table_lines = [
        "## Task contract",
        "",
        "| Order | Phase | Task ID | Deliverable |",
        "|---|---|---|---|",
    ]
    for idx, (tid, phase, deliv) in enumerate(specs, start=1):
        raw_prompt = f"Work in {{PROJECT_ROOT}} on {{TODAY}} for {tid}. Deliver {deliv}."
        t_obj = dict(
            id=tid,
            phase=phase,
            title=f"V812 task {tid}",
            status="pending",
            depends_on=[] if idx == 1 else ["exp9591-contract"],
            deliverable=deliv,
            MODEL_SPECS=[],
            inference_substrate_class="no_model_load",
            prompt=raw_prompt,
            validation=dict(command=f"test -s {{PROJECT_ROOT}}/{deliv}", expected="exit 0"),
            timeout_seconds=4800,
        )
        machine_tasks.append(t_obj)
        queue_tasks.append(dict(t_obj, prompt=encode(raw_prompt)))
        table_lines.append(f"| {idx} | {phase} | {tid} | {deliv} |")
    machine_doc = dict(milestone="2026.11.812", tasks=machine_tasks)
    queue_doc = dict(milestone="2026.11.812", tasks=queue_tasks)
    (root / e.ACTIVE).write_text(yaml.safe_dump(queue_doc, sort_keys=False))
    md_text = (
        "# V812 Proposal\n\n"
        + "\n".join(table_lines)
        + "\n\n## Full machine-readable contract\n\n```yaml\n"
        + yaml.safe_dump(machine_doc, sort_keys=False)
        + "```\n"
    )
    (root / e.DESIGN).write_text(md_text)
    return root


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    """Release historical parser heaps on child exit without relaxing the RSS guard."""
    raw = tmp_path_factory.mktemp("contract9591")
    inputs = (
        original_root(tmp_path_factory.mktemp("inputs9591"), 812)
        if 812 in c.e.original_root.__globals__.get("CAPSTONES", {})
        else e.ROOT
    )
    source = raw / "measure_fixture.py"
    source.write_text(
        "import sys\nfrom pathlib import Path\n"
        + "sys.path[:0] = "
        + repr([str(e.ROOT / "python"), str(e.ROOT)])
        + "\nfrom carnot.reporting import v812_contract as c\n"
        + f"c.measure(Path({str(inputs)!r}), Path({str(raw)!r}), '20261130')\n"
    )
    python = [sys.executable, "-u"]
    if os.environ.get("COVERAGE_RCFILE"):
        python = [sys.executable, "-m", "coverage", "run"]
    receipt = c.legacy.lifecycle.child(
        "measure_fixture",
        [
            "env",
            "--unset=PYTHONPATH",
            "COVERAGE_FILE=" + str(raw / ".coverage.fixture"),
            *python,
            str(source),
        ],
        raw / "fixture_logs",
        deadline=600,
        heartbeat=30,
    )
    assert receipt["passed"], Path(receipt["stderr_path"]).read_text()
    if os.environ.get("COVERAGE_FILE"):
        coverage = Path(os.environ["COVERAGE_FILE"])
        for shard in raw.glob(".coverage.fixture*"):
            (coverage.parent / shard.name).write_bytes(shard.read_bytes())
    return json.loads((raw / "work.json").read_bytes())


def child(directory, *args):
    """Cold processes start without checkout environment imports and retain coverage."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.pop("PYTHONPATH", None)
    argv = [
        "env",
        "--unset=PYTHONPATH",
        sys.executable,
        "-u",
        str(e.ROOT / e.CLI),
        *map(str, args),
    ]
    if env.get("COVERAGE_RCFILE"):
        argv[3:4] = ["-m", "coverage", "run"]
    print("[test9591] child_before", args, flush=True)
    result = subprocess.run(
        argv, cwd=directory, env=env, capture_output=True, text=True, timeout=300
    )
    print("[test9591] child_after", result.returncode, flush=True)
    return result


def test_cli_full_statement_coverage_preflight(tmp_path):
    """REQ-REPORT-9591-V812 / SCENARIO-REPORT-9591-V812-CONTROLS: fast (<15s) pre-flight 100.0 percent CLI statement coverage gate."""
    started = time.monotonic()
    rc = tmp_path / "cli_coverage.ini"
    rc.write_text(
        "[run]\nparallel = true\npatch = subprocess\ninclude =\n    "
        + str(e.ROOT / e.CLI)
        + "\n[report]\nexclude_lines =\n"
    )
    cov_base = tmp_path / ".coverage.cli_preflight"
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        COVERAGE_FILE=str(cov_base),
        COVERAGE_RCFILE=str(rc),
    )
    env.pop("PYTHONPATH", None)
    argv = [
        "env",
        "--unset=PYTHONPATH",
        sys.executable,
        "-m",
        "coverage",
        "run",
        str(e.ROOT / e.CLI),
        "--date",
        "bad",
    ]
    print("[test9591] cli_preflight_before", flush=True)
    result = subprocess.run(argv, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 1
    shards = sorted(tmp_path.glob(".coverage.cli_preflight*"))
    assert shards
    report = c.legacy.lifecycle.measured(shards, [e.CLI], tmp_path / "cli_cov_report")
    assert report["complete"] is True
    assert report["percent"] == 100.0
    assert len(report["files"]) == 1
    cli_row = report["files"][0]
    assert cli_row["path"] == e.CLI
    assert cli_row["missing"] == []
    assert cli_row["excluded"] == []
    assert cli_row["statements"] == 11
    assert time.monotonic() - started < 15
    print("[test9591] cli_preflight_after", flush=True)
    if os.environ.get("COVERAGE_RCFILE"):
        assert child(tmp_path, "--date", "bad").returncode == 1


def test_yaml_cache_lru_bound_and_mutation_isolation(monkeypatch):
    """SCENARIO-REPORT-9591-V812-CONTROLS: bytes-only >= 1MB LRU cap of 2 and defensive deepcopy."""
    monkeypatch.setattr(historical, "_YAML_CACHE", {})
    small_bytes = b"tasks:\n- id: exp9255\n  pad: " + (b"x" * 200_000) + b"\n"
    parsed_small = historical._cached_safe_load(small_bytes)
    assert len(historical._YAML_CACHE) == 0
    parsed_small["tasks"][0]["id"] = 9255
    assert historical._cached_safe_load(small_bytes)["tasks"][0]["id"] == "exp9255"

    big_1 = b"tasks:\n- id: first\n  pad: " + (b"a" * 1_000_050) + b"\n"
    big_2 = b"tasks:\n- id: second\n  pad: " + (b"b" * 1_000_050) + b"\n"
    big_3 = b"tasks:\n- id: third\n  pad: " + (b"c" * 1_000_050) + b"\n"
    p1 = historical._cached_safe_load(big_1)
    p1["tasks"][0]["id"] = 9999
    assert historical._cached_safe_load(big_1)["tasks"][0]["id"] == "first"
    assert len(historical._YAML_CACHE) == 1
    historical._cached_safe_load(big_2)
    assert len(historical._YAML_CACHE) == 2
    historical._cached_safe_load(big_1)
    historical._cached_safe_load(big_3)
    assert len(historical._YAML_CACHE) == 2
    assert historical.hashlib.sha256(big_2).hexdigest() not in historical._YAML_CACHE
    historical._cached_safe_load(big_2.decode())
    assert len(historical._YAML_CACHE) == 2


def test_historical_import_preserves_private_serialization_cache(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9591-V812-CONTROLS: root caching preserves authenticated small caches."""
    from carnot import reporting

    payload = dict(affected_v789_paths=["private.py"], required_by=["exp9591"])
    digest = canonical_hash(payload)
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    hit = (digest, data, "sha256:" + historical.hashlib.sha256(data).hexdigest())
    key = tuple((key, json.dumps(payload[key], separators=(",", ":"))) for key in sorted(payload))
    cache = tmp_path / "cache.pkl"
    cache.write_bytes(historical.pickle.dumps({key: hit}))
    monkeypatch.setattr(reporting, "_VO_FILE", cache)
    monkeypatch.setattr(reporting, "_VO_CACHE", {})
    assert reporting._vo_hit(payload) == hit
    output = tmp_path / "cached.json"
    reporting._fast_atomic_json(output, payload)
    assert output.read_bytes() == data
    assert historical._digest(output) == hit[2]


def test_compactness_guard():
    """SCENARIO-REPORT-9591-V812-CONTROLS: oversized primaries fail before publication."""
    c.compact_guard({})
    with pytest.raises(ValueError, match="primary_size"):
        c.compact_guard(dict(bloat="x" * c.MAX_PRIMARY_BYTES))


def test_binding_restores_all_predecessor_partitions():
    """SCENARIO-REPORT-9591-V812-CONTROLS: nested bindings restore original partition owners."""
    original_788 = v811.verify_v788_contract_partition
    original_808 = v811.verify_v808_contract_partition
    original_809 = v811.verify_v809_contract_partition
    original_810 = v811.verify_v810_contract_partition
    original_legacy = v808.verify_v788_contract_partition
    with c.binding():
        assert v811.verify_v788_contract_partition is c.verify_v788_contract_partition
        assert v811.verify_v808_contract_partition is c.verify_v808_contract_partition
        assert v811.verify_v809_contract_partition is c.verify_v809_contract_partition
        assert v811.verify_v810_contract_partition is c.verify_v810_contract_partition
        assert v808.verify_v788_contract_partition is c.verify_v788_contract_partition
        assert c.verify_v811_contract_partition()["union_count"] == 34
        assert c.verify_v812_owned_partition()["union_count"] == 34
        with c.binding():
            assert v811.verify_v810_contract_partition()["union_count"] == 34
            assert v811.verify_v809_contract_partition()["union_count"] == 33
            assert v811.verify_v808_contract_partition()["union_count"] == 30
        assert v811.verify_v810_contract_partition is c.verify_v810_contract_partition
    assert v811.verify_v788_contract_partition is original_788
    assert v811.verify_v808_contract_partition is original_808
    assert v811.verify_v809_contract_partition is original_809
    assert v811.verify_v810_contract_partition is original_810
    assert v808.verify_v788_contract_partition is original_legacy


def test_v811_root_preserves_cold_producer_projections(tmp_path):
    """SCENARIO-REPORT-9591-V812-CONTROLS: historical setup cannot rewrite shared projections."""
    from carnot.reporting import v811_capstone_evidence as capstone

    paths = [
        e.ROOT / "results/experiment_9255_v788_contract.json",
        e.ROOT / "results/experiment_9256_v788_corpus_prefilter.json",
    ]
    before = [canonical_hash(capstone.load_projected(path)) for path in paths]
    original_root(tmp_path / "v811", 811, suite="capstone")
    assert [canonical_hash(capstone.load_projected(path)) for path in paths] == before


def test_historical_v783_queue_name_uses_pinned_authority():
    """SCENARIO-REPORT-9591-V812-CONTROLS: successor planner files cannot select V783 inputs."""
    assert v783_e.ACTIVE == "research-roadmap.yaml"
    assert v783_e.ACTIVE in v783_e.FROZEN["pins"]


def test_root_recipe_memoization_keeps_private_copies_and_reauthenticates(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9591-V812-CONTROLS: cache setup without trusting changed bytes."""
    source = tmp_path / "original.yaml"
    source.write_text("milestone: original\n")
    reference = e.ref(source)
    calls = []

    def recipe(generation, *, suite="contract"):
        calls.append(generation)
        historical.authenticated(reference, read=False)
        return {e.ACTIVE: reference}

    monkeypatch.setattr(historical, "_root_sources", recipe)
    monkeypatch.setattr(historical, "_ROOT_SOURCES", {})
    first = original_root(tmp_path / "first", 999)
    second = original_root(tmp_path / "second", 999)
    assert calls == [999]
    assert (first / e.ACTIVE).stat().st_ino != (second / e.ACTIVE).stat().st_ino
    (first / e.ACTIVE).write_text("tampered\n")
    assert (second / e.ACTIVE).read_bytes() == source.read_bytes()
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(first, 999)
    assert (first / e.ACTIVE).read_text() == "tampered\n"
    source.write_text("changed original\n")
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(second, 999)


def test_compact_sidecars_preserve_interleaved_references(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9591-V812-CONTROLS: older replay cannot overwrite V812 tables."""
    original = e.compact_table(tmp_path, "validation_obligations", {"generation": 812})
    earlier = e.compact_table(tmp_path, "validation_obligations", {"generation": 811})
    assert original["path"] != earlier["path"]
    assert e.ref(Path(original["path"]))["sha256"] == original["sha256"]
    assert e.compact_table(tmp_path, "validation_obligations", {"generation": 812}) == original
    with monkeypatch.context() as bounded:
        bounded.setattr(Path, "read_bytes", lambda _: pytest.fail("whole_sidecar_read"))
        assert e.compact_table(tmp_path, "validation_obligations", {"generation": 812}) == original
    table_path = Path(original["path"])
    table_path.write_text(json.dumps({"generation": 999}))
    with pytest.raises(ValueError, match="compact_sidecar_drift:validation_obligations"):
        e.compact_table(tmp_path, "validation_obligations", {"generation": 812})


def test_compact_tables_stream_without_whole_table_dumps(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9591-V812-CONTROLS: bound encoding memory without changing bytes."""
    payload = {
        "metadata": {"count": 100, "empty": {}},
        "units": [{"id": index, "text": "authority" * 100} for index in range(100)],
    }
    expected_digest = canonical_hash(payload).split(":")[-1]
    expected_bytes = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    original = json.dumps

    def reject_whole_table(value, *args, **kwargs):
        assert value is not payload, "whole_table_encoding"
        assert value is not payload["units"], "whole_inventory_encoding"
        return original(value, *args, **kwargs)

    monkeypatch.setattr(e.json, "dumps", reject_whole_table)
    reference = e.compact_table(tmp_path, "validation_obligations", payload)
    path = Path(reference["path"])
    assert path.name == "validation_obligations_" + expected_digest + ".json"
    assert path.read_bytes() == expected_bytes
    assert reference["sha256"] == e.ref(path)["sha256"]


def test_cli_declares_no_model_work():
    """REQ-REPORT-9591-V812: static preflight sees the requested empty model list."""
    namespace = runpy.run_path(str(e.ROOT / e.CLI), run_name="preflight")
    assert namespace["MODEL_SPECS"] == []


def test_cold_replay_uses_reserved_verification_budget(monkeypatch):
    """SCENARIO-REPORT-9591-V812-CONTROLS: full root authentication gets a bounded 600s."""
    observed = []

    def supervisor(name, *args, **kwargs):
        observed.append(kwargs["deadline"])
        return {}

    def invoke(args):
        c.legacy.lifecycle.child("cold_replay", [], Path("/tmp"), deadline=120)
        c.legacy.lifecycle.child("replay_inspection", [], Path("/tmp"), deadline=120)
        return 0

    monkeypatch.setattr(c.legacy.lifecycle, "child", supervisor)
    monkeypatch.setattr(c, "_main", invoke)
    times = iter([100.0, 4000.0, 4000.0])
    monkeypatch.setattr("time.monotonic", lambda: next(times))
    monkeypatch.delenv("CARNOT_V812_DEADLINE", raising=False)
    assert c.main(["--date", "20261130"]) == 0
    assert observed == [600, 120]


def test_owned_coverage_list_mismatch(work, monkeypatch):
    """SCENARIO-REPORT-9591-V812-CONTROLS: exact coverage ownership is mandatory."""
    coverage = dict(files=[dict(path=p) for p in e.OWNED])
    with monkeypatch.context() as scoped:
        scoped.setattr(c.legacy, "receipts_pass", lambda *_: True)
        assert c.receipts_pass(work, dict(owned_statement_coverage=coverage))
        for paths in [[], e.OWNED[:-1], [*e.OWNED, "extra.py"]]:
            bad = dict(work, scope=dict(work["scope"], owned_changed_paths=paths))
            assert not c.receipts_pass(bad, dict(owned_statement_coverage=coverage))
        reordered = dict(files=list(reversed(coverage["files"])))
        assert not c.receipts_pass(work, dict(owned_statement_coverage=reordered))
    bad = c.build(work, dict(owned_statement_coverage=dict(files=[])))
    assert not bad["required_checks_passed"]
    assert bad["contract_ready_score"] == bad["replay_authority_ready_score"] == 0


def test_zero_victris_in_parallel_and_all_disjoint_partitions(monkeypatch):
    """REQ-REPORT-9591-V812 / SCENARIO-REPORT-9591-V812-CONTROLS: zero victris files in parallel lanes, exact v788, v805, v806, v807, v808, v809, v810, v811, and v812 owned covers."""
    assert len(c.SHARDS) == 48
    assert len(c.VICTRIS_LATENCY_SHARDS) == 12
    assert c.OWNING_COVERAGE_SHARDS == frozenset(
        ("owned_tests_a", "owned_tests_b", "direct_consumers_core", "direct_consumers_v783")
    )
    parallel_shards = [
        (name, items) for name, items in c.SHARDS if name not in c.VICTRIS_LATENCY_SHARDS
    ]
    assert len(parallel_shards) == 36
    for shard_name, items in [*c.OWNED_SHARDS, *parallel_shards]:
        assert "victris" not in shard_name.lower()
        for item in items:
            assert "victris" not in item.split("::", 1)[0].lower(), (
                f"Victris file {item} leaked into parallel shard {shard_name}"
            )
    assert len(c.PARALLEL_LPT_PRIORITY) == 38
    assert set(c.PARALLEL_LPT_PRIORITY) == {
        "owned_tests_a",
        "owned_tests_b",
        *[name for name, _ in parallel_shards],
    }
    assert c.PARALLEL_LPT_PRIORITY.index("owned_tests_b") < c.PARALLEL_LPT_PRIORITY.index(
        "direct_consumers_core"
    )
    assert c.PARALLEL_LPT_PRIORITY.index("owned_tests_a") < c.PARALLEL_LPT_PRIORITY.index(
        "direct_consumers_core"
    )
    assert c.PARALLEL_LPT_PRIORITY.index(
        "direct_consumers_v811_contract_b"
    ) < c.PARALLEL_LPT_PRIORITY.index("direct_consumers_core")
    assert c.PARALLEL_LPT_PRIORITY.index(
        "direct_consumers_v810_contract_b"
    ) < c.PARALLEL_LPT_PRIORITY.index("direct_consumers_core")
    assert c.PARALLEL_LPT_PRIORITY.index(
        "direct_consumers_v807_contract_b"
    ) < c.PARALLEL_LPT_PRIORITY.index("direct_consumers_core")

    part788 = c.verify_v788_contract_partition()
    assert len(part788["v788_contract_a_nodes"]) == 11
    assert len(part788["v788_contract_b_nodes"]) == 10
    assert len(part788["v788_victris_nodes"]) == 4
    assert part788["union_count"] == 25 and part788["disjoint"] and part788["complete"]

    for verify_fn, key_a, key_b, len_a, len_b, total in [
        (
            c.verify_v805_contract_partition,
            "v805_contract_a_nodes",
            "v805_contract_b_nodes",
            12,
            12,
            24,
        ),
        (
            c.verify_v806_contract_partition,
            "v806_contract_a_nodes",
            "v806_contract_b_nodes",
            14,
            14,
            28,
        ),
        (
            c.verify_v807_contract_partition,
            "v807_contract_a_nodes",
            "v807_contract_b_nodes",
            15,
            15,
            30,
        ),
        (
            c.verify_v808_contract_partition,
            "v808_contract_a_nodes",
            "v808_contract_b_nodes",
            15,
            15,
            30,
        ),
        (
            c.verify_v809_contract_partition,
            "v809_contract_a_nodes",
            "v809_contract_b_nodes",
            16,
            17,
            33,
        ),
        (
            c.verify_v810_contract_partition,
            "v810_contract_a_nodes",
            "v810_contract_b_nodes",
            17,
            17,
            34,
        ),
        (
            c.verify_v811_contract_partition,
            "v811_contract_a_nodes",
            "v811_contract_b_nodes",
            17,
            17,
            34,
        ),
        (
            c.verify_v812_owned_partition,
            "owned_tests_a_nodes",
            "owned_tests_b_nodes",
            17,
            17,
            34,
        ),
    ]:
        part = verify_fn()
        assert len(part[key_a]) == len_a
        assert len(part[key_b]) == len_b
        assert part["union_count"] == total
        assert part["disjoint"] is True
        assert part["complete"] is True

    shard_map = dict(c.SHARDS)
    for target_a, target_b, verify_fn, err_match in [
        (
            "direct_consumers_v788_contract_a",
            "direct_consumers_v788_contract_b",
            c.verify_v788_contract_partition,
            "v788_contract_shard_partition_drift",
        ),
        (
            "direct_consumers_v805_contract_a",
            "direct_consumers_v805_contract_b",
            c.verify_v805_contract_partition,
            "v805_contract_shard_partition_drift",
        ),
        (
            "direct_consumers_v806_contract_a",
            "direct_consumers_v806_contract_b",
            c.verify_v806_contract_partition,
            "v806_contract_shard_partition_drift",
        ),
        (
            "direct_consumers_v807_contract_a",
            "direct_consumers_v807_contract_b",
            c.verify_v807_contract_partition,
            "v807_contract_shard_partition_drift",
        ),
        (
            "direct_consumers_v808_contract_a",
            "direct_consumers_v808_contract_b",
            c.verify_v808_contract_partition,
            "v808_contract_shard_partition_drift",
        ),
        (
            "direct_consumers_v809_contract_a",
            "direct_consumers_v809_contract_b",
            c.verify_v809_contract_partition,
            "v809_contract_shard_partition_drift",
        ),
        (
            "direct_consumers_v810_contract_a",
            "direct_consumers_v810_contract_b",
            c.verify_v810_contract_partition,
            "v810_contract_shard_partition_drift",
        ),
        (
            "direct_consumers_v811_contract_a",
            "direct_consumers_v811_contract_b",
            c.verify_v811_contract_partition,
            "v811_contract_shard_partition_drift",
        ),
    ]:
        with monkeypatch.context() as scoped:
            dropped = [
                (name, items[:-1] if name == target_a else items) for name, items in c.SHARDS
            ]
            scoped.setattr(c, "SHARDS", dropped)
            with pytest.raises(ValueError, match=err_match):
                verify_fn()
            overlapping = [
                (
                    name,
                    [*items, shard_map[target_a][0]] if name == target_b else items,
                )
                for name, items in c.SHARDS
            ]
            scoped.setattr(c, "SHARDS", overlapping)
            with pytest.raises(ValueError, match=err_match):
                verify_fn()
    with monkeypatch.context() as scoped:
        scoped.setattr(
            c,
            "OWNED_SHARDS",
            (("owned_tests_a", c.V812_OWNED_A_NODES[:-1]), ("owned_tests_b", c.V812_OWNED_B_NODES)),
        )
        with pytest.raises(ValueError, match="v812_owned_shard_partition_drift"):
            c.verify_v812_owned_partition()


def test_isolated_v780_to_v811_historical_roots(tmp_path):
    """SCENARIO-REPORT-9591-V812 / SCENARIO-REPORT-9591-V812-CONTROLS: isolate V780-V811 roots, memoize setup, and reject pollution."""

    def authenticate_capstone(root, raw, generation):
        """Release historical parser heaps on child exit, retaining every original assertion."""
        raw.mkdir(parents=True)
        source = raw / "authenticate.py"
        source.write_text(
            "import sys\nfrom pathlib import Path\nfrom importlib import import_module\n"
            + "sys.path[:0] = "
            + repr([str(e.ROOT / "python"), str(e.ROOT)])
            + f"\nm = import_module('carnot.reporting.v{generation}_capstone')\n"
            + f"value = m.evidence.authenticate(Path({str(root)!r}), Path({str(raw)!r}))\n"
            + "assert all(r['passed'] for r in value['checks']), [r for r in value['checks'] if not r['passed']]\n"
        )
        receipt = c.legacy.lifecycle.child(
            f"authenticate_v{generation}",
            [
                "env",
                "--unset=PYTHONPATH",
                "--unset=COVERAGE_FILE",
                "--unset=COVERAGE_RCFILE",
                "--unset=COVERAGE_CORE",
                "--unset=COVERAGE_PROCESS_START",
                sys.executable,
                "-u",
                str(source),
            ],
            raw / "logs",
            deadline=600,
            heartbeat=30,
        )
        assert receipt["passed"], (
            Path(receipt["stdout_path"]).read_text() + Path(receipt["stderr_path"]).read_text()
        )

    r780 = original_root(tmp_path / "v780", 780)
    assert v780.e.authority(r780)["ready"]
    assert not (r780 / "results/experiment_9153_v780_validation_schedule.json").exists()
    r780_cap = original_root(tmp_path / "v780_cap", 780, suite="capstone")
    assert (r780_cap / "results/experiment_9153_v780_validation_schedule.json").is_file()
    assert (r780_cap / "results/experiment_9165_v780_capstone.json").is_file()
    authenticate_capstone(r780_cap, tmp_path / "raw780c", 780)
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
    authenticate_capstone(r781_cap, tmp_path / "raw781c", 781)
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
    authenticate_capstone(r789_cap, tmp_path / "raw789c", 789)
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
    authenticate_capstone(r790_cap, tmp_path / "raw790c", 790)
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

    r791 = original_root(tmp_path / "v791", 791)
    auth791 = v791.e.authority(r791)
    assert len(auth791["tasks"]) == 9 and len(auth791["rows"]) == 14
    for post_run in [
        "results/experiment_9297_v791_contract.json",
        "results/experiment_9298_validation_remediation.json",
        "results/experiment_9300_v791_victris_conformal_belief_bot.json",
    ]:
        assert not (r791 / post_run).exists()
    r791_cap = original_root(tmp_path / "v791_cap", 791, suite="capstone")
    for post_run in [
        "results/experiment_9297_v791_contract.json",
        "results/experiment_9298_validation_remediation.json",
        "results/experiment_9300_v791_victris_conformal_belief_bot.json",
    ]:
        assert (r791_cap / post_run).is_file()
    (r791 / v791.e.ACTIVE).write_bytes((e.ROOT / e.ACTIVE).read_bytes())
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(r791, 791)

    r792 = original_root(tmp_path / "v792", 792)
    auth792 = v792.e.authority(r792)
    assert len(auth792["tasks"]) == 4 and len(auth792["rows"]) == 14
    for post_run in [
        "results/experiment_9311_v792_contract.json",
        "results/experiment_9312_validation_remediation.json",
        "results/experiment_9314_v792_victris_td_calibration_replay.json",
    ]:
        assert not (r792 / post_run).exists()
    r792_cap = original_root(tmp_path / "v792_cap", 792, suite="capstone")
    for post_run in [
        "results/experiment_9311_v792_contract.json",
        "results/experiment_9312_validation_remediation.json",
        "results/experiment_9314_v792_victris_td_calibration_replay.json",
    ]:
        assert (r792_cap / post_run).is_file()
    (r792 / v792.e.ACTIVE).write_bytes((e.ROOT / e.ACTIVE).read_bytes())
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(r792, 792)
    r793 = original_root(tmp_path / "v793", 793)
    auth793 = v793.e.authority(r793)
    assert auth793["ready"]
    assert len(auth793["tasks"]) == 14 and len(auth793["rows"]) == 14
    for post_run in [
        "results/experiment_9325_v793_contract.json",
        "results/experiment_9326_v793_validation_remediation.json",
        "results/experiment_9327_forward_qualification.json",
    ]:
        assert not (r793 / post_run).exists()
    r793_cap = original_root(tmp_path / "v793_cap", 793, suite="capstone")
    for post_run in [
        "results/experiment_9325_v793_contract.json",
        "results/experiment_9326_v793_validation_remediation.json",
        "results/experiment_9327_forward_qualification.json",
    ]:
        assert (r793_cap / post_run).is_file()
    (r793 / v793.e.ACTIVE).write_bytes((e.ROOT / e.ACTIVE).read_bytes())
    assert not v793.e.authority(r793)["ready"]
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(r793, 793)
    for gen, mod, post_runs in [
        (
            805,
            v805,
            [
                "results/experiment_9493_v805_contract.json",
                "results/experiment_9494_validation_closure.json",
                "results/experiment_9496_v805_victris_cfr_opponent_search.json",
                "results/experiment_9506_v805_capstone.json",
            ],
        ),
        (
            806,
            v806,
            [
                "results/experiment_9507_v806_contract.json",
                "results/experiment_9508_validation_closure.json",
                "results/experiment_9510_v806_victris_consistent_exploitation.json",
                "results/experiment_9520_v806_capstone.json",
            ],
        ),
        (
            807,
            v807,
            [
                "results/experiment_9521_v807_contract.json",
                "results/experiment_9522_validation_closure.json",
                "results/experiment_9524_v807_victris_depth_limited_counter.json",
                "results/experiment_9534_v807_capstone.json",
            ],
        ),
        (
            808,
            v808,
            [
                "results/experiment_9535_v808_contract.json",
                "results/experiment_9536_validation_closure.json",
                "results/experiment_9538_v808_victris_imperfect_recall_rm.json",
                "results/experiment_9548_v808_capstone.json",
            ],
        ),
        (
            809,
            v809,
            [
                "results/experiment_9549_v809_contract.json",
                "results/experiment_9550_v809_validation_closure.json",
                "results/experiment_9551_v809_forward_qualification.json",
                "results/experiment_9552_v809_victris_alternating_prm.json",
                "results/experiment_9553_logit_runtime.json",
                "results/experiment_9562_v809_capstone.json",
            ],
        ),
        (
            810,
            v810,
            [
                "results/experiment_9563_v810_contract.json",
                "results/experiment_9564_v810_union_remediation.json",
                "results/experiment_9565_forward_qualification.json",
                "results/experiment_9566_v810_victris_constrained_rm.json",
                "results/experiment_9576_v810_capstone.json",
            ],
        ),
        (
            811,
            v811,
            [
                "results/experiment_9577_v811_contract.json",
                "results/experiment_9578_union_remediation.json",
                "results/experiment_9580_v811_victris_optimal_alt_regret.json",
                "results/experiment_9590_v811_capstone.json",
            ],
        ),
    ]:
        r_con = original_root(tmp_path / f"v{gen}", gen)
        auth_con = mod.e.authority(r_con)
        assert auth_con["ready"]
        assert len(auth_con["tasks"]) == 14 and len(auth_con["rows"]) == 14
        for post_run in post_runs:
            assert not (r_con / post_run).exists()
        r_cap = original_root(tmp_path / f"v{gen}_cap", gen, suite="capstone")
        for post_run in post_runs:
            assert (r_cap / post_run).is_file()
        authenticate_capstone(r_cap, tmp_path / f"raw{gen}c", gen)
        (r_con / mod.e.ACTIVE).write_bytes((e.ROOT / e.ACTIVE).read_bytes())
        assert not mod.e.authority(r_con)["ready"]
        with pytest.raises(ValueError, match="historical_input_drift"):
            original_root(r_con, gen)
        historical._PROJECTED_CACHE.clear()
        historical._COMPACT_CACHE.clear()
        historical.gc.collect()


def test_cold_terminal_and_cache_persistence_controls(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9591-V812-CONTROLS: cold terminal log tampering and cache persistence."""
    monkeypatch.setattr(historical, "_COLD_TERMINAL", tmp_path / "cold811")
    for gen in (811, 810, 809, 808, 807, 806, 805, 793):
        original_root(tmp_path / f"inputs{gen}_a", gen)
        original_root(tmp_path / f"inputs{gen}_b", gen)
    cold_log = tmp_path / "cold811/cold_replay.stdout"
    original_log = cold_log.read_bytes()
    cold_log.write_bytes(b"tampered after setup")
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(tmp_path / "inputs811_c", 811)
    cold_log.write_bytes(original_log)

    assert set(historical.PRESERVED_LINEAGE) == set(range(794, 805))
    for gen, entry in historical.PRESERVED_LINEAGE.items():
        assert entry["milestone"] == f"2026.11.{gen}"
        assert entry["experiments_completed"] == 0
        for key in ("queue", "design", "operational_retro"):
            assert historical.authenticated(entry[key], read=False) == b""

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
    """SCENARIO-REPORT-9591-V812: forty-eight shards + two split owned shards, isolated V780-V811 roots, V794-V804 lineage, and preserved historical facts."""
    inspected = work["inspection"]
    assert inspected["contract"]["ready"]
    assert all(r["passed"] for r in inspected["checks"]), [
        r for r in inspected["checks"] if not r["passed"]
    ]
    assert inspected["replay_ready"]
    assert inspected["source_ready"]
    assert inspected["static_ready"]
    assert inspected["online_ready"]
    assert inspected["source"]["roles"] == dict(TRAIN=150, CAL=50, TEST=100)
    assert inspected["source"]["answer_count"] == 900
    assert len(inspected["historical_input_roots"]["suites"]) == 35
    assert {r["generation"] for r in inspected["historical_input_roots"]["suites"]} == {
        *range(780, 794),
        805,
        806,
        807,
        808,
        809,
        810,
        811,
    }
    assert set(inspected["historical_input_roots"]["preserved_lineage"]) == {
        str(g) for g in range(794, 805)
    }
    value = c.build(work, {})
    assert len(value["consumer_shard_rows"]) == 48
    for row in value["consumer_shard_rows"]:
        if row["shard_name"] in c.VICTRIS_LATENCY_SHARDS:
            assert row["execution_lane"] == "serial_no_trace"
            assert row["coverage_shard_path"] is None
        elif row["shard_name"] in c.OWNING_COVERAGE_SHARDS:
            assert row["execution_lane"] == "parallel_coverage"
            assert row["coverage_shard_path"] is not None
            assert not any("victris" in tf.split("::", 1)[0].lower() for tf in row["test_files"])
        else:
            assert row["execution_lane"] == "parallel_no_trace"
            assert row["coverage_shard_path"] is None
            assert not any("victris" in tf.split("::", 1)[0].lower() for tf in row["test_files"])
    assert value["MODEL_SPECS"] == []
    assert value["inference_substrate"] == "cpu_deterministic_contract_v812"
    assert value["per_unit_rows"] == value["rows"]
    assert value["full_task_digest"] == value["canonical_task_hash"]
    assert set(value["compact_table_references"]) == set(e.TABLES)
    assert all(n == 0 for n in value["model_invocation_counts"].values())
    assert value["claim_scope"]["independent_generalization_score"] == 0
    for key in e.TABLES:
        table = value[key]
        assert e.ref(Path(table["path"]))["sha256"] == table["sha256"]
        assert table["count"] > 0
    encoded_bytes = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
    assert len(encoded_bytes) < c.MAX_PRIMARY_BYTES - 4 * 1024 * 1024
    assert value["preserved_v789"]["9269"]["contract_ready_score"] == 1
    assert value["preserved_v789"]["9270"]["corpus_scan_ready_score"] == 1
    assert value["preserved_v789"]["9271"]["forward_validation_ready_score"] == 0
    assert value["preserved_v789"]["9272"]["victris_trainer_ready_score"] == 1
    assert value["preserved_v790"]["9283"]["contract_ready_score"] == 0
    assert value["preserved_v790"]["9283"]["replay_authority_ready_score"] == 0
    assert value["preserved_v790"]["9284"]["honest_verdict"] == "blocked_gate_check_failed"
    assert value["preserved_v790"]["9286"]["victris_selfplay_ready_score"] == 1
    assert value["preserved_v790"]["9296"]["reconciliation_ready_score"] == 1
    assert value["preserved_v791"]["9297"]["contract_ready_score"] == 0
    assert value["preserved_v791"]["9297"]["replay_authority_ready_score"] == 0
    assert value["preserved_v791"]["9298"]["honest_verdict"] == "blocked_gate_check_failed"
    assert value["preserved_v791"]["9300"]["victris_conformal_belief_ready_score"] == 1
    assert value["preserved_v792"]["9311"]["contract_ready_score"] == 0
    assert value["preserved_v792"]["9311"]["replay_authority_ready_score"] == 1
    assert value["preserved_v792"]["9311"]["source_ready_score"] == 1
    assert value["preserved_v792"]["9311"]["static_methods_ready_score"] == 1
    assert value["preserved_v792"]["9311"]["online_methods_ready_score"] == 1
    assert value["preserved_v792"]["9312"]["honest_verdict"] == "blocked_gate_check_failed"
    assert value["preserved_v792"]["9314"]["victris_td_calibration_ready_score"] == 1
    assert value["preserved_v793"]["9325"]["contract_ready_score"] == 1
    assert value["preserved_v793"]["9325"]["replay_authority_ready_score"] == 1
    assert value["preserved_v793"]["9325"]["source_ready_score"] == 1
    assert value["preserved_v793"]["9325"]["static_methods_ready_score"] == 1
    assert value["preserved_v793"]["9325"]["online_methods_ready_score"] == 1
    assert (
        value["preserved_v793"]["9326"]["honest_verdict"]
        == "complete_disqualified_v793_validation_remediation"
    )
    assert value["preserved_v793"]["9326"]["shard_remediation_ready_score"] == 0
    assert value["preserved_v793"]["9327"]["honest_verdict"] == "blocked_gate_check_failed"
    for p_key, c_id, v_id, v_field, cap_id in [
        ("preserved_v805", "9493", "9496", "victris_cfr_search_ready_score", "9506"),
        ("preserved_v806", "9507", "9510", "victris_v7_ready_score", "9520"),
        ("preserved_v807", "9521", "9524", "victris_v8_ready_score", "9534"),
        ("preserved_v808", "9535", "9538", "victris_v9_ready_score", "9548"),
    ]:
        assert value[p_key][c_id]["contract_ready_score"] == 0
        assert value[p_key][c_id]["replay_authority_ready_score"] == 0
        assert value[p_key][v_id][v_field] == 1
        assert value[p_key][cap_id]["reconciliation_ready_score"] == 1
        assert value[p_key]["operational_retro"]["experiments_completed"] == 3
    assert value["preserved_v809"]["9549"]["contract_ready_score"] == 1
    assert value["preserved_v809"]["9550"]["shard_remediation_ready_score"] == 1
    assert value["preserved_v809"]["9551"]["forward_validation_ready_score"] == 0
    assert value["preserved_v809"]["9552"]["victris_v10_ready_score"] == 1
    assert value["preserved_v809"]["9553"]["honest_verdict"] == "blocked_gate_check_failed"
    assert value["preserved_v809"]["9562"]["reconciliation_ready_score"] == 1
    assert value["preserved_v809"]["operational_retro"]["experiments_completed"] == 5
    assert value["preserved_v810"]["9563"]["contract_ready_score"] == 1
    assert value["preserved_v810"]["9564"]["union_remediation_ready_score"] == 0
    assert value["preserved_v810"]["9565"]["honest_verdict"] == "blocked_gate_check_failed"
    assert value["preserved_v810"]["9566"]["victris_v11_ready_score"] == 1
    assert value["preserved_v810"]["9576"]["reconciliation_ready_score"] == 1
    assert value["preserved_v810"]["operational_retro"]["experiments_completed"] == 4
    assert value["preserved_v811"]["9577"]["contract_ready_score"] == 0
    assert value["preserved_v811"]["9577"]["replay_authority_ready_score"] == 0
    assert (
        value["preserved_v811"]["9577"]["honest_verdict"] == "complete_disqualified_v811_contract"
    )
    assert value["preserved_v811"]["9578"]["honest_verdict"] == "blocked_gate_check_failed"
    assert value["preserved_v811"]["9580"]["victris_v12_ready_score"] == 0
    assert (
        value["preserved_v811"]["9580"]["honest_verdict"]
        == "complete_disqualified_victris_v12_optimal_alt_regret"
    )
    assert value["preserved_v811"]["9590"]["reconciliation_ready_score"] == 1
    assert value["preserved_v811"]["operational_retro"]["experiments_completed"] == 3
    assert set(value["preserved_v794_v804"]) == {str(g) for g in range(794, 805)}
    for ref_key in [
        "victris_conformal_belief_reference",
        "victris_td_calibration_reference",
        "v793_contract_reference",
        "victris_cfr_search_reference",
        "v805_capstone_reference",
        "victris_consistent_exploitation_reference",
        "v806_capstone_reference",
        "victris_depth_limited_counter_reference",
        "v807_capstone_reference",
        "victris_imperfect_recall_rm_reference",
        "v808_capstone_reference",
        "v809_validation_closure_reference",
        "v809_forward_qualification_reference",
        "victris_alternating_prm_reference",
        "v809_capstone_reference",
        "v810_contract_reference",
        "v810_union_remediation_reference",
        "victris_constrained_rm_reference",
        "v810_capstone_reference",
        "v811_contract_reference",
        "victris_optimal_alt_regret_reference",
        "v811_capstone_reference",
    ]:
        assert ref_key in value["protocol_references"]
    shard_end = 2 + len(c.SHARDS)
    for command in work["scope"]["commands"][:shard_end]:
        assert "--unset=PYTHONPATH" in command["argv"]
        if command["name"] in c.OWNING_COVERAGE_SHARDS:
            assert "coverage" in command["argv"] and "run" in command["argv"]
            assert "COVERAGE_CORE=sysmon" in command["argv"]
            assert any(arg.startswith("COVERAGE_FILE=") for arg in command["argv"])
        else:
            assert "coverage" not in command["argv"]
            for variable in [
                "COVERAGE_FILE",
                "COVERAGE_RCFILE",
                "COVERAGE_CORE",
                "COVERAGE_PROCESS_START",
            ]:
                assert "--unset=" + variable in command["argv"]
            python_index = command["argv"].index(str(e.ROOT / ".venv/bin/python"))
            assert command["argv"][python_index + 1 : python_index + 8] == [
                "-m",
                "pytest",
                "-n",
                "0",
                "-o",
                "addopts=",
                "--no-cov",
            ]
            assert not any(
                arg.startswith(
                    ("COVERAGE_FILE=", "COVERAGE_RCFILE=", "COVERAGE_CORE=", "--rcfile=")
                )
                for arg in command["argv"]
            )
    for command in work["scope"]["commands"][shard_end:]:
        assert all("::" not in arg for arg in command["argv"])
    assert all("::" not in r["path"] and r["sha256"] for r in work["scope"]["code_test_hashes"])
    obligations = json.loads(Path(inspected["validation_obligations"]["path"]).read_bytes())
    assert len(obligations["node_bindings"]) == 674
    assert {
        "tests/python/test_v811_contract_9577.py",
        "tests/python/test_victris_optimal_alt_regret_9580.py",
        "tests/python/test_v811_capstone_9590.py",
    }.issubset(obligations["affected_v812_paths"])


def test_non_owning_and_serial_commands_clear_inherited_coverage(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9591-V812-CONTROLS: only the 4 OWNING_COVERAGE_SHARDS run coverage; all 34 parallel_no_trace and 12 serial_no_trace shards scrub COVERAGE_*."""
    monkeypatch.setenv("TMPDIR", str(tmp_path / "scratch"))
    commands = [
        dict(
            name=name,
            argv=[
                "env",
                "--chdir=" + str(tmp_path / "priv" / name),
                "TMPDIR=/var/tmp",
                "COVERAGE_FILE=old",
                "COVERAGE_RCFILE=old",
                str(e.ROOT / ".venv/bin/python"),
                "-m",
                "coverage",
                "run",
                "--rcfile=old",
                "-m",
                "pytest",
                "-n",
                "0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                files[0],
            ],
        )
        for name, files in [("owned_tests", [e.TEST]), *c.SHARDS]
    ]
    scope = dict(
        commands=commands,
        consumer_shards=[dict(shard_name=name) for name, _ in c.SHARDS],
        code_test_hashes=[],
        validation_command_deadlines_s={"owned_tests": 1800},
    )
    monkeypatch.setattr(c, "_measure", lambda *args: dict(scope=scope))
    result = c.measure(e.ROOT, tmp_path, "20261130")
    assert "owned_tests" not in result["scope"]["validation_command_deadlines_s"]
    assert result["scope"]["validation_command_deadlines_s"]["owned_tests_a"] == 1800
    assert result["scope"]["validation_command_deadlines_s"]["owned_tests_b"] == 1800
    assert result["scope"]["coverage_core"] == "sysmon"
    assert result["scope"]["temporary_directory"] == str(tmp_path / "scratch")
    for command in result["scope"]["commands"]:
        assert "TMPDIR=" + str(tmp_path / "scratch") in command["argv"]
        if command["name"] in c.OWNING_COVERAGE_SHARDS:
            assert "COVERAGE_CORE=sysmon" in command["argv"]
            assert "coverage" in command["argv"]
            if command["name"] in {"owned_tests_a", "owned_tests_b"}:
                assert "--rcfile=" + str(tmp_path / "coverage_shards.ini") in command["argv"]
                assert "COVERAGE_RCFILE=" + str(tmp_path / "coverage_shards.ini") in command["argv"]
                assert (
                    "COVERAGE_FILE=" + str(tmp_path / f".coverage.{command['name']}")
                    in command["argv"]
                )
        else:
            assert "COVERAGE_CORE=sysmon" not in command["argv"]
            assert "coverage" not in command["argv"]
            for variable in [
                "COVERAGE_FILE",
                "COVERAGE_RCFILE",
                "COVERAGE_CORE",
                "COVERAGE_PROCESS_START",
            ]:
                assert "--unset=" + variable in command["argv"]


def test_lpt_parallel_scheduling_and_victris_serial_no_trace_after_pool_drains(work, monkeypatch):
    """REQ-REPORT-9591-V812 / SCENARIO-REPORT-9591-V812-CONTROLS: LPT parallel submission order at max_workers=12, canonical CHECKS output order, and all 12 VICTRIS_LATENCY_SHARDS serially after ThreadPoolExecutor exits without coverage run."""
    events: list[tuple[str, str, bool, list[str]]] = []
    pool_state = {"active": False, "exited": False}

    class TrackingPool:
        def __init__(self, *, max_workers: int):
            assert max_workers == 12

        def __enter__(self):
            pool_state["active"] = True
            return self

        def map(self, fn, iterable):
            return [fn(item) for item in iterable]

        def __exit__(self, exc_type, exc, tb):
            pool_state["active"] = False
            pool_state["exited"] = True
            return False

    def tracking_child(name, argv, *args, **kwargs):
        events.append(
            (
                name,
                "pool" if pool_state["active"] else "after_pool",
                pool_state["exited"],
                list(argv),
            )
        )
        return dict(name=name, argv=argv, passed=True, exit_code=0, duration_s=0.1)

    monkeypatch.setattr(c, "ThreadPoolExecutor", TrackingPool)
    monkeypatch.setattr(c.legacy.lifecycle, "child", tracking_child)
    monkeypatch.setattr(
        c.legacy.lifecycle, "measured", lambda paths, owned, out: dict(complete=True)
    )
    validation = c.qualify(work)
    pool_names = [name for name, phase, exited, _ in events if phase == "pool" and not exited]
    assert len(pool_names) == 38
    assert pool_names == list(c.PARALLEL_LPT_PRIORITY)
    assert pool_names[0] == "owned_tests_b"
    assert pool_names[1] == "owned_tests_a"
    assert pool_names[2] == "direct_consumers_v811_contract_b"
    assert pool_names.index("owned_tests_b") < pool_names.index("direct_consumers_core")
    assert pool_names.index("owned_tests_a") < pool_names.index("direct_consumers_core")
    assert pool_names.index("direct_consumers_v811_contract_b") < pool_names.index(
        "direct_consumers_core"
    )
    assert pool_names.index("direct_consumers_v807_contract_b") < pool_names.index(
        "direct_consumers_core"
    )
    assert not (set(pool_names) & set(c.VICTRIS_LATENCY_SHARDS))
    after_names = [name for name, phase, exited, _ in events if phase == "after_pool" and exited]
    assert after_names[:12] == [
        "direct_consumers_v788_victris",
        "direct_consumers_v789_victris",
        "direct_consumers_v790_victris",
        "direct_consumers_v791_victris",
        "direct_consumers_v792_victris",
        "direct_consumers_v805_victris",
        "direct_consumers_v806_victris",
        "direct_consumers_v807_victris",
        "direct_consumers_v808_victris",
        "direct_consumers_v809_victris",
        "direct_consumers_v810_victris",
        "direct_consumers_v811_victris",
    ]
    assert [r["name"] for r in validation["checks"]] == c.CHECKS
    for name, _, _, argv in events:
        if name == "cli_preflight" or name in c.OWNING_COVERAGE_SHARDS:
            assert "coverage" in argv
        elif name not in {*c.TAIL_CHECKS, "global_python_suite"}:
            assert "coverage" not in argv
            assert "-m" in argv and "pytest" in argv and "--no-cov" in argv


def test_partitioned_supervisor_and_deadline(work, monkeypatch):
    """REQ-REPORT-9591-V812: measured receives the identical owned list and fifty-four checks."""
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
    assert measured[0] == [e.CLI]
    assert measured[-1] is work["scope"]["owned_changed_paths"]
    assert seen[0] == "cli_preflight"
    assert validation["cli_preflight"]["passed"]
    assert set(seen) == {*c.CHECKS, "global_python_suite", "cli_preflight"}
    assert len(validation["checks"]) == 54
    assert [r["name"] for r in validation["checks"]] == c.CHECKS
    for shard_1800 in [
        "owned_tests_a",
        "owned_tests_b",
        "direct_consumers_v805_contract_a",
        "direct_consumers_v805_contract_b",
        "direct_consumers_v806_contract_a",
        "direct_consumers_v806_contract_b",
        "direct_consumers_v807_contract_a",
        "direct_consumers_v807_contract_b",
        "direct_consumers_v811_contract_a",
        "direct_consumers_v811_contract_b",
        "direct_consumers_v811_capstone",
    ]:
        assert work["scope"]["validation_command_deadlines_s"][shard_1800] == 1800
    for shard_1200 in c.VICTRIS_LATENCY_SHARDS:
        assert work["scope"]["validation_command_deadlines_s"][shard_1200] == 1200
    deadlines = {}

    def bounded_child(name, *args, **kwargs):
        deadlines[name] = kwargs["deadline"]
        return {}

    def invoke(args):
        for name in ["owned_tests_a", "cold_replay", "replay_inspection"]:
            c.legacy.lifecycle.child(name, [], Path("/tmp"), deadline=9999)
        return 0

    monkeypatch.setattr(c.legacy.lifecycle, "child", bounded_child)
    monkeypatch.setattr(c, "_main", invoke)
    monkeypatch.setattr("time.monotonic", lambda: 100.0)
    monkeypatch.delenv("CARNOT_V812_DEADLINE", raising=False)
    assert c.main(["--date", "20261130"]) == 0
    assert deadlines == dict(owned_tests_a=3300, cold_replay=4500, replay_inspection=4500)


def test_qualification_bounds_independent_workers(tmp_path, monkeypatch):
    """REQ-REPORT-9591-V812: bound concurrent private workers to max_workers=12 without changing the scope."""
    executor = c.ThreadPoolExecutor
    observed = []

    def pool(*, max_workers):
        observed.append(max_workers)
        return executor(max_workers=1)

    monkeypatch.setattr(c, "ThreadPoolExecutor", pool)
    monkeypatch.setattr(c.legacy.lifecycle, "child", lambda *a, **k: {"passed": True})
    monkeypatch.setattr(c.legacy.lifecycle, "measured", lambda *a: {"complete": True})
    c.qualify(dict(raw=str(tmp_path), scope=dict(commands=[], owned_changed_paths=e.OWNED)))
    assert observed == [12]


def test_cli_preflight_failure_blocks_all_shards(tmp_path, monkeypatch):
    """REQ-REPORT-9591-V812: failed CLI coverage prevents any expensive qualification."""
    calls = []

    def failed(name, argv, output, **kwargs):
        calls.append(name)
        assert kwargs["deadline"] == 15
        assert kwargs["expected"] == 1
        assert argv[-2:] == ["--date", "bad"]
        assert "coverage" in argv
        return {"passed": False}

    monkeypatch.setattr(c.legacy.lifecycle, "child", failed)
    with pytest.raises(ValueError, match="cli_preflight_failed"):
        c.qualify({"raw": str(tmp_path)})
    assert calls == ["cli_preflight"]


def test_cli_preflight_missing_statements_block_all_shards(tmp_path, monkeypatch):
    """REQ-REPORT-9591-V812: a normal CLI exit cannot hide incomplete statement coverage."""
    monkeypatch.setattr(c.legacy.lifecycle, "child", lambda *a, **k: {"passed": True})
    monkeypatch.setattr(c.legacy.lifecycle, "measured", lambda *a: {"complete": False})
    with pytest.raises(ValueError, match="cli_preflight_coverage"):
        c.qualify({"raw": str(tmp_path)})


def test_private_publication_tamper_and_interleaved_replay(work, tmp_path):
    """SCENARIO-REPORT-9591-V812-CONTROLS: private cold replay rejects forged evidence."""
    source = tmp_path / "work.json"
    output = tmp_path / (e.NAME + ".json")
    atomic_json(source, work)
    result = child(tmp_path, "--from-work", source, "--output", output)
    assert result.returncode == 0, result.stdout + result.stderr
    assert c.replay(output)["passed"]
    replayed = child(tmp_path, "--cold-replay", output)
    assert replayed.returncode == 0, replayed.stdout + replayed.stderr
    assert json.loads(replayed.stdout.splitlines()[-1])["replay_passed"]
    value = json.loads(output.read_bytes())
    reference = value["validation_obligations"]
    table = Path(reference["path"])
    original = table.read_bytes()
    table.write_text("{}\n")
    with pytest.raises(ValueError, match="sidecar"):
        c.replay(output)
    assert child(tmp_path, "--cold-replay", output).returncode == 1
    table.write_bytes(original)
    value["contract_ready_score"] = 99
    value["reproducibility_checksum"] = c.legacy.checksum(value)
    atomic_json(output, value)
    rejected = child(tmp_path, "--cold-replay", output)
    assert rejected.returncode == 1
    assert "reduction_drift" in rejected.stdout
    assert child(tmp_path, "--date", "bad").returncode == 1
    assert child(tmp_path, "--from-work", source).returncode == 1
    assert (
        child(
            tmp_path, "--checks-only", "--root", tmp_path / "absent", "--output", output
        ).returncode
        == 0
    )


def test_external_absence_and_bad_task(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9591-V812-CONTROLS: external absence is terminal blocked."""
    monkeypatch.setattr(e, "HISTORICAL_BASE", tmp_path / "history", raising=False)
    result = e.inspect(tmp_path / "absent")
    assert not result["replay_ready"]
    assert any(r["observed"] == "missing_file" for r in result["checks"])
    missing = c.measure(tmp_path / "absent", tmp_path / "raw_missing", "20261130")
    missing_val = c.build(missing, {})
    assert missing_val["rows"][0]["unit_id"] == "exp9591"
    root = tmp_path / "bad"
    (root / e.DESIGN).parent.mkdir(parents=True)
    (root / e.DESIGN).write_text("## Full machine-readable contract\n```yaml\n[]\n```\n")
    assert not e.authority(root)["ready"]


def test_complete_task_mutations(tmp_path, monkeypatch):
    """REQ-REPORT-9591-V812: hashes alone cannot bless reordered or edited objects."""
    root = build_v812_fixture_tree(tmp_path / "authority")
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
    """REQ-REPORT-9591-V812: unavailable original authority keeps its named operand."""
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

    monkeypatch.setattr(e, "HISTORICAL_BASE", tmp_path / "historical")
    monkeypatch.setattr(c.legacy.lifecycle, "child", lambda *a, **k: dict(passed=False))
    with pytest.raises(ValueError, match="replay_inspection_failed"):
        c._fresh_inspection(e.ROOT)
    payload = dict(complete=[1, 2, {"field": "retained"}])

    def completed(name, argv, logs, **kwargs):
        assert name == "replay_inspection"
        assert kwargs == dict(deadline=600, heartbeat=30)
        assert "--unset=PYTHONPATH" in argv
        assert ("coverage" in argv) == bool(os.environ.get("COVERAGE_RCFILE"))
        atomic_json(Path(argv[-1]), payload)
        return dict(passed=True)

    monkeypatch.setattr(c.legacy.lifecycle, "child", completed)
    for traced in (False, True):
        with monkeypatch.context() as env:
            if traced:
                env.setenv("COVERAGE_RCFILE", "coverage.ini")
            else:
                env.delenv("COVERAGE_RCFILE", raising=False)
            assert c._fresh_inspection(e.ROOT) == payload


@pytest.mark.parametrize("field", ["title", "MODEL_SPECS", "inference_substrate_class"])
def test_matching_task_omissions_are_blocked(tmp_path, monkeypatch, field):
    """SCENARIO-REPORT-9591-V812-CONTROLS: equal incomplete objects cannot qualify."""
    root = build_v812_fixture_tree(tmp_path / "incomplete")
    queue = yaml.safe_load((root / e.ACTIVE).read_bytes())
    design = (root / e.DESIGN).read_text()
    machine = yaml.safe_load(design.split("```yaml\n", 1)[1].split("```", 1)[0])
    del queue["tasks"][0][field]
    del machine["tasks"][0][field]
    (root / e.ACTIVE).write_text(yaml.safe_dump(queue, sort_keys=False))
    (root / e.DESIGN).write_text(
        design.split("```yaml\n", 1)[0]
        + "```yaml\n"
        + yaml.safe_dump(machine, sort_keys=False)
        + "```\n"
    )
    frozen = deepcopy(e.FROZEN)
    for name in [e.DESIGN, e.ACTIVE]:
        frozen["pins"][name] = e.ref(root / name)["sha256"]
    monkeypatch.setattr(e, "FROZEN", frozen)
    result = e.authority(root)
    assert not result["ready"]
    assert any(
        row["artifact_field"] == "tasks[0]." + field and row["observed"] == "missing_field"
        for row in result["checks"]
    )


def test_all_qualified_scores_from_rows(work, tmp_path, monkeypatch):
    """REQ-REPORT-9591-V812: administrative readiness qualifies positive contract verdict without claiming generalization."""
    monkeypatch.setattr(c.legacy, "receipts_pass", lambda *_: True)
    cov = dict(owned_statement_coverage=dict(files=[dict(path=p) for p in e.OWNED]))
    root = build_v812_fixture_tree(tmp_path / "full14")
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
    assert value["verdict_class"] == "positive"
    assert value["honest_verdict"] == "complete_positive_v812_contract"
    assert all(r["numerator"] == r["denominator"] == 1 for r in value["rows"])


def test_replay_size_and_count_controls(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9591-V812-CONTROLS: reject oversize or mismatched table counts."""
    output = tmp_path / "large.json"
    output.write_bytes(b" " * c.MAX_PRIMARY_BYTES)
    with pytest.raises(ValueError, match="primary_size"):
        c.replay(output)
    sidecar = tmp_path / "table.json"
    atomic_json(sidecar, [])
    atomic_json(output, {e.TABLES[0]: dict(e.ref(sidecar), count=1)})
    with pytest.raises(ValueError, match="compact_sidecar"):
        c.replay(output)

    # Each historical wrapper used to reload all tables before the same reduction.
    work_path = tmp_path / "work.json"
    atomic_json(work_path, dict(raw=str(tmp_path), protocol_owner_rows=[]))
    compact = {"work_reference": e.ref(work_path)}
    sidecars = set()
    for name in e.TABLES:
        table = tmp_path / (name + ".json")
        atomic_json(table, [])
        compact[name] = dict(e.ref(table), count=0)
        sidecars.add(table)
    atomic_json(output, compact)
    reads = []
    protocols = []
    read_bytes = Path.read_bytes

    def counted_read(path):
        if path in sidecars:
            reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counted_read)
    monkeypatch.setattr(replay_owner, "protocol_rows", lambda _: [])
    monkeypatch.setattr(replay_owner, "validate", lambda _, name: protocols.append(name))
    monkeypatch.setattr(replay_owner, "_base_replay", lambda _: dict(passed=True))
    assert c.replay(output)["passed"]
    assert protocols == ["conformal_risk_protocol"]
    assert all(reads.count(table) == 1 for table in sidecars)


def test_interleaved_generations(work, tmp_path):
    """SCENARIO-REPORT-9591-V812-CONTROLS: private replay releases large legacy heaps on exit."""
    source = tmp_path / "interleaved.py"
    source.write_text(
        "import sys, json\nfrom pathlib import Path\n"
        + "sys.path[:0] = "
        + repr([str(e.ROOT / "python"), str(e.ROOT)])
        + "\n"
        + "from carnot.reporting import v812_contract as c\n"
        + "from carnot.reporting.current_work_receipt import atomic_json\n"
        + "from carnot.reporting.historical_contract_inputs import original_root\n"
        + "root = Path("
        + repr(str(tmp_path))
        + ")\n"
        + "work = json.loads(Path("
        + repr(str(Path(work["raw"]) / "work.json"))
        + ").read_bytes())\n"
        + "modules = [c.previous, c]\noutputs = []\n"
        + "for module, (generation, date) in zip(modules, [(811, '20261129'), (812, '20261130')]):\n"
        + "    current = work if generation == 812 else module.measure(original_root(root / str(generation), generation), root / f'raw{generation}', date)\n"
        + "    path = root / f'v{generation}.json'\n"
        + "    atomic_json(path, module.build(current, {}))\n    outputs.append(path)\n"
        + "for index in [1, 0, 1]:\n    assert modules[index].replay(outputs[index])['passed']\n"
    )
    receipt = c.legacy.lifecycle.child(
        "interleaved_generations",
        [
            "env",
            "--unset=PYTHONPATH",
            "--unset=COVERAGE_FILE",
            "--unset=COVERAGE_RCFILE",
            "--unset=COVERAGE_CORE",
            "--unset=COVERAGE_PROCESS_START",
            "--chdir=" + str(tmp_path),
            sys.executable,
            "-u",
            str(source),
        ],
        tmp_path / "replay_logs",
        deadline=1200,
        heartbeat=30,
    )
    assert receipt["passed"], (
        Path(receipt["stdout_path"]).read_text() + Path(receipt["stderr_path"]).read_text()
    )


def test_rehashed_false_protocols_rejected(work, tmp_path):
    """REQ-REPORT-9591-V812: new hashes never turn false protocols into original owners."""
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
        with pytest.raises(ValueError):
            c.replay(output)


@pytest.mark.parametrize("machine", ["[bad]", "{}", "tasks: []"])
def test_invalid_machine_contract(tmp_path, machine):
    """REQ-REPORT-9591-V812: malformed fenced YAML cannot become an execution contract."""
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
        (791, "experiment_9300_v791_victris_conformal_belief_bot.json"),
        (792, "experiment_9314_v792_victris_td_calibration_replay.json"),
        (793, "experiment_9325_v793_contract.json"),
        (805, "experiment_9493_v805_contract.json"),
        (806, "experiment_9507_v806_contract.json"),
        (807, "experiment_9521_v807_contract.json"),
        (808, "experiment_9535_v808_contract.json"),
        (809, "experiment_9549_v809_contract.json"),
        (810, "experiment_9563_v810_contract.json"),
        (811, "experiment_9577_v811_contract.json"),
    ],
)
def test_reused_contract_root_rejects_post_run_pollution(tmp_path, generation, post_run):
    """SCENARIO-REPORT-9591-V812-CONTROLS: copied hashes cannot hide post-run results."""
    root = original_root(tmp_path / "historical", generation)
    (root / "results" / post_run).write_text("{}\n")
    with pytest.raises(ValueError, match="historical_input_drift"):
        original_root(root, generation)
