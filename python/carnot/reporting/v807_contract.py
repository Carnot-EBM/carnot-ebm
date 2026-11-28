"""REQ-REPORT-9521-V807: qualify twenty-three private replay shards with serial no-trace Victris latency shards, isolated V780-V806 roots, bounded LRU YAML cache, and compact authenticated tables."""

import ast
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from unittest.mock import patch

from carnot.reporting import v806_contract as previous
from carnot.reporting import v807_contract_evidence as e
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash

Json = dict[str, Any]
legacy = previous.legacy
_measure, _build, _replay = previous.measure, previous.build, previous.replay
_main, _binding = previous._main, previous.binding
V788_CONTRACT_FILE = previous.V788_CONTRACT_FILE
V788_VICTRIS_FILE = previous.V788_VICTRIS_FILE
V788_CONTRACT_A_NODES = previous.V788_CONTRACT_A_NODES
V788_CONTRACT_B_NODES = previous.V788_CONTRACT_B_NODES
SHARDS = [
    *previous.SHARDS,
    (
        "direct_consumers_v806_contract",
        [
            "tests/python/test_v806_contract_9507.py",
        ],
    ),
    (
        "direct_consumers_v806_victris",
        [
            "tests/python/test_victris_consistent_exploitation_9510.py",
        ],
    ),
    (
        "direct_consumers_v806_capstone",
        [
            "tests/python/test_v806_capstone_9520.py",
        ],
    ),
]
VICTRIS_LATENCY_SHARDS = frozenset(
    (
        "direct_consumers_v791_victris",
        "direct_consumers_v792_victris",
        "direct_consumers_v805_victris",
        "direct_consumers_v806_victris",
    )
)
CHECKS = [
    "owned_tests",
    *[name for name, _ in SHARDS],
    "ruff_check",
    "ruff_format",
    "strict_mypy",
    "spec_coverage",
]
MAX_PRIMARY_BYTES = 10_485_760


def _expand_shard_nodes(items: list[str]) -> list[str]:
    """Expand file or explicit pytest node targets into canonical file::test_name IDs."""
    nodes: list[str] = []
    for item in items:
        if "::" in item:
            nodes.append(item)
        else:
            tree = ast.parse((e.ROOT / item).read_bytes())
            nodes.extend(
                f"{item}::{node.name}"
                for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
            )
    return nodes


def verify_v788_contract_partition() -> Json:
    """Verify v788_contract_a and v788_contract_b form an exact disjoint cover of 9255 + 9258."""
    shard_map = dict(SHARDS)
    nodes_a = _expand_shard_nodes(shard_map["direct_consumers_v788_contract_a"])
    nodes_b = _expand_shard_nodes(shard_map["direct_consumers_v788_contract_b"])
    expected = _expand_shard_nodes([V788_CONTRACT_FILE, V788_VICTRIS_FILE])
    disjoint = len(set(nodes_a) & set(nodes_b)) == 0 and len(nodes_a) + len(nodes_b) == len(
        set(nodes_a) | set(nodes_b)
    )
    complete = nodes_a + nodes_b == expected
    if not (disjoint and complete and len(nodes_a) == 11 and len(nodes_b) == 14):
        raise ValueError("v788_contract_shard_partition_drift")
    return dict(
        v788_contract_a_nodes=nodes_a,
        v788_contract_b_nodes=nodes_b,
        expected_nodes=expected,
        union_count=len(expected),
        disjoint=disjoint,
        complete=complete,
    )


@contextmanager
def binding() -> Iterator[None]:
    """Restore all predecessor bindings so interleaved historical replay keeps its identity."""
    with (
        patch.multiple(
            previous,
            e=e,
            SHARDS=SHARDS,
            CHECKS=CHECKS,
            measure=measure,
            build=build,
            replay=replay,
            qualify=qualify,
            receipts_pass=receipts_pass,
        ),
        _binding(),
    ):
        yield


def compact_guard(value: Json) -> None:
    """Reject oversized primary bytes before checkers or consumers allocate them."""
    if len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode()) >= MAX_PRIMARY_BYTES:
        raise ValueError("primary_size")


def receipts_pass(work: Json, validation: Json) -> bool:
    """Statement coverage must name exactly the frozen owned list in the same order."""
    owned = work["scope"].get("owned_changed_paths", [])
    coverage = validation.get("owned_statement_coverage", {})
    if owned != e.OWNED or [r.get("path") for r in coverage.get("files", [])] != owned:
        return False
    with binding():
        return bool(legacy.receipts_pass(work, validation))


def measure(root: Path, raw: Path, date: str) -> Json:
    """Reuse private shard construction with V807 identity, immutable V780-V806 inputs, and serial no-trace Victris commands."""
    partition = verify_v788_contract_partition()
    with binding():
        work = dict(_measure(root, raw, date))
    for command in work["scope"]["commands"]:
        if command["name"] in {"ruff_check", "ruff_format", "spec_coverage"}:
            command["argv"] = list(dict.fromkeys(arg.split("::", 1)[0] for arg in command["argv"]))
        elif command["name"] == "owned_tests":
            shard_config = str(raw / "coverage_shards.ini")
            command["argv"] = [
                "COVERAGE_RCFILE=" + shard_config
                if arg.startswith("COVERAGE_RCFILE=")
                else "--rcfile=" + shard_config
                if arg.startswith("--rcfile=")
                else arg
                for arg in command["argv"]
            ]
        elif command["name"] in VICTRIS_LATENCY_SHARDS:
            argv = [
                arg
                for arg in command["argv"]
                if not arg.startswith(("COVERAGE_FILE=", "COVERAGE_RCFILE=", "--rcfile="))
            ]
            if "-m" in argv and "coverage" in argv:
                cov_idx = argv.index("coverage")
                del argv[cov_idx - 1 : cov_idx + 2]
            command["argv"] = [
                argv[0],
                "--unset=COVERAGE_FILE",
                "--unset=COVERAGE_RCFILE",
                "--unset=COVERAGE_PROCESS_START",
                *argv[1:],
            ]
    for shard in work["scope"]["consumer_shards"]:
        if shard["shard_name"] in VICTRIS_LATENCY_SHARDS:
            shard["execution_lane"] = "serial_no_trace"
            shard["coverage_shard_path"] = None
        else:
            shard["execution_lane"] = "parallel_coverage"
    dedup_hashes: dict[str, Json] = {}
    for entry in work["scope"]["code_test_hashes"]:
        clean_path = Path(str(entry["path"]).split("::", 1)[0])
        dedup_hashes.setdefault(str(clean_path), e.ref(clean_path))
    work["scope"]["code_test_hashes"] = list(dedup_hashes.values())
    work["scope"]["v788_contract_node_partition"] = partition
    work["scope"]["victris_latency_shards"] = sorted(VICTRIS_LATENCY_SHARDS)
    deadlines = work["scope"]["validation_command_deadlines_s"]
    deadlines.pop("direct_consumers_v788_contract", None)
    for shard_name in [
        "direct_consumers_v788_contract_a",
        "direct_consumers_v788_capstone",
        "direct_consumers_v789",
        "direct_consumers_v790",
        "direct_consumers_v791_victris",
        "direct_consumers_v792_victris",
        "direct_consumers_v805_victris",
        "direct_consumers_v806_victris",
    ]:
        deadlines[shard_name] = 1200
    for shard_name in [
        "direct_consumers_v788_contract_b",
        "direct_consumers_v791_contract",
        "direct_consumers_v792_contract",
        "direct_consumers_v793_contract",
        "direct_consumers_v805_contract",
        "direct_consumers_v805_capstone",
        "direct_consumers_v806_contract",
        "direct_consumers_v806_capstone",
    ]:
        deadlines[shard_name] = 1800
    work["scope"]["deferred_validation_obligations"] = [
        dict(
            node_file=p,
            producer_reference=e.ref(e.ROOT / p),
            required_by=task,
            current_qualification_credit=0,
        )
        for p, task in [
            ("tests/python/test_causal_validation_9181.py", "exp9523-forward-qualification"),
            ("tests/python/test_v788_corpus_prefilter_9256.py", "exp9522-validation-closure"),
            ("tests/python/test_v789_corpus_prefilter_9270.py", "exp9522-validation-closure"),
            (
                "tests/python/test_v789_forward_qualification_9271.py",
                "exp9523-forward-qualification",
            ),
            (
                "tests/python/test_v793_validation_remediation_9326.py",
                "exp9522-validation-closure",
            ),
        ]
    ]
    atomic_json(raw / "frozen_scope.json", work["scope"])
    atomic_json(raw / "work.json", work)
    return work


def qualify(work: Json) -> Json:
    """Supervise 19 parallel reporting shards + owned_tests with coverage, then run 4 Victris shards serially without coverage tracing."""
    raw = Path(work["raw"])

    def run(command: Json) -> Json:
        e.progress(f"{command['name']}_before")
        result = dict(
            legacy.lifecycle.child(
                command["name"],
                command["argv"],
                raw / "validation",
                deadline=work["scope"]["validation_command_deadlines_s"].get(command["name"], 600),
                heartbeat=30,
            )
        )
        e.progress(f"{command['name']}_after")
        return result

    commands = work["scope"]["commands"]
    parallel_commands = [cmd for cmd in commands[:24] if cmd["name"] not in VICTRIS_LATENCY_SHARDS]
    serial_victris_commands = [
        cmd for cmd in commands[:24] if cmd["name"] in VICTRIS_LATENCY_SHARDS
    ]
    tail_commands = list(commands[24:])
    with binding():
        with ThreadPoolExecutor(max_workers=8) as pool:
            parallel_checks = list(pool.map(run, parallel_commands))
        e.progress("victris_serial_no_trace_before")
        serial_victris_checks = [run(command) for command in serial_victris_commands]
        e.progress("victris_serial_no_trace_after")
        tail_checks = [run(command) for command in tail_commands]
        checks = [*parallel_checks, *serial_victris_checks, *tail_checks]
        for receipt in checks:
            receipt["scope_sha256"] = canonical_hash(work["scope"])
        e.progress("combined_coverage_before")
        coverage = legacy.lifecycle.measured(
            sorted(raw.glob(".coverage.*")),
            work["scope"]["owned_changed_paths"],
            raw / "combined_coverage",
        )
        e.progress("combined_coverage_after")
        e.progress("global_python_suite_before")
        health = legacy.lifecycle.child(
            "global_python_suite",
            [str(e.ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
            raw / "repository_health",
            deadline=600,
            heartbeat=30,
            scope="repository_health",
        )
        e.progress("global_python_suite_after")
    return dict(checks=checks, owned_statement_coverage=coverage, repository_health=health)


def build(work: Json, validation: Json) -> Json:
    """Only current affected checks qualify readiness; historical zeros remain historical."""
    with binding():
        value = dict(_build(work, validation))
    verdict_class = (
        "positive"
        if (
            value["verdict_class"] == "null"
            and value["contract_ready_score"] == 1
            and value["replay_authority_ready_score"] == 1
            and value["required_checks_passed"]
        )
        else value["verdict_class"]
    )
    consumer_shard_rows = [
        dict(
            row,
            execution_lane=(
                "serial_no_trace"
                if row["shard_name"] in VICTRIS_LATENCY_SHARDS
                else "parallel_coverage"
            ),
            coverage_shard_path=(
                None
                if row["shard_name"] in VICTRIS_LATENCY_SHARDS
                else row.get("coverage_shard_path")
            ),
        )
        for row in value["consumer_shard_rows"]
    ]
    value.update(
        schema="carnot.v807_contract.v1",
        experiment_id=9521,
        task_id=e.TASK,
        milestone="2026.11.807",
        inference_substrate="cpu_deterministic_contract",
        verdict_class=verdict_class,
        honest_verdict="complete_" + verdict_class + "_v807_contract",
        consumer_shard_rows=consumer_shard_rows,
        preserved_v788=work["inspection"]["preserved_v788"],
        preserved_v789=work["inspection"]["preserved_v789"],
        preserved_v790=work["inspection"]["preserved_v790"],
        preserved_v791=work["inspection"]["preserved_v791"],
        preserved_v792=work["inspection"]["preserved_v792"],
        preserved_v793=work["inspection"]["preserved_v793"],
        preserved_v794_v804=work["inspection"]["preserved_v794_v804"],
        preserved_v805=work["inspection"]["preserved_v805"],
        preserved_v806=work["inspection"]["preserved_v806"],
    )
    if not work["inspection"]["contract"]["rows"]:
        for index, row in enumerate(value["rows"]):
            row.update(unit_id=f"exp{9521 + index}", group_id=f"exp{9521 + index}")
    value["per_unit_rows"] = value["rows"]
    value["full_task_digest"] = value["canonical_task_hash"]
    value["validation_scope_manifest"] = e.compact_table(
        Path(work["raw"]), "validation_scope_manifest", work["scope"]
    )
    value["compact_table_references"] = {name: value[name] for name in e.TABLES}
    value["methodology_note"] = (
        "Authenticate original human source, four immutable protocol owners, and V789-V806 primaries; isolate V780-V806 roots and preserve V794-V804 lineage; keep _YAML_CACHE bytes-only >=1MB LRU cap of 2 and deepcopy return; memoize read-only historical root setup; keep V788-contract split into two disjoint node-list shards with 1800s headroom on part_b and add V806 contract, victris, and capstone shards; execute 19 reporting shards + owned_tests in the 8-worker parallel coverage pool and run all 4 latency-sensitive Victris shards serially without coverage tracing after the parallel pool drains; bind fourteen complete ordered V807 tasks. Bulky tables retain hashed sidecars. No model load, generation, queue activation or independent generalization."
    )
    value["acceptance_gates"]["replay_authority"]["condition"] = (
        "All twenty-three private consumer shards (19 parallel coverage reporting shards + 4 serial no-trace Victris shards), isolated V780-V806 roots, owned coverage at 100 percent with zero exclusions, scoped checks, E2E-018/021 and cold replay pass."
    )
    value["acceptance_gates"]["replay_authority"]["principle"] = (
        "Twenty-three split consumer shards across parallel reporting coverage and serial no-trace Victris lanes, isolated V780-V806 roots, exact coverage file-set parity and fresh-process cold replay must all pass."
    )
    value["field_principles"].update(
        historical_input_roots="Successor queues cannot contaminate historical test authority or bloat primary JSON.",
        consumer_shard_rows="Twenty-three bounded consumer shards with 19 parallel coverage reporting shards and 4 serial no-trace Victris latency shards eliminate parallel contention and trace-hook overhead without dropping any test or weakening any <5.0ms assertion.",
        replay_authority_ready_score="Twenty-three split consumer shards, isolated V780-V806 roots, exact coverage file-set parity and fresh-process cold replay must all pass.",
        validation_scope_manifest="Contract checks grant no omitted-test credit for Exp9522 or Exp9523.",
        preserved_v789="Historical V789 outcomes remain immutable facts.",
        preserved_v790="Historical V790 outcomes remain immutable facts.",
        preserved_v791="Historical V791 outcomes remain immutable facts.",
        preserved_v792="Historical V792 outcomes remain immutable facts.",
        preserved_v793="Historical V793 outcomes remain immutable facts.",
        preserved_v794_v804="Historical V794-V804 preserved queues, designs, and zero-execution retrospectives remain immutable facts.",
        preserved_v805="Historical V805 outcomes remain immutable facts.",
        preserved_v806="Historical V806 outcomes remain immutable facts.",
        per_unit_rows="Fourteen ordered V807 task contract rows bind exact task parity.",
        full_task_digest="Canonical SHA256 digest of the fourteen ordered V807 task objects.",
        compact_table_references="Hashed sidecar references keep primary JSON strictly below 10 MB.",
    )
    value["acceptance_gates"]["compactness"] = dict(
        condition="Primary JSON is strictly below 10 MB; all three compact sidecars authenticate",
        principle="Compact storage cannot omit validation obligations or weaken replay authority",
    )
    value["reproducibility_checksum"] = legacy.checksum(value)
    compact_guard(value)
    return value


def replay(path: Path) -> Json:
    """Reauthenticate compact tables and all four owners before the original cold reduction."""
    if path.stat().st_size >= MAX_PRIMARY_BYTES:
        raise ValueError("primary_size")
    value = json.loads(path.read_bytes())
    for name in e.TABLES:
        reference = value[name]
        sidecar = Path(reference["path"])
        if (
            e.ref(sidecar)["sha256"] != reference["sha256"]
            or len(json.loads(sidecar.read_bytes())) != reference["count"]
        ):
            raise ValueError("compact_sidecar_drift:" + name)
    with binding():
        return dict(_replay(path))


def main(argv: list[str] | None = None) -> int:
    """One monotonic budget reserves 1200 seconds for verification and 300 for publication."""
    args = sys.argv[1:] if argv is None else argv
    started = time.monotonic()
    deadline = min(float(os.environ.get("CARNOT_V807_DEADLINE", started + 4800)), started + 4800)
    supervisor = legacy.lifecycle.child

    def bounded(name: str, *args: Any, **kwargs: Any) -> Json:
        reserve = 300 if name in {"cold_replay", "adversarial", "strict_rows"} else 1500
        if name == "cold_replay":
            kwargs["deadline"] = max(kwargs.get("deadline", 600), 600)
        kwargs["deadline"] = min(
            kwargs.get("deadline", 600), max(0, deadline - reserve - time.monotonic())
        )
        return dict(supervisor(name, *args, **kwargs))

    mapped = [
        "20261117"
        if a == "20261128"
        else "invalid"
        if a in {"20261117", "20261121", "20261122"}
        else a
        for a in args
    ]
    original_measure = measure
    with (
        patch(__name__ + ".measure", lambda root, raw, _: original_measure(root, raw, "20261128")),
        binding(),
        patch.object(legacy.lifecycle, "child", bounded),
        patch.dict(
            os.environ,
            CARNOT_V783_DEADLINE=str(deadline),
            CARNOT_V789_DEADLINE=str(deadline),
            CARNOT_V790_DEADLINE=str(deadline),
            CARNOT_V791_DEADLINE=str(deadline),
            CARNOT_V792_DEADLINE=str(deadline),
            CARNOT_V793_DEADLINE=str(deadline),
            CARNOT_V805_DEADLINE=str(deadline),
            CARNOT_V806_DEADLINE=str(deadline),
            CARNOT_V807_DEADLINE=str(deadline),
        ),
    ):
        return int(_main(mapped))
