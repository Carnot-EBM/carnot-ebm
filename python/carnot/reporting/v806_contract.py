"""REQ-REPORT-9507-V806: qualify twenty private replay shards with split V788-contract node shards, isolated V780-V805 roots, bounded LRU YAML cache, and compact authenticated tables."""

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

from carnot.reporting import v805_contract as previous
from carnot.reporting import v806_contract_evidence as e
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
        "direct_consumers_v805_contract",
        [
            "tests/python/test_v805_contract_9493.py",
        ],
    ),
    (
        "direct_consumers_v805_victris",
        [
            "tests/python/test_victris_cfr_opponent_search_9496.py",
        ],
    ),
    (
        "direct_consumers_v805_capstone",
        [
            "tests/python/test_v805_capstone_9506.py",
        ],
    ),
]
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
    """Reuse private shard construction with V806 identity and immutable V780-V805 inputs."""
    partition = verify_v788_contract_partition()
    with binding():
        work = dict(_measure(root, raw, date))
    for command in work["scope"]["commands"]:
        if command["name"] in {"ruff_check", "ruff_format", "spec_coverage"}:
            command["argv"] = list(dict.fromkeys(arg.split("::", 1)[0] for arg in command["argv"]))
    dedup_hashes: dict[str, Json] = {}
    for entry in work["scope"]["code_test_hashes"]:
        clean_path = Path(str(entry["path"]).split("::", 1)[0])
        dedup_hashes.setdefault(str(clean_path), e.ref(clean_path))
    work["scope"]["code_test_hashes"] = list(dedup_hashes.values())
    work["scope"]["v788_contract_node_partition"] = partition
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
    ]:
        deadlines[shard_name] = 1200
    for shard_name in [
        "direct_consumers_v788_contract_b",
        "direct_consumers_v791_contract",
        "direct_consumers_v792_contract",
        "direct_consumers_v793_contract",
        "direct_consumers_v805_contract",
        "direct_consumers_v805_capstone",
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
            ("tests/python/test_causal_validation_9181.py", "exp9509-forward-qualification"),
            ("tests/python/test_v788_corpus_prefilter_9256.py", "exp9508-validation-closure"),
            ("tests/python/test_v789_corpus_prefilter_9270.py", "exp9508-validation-closure"),
            (
                "tests/python/test_v789_forward_qualification_9271.py",
                "exp9509-forward-qualification",
            ),
            (
                "tests/python/test_v793_validation_remediation_9326.py",
                "exp9508-validation-closure",
            ),
        ]
    ]
    atomic_json(raw / "frozen_scope.json", work["scope"])
    atomic_json(raw / "work.json", work)
    return work


def qualify(work: Json) -> Json:
    """Supervise each private shard once; measure exactly the owned implementation files."""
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
    with binding(), ThreadPoolExecutor(max_workers=8) as pool:
        checks = list(pool.map(run, commands[:21]))
        checks.extend(run(command) for command in commands[21:])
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
    value.update(
        schema="carnot.v806_contract.v1",
        experiment_id=9507,
        task_id=e.TASK,
        milestone="2026.11.806",
        honest_verdict="complete_" + value["verdict_class"] + "_v806_contract",
        preserved_v788=work["inspection"]["preserved_v788"],
        preserved_v789=work["inspection"]["preserved_v789"],
        preserved_v790=work["inspection"]["preserved_v790"],
        preserved_v791=work["inspection"]["preserved_v791"],
        preserved_v792=work["inspection"]["preserved_v792"],
        preserved_v793=work["inspection"]["preserved_v793"],
        preserved_v794_v804=work["inspection"]["preserved_v794_v804"],
        preserved_v805=work["inspection"]["preserved_v805"],
    )
    if not work["inspection"]["contract"]["rows"]:
        for index, row in enumerate(value["rows"]):
            row.update(unit_id=f"exp{9507 + index}", group_id=f"exp{9507 + index}")
    value["validation_scope_manifest"] = e.compact_table(
        Path(work["raw"]), "validation_scope_manifest", work["scope"]
    )
    value["methodology_note"] = (
        "Authenticate original human source, four immutable protocol owners, and V789-V805 primaries; isolate V780-V805 roots and preserve V794-V804 lineage; repair _YAML_CACHE with bytes-only >=1MB LRU cap of 2 and deepcopy return; memoize read-only historical root setup; keep V788-contract split into two disjoint node-list shards with 1800s headroom on part_b and add V805 contract, victris, and capstone shards; execute twenty consumer shards and exact owned coverage; bind fourteen complete ordered V806 tasks. Bulky tables retain hashed sidecars. No model load, generation, queue activation or independent generalization."
    )
    value["acceptance_gates"]["replay_authority"]["condition"] = (
        "All twenty private consumer shards, isolated V780-V805 roots, owned coverage at 100 percent with zero exclusions, scoped checks, E2E-018/021 and cold replay pass."
    )
    value["acceptance_gates"]["replay_authority"]["principle"] = (
        "Twenty split consumer shards, isolated V780-V805 roots, exact coverage file-set parity and fresh-process cold replay must all pass."
    )
    value["field_principles"].update(
        historical_input_roots="Successor queues cannot contaminate historical test authority or bloat primary JSON.",
        consumer_shard_rows="Twenty bounded consumer shards with 1800s headroom on v788_contract_b, v791-v793 contract, v805_contract, and v805_capstone shards plus bounded LRU YAML cache eliminate timeouts and memory leaks without dropping any test.",
        replay_authority_ready_score="Twenty split consumer shards, isolated V780-V805 roots, exact coverage file-set parity and fresh-process cold replay must all pass.",
        validation_scope_manifest="Contract checks grant no omitted-test credit for Exp9508 or Exp9509.",
        preserved_v789="Historical V789 outcomes remain immutable facts.",
        preserved_v790="Historical V790 outcomes remain immutable facts.",
        preserved_v791="Historical V791 outcomes remain immutable facts.",
        preserved_v792="Historical V792 outcomes remain immutable facts.",
        preserved_v793="Historical V793 outcomes remain immutable facts.",
        preserved_v794_v804="Historical V794-V804 preserved queues, designs, and zero-execution retrospectives remain immutable facts.",
        preserved_v805="Historical V805 outcomes remain immutable facts.",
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
    deadline = min(float(os.environ.get("CARNOT_V806_DEADLINE", started + 4800)), started + 4800)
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
        ),
    ):
        return int(_main(mapped))
