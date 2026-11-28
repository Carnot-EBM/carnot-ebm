"""REQ-REPORT-9311-V792: qualify fourteen private replay shards with split V788-contract node shards, isolated V780-V791 roots, and compact authenticated tables."""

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

from carnot.reporting import v791_contract as previous
from carnot.reporting import v792_contract_evidence as e
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash

Json = dict[str, Any]
legacy = previous.legacy
_measure, _build, _replay = previous.measure, previous.build, previous.replay
_main, _binding = previous._main, previous.binding
V788_CONTRACT_FILE = "tests/python/test_v788_contract_9255.py"
V788_VICTRIS_FILE = "tests/python/test_victris_energy_bot_9258.py"
V788_CONTRACT_A_NODES = [
    f"{V788_CONTRACT_FILE}::test_private_cli_budget_includes_publication_and_replay",
    f"{V788_CONTRACT_FILE}::test_large_historical_target_rejects_pollution",
    f"{V788_CONTRACT_FILE}::test_retained_cold_logs_reject_pollution",
    f"{V788_CONTRACT_FILE}::test_historical_digest_invalidates_restored_mtime",
    f"{V788_CONTRACT_FILE}::test_protocol_owners_all_four_and_false_rehash",
    f"{V788_CONTRACT_FILE}::test_historical_roots_v782_to_v787_and_pollution",
    f"{V788_CONTRACT_FILE}::test_prior_protocol_rosters_remain_original",
    f"{V788_CONTRACT_FILE}::test_private_shard_commands_and_full_obligations",
    f"{V788_CONTRACT_FILE}::test_coverage_list_parity_and_mismatch_regression_control",
    f"{V788_CONTRACT_FILE}::test_owned_scope_excludes_unchanged_protocol_owner",
    f"{V788_CONTRACT_FILE}::test_external_failure_operand_kind",
]
V788_CONTRACT_B_NODES = [
    f"{V788_CONTRACT_FILE}::test_malformed_planner_identity_is_blocked",
    f"{V788_CONTRACT_FILE}::test_missing_design_names_its_operand",
    f"{V788_CONTRACT_FILE}::test_malformed_yaml_container_is_blocked",
    f"{V788_CONTRACT_FILE}::test_shared_measurement_deadline_reserves_verification",
    f"{V788_CONTRACT_FILE}::test_checkout_and_complete_contract_scope",
    f"{V788_CONTRACT_FILE}::test_private_cli_and_interleaved_replays",
    f"{V788_CONTRACT_FILE}::test_missing_inputs_and_changed_owner",
    f"{V788_CONTRACT_FILE}::test_complete_object_mutations_and_collisions",
    f"{V788_CONTRACT_FILE}::test_external_absence_and_protocol_failure_controls",
    f"{V788_CONTRACT_FILE}::test_orchestration_and_partitioned_supervisor",
    V788_VICTRIS_FILE,
]
SHARDS = [
    *[
        s
        for s in previous.SHARDS
        if s[0]
        not in {
            "direct_consumers_v788_contract",
            "direct_consumers_v788_capstone",
            "direct_consumers_v789",
            "direct_consumers_v790",
        }
    ],
    ("direct_consumers_v788_contract_a", V788_CONTRACT_A_NODES),
    ("direct_consumers_v788_contract_b", V788_CONTRACT_B_NODES),
    (
        "direct_consumers_v788_capstone",
        [
            "tests/python/test_v788_capstone_9268.py",
        ],
    ),
    (
        "direct_consumers_v789",
        [
            "tests/python/test_v789_contract_9269.py",
            "tests/python/test_v789_capstone_9282.py",
            "tests/python/test_victris_epo_trainer_9272.py",
        ],
    ),
    (
        "direct_consumers_v790",
        [
            "tests/python/test_v790_contract_9283.py",
            "tests/python/test_v790_capstone_9296.py",
            "tests/python/test_victris_ensemble_selfplay_9286.py",
        ],
    ),
    (
        "direct_consumers_v791_contract",
        [
            "tests/python/test_v791_contract_9297.py",
        ],
    ),
    (
        "direct_consumers_v791_victris",
        [
            "tests/python/test_victris_conformal_belief_9300.py",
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
    """Reuse private shard construction with V792 identity and immutable V780-V791 inputs."""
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
        "direct_consumers_v788_contract_b",
        "direct_consumers_v788_capstone",
        "direct_consumers_v789",
        "direct_consumers_v790",
        "direct_consumers_v791_victris",
    ]:
        deadlines[shard_name] = 1200
    deadlines["direct_consumers_v791_contract"] = 1800
    work["scope"]["deferred_validation_obligations"] = [
        dict(
            node_file=p,
            producer_reference=e.ref(e.ROOT / p),
            required_by=task,
            current_qualification_credit=0,
        )
        for p, task in [
            ("tests/python/test_causal_validation_9181.py", "exp9313-forward-qualification"),
            ("tests/python/test_v788_corpus_prefilter_9256.py", "exp9312-validation-remediation"),
            ("tests/python/test_v789_corpus_prefilter_9270.py", "exp9312-validation-remediation"),
            (
                "tests/python/test_v789_forward_qualification_9271.py",
                "exp9313-forward-qualification",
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
        return dict(
            legacy.lifecycle.child(
                command["name"],
                command["argv"],
                raw / "validation",
                deadline=work["scope"]["validation_command_deadlines_s"].get(command["name"], 600),
                heartbeat=30,
            )
        )

    commands = work["scope"]["commands"]
    with binding(), ThreadPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(run, commands[:15]))
        checks.extend(run(command) for command in commands[15:])
        for receipt in checks:
            receipt["scope_sha256"] = canonical_hash(work["scope"])
        coverage = legacy.lifecycle.measured(
            sorted(raw.glob(".coverage.*")),
            work["scope"]["owned_changed_paths"],
            raw / "combined_coverage",
        )
        health = legacy.lifecycle.child(
            "global_python_suite",
            [str(e.ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
            raw / "repository_health",
            deadline=600,
            heartbeat=30,
            scope="repository_health",
        )
    return dict(checks=checks, owned_statement_coverage=coverage, repository_health=health)


def build(work: Json, validation: Json) -> Json:
    """Only current affected checks qualify readiness; historical zeros remain historical."""
    with binding():
        value = dict(_build(work, validation))
    value.update(
        schema="carnot.v792_contract.v1",
        experiment_id=9311,
        task_id=e.TASK,
        milestone="2026.11.792",
        honest_verdict="complete_" + value["verdict_class"] + "_v792_contract",
        preserved_v788=work["inspection"]["preserved_v788"],
        preserved_v789=work["inspection"]["preserved_v789"],
        preserved_v790=work["inspection"]["preserved_v790"],
        preserved_v791=work["inspection"]["preserved_v791"],
    )
    if not work["inspection"]["contract"]["rows"]:
        for index, row in enumerate(value["rows"]):
            row.update(unit_id=f"exp{9311 + index}", group_id=f"exp{9311 + index}")
    value["validation_scope_manifest"] = e.compact_table(
        Path(work["raw"]), "validation_scope_manifest", work["scope"]
    )
    value["methodology_note"] = (
        "Authenticate original human source, four immutable protocol owners, and V789-V791 primaries; isolate V780-V791 roots; split V788-contract consumer shard into two disjoint node-list shards and add V791 contract and Victris shards; execute fourteen consumer shards and exact owned coverage; bind fourteen complete ordered V792 tasks. Bulky tables retain hashed sidecars. No model load, generation, queue activation or independent generalization."
    )
    value["acceptance_gates"]["replay_authority"]["condition"] = (
        "All fourteen private consumer shards, isolated V780-V791 roots, owned coverage at 100 percent with zero exclusions, scoped checks, E2E-018/021 and cold replay pass."
    )
    value["acceptance_gates"]["replay_authority"]["principle"] = (
        "Fourteen split consumer shards, isolated V780-V791 roots, exact coverage file-set parity and fresh-process cold replay must all pass."
    )
    value["field_principles"].update(
        historical_input_roots="Successor queues cannot contaminate historical test authority or bloat primary JSON.",
        consumer_shard_rows="Splitting v788_contract into two disjoint node shards and isolating v791_contract eliminates 1200s timeouts without dropping any test.",
        replay_authority_ready_score="Fourteen split consumer shards, isolated V780-V791 roots, exact coverage file-set parity and fresh-process cold replay must all pass.",
        validation_scope_manifest="Contract checks grant no omitted-test credit for Exp9312 or Exp9313.",
        preserved_v789="Historical V789 outcomes remain immutable facts.",
        preserved_v790="Historical V790 outcomes remain immutable facts.",
        preserved_v791="Historical V791 outcomes remain immutable facts.",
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
    deadline = min(float(os.environ.get("CARNOT_V792_DEADLINE", started + 4800)), started + 4800)
    supervisor = legacy.lifecycle.child

    def bounded(name: str, *args: Any, **kwargs: Any) -> Json:
        reserve = 300 if name in {"cold_replay", "adversarial", "strict_rows"} else 1500
        kwargs["deadline"] = min(
            kwargs.get("deadline", 600), max(0, deadline - reserve - time.monotonic())
        )
        return dict(supervisor(name, *args, **kwargs))

    mapped = [
        "20261117" if a == "20261122" else "invalid" if a in {"20261117", "20261121"} else a
        for a in args
    ]
    original_measure = measure
    with (
        patch(__name__ + ".measure", lambda root, raw, _: original_measure(root, raw, "20261122")),
        binding(),
        patch.object(legacy.lifecycle, "child", bounded),
        patch.dict(
            os.environ,
            CARNOT_V783_DEADLINE=str(deadline),
            CARNOT_V789_DEADLINE=str(deadline),
            CARNOT_V790_DEADLINE=str(deadline),
            CARNOT_V791_DEADLINE=str(deadline),
            CARNOT_V792_DEADLINE=str(deadline),
        ),
    ):
        return int(_main(mapped))
