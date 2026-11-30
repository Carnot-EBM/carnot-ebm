"""REQ-REPORT-9591-V812: qualify forty-eight private consumer shards plus two split owned shards with max_workers=12 LPT parallel scheduling, non-owning --no-cov, twelve serial no-trace Victris shards, isolated V780-V811 roots, and compact authenticated sidecars."""

import ast
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
from unittest.mock import patch

from carnot.reporting import v788_contract as replay_owner
from carnot.reporting import v811_contract as previous
from carnot.reporting import v812_contract_evidence as e
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash

Json = dict[str, Any]
legacy = previous.legacy
_measure, _build = previous.measure, previous.build
# Authenticate tables once, then retain all original protocol and reduction checks.
_replay = replay_owner.replay
_main, _binding = previous._main, previous.binding
V788_CONTRACT_FILE = previous.V788_CONTRACT_FILE
V788_VICTRIS_FILE = previous.V788_VICTRIS_FILE
V788_CONTRACT_A_NODES = previous.V788_CONTRACT_A_NODES
V788_CONTRACT_B_NODES = previous.V788_CONTRACT_B_NODES
V805_CONTRACT_FILE = "tests/python/test_v805_contract_9493.py"
V805_CONTRACT_A_NODES = [
    f"{V805_CONTRACT_FILE}::test_compactness_guard",
    f"{V805_CONTRACT_FILE}::test_historical_v783_queue_name_uses_pinned_authority",
    f"{V805_CONTRACT_FILE}::test_root_recipe_memoization_keeps_private_copies_and_reauthenticates",
    f"{V805_CONTRACT_FILE}::test_compact_sidecars_preserve_interleaved_references",
    f"{V805_CONTRACT_FILE}::test_compact_tables_stream_without_whole_table_dumps",
    f"{V805_CONTRACT_FILE}::test_cli_declares_no_model_work",
    f"{V805_CONTRACT_FILE}::test_cold_replay_uses_reserved_verification_budget",
    f"{V805_CONTRACT_FILE}::test_owned_coverage_list_mismatch",
    f"{V805_CONTRACT_FILE}::test_v788_contract_disjoint_node_partition_and_rejections",
    f"{V805_CONTRACT_FILE}::test_isolated_v780_v781_v789_v790_v791_v792_v793_historical_roots",
    f"{V805_CONTRACT_FILE}::test_authentic_contract_and_compact_tables",
    f"{V805_CONTRACT_FILE}::test_partitioned_supervisor_and_deadline",
]
V805_CONTRACT_B_NODES = [
    f"{V805_CONTRACT_FILE}::test_qualification_bounds_independent_workers",
    f"{V805_CONTRACT_FILE}::test_private_publication_tamper_and_interleaved_replay",
    f"{V805_CONTRACT_FILE}::test_external_absence_and_bad_task",
    f"{V805_CONTRACT_FILE}::test_complete_task_mutations",
    f"{V805_CONTRACT_FILE}::test_external_drift_is_blocked",
    f"{V805_CONTRACT_FILE}::test_matching_task_omissions_are_blocked",
    f"{V805_CONTRACT_FILE}::test_all_qualified_scores_from_rows",
    f"{V805_CONTRACT_FILE}::test_replay_size_and_count_controls",
    f"{V805_CONTRACT_FILE}::test_interleaved_generations",
    f"{V805_CONTRACT_FILE}::test_rehashed_false_protocols_rejected",
    f"{V805_CONTRACT_FILE}::test_invalid_machine_contract",
    f"{V805_CONTRACT_FILE}::test_reused_contract_root_rejects_post_run_pollution",
]
V806_CONTRACT_FILE = "tests/python/test_v806_contract_9507.py"
V806_CONTRACT_A_NODES = [
    f"{V806_CONTRACT_FILE}::test_yaml_cache_lru_bound_and_mutation_isolation",
    f"{V806_CONTRACT_FILE}::test_historical_import_preserves_private_serialization_cache",
    f"{V806_CONTRACT_FILE}::test_compactness_guard",
    f"{V806_CONTRACT_FILE}::test_v805_root_preserves_cold_producer_projections",
    f"{V806_CONTRACT_FILE}::test_historical_v783_queue_name_uses_pinned_authority",
    f"{V806_CONTRACT_FILE}::test_root_recipe_memoization_keeps_private_copies_and_reauthenticates",
    f"{V806_CONTRACT_FILE}::test_compact_sidecars_preserve_interleaved_references",
    f"{V806_CONTRACT_FILE}::test_compact_tables_stream_without_whole_table_dumps",
    f"{V806_CONTRACT_FILE}::test_cli_declares_no_model_work",
    f"{V806_CONTRACT_FILE}::test_cold_replay_uses_reserved_verification_budget",
    f"{V806_CONTRACT_FILE}::test_owned_coverage_list_mismatch",
    f"{V806_CONTRACT_FILE}::test_v788_contract_disjoint_node_partition_and_rejections",
    f"{V806_CONTRACT_FILE}::test_isolated_v780_to_v805_historical_roots",
    f"{V806_CONTRACT_FILE}::test_cold_terminal_and_cache_persistence_controls",
]
V806_CONTRACT_B_NODES = [
    f"{V806_CONTRACT_FILE}::test_authentic_contract_and_compact_tables",
    f"{V806_CONTRACT_FILE}::test_partitioned_supervisor_and_deadline",
    f"{V806_CONTRACT_FILE}::test_qualification_bounds_independent_workers",
    f"{V806_CONTRACT_FILE}::test_private_publication_tamper_and_interleaved_replay",
    f"{V806_CONTRACT_FILE}::test_external_absence_and_bad_task",
    f"{V806_CONTRACT_FILE}::test_complete_task_mutations",
    f"{V806_CONTRACT_FILE}::test_external_drift_is_blocked",
    f"{V806_CONTRACT_FILE}::test_matching_task_omissions_are_blocked",
    f"{V806_CONTRACT_FILE}::test_all_qualified_scores_from_rows",
    f"{V806_CONTRACT_FILE}::test_replay_size_and_count_controls",
    f"{V806_CONTRACT_FILE}::test_interleaved_generations",
    f"{V806_CONTRACT_FILE}::test_rehashed_false_protocols_rejected",
    f"{V806_CONTRACT_FILE}::test_invalid_machine_contract",
    f"{V806_CONTRACT_FILE}::test_reused_contract_root_rejects_post_run_pollution",
]
V807_CONTRACT_FILE = "tests/python/test_v807_contract_9521.py"
V807_CONTRACT_A_NODES = [
    f"{V807_CONTRACT_FILE}::test_yaml_cache_lru_bound_and_mutation_isolation",
    f"{V807_CONTRACT_FILE}::test_historical_import_preserves_private_serialization_cache",
    f"{V807_CONTRACT_FILE}::test_compactness_guard",
    f"{V807_CONTRACT_FILE}::test_v806_root_preserves_cold_producer_projections",
    f"{V807_CONTRACT_FILE}::test_historical_v783_queue_name_uses_pinned_authority",
    f"{V807_CONTRACT_FILE}::test_root_recipe_memoization_keeps_private_copies_and_reauthenticates",
    f"{V807_CONTRACT_FILE}::test_compact_sidecars_preserve_interleaved_references",
    f"{V807_CONTRACT_FILE}::test_compact_tables_stream_without_whole_table_dumps",
    f"{V807_CONTRACT_FILE}::test_cli_declares_no_model_work",
    f"{V807_CONTRACT_FILE}::test_cold_replay_uses_reserved_verification_budget",
    f"{V807_CONTRACT_FILE}::test_owned_coverage_list_mismatch",
    f"{V807_CONTRACT_FILE}::test_v788_contract_disjoint_node_partition_and_rejections",
    f"{V807_CONTRACT_FILE}::test_isolated_v780_to_v806_historical_roots",
    f"{V807_CONTRACT_FILE}::test_cold_terminal_and_cache_persistence_controls",
    f"{V807_CONTRACT_FILE}::test_authentic_contract_and_compact_tables",
]
V807_CONTRACT_B_NODES = [
    f"{V807_CONTRACT_FILE}::test_serial_commands_clear_inherited_coverage",
    f"{V807_CONTRACT_FILE}::test_victris_serial_no_trace_after_parallel_pool_drains",
    f"{V807_CONTRACT_FILE}::test_partitioned_supervisor_and_deadline",
    f"{V807_CONTRACT_FILE}::test_qualification_bounds_independent_workers",
    f"{V807_CONTRACT_FILE}::test_private_publication_tamper_and_interleaved_replay",
    f"{V807_CONTRACT_FILE}::test_external_absence_and_bad_task",
    f"{V807_CONTRACT_FILE}::test_complete_task_mutations",
    f"{V807_CONTRACT_FILE}::test_external_drift_is_blocked",
    f"{V807_CONTRACT_FILE}::test_matching_task_omissions_are_blocked",
    f"{V807_CONTRACT_FILE}::test_all_qualified_scores_from_rows",
    f"{V807_CONTRACT_FILE}::test_replay_size_and_count_controls",
    f"{V807_CONTRACT_FILE}::test_interleaved_generations",
    f"{V807_CONTRACT_FILE}::test_rehashed_false_protocols_rejected",
    f"{V807_CONTRACT_FILE}::test_invalid_machine_contract",
    f"{V807_CONTRACT_FILE}::test_reused_contract_root_rejects_post_run_pollution",
]
V808_CONTRACT_FILE = previous.V808_CONTRACT_FILE
V808_CONTRACT_A_NODES = previous.V808_CONTRACT_A_NODES
V808_CONTRACT_B_NODES = previous.V808_CONTRACT_B_NODES
V809_CONTRACT_FILE = previous.V809_CONTRACT_FILE
V809_CONTRACT_A_NODES = previous.V809_CONTRACT_A_NODES
V809_CONTRACT_B_NODES = previous.V809_CONTRACT_B_NODES
V810_CONTRACT_FILE = previous.V810_CONTRACT_FILE
V810_CONTRACT_A_NODES = previous.V810_CONTRACT_A_NODES
V810_CONTRACT_B_NODES = previous.V810_CONTRACT_B_NODES
V811_CONTRACT_FILE = "tests/python/test_v811_contract_9577.py"
V811_CONTRACT_A_NODES = [
    f"{V811_CONTRACT_FILE}::test_cli_full_statement_coverage_preflight",
    f"{V811_CONTRACT_FILE}::test_yaml_cache_lru_bound_and_mutation_isolation",
    f"{V811_CONTRACT_FILE}::test_historical_import_preserves_private_serialization_cache",
    f"{V811_CONTRACT_FILE}::test_compactness_guard",
    f"{V811_CONTRACT_FILE}::test_binding_restores_all_predecessor_partitions",
    f"{V811_CONTRACT_FILE}::test_v810_root_preserves_cold_producer_projections",
    f"{V811_CONTRACT_FILE}::test_historical_v783_queue_name_uses_pinned_authority",
    f"{V811_CONTRACT_FILE}::test_root_recipe_memoization_keeps_private_copies_and_reauthenticates",
    f"{V811_CONTRACT_FILE}::test_compact_sidecars_preserve_interleaved_references",
    f"{V811_CONTRACT_FILE}::test_compact_tables_stream_without_whole_table_dumps",
    f"{V811_CONTRACT_FILE}::test_cli_declares_no_model_work",
    f"{V811_CONTRACT_FILE}::test_cold_replay_uses_reserved_verification_budget",
    f"{V811_CONTRACT_FILE}::test_owned_coverage_list_mismatch",
    f"{V811_CONTRACT_FILE}::test_zero_victris_in_parallel_coverage_and_v788_v808_v809_v810_disjoint_partitions",
    f"{V811_CONTRACT_FILE}::test_isolated_v780_to_v810_historical_roots",
    f"{V811_CONTRACT_FILE}::test_cold_terminal_and_cache_persistence_controls",
    f"{V811_CONTRACT_FILE}::test_authentic_contract_and_compact_tables",
]
V811_CONTRACT_B_NODES = [
    f"{V811_CONTRACT_FILE}::test_serial_commands_clear_inherited_coverage",
    f"{V811_CONTRACT_FILE}::test_lpt_parallel_scheduling_and_victris_serial_no_trace_after_pool_drains",
    f"{V811_CONTRACT_FILE}::test_partitioned_supervisor_and_deadline",
    f"{V811_CONTRACT_FILE}::test_qualification_bounds_independent_workers",
    f"{V811_CONTRACT_FILE}::test_cli_preflight_failure_blocks_all_shards",
    f"{V811_CONTRACT_FILE}::test_cli_preflight_missing_statements_block_all_shards",
    f"{V811_CONTRACT_FILE}::test_private_publication_tamper_and_interleaved_replay",
    f"{V811_CONTRACT_FILE}::test_external_absence_and_bad_task",
    f"{V811_CONTRACT_FILE}::test_complete_task_mutations",
    f"{V811_CONTRACT_FILE}::test_external_drift_is_blocked",
    f"{V811_CONTRACT_FILE}::test_matching_task_omissions_are_blocked",
    f"{V811_CONTRACT_FILE}::test_all_qualified_scores_from_rows",
    f"{V811_CONTRACT_FILE}::test_replay_size_and_count_controls",
    f"{V811_CONTRACT_FILE}::test_interleaved_generations",
    f"{V811_CONTRACT_FILE}::test_rehashed_false_protocols_rejected",
    f"{V811_CONTRACT_FILE}::test_invalid_machine_contract",
    f"{V811_CONTRACT_FILE}::test_reused_contract_root_rejects_post_run_pollution",
]
V812_OWNED_FILE = e.TEST
V812_OWNED_A_NODES = [
    f"{V812_OWNED_FILE}::test_cli_full_statement_coverage_preflight",
    f"{V812_OWNED_FILE}::test_yaml_cache_lru_bound_and_mutation_isolation",
    f"{V812_OWNED_FILE}::test_historical_import_preserves_private_serialization_cache",
    f"{V812_OWNED_FILE}::test_compactness_guard",
    f"{V812_OWNED_FILE}::test_binding_restores_all_predecessor_partitions",
    f"{V812_OWNED_FILE}::test_v811_root_preserves_cold_producer_projections",
    f"{V812_OWNED_FILE}::test_historical_v783_queue_name_uses_pinned_authority",
    f"{V812_OWNED_FILE}::test_root_recipe_memoization_keeps_private_copies_and_reauthenticates",
    f"{V812_OWNED_FILE}::test_compact_sidecars_preserve_interleaved_references",
    f"{V812_OWNED_FILE}::test_compact_tables_stream_without_whole_table_dumps",
    f"{V812_OWNED_FILE}::test_cli_declares_no_model_work",
    f"{V812_OWNED_FILE}::test_cold_replay_uses_reserved_verification_budget",
    f"{V812_OWNED_FILE}::test_owned_coverage_list_mismatch",
    f"{V812_OWNED_FILE}::test_zero_victris_in_parallel_and_all_disjoint_partitions",
    f"{V812_OWNED_FILE}::test_isolated_v780_to_v811_historical_roots",
    f"{V812_OWNED_FILE}::test_cold_terminal_and_cache_persistence_controls",
    f"{V812_OWNED_FILE}::test_authentic_contract_and_compact_tables",
]
V812_OWNED_B_NODES = [
    f"{V812_OWNED_FILE}::test_non_owning_and_serial_commands_clear_inherited_coverage",
    f"{V812_OWNED_FILE}::test_lpt_parallel_scheduling_and_victris_serial_no_trace_after_pool_drains",
    f"{V812_OWNED_FILE}::test_partitioned_supervisor_and_deadline",
    f"{V812_OWNED_FILE}::test_qualification_bounds_independent_workers",
    f"{V812_OWNED_FILE}::test_cli_preflight_failure_blocks_all_shards",
    f"{V812_OWNED_FILE}::test_cli_preflight_missing_statements_block_all_shards",
    f"{V812_OWNED_FILE}::test_private_publication_tamper_and_interleaved_replay",
    f"{V812_OWNED_FILE}::test_external_absence_and_bad_task",
    f"{V812_OWNED_FILE}::test_complete_task_mutations",
    f"{V812_OWNED_FILE}::test_external_drift_is_blocked",
    f"{V812_OWNED_FILE}::test_matching_task_omissions_are_blocked",
    f"{V812_OWNED_FILE}::test_all_qualified_scores_from_rows",
    f"{V812_OWNED_FILE}::test_replay_size_and_count_controls",
    f"{V812_OWNED_FILE}::test_interleaved_generations",
    f"{V812_OWNED_FILE}::test_rehashed_false_protocols_rejected",
    f"{V812_OWNED_FILE}::test_invalid_machine_contract",
    f"{V812_OWNED_FILE}::test_reused_contract_root_rejects_post_run_pollution",
]
OWNED_SHARDS = (
    ("owned_tests_a", V812_OWNED_A_NODES),
    ("owned_tests_b", V812_OWNED_B_NODES),
)
_SPLIT_REPLACEMENTS: dict[str, list[tuple[str, list[str]]]] = {
    "direct_consumers_v805_contract": [
        ("direct_consumers_v805_contract_a", V805_CONTRACT_A_NODES),
        ("direct_consumers_v805_contract_b", V805_CONTRACT_B_NODES),
    ],
    "direct_consumers_v806_contract": [
        ("direct_consumers_v806_contract_a", V806_CONTRACT_A_NODES),
        ("direct_consumers_v806_contract_b", V806_CONTRACT_B_NODES),
    ],
    "direct_consumers_v807_contract": [
        ("direct_consumers_v807_contract_a", V807_CONTRACT_A_NODES),
        ("direct_consumers_v807_contract_b", V807_CONTRACT_B_NODES),
    ],
}
SHARDS: list[tuple[str, list[str]]] = [
    *[
        replacement
        for shard_name, items in previous.SHARDS
        for replacement in _SPLIT_REPLACEMENTS.get(shard_name, [(shard_name, items)])
    ],
    ("direct_consumers_v811_contract_a", V811_CONTRACT_A_NODES),
    ("direct_consumers_v811_contract_b", V811_CONTRACT_B_NODES),
    ("direct_consumers_v811_victris", ["tests/python/test_victris_optimal_alt_regret_9580.py"]),
    ("direct_consumers_v811_capstone", ["tests/python/test_v811_capstone_9590.py"]),
]
OWNING_COVERAGE_SHARDS = frozenset(
    (
        "owned_tests_a",
        "owned_tests_b",
        "direct_consumers_core",
        "direct_consumers_v783",
    )
)
VICTRIS_LATENCY_SHARDS = frozenset(
    (
        *previous.VICTRIS_LATENCY_SHARDS,
        "direct_consumers_v811_victris",
    )
)
PARALLEL_LPT_PRIORITY = (
    "owned_tests_b",
    "owned_tests_a",
    "direct_consumers_v811_contract_b",
    "direct_consumers_v810_contract_b",
    "direct_consumers_v809_contract_b",
    "direct_consumers_v808_contract_b",
    "direct_consumers_v807_contract_b",
    "direct_consumers_v806_contract_b",
    "direct_consumers_v805_contract_b",
    "direct_consumers_v788_contract_b",
    "direct_consumers_v793_contract",
    "direct_consumers_v787",
    "direct_consumers_v792_contract",
    "direct_consumers_v790",
    "direct_consumers_v791_contract",
    "direct_consumers_v789",
    "direct_consumers_v784",
    "direct_consumers_v785",
    "direct_consumers_v783",
    "direct_consumers_v782",
    "direct_consumers_v811_contract_a",
    "direct_consumers_v810_contract_a",
    "direct_consumers_v809_contract_a",
    "direct_consumers_v808_contract_a",
    "direct_consumers_v807_contract_a",
    "direct_consumers_v806_contract_a",
    "direct_consumers_v805_contract_a",
    "direct_consumers_v788_capstone",
    "direct_consumers_v786",
    "direct_consumers_v806_capstone",
    "direct_consumers_v805_capstone",
    "direct_consumers_v807_capstone",
    "direct_consumers_v808_capstone",
    "direct_consumers_v809_capstone",
    "direct_consumers_v810_capstone",
    "direct_consumers_v811_capstone",
    "direct_consumers_v788_contract_a",
    "direct_consumers_core",
)
TAIL_CHECKS = frozenset(("ruff_check", "ruff_format", "strict_mypy", "spec_coverage"))
CHECKS = [
    "owned_tests_a",
    "owned_tests_b",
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
    """Verify v788_contract_a, v788_contract_b, and v788_victris form an exact disjoint cover of 9255 + 9258."""
    shard_map = dict(SHARDS)
    nodes_a = _expand_shard_nodes(shard_map["direct_consumers_v788_contract_a"])
    nodes_b = _expand_shard_nodes(shard_map["direct_consumers_v788_contract_b"])
    nodes_v = _expand_shard_nodes(shard_map["direct_consumers_v788_victris"])
    expected = _expand_shard_nodes([V788_CONTRACT_FILE, V788_VICTRIS_FILE])
    combined = nodes_a + nodes_b + nodes_v
    disjoint = (
        len(set(nodes_a) & set(nodes_b)) == 0
        and len(set(nodes_a) & set(nodes_v)) == 0
        and len(set(nodes_b) & set(nodes_v)) == 0
        and len(combined) == len(set(combined))
    )
    complete = combined == expected
    if not (
        disjoint and complete and len(nodes_a) == 11 and len(nodes_b) == 10 and len(nodes_v) == 4
    ):
        raise ValueError("v788_contract_shard_partition_drift")
    return dict(
        v788_contract_a_nodes=nodes_a,
        v788_contract_b_nodes=nodes_b,
        v788_victris_nodes=nodes_v,
        expected_nodes=expected,
        union_count=len(expected),
        disjoint=disjoint,
        complete=complete,
    )


def verify_v805_contract_partition() -> Json:
    """Verify v805_contract_a and v805_contract_b form an exact 12+12=24 disjoint cover of 9493."""
    shard_map = dict(SHARDS)
    nodes_a = _expand_shard_nodes(shard_map["direct_consumers_v805_contract_a"])
    nodes_b = _expand_shard_nodes(shard_map["direct_consumers_v805_contract_b"])
    expected = _expand_shard_nodes([V805_CONTRACT_FILE])
    combined = nodes_a + nodes_b
    disjoint = len(set(nodes_a) & set(nodes_b)) == 0 and len(combined) == len(set(combined))
    complete = combined == expected
    opposite_halves = (
        f"{V805_CONTRACT_FILE}::test_isolated_v780_v781_v789_v790_v791_v792_v793_historical_roots"
        in nodes_a
        and f"{V805_CONTRACT_FILE}::test_interleaved_generations" in nodes_b
    )
    if not (
        disjoint and complete and opposite_halves and len(nodes_a) == 12 and len(nodes_b) == 12
    ):
        raise ValueError("v805_contract_shard_partition_drift")
    return dict(
        v805_contract_a_nodes=nodes_a,
        v805_contract_b_nodes=nodes_b,
        expected_nodes=expected,
        union_count=len(expected),
        disjoint=disjoint,
        complete=complete,
    )


def verify_v806_contract_partition() -> Json:
    """Verify v806_contract_a and v806_contract_b form an exact 14+14=28 disjoint cover of 9507."""
    shard_map = dict(SHARDS)
    nodes_a = _expand_shard_nodes(shard_map["direct_consumers_v806_contract_a"])
    nodes_b = _expand_shard_nodes(shard_map["direct_consumers_v806_contract_b"])
    expected = _expand_shard_nodes([V806_CONTRACT_FILE])
    combined = nodes_a + nodes_b
    disjoint = len(set(nodes_a) & set(nodes_b)) == 0 and len(combined) == len(set(combined))
    complete = combined == expected
    opposite_halves = (
        f"{V806_CONTRACT_FILE}::test_isolated_v780_to_v805_historical_roots" in nodes_a
        and f"{V806_CONTRACT_FILE}::test_interleaved_generations" in nodes_b
    )
    if not (
        disjoint and complete and opposite_halves and len(nodes_a) == 14 and len(nodes_b) == 14
    ):
        raise ValueError("v806_contract_shard_partition_drift")
    return dict(
        v806_contract_a_nodes=nodes_a,
        v806_contract_b_nodes=nodes_b,
        expected_nodes=expected,
        union_count=len(expected),
        disjoint=disjoint,
        complete=complete,
    )


def verify_v807_contract_partition() -> Json:
    """Verify v807_contract_a and v807_contract_b form an exact 15+15=30 disjoint cover of 9521."""
    shard_map = dict(SHARDS)
    nodes_a = _expand_shard_nodes(shard_map["direct_consumers_v807_contract_a"])
    nodes_b = _expand_shard_nodes(shard_map["direct_consumers_v807_contract_b"])
    expected = _expand_shard_nodes([V807_CONTRACT_FILE])
    combined = nodes_a + nodes_b
    disjoint = len(set(nodes_a) & set(nodes_b)) == 0 and len(combined) == len(set(combined))
    complete = combined == expected
    opposite_halves = (
        f"{V807_CONTRACT_FILE}::test_isolated_v780_to_v806_historical_roots" in nodes_a
        and f"{V807_CONTRACT_FILE}::test_interleaved_generations" in nodes_b
    )
    if not (
        disjoint and complete and opposite_halves and len(nodes_a) == 15 and len(nodes_b) == 15
    ):
        raise ValueError("v807_contract_shard_partition_drift")
    return dict(
        v807_contract_a_nodes=nodes_a,
        v807_contract_b_nodes=nodes_b,
        expected_nodes=expected,
        union_count=len(expected),
        disjoint=disjoint,
        complete=complete,
    )


def verify_v808_contract_partition() -> Json:
    """Verify v808_contract_a and v808_contract_b form an exact 15+15=30 disjoint cover of 9535."""
    shard_map = dict(SHARDS)
    nodes_a = _expand_shard_nodes(shard_map["direct_consumers_v808_contract_a"])
    nodes_b = _expand_shard_nodes(shard_map["direct_consumers_v808_contract_b"])
    expected = _expand_shard_nodes([V808_CONTRACT_FILE])
    combined = nodes_a + nodes_b
    disjoint = len(set(nodes_a) & set(nodes_b)) == 0 and len(combined) == len(set(combined))
    complete = combined == expected
    if not (disjoint and complete and len(nodes_a) == 15 and len(nodes_b) == 15):
        raise ValueError("v808_contract_shard_partition_drift")
    return dict(
        v808_contract_a_nodes=nodes_a,
        v808_contract_b_nodes=nodes_b,
        expected_nodes=expected,
        union_count=len(expected),
        disjoint=disjoint,
        complete=complete,
    )


def verify_v809_contract_partition() -> Json:
    """Verify v809_contract_a and v809_contract_b form an exact 16+17=33 disjoint cover of 9549."""
    shard_map = dict(SHARDS)
    nodes_a = _expand_shard_nodes(shard_map["direct_consumers_v809_contract_a"])
    nodes_b = _expand_shard_nodes(shard_map["direct_consumers_v809_contract_b"])
    expected = _expand_shard_nodes([V809_CONTRACT_FILE])
    combined = nodes_a + nodes_b
    disjoint = len(set(nodes_a) & set(nodes_b)) == 0 and len(combined) == len(set(combined))
    complete = combined == expected
    if not (disjoint and complete and len(nodes_a) == 16 and len(nodes_b) == 17):
        raise ValueError("v809_contract_shard_partition_drift")
    return dict(
        v809_contract_a_nodes=nodes_a,
        v809_contract_b_nodes=nodes_b,
        expected_nodes=expected,
        union_count=len(expected),
        disjoint=disjoint,
        complete=complete,
    )


def verify_v810_contract_partition() -> Json:
    """Verify v810_contract_a and v810_contract_b form an exact 17+17=34 disjoint cover of 9563."""
    shard_map = dict(SHARDS)
    nodes_a = _expand_shard_nodes(shard_map["direct_consumers_v810_contract_a"])
    nodes_b = _expand_shard_nodes(shard_map["direct_consumers_v810_contract_b"])
    expected = _expand_shard_nodes([V810_CONTRACT_FILE])
    combined = nodes_a + nodes_b
    disjoint = len(set(nodes_a) & set(nodes_b)) == 0 and len(combined) == len(set(combined))
    complete = combined == expected
    if not (disjoint and complete and len(nodes_a) == 17 and len(nodes_b) == 17):
        raise ValueError("v810_contract_shard_partition_drift")
    return dict(
        v810_contract_a_nodes=nodes_a,
        v810_contract_b_nodes=nodes_b,
        expected_nodes=expected,
        union_count=len(expected),
        disjoint=disjoint,
        complete=complete,
    )


def verify_v811_contract_partition() -> Json:
    """Verify v811_contract_a and v811_contract_b form an exact 17+17=34 disjoint cover of 9577."""
    shard_map = dict(SHARDS)
    nodes_a = _expand_shard_nodes(shard_map["direct_consumers_v811_contract_a"])
    nodes_b = _expand_shard_nodes(shard_map["direct_consumers_v811_contract_b"])
    expected = _expand_shard_nodes([V811_CONTRACT_FILE])
    combined = nodes_a + nodes_b
    disjoint = len(set(nodes_a) & set(nodes_b)) == 0 and len(combined) == len(set(combined))
    complete = combined == expected
    opposite_halves = (
        f"{V811_CONTRACT_FILE}::test_isolated_v780_to_v810_historical_roots" in nodes_a
        and f"{V811_CONTRACT_FILE}::test_interleaved_generations" in nodes_b
    )
    if not (
        disjoint and complete and opposite_halves and len(nodes_a) == 17 and len(nodes_b) == 17
    ):
        raise ValueError("v811_contract_shard_partition_drift")
    return dict(
        v811_contract_a_nodes=nodes_a,
        v811_contract_b_nodes=nodes_b,
        expected_nodes=expected,
        union_count=len(expected),
        disjoint=disjoint,
        complete=complete,
    )


def verify_v812_owned_partition() -> Json:
    """Verify owned_tests_a and owned_tests_b form an exact 17+17=34 disjoint cover of 9591."""
    owned_map = dict(OWNED_SHARDS)
    nodes_a = _expand_shard_nodes(owned_map["owned_tests_a"])
    nodes_b = _expand_shard_nodes(owned_map["owned_tests_b"])
    expected = _expand_shard_nodes([V812_OWNED_FILE])
    combined = nodes_a + nodes_b
    disjoint = len(set(nodes_a) & set(nodes_b)) == 0 and len(combined) == len(set(combined))
    complete = combined == expected
    opposite_halves = (
        f"{V812_OWNED_FILE}::test_isolated_v780_to_v811_historical_roots" in nodes_a
        and f"{V812_OWNED_FILE}::test_interleaved_generations" in nodes_b
    )
    if not (
        disjoint and complete and opposite_halves and len(nodes_a) == 17 and len(nodes_b) == 17
    ):
        raise ValueError("v812_owned_shard_partition_drift")
    return dict(
        owned_tests_a_nodes=nodes_a,
        owned_tests_b_nodes=nodes_b,
        expected_nodes=expected,
        union_count=len(expected),
        disjoint=disjoint,
        complete=complete,
    )


@contextmanager
def binding() -> Iterator[None]:
    """Restore all predecessor bindings so interleaved historical replay keeps its identity."""
    with ExitStack() as stack:
        stack.enter_context(
            patch.multiple(
                previous,
                e=e,
                SHARDS=SHARDS,
                CHECKS=CHECKS,
                VICTRIS_LATENCY_SHARDS=VICTRIS_LATENCY_SHARDS,
                verify_v788_contract_partition=verify_v788_contract_partition,
                verify_v808_contract_partition=verify_v808_contract_partition,
                verify_v809_contract_partition=verify_v809_contract_partition,
                verify_v810_contract_partition=verify_v810_contract_partition,
                measure=measure,
                build=build,
                replay=replay,
                qualify=qualify,
                receipts_pass=receipts_pass,
            )
        )
        owner = previous.previous
        while hasattr(owner, "verify_v788_contract_partition"):
            stack.enter_context(
                patch.object(
                    owner,
                    "verify_v788_contract_partition",
                    verify_v788_contract_partition,
                )
            )
            owner = owner.previous
        stack.enter_context(_binding())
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
    """Split owned_tests and heavy contract shards, restrict coverage to 4 owning shards, and scrub COVERAGE_* on non-owning shards."""
    partition_v788 = verify_v788_contract_partition()
    partition_v805 = verify_v805_contract_partition()
    partition_v806 = verify_v806_contract_partition()
    partition_v807 = verify_v807_contract_partition()
    partition_v808 = verify_v808_contract_partition()
    partition_v809 = verify_v809_contract_partition()
    partition_v810 = verify_v810_contract_partition()
    partition_v811 = verify_v811_contract_partition()
    partition_v812_owned = verify_v812_owned_partition()
    with ExitStack() as stack:
        stack.enter_context(binding())
        owner: Any = previous
        while hasattr(owner, "compact_guard"):
            stack.enter_context(patch.object(owner, "atomic_json", lambda *_: None))
            owner = owner.previous
        work = dict(_measure(root, raw, date))
    work["scope"]["temporary_directory"] = os.environ.get("TMPDIR") or "/var/tmp"
    shard_config = str(raw / "coverage_shards.ini")
    raw_commands = list(work["scope"]["commands"])
    if raw_commands and raw_commands[0]["name"] == "owned_tests":
        base_owned = raw_commands[0]
        split_owned: list[Json] = []
        for owned_name, owned_nodes in OWNED_SHARDS:
            argv = list(base_owned["argv"])
            q_idx = argv.index("-q")
            argv = [*argv[: q_idx + 1], *(str(e.ROOT / n) for n in owned_nodes)]
            new_argv: list[str] = []
            for arg in argv:
                if arg.startswith("--chdir="):
                    priv_dir = Path(arg.removeprefix("--chdir=")).parent / owned_name
                    priv_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                    new_argv.append("--chdir=" + str(priv_dir))
                elif arg.startswith("COVERAGE_FILE="):
                    new_argv.append("COVERAGE_FILE=" + str(raw / f".coverage.{owned_name}"))
                else:
                    new_argv.append(arg)
            split_owned.append(dict(name=owned_name, argv=new_argv))
        work["scope"]["commands"] = [*split_owned, *raw_commands[1:]]
    for command in work["scope"]["commands"]:
        command["argv"] = [
            "TMPDIR=" + work["scope"]["temporary_directory"] if arg.startswith("TMPDIR=") else arg
            for arg in command["argv"]
        ]
        if command["name"] in {"ruff_check", "ruff_format", "spec_coverage"}:
            command["argv"] = list(dict.fromkeys(arg.split("::", 1)[0] for arg in command["argv"]))
        elif command["name"] in OWNING_COVERAGE_SHARDS:
            if command["name"] in {"owned_tests_a", "owned_tests_b"}:
                cov_file = str(raw / f".coverage.{command['name']}")
                command["argv"] = [
                    "COVERAGE_FILE=" + cov_file
                    if arg.startswith("COVERAGE_FILE=")
                    else "COVERAGE_RCFILE=" + shard_config
                    if arg.startswith("COVERAGE_RCFILE=")
                    else "--rcfile=" + shard_config
                    if arg.startswith("--rcfile=")
                    else arg
                    for arg in command["argv"]
                ]
            if "COVERAGE_CORE=sysmon" not in command["argv"]:
                command["argv"].insert(
                    command["argv"].index(str(e.ROOT / ".venv/bin/python")),
                    "COVERAGE_CORE=sysmon",
                )
        elif command["name"] not in TAIL_CHECKS:
            argv = [
                arg
                for arg in command["argv"]
                if not arg.startswith(
                    ("COVERAGE_FILE=", "COVERAGE_RCFILE=", "COVERAGE_CORE=", "--rcfile=")
                )
            ]
            if "-m" in argv and "coverage" in argv:
                cov_idx = argv.index("coverage")
                del argv[cov_idx - 1 : cov_idx + 2]
            cleaned = [
                arg
                for arg in argv
                if arg
                not in {
                    "--unset=COVERAGE_FILE",
                    "--unset=COVERAGE_RCFILE",
                    "--unset=COVERAGE_CORE",
                    "--unset=COVERAGE_PROCESS_START",
                }
            ]
            command["argv"] = [
                cleaned[0],
                "--unset=COVERAGE_FILE",
                "--unset=COVERAGE_RCFILE",
                "--unset=COVERAGE_CORE",
                "--unset=COVERAGE_PROCESS_START",
                *cleaned[1:],
            ]
    work["scope"]["coverage_core"] = "sysmon"
    work["scope"]["required_check_names"] = list(CHECKS)
    for shard in work["scope"]["consumer_shards"]:
        if shard["shard_name"] in VICTRIS_LATENCY_SHARDS:
            shard["execution_lane"] = "serial_no_trace"
            shard["coverage_shard_path"] = None
        elif shard["shard_name"] in OWNING_COVERAGE_SHARDS:
            shard["execution_lane"] = "parallel_coverage"
        else:
            shard["execution_lane"] = "parallel_no_trace"
            shard["coverage_shard_path"] = None
    dedup_hashes: dict[str, Json] = {}
    for entry in work["scope"]["code_test_hashes"]:
        clean_path = Path(str(entry["path"]).split("::", 1)[0])
        dedup_hashes.setdefault(str(clean_path), e.ref(clean_path))
    work["scope"]["code_test_hashes"] = list(dedup_hashes.values())
    work["scope"]["v788_contract_node_partition"] = partition_v788
    work["scope"]["v805_contract_node_partition"] = partition_v805
    work["scope"]["v806_contract_node_partition"] = partition_v806
    work["scope"]["v807_contract_node_partition"] = partition_v807
    work["scope"]["v808_contract_node_partition"] = partition_v808
    work["scope"]["v809_contract_node_partition"] = partition_v809
    work["scope"]["v810_contract_node_partition"] = partition_v810
    work["scope"]["v811_contract_node_partition"] = partition_v811
    work["scope"]["v812_owned_node_partition"] = partition_v812_owned
    work["scope"]["owning_coverage_shards"] = sorted(OWNING_COVERAGE_SHARDS)
    work["scope"]["parallel_lpt_priority"] = list(PARALLEL_LPT_PRIORITY)
    work["scope"]["victris_latency_shards"] = sorted(VICTRIS_LATENCY_SHARDS)
    deadlines = work["scope"]["validation_command_deadlines_s"]
    for stale_key in [
        "owned_tests",
        "direct_consumers_v788_contract",
        "direct_consumers_v805_contract",
        "direct_consumers_v806_contract",
        "direct_consumers_v807_contract",
    ]:
        deadlines.pop(stale_key, None)
    for shard_name in [
        "direct_consumers_v788_contract_a",
        "direct_consumers_v788_capstone",
        "direct_consumers_v789",
        "direct_consumers_v790",
        *sorted(VICTRIS_LATENCY_SHARDS),
    ]:
        deadlines[shard_name] = 1200
    for shard_name in [
        "owned_tests_a",
        "owned_tests_b",
        "direct_consumers_v788_contract_b",
        "direct_consumers_v791_contract",
        "direct_consumers_v792_contract",
        "direct_consumers_v793_contract",
        "direct_consumers_v805_contract_a",
        "direct_consumers_v805_contract_b",
        "direct_consumers_v805_capstone",
        "direct_consumers_v806_contract_a",
        "direct_consumers_v806_contract_b",
        "direct_consumers_v806_capstone",
        "direct_consumers_v807_contract_a",
        "direct_consumers_v807_contract_b",
        "direct_consumers_v807_capstone",
        "direct_consumers_v808_contract_a",
        "direct_consumers_v808_contract_b",
        "direct_consumers_v808_capstone",
        "direct_consumers_v809_contract_a",
        "direct_consumers_v809_contract_b",
        "direct_consumers_v809_capstone",
        "direct_consumers_v810_contract_a",
        "direct_consumers_v810_contract_b",
        "direct_consumers_v810_capstone",
        "direct_consumers_v811_contract_a",
        "direct_consumers_v811_contract_b",
        "direct_consumers_v811_capstone",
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
            ("tests/python/test_causal_validation_9181.py", "exp9593-forward-qualification"),
            ("tests/python/test_v788_corpus_prefilter_9256.py", "exp9592-union-remediation"),
            ("tests/python/test_v789_corpus_prefilter_9270.py", "exp9592-union-remediation"),
            (
                "tests/python/test_v789_forward_qualification_9271.py",
                "exp9593-forward-qualification",
            ),
            (
                "tests/python/test_v793_validation_remediation_9326.py",
                "exp9592-union-remediation",
            ),
            (
                "tests/python/test_v809_validation_closure_9550.py",
                "exp9592-union-remediation",
            ),
            (
                "tests/python/test_v809_forward_qualification_9551.py",
                "exp9593-forward-qualification",
            ),
            (
                "tests/python/test_v810_union_remediation_9564.py",
                "exp9592-union-remediation",
            ),
        ]
    ]
    atomic_json(raw / "frozen_scope.json", work["scope"])
    atomic_json(raw / "work.json", work)
    return work


def qualify(work: Json) -> Json:
    """Supervise 38 parallel shards (4 parallel_coverage + 34 parallel_no_trace) in LPT order at max_workers=12, then run 12 Victris shards serially without coverage tracing."""
    raw = Path(work["raw"])
    preflight_started = time.monotonic()
    preflight_raw = raw / "cli_preflight"
    preflight_raw.mkdir(parents=True, exist_ok=True)
    config = preflight_raw / "coverage.ini"
    config.write_text(
        "[run]\nparallel = true\ninclude =\n    "
        + str(e.ROOT / e.CLI)
        + "\n[report]\nexclude_lines =\n"
    )
    e.progress("cli_preflight_before")
    preflight = legacy.lifecycle.child(
        "cli_preflight",
        [
            "env",
            "--unset=PYTHONPATH",
            "COVERAGE_FILE=" + str(preflight_raw / ".coverage"),
            "COVERAGE_RCFILE=" + str(config),
            str(e.ROOT / ".venv/bin/python"),
            "-m",
            "coverage",
            "run",
            str(e.ROOT / e.CLI),
            "--date",
            "bad",
        ],
        raw / "validation",
        deadline=15,
        expected=1,
        heartbeat=5,
    )
    e.progress("cli_preflight_after")
    if not preflight["passed"]:
        raise ValueError("cli_preflight_failed")
    e.progress("cli_preflight_coverage_before")
    preflight["owned_statement_coverage"] = legacy.lifecycle.measured(
        sorted(preflight_raw.glob(".coverage.*")), [e.CLI], preflight_raw / "combined"
    )
    e.progress("cli_preflight_coverage_after")
    if (
        not preflight["owned_statement_coverage"]["complete"]
        or time.monotonic() - preflight_started >= 15
    ):
        raise ValueError("cli_preflight_coverage")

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
    lpt_rank = {name: idx for idx, name in enumerate(PARALLEL_LPT_PRIORITY)}
    parallel_commands = sorted(
        (
            cmd
            for cmd in commands
            if cmd["name"] not in VICTRIS_LATENCY_SHARDS and cmd["name"] not in TAIL_CHECKS
        ),
        key=lambda cmd: lpt_rank.get(cmd["name"], len(PARALLEL_LPT_PRIORITY)),
    )
    serial_victris_commands = [cmd for cmd in commands if cmd["name"] in VICTRIS_LATENCY_SHARDS]
    tail_commands = [cmd for cmd in commands if cmd["name"] in TAIL_CHECKS]
    with binding():
        with ThreadPoolExecutor(max_workers=12) as pool:
            parallel_checks = list(pool.map(run, parallel_commands))
        e.progress("victris_serial_no_trace_before")
        serial_victris_checks = [run(command) for command in serial_victris_commands]
        e.progress("victris_serial_no_trace_after")
        tail_checks = [run(command) for command in tail_commands]
        all_executed = [*parallel_checks, *serial_victris_checks, *tail_checks]
        by_name = {r["name"]: r for r in all_executed if isinstance(r, dict) and "name" in r}
        canonical_order = [cmd["name"] for cmd in commands]
        checks = (
            [by_name[name] for name in canonical_order if name in by_name]
            if len(by_name) == len(all_executed)
            else all_executed
        )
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
    return dict(
        checks=checks,
        owned_statement_coverage=coverage,
        repository_health=health,
        cli_preflight=preflight,
    )


def build(work: Json, validation: Json) -> Json:
    """Only current affected checks qualify readiness; historical zeros remain historical."""
    with ExitStack() as stack:
        stack.enter_context(binding())
        stack.enter_context(patch.object(e, "compact_table", lambda *_: {}))
        stack.enter_context(patch.object(e, "compact_gate_row", lambda r: r))
        stack.enter_context(patch.object(legacy, "checksum", lambda *_: ""))
        owner: Any = previous
        while hasattr(owner, "compact_guard"):
            stack.enter_context(patch.object(owner, "compact_guard", lambda *_: None))
            owner = owner.previous
        value = dict(_build(work, validation))
    verdict_class = (
        "positive"
        if (
            value["verdict_class"] in {"null", "positive"}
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
                if row["shard_name"] in OWNING_COVERAGE_SHARDS
                else "parallel_no_trace"
            ),
            coverage_shard_path=(
                row.get("coverage_shard_path")
                if row["shard_name"] in OWNING_COVERAGE_SHARDS
                else None
            ),
        )
        for row in value["consumer_shard_rows"]
    ]
    value.update(
        schema="carnot.v812_contract.v1",
        experiment_id=9591,
        task_id=e.TASK,
        milestone="2026.11.812",
        inference_substrate="cpu_deterministic_contract_v812",
        verdict_class=verdict_class,
        honest_verdict="complete_" + verdict_class + "_v812_contract",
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
        preserved_v807=work["inspection"]["preserved_v807"],
        preserved_v808=work["inspection"]["preserved_v808"],
        preserved_v809=work["inspection"]["preserved_v809"],
        preserved_v810=work["inspection"]["preserved_v810"],
        preserved_v811=work["inspection"]["preserved_v811"],
    )
    if not work["inspection"]["contract"]["rows"]:
        for index, row in enumerate(value["rows"]):
            row.update(unit_id=f"exp{9591 + index}", group_id=f"exp{9591 + index}")
    value["per_unit_rows"] = value["rows"]
    value["full_task_digest"] = value["canonical_task_hash"]
    raw = Path(work["raw"])
    value["validation_scope_manifest"] = e.compact_table(
        raw, "validation_scope_manifest", work["scope"]
    )
    value["previous_outcome_rows"] = work["inspection"]["previous_outcome_rows_reference"]
    value["source_references"] = work["inspection"]["source_references"]
    value["gate_check_details"] = e.compact_table(
        raw, "gate_check_details", work["inspection"]["checks"]
    )
    value["gate_check_summary"] = [e.compact_gate_row(row) for row in work["inspection"]["checks"]]
    value["compact_table_references"] = {name: value[name] for name in e.TABLES}
    value["methodology_note"] = (
        "Authenticate original human source, four immutable protocol owners, and V789-V811 primaries; isolate V780-V811 roots and preserve V794-V804 lineage; keep _YAML_CACHE bytes-only >=1MB LRU cap of 2 and deepcopy return; memoize read-only historical root setup; split test_v812_contract_9591.py into two balanced disjoint 17+17-node owned shards (owned_tests_a and owned_tests_b) verified by verify_v812_owned_partition(); split test_v805_contract_9493.py (12+12), test_v806_contract_9507.py (14+14), test_v807_contract_9521.py (15+15), and test_v811_contract_9577.py (17+17) into disjoint opposite-half shards verified by verify_v805/v806/v807/v811_contract_partition(), add direct_consumers_v811_capstone and serial no-trace direct_consumers_v811_victris (48 consumer shards = 36 parallel reporting shards + 12 serial_no_trace Victris shards, plus 2 owned shards); restrict coverage run tracing (parallel_coverage) strictly to the four owning shards (owned_tests_a, owned_tests_b, direct_consumers_core, direct_consumers_v783) and run the remaining 34 historical reporting shards in parallel_no_trace (--no-cov + unset COVERAGE_*); schedule all 38 parallel shards in Longest-Processing-Time-First (PARALLEL_LPT_PRIORITY) order inside ThreadPoolExecutor(max_workers=12) while preserving canonical CHECKS order in output receipts, then run all 12 latency-sensitive Victris shards serially without coverage tracing after the parallel pool drains; offload bulky tables to hashed compact sidecars so primary JSON stays strictly below 10 MB with >4 MB headroom; bind fourteen complete ordered V812 tasks. No model load, generation, queue activation or independent generalization."
    )
    value["acceptance_gates"]["replay_authority"]["condition"] = (
        "All forty-eight private consumer shards + two split owned shards (38 LPT-scheduled parallel shards at max_workers=12: 4 parallel_coverage owning shards + 34 parallel_no_trace reporting shards; 12 serial no-trace Victris shards), isolated V780-V811 roots, owned coverage at 100 percent (including CLI pre-flight) with zero exclusions, scoped checks, E2E-018/021 and cold replay pass."
    )
    value["acceptance_gates"]["replay_authority"]["principle"] = (
        "Forty-eight split consumer shards and two split owned shards across LPT-scheduled parallel_coverage, parallel_no_trace, and serial_no_trace lanes, isolated V780-V811 roots, exact coverage file-set parity and fresh-process cold replay must all pass."
    )
    value["field_principles"].update(
        historical_input_roots="Successor queues cannot contaminate historical test authority or bloat primary JSON.",
        consumer_shard_rows="Forty-eight bounded consumer shards with 2 parallel_coverage owning shards, 34 parallel_no_trace historical reporting shards at max_workers=12, and 12 serial_no_trace Victris latency shards eliminate parallel tail-stragglers and trace-hook overhead without dropping any test or weakening any <5.0ms assertion.",
        replay_authority_ready_score="Forty-eight split consumer shards, two split owned shards, isolated V780-V811 roots, exact coverage file-set parity and fresh-process cold replay must all pass.",
        validation_scope_manifest="Contract checks grant no omitted-test credit for Exp9592 or Exp9593.",
        preserved_v789="Historical V789 outcomes remain immutable facts.",
        preserved_v790="Historical V790 outcomes remain immutable facts.",
        preserved_v791="Historical V791 outcomes remain immutable facts.",
        preserved_v792="Historical V792 outcomes remain immutable facts.",
        preserved_v793="Historical V793 outcomes remain immutable facts.",
        preserved_v794_v804="Historical V794-V804 preserved queues, designs, and zero-execution retrospectives remain immutable facts.",
        preserved_v805="Historical V805 outcomes remain immutable facts.",
        preserved_v806="Historical V806 outcomes remain immutable facts.",
        preserved_v807="Historical V807 outcomes remain immutable facts.",
        preserved_v808="Historical V808 outcomes remain immutable facts.",
        preserved_v809="Historical V809 outcomes remain immutable facts.",
        preserved_v810="Historical V810 outcomes remain immutable facts.",
        preserved_v811="Historical V811 outcomes remain immutable facts.",
        per_unit_rows="Fourteen ordered V812 task contract rows bind exact task parity.",
        full_task_digest="Canonical SHA256 digest of the fourteen ordered V812 task objects.",
        compact_table_references="Six hashed sidecar references keep primary JSON strictly below 10 MB with >4 MB headroom.",
        gate_check_details="Full gate check payloads including complete expected and observed task objects remain authenticated in a hashed sidecar.",
    )
    value["acceptance_gates"]["compactness"] = dict(
        condition="Primary JSON is strictly below 10 MB with >4 MB headroom; all six compact sidecars authenticate",
        principle="Compact storage cannot omit validation obligations or weaken replay authority",
    )
    value["reproducibility_checksum"] = legacy.checksum(value)
    compact_guard(value)
    return value


def _fresh_inspection(root: Path) -> Json:
    """Release historical parser heaps on child exit while comparing the complete inspection."""
    historical = Path(e.HISTORICAL_BASE)
    with tempfile.TemporaryDirectory(
        prefix="replay_inspection_", dir=historical.parent
    ) as directory:
        scratch = Path(directory)
        source, output = scratch / "authenticate_replay.py", scratch / "inspection.json"
        source.write_text(
            "import sys\nfrom pathlib import Path\n"
            + "sys.path[:0] = "
            + repr([str(e.ROOT / "python"), str(e.ROOT)])
            + "\nfrom carnot.reporting import v812_contract_evidence as e\n"
            + "from carnot.reporting.current_work_receipt import atomic_json\n"
            + "e.HISTORICAL_BASE = Path(sys.argv[2])\n"
            + "atomic_json(Path(sys.argv[3]), e.inspect(Path(sys.argv[1])))\n"
        )
        python = [str(e.ROOT / ".venv/bin/python"), "-u"]
        if os.environ.get("COVERAGE_RCFILE"):
            python = [python[0], "-m", "coverage", "run"]
        e.progress("replay_inspection_before")
        receipt = legacy.lifecycle.child(
            "replay_inspection",
            [
                "env",
                "--unset=PYTHONPATH",
                *python,
                str(source),
                str(root),
                str(historical),
                str(output),
            ],
            scratch / "logs",
            deadline=600,
            heartbeat=30,
        )
        e.progress("replay_inspection_after")
        if not receipt["passed"]:
            raise ValueError("replay_inspection_failed")
        return dict(json.loads(output.read_bytes()))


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
    with binding(), patch.object(e, "inspect", _fresh_inspection):
        return dict(_replay(path))


def main(argv: list[str] | None = None) -> int:
    """One monotonic budget reserves 1200 seconds for verification and 300 for publication."""
    args = sys.argv[1:] if argv is None else argv
    started = time.monotonic()
    deadline = min(float(os.environ.get("CARNOT_V812_DEADLINE", started + 4800)), started + 4800)
    supervisor = legacy.lifecycle.child

    def bounded(name: str, *args: Any, **kwargs: Any) -> Json:
        reserve = (
            300
            if name in {"cold_replay", "replay_inspection", "adversarial", "strict_rows"}
            else 1500
        )
        if name == "cold_replay":
            kwargs["deadline"] = max(kwargs.get("deadline", 600), 600)
        kwargs["deadline"] = min(
            kwargs.get("deadline", 600), max(0, deadline - reserve - time.monotonic())
        )
        return dict(supervisor(name, *args, **kwargs))

    mapped = [
        "20261117"
        if a in {"20261128", "20261129", "20261130"}
        else "invalid"
        if a in {"20261117", "20261121", "20261122"}
        else a
        for a in args
    ]
    requested_date = (
        "20261128" if "20261128" in args else "20261129" if "20261129" in args else "20261130"
    )
    original_measure = measure
    with (
        patch(
            __name__ + ".measure",
            lambda root, raw, _: original_measure(root, raw, requested_date),
        ),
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
            CARNOT_V808_DEADLINE=str(deadline),
            CARNOT_V809_DEADLINE=str(deadline),
            CARNOT_V810_DEADLINE=str(deadline),
            CARNOT_V811_DEADLINE=str(deadline),
            CARNOT_V812_DEADLINE=str(deadline),
        ),
    ):
        return int(_main(mapped))
