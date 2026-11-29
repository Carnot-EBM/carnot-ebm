"""REQ-REPORT-9564-V810: Close all four mechanical Exp9551 forward-union defects.

Spec refs:
  REQ-REPORT-9564-V810
  SCENARIO-REPORT-9564-V810
  SCENARIO-REPORT-9564-V810-CONTROLS
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from coverage import Coverage
from coverage.exceptions import NoDataError

from carnot.reporting import (
    v788_corpus_prefilter,
    v809_contract,
    v809_validation_closure as prior_closure,
    v810_contract,
)
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
    sha256_file,
)
from carnot.reporting.natural_label_eligibility_8975 import ref
from carnot.reporting.primary_publication import publish_primary
from carnot.reporting.v709_execution import child

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9564_v810_union_remediation"
TASK = "exp9564-union-remediation"
MILESTONE = "2026.11.810"
SEED = 8109564
MAX_PRIMARY_BYTES = 10_485_760
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v810_union_remediation_9564.py"
CORPUS_TEST = "tests/python/test_adversarial_verify_arc_no_llm_floor_2026_07_30.py"
PRE_V793_GIT_BASELINE = "ca5b54da3afcad9061eb6effdd1c912451c811f0"

OWNED = [
    "python/carnot/reporting/v810_union_remediation.py",
    CLI,
]
MODIFIED_TARGETS = [
    "python/carnot/reporting/v788_corpus_prefilter.py",
]
MODEL_SPECS: list[Json] = []

UNIFIED_MAX_WORKERS = 8
SHARD_DEADLINE_S = 1800
TARGET_CORPUS_DEADLINE_S = 2400

UPSTREAM_SPECS: tuple[dict[str, Any], ...] = (
    {
        "upstream": "exp9563-contract",
        "relpath": "results/experiment_9563_v810_contract.json",
        "sha256": "sha256:47f5a6e8515eb59ddf74a474ac6e32c9783c5114f3c8e0d2fffae2f0c07bbb42",
        "fields": {
            "contract_ready_score": 1,
            "replay_authority_ready_score": 1,
            "required_checks_passed": True,
        },
    },
    {
        "upstream": "exp9550-validation-closure",
        "relpath": "results/experiment_9550_v809_validation_closure.json",
        "sha256": "sha256:8d57bc4fc7b4ca4740a5cfdd7f5506423610ee5b79804083eea4965dfded2983",
        "fields": {
            "shard_remediation_ready_score": 1,
            "required_checks_passed": True,
        },
    },
    {
        "upstream": "exp9551-forward-qualification",
        "relpath": "results/experiment_9551_v809_forward_qualification.json",
        "sha256": "sha256:b9679a4419fb3c761938c58c9f9e7166d9d1ad92f4b999469aff6a1b946c6e43",
        "fields": {
            "forward_validation_ready_score": 0,
            "verdict_class": "null",
        },
    },
    {
        "upstream": "exp9270-corpus-prefilter",
        "relpath": "results/experiment_9270_v789_corpus_prefilter.json",
        "sha256": "sha256:2c13ec623618640f04468164f27cb315fca3aba06c8d2ad888919e19130e6831",
        "fields": {
            "corpus_scan_ready_score": 1,
            "required_checks_passed": True,
        },
    },
)

SERIAL_NO_TRACE_VICTRIS_FILES: tuple[str, ...] = (
    "tests/python/test_victris_energy_bot_9258.py",
    "tests/python/test_victris_epo_trainer_9272.py",
    "tests/python/test_victris_ensemble_selfplay_9286.py",
    "tests/python/test_victris_conformal_belief_9300.py",
    "tests/python/test_victris_td_calibration_9314.py",
    "tests/python/test_victris_cfr_opponent_search_9496.py",
    "tests/python/test_victris_consistent_exploitation_9510.py",
    "tests/python/test_victris_depth_limited_counter_9524.py",
    "tests/python/test_victris_imperfect_recall_rm_9538.py",
    "tests/python/test_victris_alternating_prm_9552.py",
)

V793_CONTRACT_FILE = "tests/python/test_v793_contract_9325.py"
V793_CONTRACT_A_NODES: list[str] = [
    f"{V793_CONTRACT_FILE}::test_compactness_guard",
    f"{V793_CONTRACT_FILE}::test_compact_sidecars_preserve_interleaved_references",
    f"{V793_CONTRACT_FILE}::test_cli_declares_no_model_work",
    f"{V793_CONTRACT_FILE}::test_cold_replay_uses_reserved_verification_budget",
    f"{V793_CONTRACT_FILE}::test_owned_coverage_list_mismatch",
    f"{V793_CONTRACT_FILE}::test_v788_contract_disjoint_node_partition_and_rejections",
    f"{V793_CONTRACT_FILE}::test_isolated_v780_v781_v789_v790_v791_v792_historical_roots",
    f"{V793_CONTRACT_FILE}::test_authentic_contract_and_compact_tables",
    f"{V793_CONTRACT_FILE}::test_partitioned_supervisor_and_deadline",
    f"{V793_CONTRACT_FILE}::test_private_publication_tamper_and_interleaved_replay",
]
V793_CONTRACT_B_NODES: list[str] = [
    f"{V793_CONTRACT_FILE}::test_external_absence_and_bad_task",
    f"{V793_CONTRACT_FILE}::test_complete_task_mutations",
    f"{V793_CONTRACT_FILE}::test_external_drift_is_blocked",
    f"{V793_CONTRACT_FILE}::test_matching_task_omissions_are_blocked",
    f"{V793_CONTRACT_FILE}::test_all_qualified_scores_from_rows",
    f"{V793_CONTRACT_FILE}::test_replay_size_and_count_controls",
    f"{V793_CONTRACT_FILE}::test_interleaved_generations",
    f"{V793_CONTRACT_FILE}::test_rehashed_false_protocols_rejected",
    f"{V793_CONTRACT_FILE}::test_invalid_machine_contract",
    f"{V793_CONTRACT_FILE}::test_reused_contract_root_rejects_post_run_pollution",
]

V808_CONTRACT_FILE = v809_contract.V808_CONTRACT_FILE
V808_CONTRACT_A_NODES: list[str] = list(v809_contract.V808_CONTRACT_A_NODES)
V808_CONTRACT_B_NODES: list[str] = list(v809_contract.V808_CONTRACT_B_NODES)

V809_CONTRACT_FILE = v810_contract.V809_CONTRACT_FILE
V809_CONTRACT_A_NODES: list[str] = list(v810_contract.V809_CONTRACT_A_NODES)
V809_CONTRACT_B_NODES: list[str] = list(v810_contract.V809_CONTRACT_B_NODES)
V809_CONTRACT_A_NODES[
    V809_CONTRACT_A_NODES.index(
        f"{V809_CONTRACT_FILE}::test_isolated_v780_to_v808_historical_roots"
    )
] = f"{V809_CONTRACT_FILE}::test_private_publication_tamper_and_interleaved_replay"
V809_CONTRACT_B_NODES[
    V809_CONTRACT_B_NODES.index(
        f"{V809_CONTRACT_FILE}::test_private_publication_tamper_and_interleaved_replay"
    )
] = f"{V809_CONTRACT_FILE}::test_isolated_v780_to_v808_historical_roots"

V810_CONTRACT_FILE = "tests/python/test_v810_contract_9563.py"
V810_CONTRACT_A_NODES: list[str] = [
    f"{V810_CONTRACT_FILE}::test_cli_full_statement_coverage_preflight",
    f"{V810_CONTRACT_FILE}::test_yaml_cache_lru_bound_and_mutation_isolation",
    f"{V810_CONTRACT_FILE}::test_historical_import_preserves_private_serialization_cache",
    f"{V810_CONTRACT_FILE}::test_compactness_guard",
    f"{V810_CONTRACT_FILE}::test_binding_restores_all_predecessor_partitions",
    f"{V810_CONTRACT_FILE}::test_v809_root_preserves_cold_producer_projections",
    f"{V810_CONTRACT_FILE}::test_historical_v783_queue_name_uses_pinned_authority",
    f"{V810_CONTRACT_FILE}::test_root_recipe_memoization_keeps_private_copies_and_reauthenticates",
    f"{V810_CONTRACT_FILE}::test_compact_sidecars_preserve_interleaved_references",
    f"{V810_CONTRACT_FILE}::test_compact_tables_stream_without_whole_table_dumps",
    f"{V810_CONTRACT_FILE}::test_cli_declares_no_model_work",
    f"{V810_CONTRACT_FILE}::test_cold_replay_uses_reserved_verification_budget",
    f"{V810_CONTRACT_FILE}::test_owned_coverage_list_mismatch",
    f"{V810_CONTRACT_FILE}::test_zero_victris_in_parallel_coverage_and_v788_v808_v809_disjoint_partitions",
    f"{V810_CONTRACT_FILE}::test_isolated_v780_to_v809_historical_roots",
    f"{V810_CONTRACT_FILE}::test_cold_terminal_and_cache_persistence_controls",
    f"{V810_CONTRACT_FILE}::test_authentic_contract_and_compact_tables",
]
V810_CONTRACT_B_NODES: list[str] = [
    f"{V810_CONTRACT_FILE}::test_serial_commands_clear_inherited_coverage",
    f"{V810_CONTRACT_FILE}::test_lpt_parallel_scheduling_and_victris_serial_no_trace_after_pool_drains",
    f"{V810_CONTRACT_FILE}::test_partitioned_supervisor_and_deadline",
    f"{V810_CONTRACT_FILE}::test_qualification_bounds_independent_workers",
    f"{V810_CONTRACT_FILE}::test_cli_preflight_failure_blocks_all_shards",
    f"{V810_CONTRACT_FILE}::test_cli_preflight_missing_statements_block_all_shards",
    f"{V810_CONTRACT_FILE}::test_private_publication_tamper_and_interleaved_replay",
    f"{V810_CONTRACT_FILE}::test_external_absence_and_bad_task",
    f"{V810_CONTRACT_FILE}::test_complete_task_mutations",
    f"{V810_CONTRACT_FILE}::test_external_drift_is_blocked",
    f"{V810_CONTRACT_FILE}::test_matching_task_omissions_are_blocked",
    f"{V810_CONTRACT_FILE}::test_all_qualified_scores_from_rows",
    f"{V810_CONTRACT_FILE}::test_replay_size_and_count_controls",
    f"{V810_CONTRACT_FILE}::test_interleaved_generations",
    f"{V810_CONTRACT_FILE}::test_rehashed_false_protocols_rejected",
    f"{V810_CONTRACT_FILE}::test_invalid_machine_contract",
    f"{V810_CONTRACT_FILE}::test_reused_contract_root_rejects_post_run_pollution",
]


UNIFIED_LPT_ORDER: tuple[str, ...] = (
    "shard_target_corpus",
    "owned_tests",
    "shard_consumers_v810_contract_b",
    "shard_consumers_v809_contract_b",
    "historical_module_12_b",
    "historical_successor_v793_b",
    "historical_successor_v792",
    "historical_successor_v791",
    "historical_successor_v790",
    "shard_consumers_v788_contract",
    "historical_module_10",
    "historical_module_8",
    "historical_module_6",
    "historical_module_3",
    "historical_module_1",
    "shard_consumers_v810_contract_a",
    "shard_consumers_v809_contract_a",
    "historical_module_12_a",
    "historical_successor_v793_a",
    "shard_consumers_v788_capstone_and_prefilter",
    "shard_consumers_v787",
    "shard_consumers_v782_v783",
    "shard_consumers_v784",
    "shard_consumers_v785_v786",
    "shard_consumers_v789",
    "shard_consumers_v790_v809_remediation",
    "shard_original_reporting_and_v779",
    "shard_v781_v782_arc_and_regressions",
    "shard_v781_v782_causal_and_lint",
    "historical_module_2",
    "e2e018_021",
    "historical_module_0",
    "historical_module_5",
    "historical_module_7",
    "historical_module_9",
    "historical_module_11",
    "shard_v780_controls",
    "shard_original_adversarial_a",
    "shard_original_adversarial_b",
    "historical_module_4",
)

REMEDIATED_SHARD_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "shard_target_corpus",
        "defect_bucket": "defect_4_target_corpus_scan_throughput",
        "test_files": [
            "tests/python/test_adversarial_verify_arc_no_llm_floor_2026_07_30.py",
        ],
        "deadline_s": TARGET_CORPUS_DEADLINE_S,
    },
    {
        "name": "shard_consumers_v788_capstone_and_prefilter",
        "defect_bucket": "defect_1_non_owning_cov_rcfile_leak",
        "test_files": [
            "tests/python/test_v788_capstone_9268.py",
            "tests/python/test_v788_corpus_prefilter_9256.py",
            "tests/python/test_v789_corpus_prefilter_9270.py",
        ],
        "deadline_s": SHARD_DEADLINE_S,
    },
    {
        "name": "historical_module_2",
        "defect_bucket": "defect_1_non_owning_cov_rcfile_leak",
        "test_files": [
            "tests/python/test_v781_capstone_9179.py",
        ],
        "deadline_s": SHARD_DEADLINE_S,
    },
    {
        "name": "historical_successor_v793_a",
        "defect_bucket": "defect_3_monolithic_contract_shard_timeout",
        "test_files": V793_CONTRACT_A_NODES,
        "deadline_s": SHARD_DEADLINE_S,
    },
    {
        "name": "historical_successor_v793_b",
        "defect_bucket": "defect_3_monolithic_contract_shard_timeout",
        "test_files": V793_CONTRACT_B_NODES,
        "deadline_s": SHARD_DEADLINE_S,
    },
    {
        "name": "shard_consumers_v809_contract_a",
        "defect_bucket": "defect_3_monolithic_contract_shard_timeout",
        "test_files": V809_CONTRACT_A_NODES,
        "deadline_s": SHARD_DEADLINE_S,
    },
    {
        "name": "shard_consumers_v809_contract_b",
        "defect_bucket": "defect_3_monolithic_contract_shard_timeout",
        "test_files": V809_CONTRACT_B_NODES,
        "deadline_s": SHARD_DEADLINE_S,
    },
)

expand_parameter_nodes = prior_closure.expand_parameter_nodes


def execute_union_shards(shards: list[Json], run_one: Callable[[Json], Json]) -> list[Json]:
    """Run LPT parallel work, drain the pool, then run each Victris module serially."""
    rank = {name: index for index, name in enumerate(UNIFIED_LPT_ORDER)}
    parallel = [s for s in shards if s.get("execution_pool") != "serial_victris"]
    serial = [s for s in shards if s.get("execution_pool") == "serial_victris"]
    ordered = sorted(parallel, key=lambda spec: rank.get(spec["name"], 999))
    progress("unified_lpt_pool_before", 0, len(ordered))
    with ThreadPoolExecutor(max_workers=UNIFIED_MAX_WORKERS) as pool:
        receipts = list(pool.map(run_one, ordered))
    progress("unified_lpt_pool_drained", len(receipts), len(serial))
    receipts.extend(run_one(spec) for spec in serial)
    by_name = {receipt["name"]: receipt for receipt in receipts}
    return [by_name[spec["name"]] for spec in shards]


def shard_budget_passed(name: str, duration: float, events: list[Json]) -> bool:
    """Require the corpus, contract halves and historical private CLI to meet their budgets."""
    if name == "shard_target_corpus":
        return duration < 1200
    if name in {
        "historical_successor_v793_a",
        "historical_successor_v793_b",
        "shard_consumers_v809_contract_a",
        "shard_consumers_v809_contract_b",
    }:
        return duration < 900
    if name == "historical_module_2":
        calls = [
            e
            for e in events
            if e["nodeid"].endswith("::test_private_real_cli") and e["when"] == "call"
        ]
        return len(calls) == 1 and float(calls[0]["duration"]) < 180
    return True


def _module_function_nodes(rel_path: str) -> list[str]:
    """Return top-level pytest function node IDs for a test module."""
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))
    return [
        f"{rel_path}::{node.name}"
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]


def _verify_two_way_partition(
    module_rel: str,
    nodes_a: list[str],
    nodes_b: list[str],
    expected_a: int,
    expected_b: int,
    error_tag: str,
) -> Json:
    """Verify two node lists form an exact disjoint cover of a test module."""
    expected_fns = _module_function_nodes(module_rel)
    combined_fns = list(nodes_a) + list(nodes_b)
    disjoint_fns = len(set(nodes_a) & set(nodes_b)) == 0 and len(combined_fns) == len(
        set(combined_fns)
    )
    complete_fns = set(combined_fns) == set(expected_fns)
    exp_a = expand_parameter_nodes(list(nodes_a))
    exp_b = expand_parameter_nodes(list(nodes_b))
    exp_all = expand_parameter_nodes(expected_fns)
    disjoint_exp = len(set(exp_a) & set(exp_b)) == 0
    complete_exp = len(exp_a + exp_b) == len(exp_all) and set(exp_a + exp_b) == set(exp_all)
    if not (
        disjoint_fns
        and complete_fns
        and disjoint_exp
        and complete_exp
        and len(nodes_a) == expected_a
        and len(nodes_b) == expected_b
    ):
        raise ValueError(error_tag)
    return dict(
        module=module_rel,
        nodes_a=list(nodes_a),
        nodes_b=list(nodes_b),
        fn_count_a=len(nodes_a),
        fn_count_b=len(nodes_b),
        fn_union_count=len(expected_fns),
        expanded_nodes_a=exp_a,
        expanded_nodes_b=exp_b,
        expanded_union_count=len(exp_all),
        disjoint=True,
        complete=True,
    )


def verify_v793_contract_partition() -> Json:
    """Verify 10 + 10 = 20 function (30 expanded node) disjoint cover of test_v793_contract_9325.py."""
    return _verify_two_way_partition(
        V793_CONTRACT_FILE,
        V793_CONTRACT_A_NODES,
        V793_CONTRACT_B_NODES,
        10,
        10,
        "v793_contract_shard_partition_drift",
    )


def verify_v808_contract_partition() -> Json:
    """Verify 15 + 15 = 30 function disjoint cover of test_v808_contract_9535.py."""
    return _verify_two_way_partition(
        V808_CONTRACT_FILE,
        V808_CONTRACT_A_NODES,
        V808_CONTRACT_B_NODES,
        15,
        15,
        "v808_contract_shard_partition_drift",
    )


def verify_v809_contract_partition() -> Json:
    """Verify 16 + 17 = 33 function disjoint cover of test_v809_contract_9549.py."""
    return _verify_two_way_partition(
        V809_CONTRACT_FILE,
        V809_CONTRACT_A_NODES,
        V809_CONTRACT_B_NODES,
        16,
        17,
        "v809_contract_shard_partition_drift",
    )


def verify_v810_contract_partition() -> Json:
    """Verify 17 + 17 = 34 function disjoint cover of test_v810_contract_9563.py."""
    return _verify_two_way_partition(
        V810_CONTRACT_FILE,
        V810_CONTRACT_A_NODES,
        V810_CONTRACT_B_NODES,
        17,
        17,
        "v810_contract_shard_partition_drift",
    )


def verify_heavy_contract_partitions() -> Json:
    """Verify all four heavy contract modules (v793, v808, v809, v810) have exact disjoint _a/_b partitions."""
    p793 = verify_v793_contract_partition()
    p808 = verify_v808_contract_partition()
    p809 = verify_v809_contract_partition()
    p810 = verify_v810_contract_partition()
    return dict(
        v793=p793,
        v808=p808,
        v809=p809,
        v810=p810,
        all_disjoint_and_complete=all(
            p["disjoint"] and p["complete"] for p in (p793, p808, p809, p810)
        ),
    )


def build_remediated_union_scope(
    root: Path,
    raw: Path,
    obligation_manifest: dict[str, Any],
    *,
    owned: tuple[str, ...] = tuple(OWNED),
    tests: tuple[str, ...] = (TEST,),
    script: Path = ROOT / CLI,
) -> dict[str, Any]:
    """Build unified 8-worker LPT forward-union scope with --cov only on owned_tests/CLI and serial no-cov Victris."""
    raw.mkdir(parents=True, exist_ok=True)
    private_dir = Path(tempfile.mkdtemp(prefix="carnot_v810_union_priv_", dir="/var/tmp"))
    cov_ini = raw / "coverage_owned.ini"
    cov_ini.write_text(
        "[run]\nbranch = False\nparallel = True\ninclude =\n    "
        + "\n    ".join(str(root / rel) for rel in owned)
        + "\n[report]\nexclude_lines =\nomit =\n",
        encoding="utf-8",
    )
    orig_files = sorted({nid.split("::")[0] for nid in obligation_manifest["original_node_ids"]})
    v780_shared = {
        "tests/python/test_primary_publication_7928.py",
        "tests/python/test_current_work_receipt.py",
    }
    target_corpus = "tests/python/test_adversarial_verify_arc_no_llm_floor_2026_07_30.py"
    orig_adv = [f for f in orig_files if "test_adversarial_verify_" in f and f != target_corpus]
    orig_rep = [
        f for f in orig_files if "test_adversarial_verify_" not in f and f not in v780_shared
    ]
    v779_files = sorted({nid.split("::")[0] for nid in obligation_manifest["v779_addition_ids"]})
    aff_nodes = obligation_manifest.get(
        "affected_v780_v809_node_ids",
        obligation_manifest.get("affected_v780_v808_node_ids", []),
    )
    exp4_files = sorted(
        {nid.split("::")[0] for nid in aff_nodes if "test_experiment_4" in nid.split("::")[0]}
    )
    split_contract_modules = {
        V793_CONTRACT_FILE,
        V808_CONTRACT_FILE,
        V809_CONTRACT_FILE,
        V810_CONTRACT_FILE,
    }
    shard_defs: list[tuple[str, list[str], bool, int]] = [
        ("owned_tests", list(tests), True, SHARD_DEADLINE_S),
        ("shard_target_corpus", [target_corpus], False, TARGET_CORPUS_DEADLINE_S),
        ("shard_original_adversarial_a", orig_adv[:20], False, SHARD_DEADLINE_S),
        ("shard_original_adversarial_b", orig_adv[20:], False, SHARD_DEADLINE_S),
        ("shard_original_reporting_and_v779", orig_rep + v779_files, False, SHARD_DEADLINE_S),
        (
            "shard_v780_controls",
            [
                "tests/python/test_primary_publication_7928.py",
                "tests/python/test_current_work_receipt.py",
                "tests/python/test_conductor_gates.py",
                "tests/python/test_validation_schedule_9153.py",
            ],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "shard_v781_v782_causal_and_lint",
            [
                "tests/python/test_causal_validation_9167.py",
                "tests/python/test_causal_validation_9181.py",
                "tests/python/test_verdict_row_consistency_lint.py",
            ],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "shard_v781_v782_arc_and_regressions",
            [
                "tests/python/test_arc_mechanic_routing_9178.py",
                "tests/python/test_arc_mechanic_routing_9192.py",
                "tests/python/test_hard_exit_learning_qualification_8206.py",
                *exp4_files,
            ],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "shard_consumers_v782_v783",
            [
                "tests/python/test_v782_contract_9180.py",
                "tests/python/test_v782_capstone_9193.py",
                "tests/python/test_v783_contract_9194.py",
                "tests/python/test_v783_capstone_9207.py",
            ],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "shard_consumers_v784",
            [
                "tests/python/test_v784_contract_9208.py",
                "tests/python/test_v784_capstone_9221.py",
                "tests/python/test_label_ambiguity_9211.py",
            ],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "shard_consumers_v785_v786",
            [
                "tests/python/test_v785_contract_9222.py",
                "tests/python/test_selective_deferral_9225.py",
                "tests/python/test_v786_capstone_9240.py",
            ],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "shard_consumers_v787",
            [
                "tests/python/test_v787_contract_9241.py",
                "tests/python/test_conformal_risk_9244.py",
            ],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "shard_consumers_v788_contract",
            ["tests/python/test_v788_contract_9255.py"],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "shard_consumers_v788_capstone_and_prefilter",
            [
                "tests/python/test_v788_capstone_9268.py",
                "tests/python/test_v788_corpus_prefilter_9256.py",
                "tests/python/test_v789_corpus_prefilter_9270.py",
            ],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "shard_consumers_v789",
            [
                "tests/python/test_v789_contract_9269.py",
                "tests/python/test_v789_capstone_9282.py",
                "tests/python/test_v789_forward_qualification_9271.py",
            ],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "historical_successor_v790",
            ["tests/python/test_v790_contract_9283.py"],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "shard_consumers_v790_v809_remediation",
            [
                "tests/python/test_v790_capstone_9296.py",
                "tests/python/test_v793_validation_remediation_9326.py",
                "tests/python/test_v809_validation_closure_9550.py",
            ],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "historical_successor_v791",
            ["tests/python/test_v791_contract_9297.py"],
            False,
            SHARD_DEADLINE_S,
        ),
        (
            "historical_successor_v792",
            ["tests/python/test_v792_contract_9311.py"],
            False,
            SHARD_DEADLINE_S,
        ),
        ("historical_successor_v793_a", list(V793_CONTRACT_A_NODES), False, SHARD_DEADLINE_S),
        ("historical_successor_v793_b", list(V793_CONTRACT_B_NODES), False, SHARD_DEADLINE_S),
        ("historical_module_12_a", list(V808_CONTRACT_A_NODES), False, SHARD_DEADLINE_S),
        ("historical_module_12_b", list(V808_CONTRACT_B_NODES), False, SHARD_DEADLINE_S),
        ("shard_consumers_v809_contract_a", list(V809_CONTRACT_A_NODES), False, SHARD_DEADLINE_S),
        ("shard_consumers_v809_contract_b", list(V809_CONTRACT_B_NODES), False, SHARD_DEADLINE_S),
        ("shard_consumers_v810_contract_a", list(V810_CONTRACT_A_NODES), False, SHARD_DEADLINE_S),
        ("shard_consumers_v810_contract_b", list(V810_CONTRACT_B_NODES), False, SHARD_DEADLINE_S),
        (
            "e2e018_021",
            [
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            False,
            SHARD_DEADLINE_S,
        ),
    ]
    assigned_modules = (
        {item.split("::")[0] for _, files, _, _ in shard_defs for item in files}
        | split_contract_modules
        | set(SERIAL_NO_TRACE_VICTRIS_FILES)
    )
    remaining = sorted(
        {nid.split("::")[0] for nid in obligation_manifest["all_expected_node_ids"]}
        - assigned_modules
    )
    shard_defs.extend(
        (f"historical_module_{i}", [rel], False, SHARD_DEADLINE_S)
        for i, rel in enumerate(remaining)
        if "victris" not in rel.lower()
    )
    for rel in SERIAL_NO_TRACE_VICTRIS_FILES:
        shard_defs.append(
            (f"serial_no_trace_victris_{Path(rel).stem}", [rel], False, SHARD_DEADLINE_S)
        )
    all_expected = list(obligation_manifest["all_expected_node_ids"])
    all_expected_set = set(all_expected)
    shard_expected_nodes: dict[str, list[str]] = {}
    shards: list[dict[str, Any]] = []
    for name, files, is_owning, deadline_s in shard_defs:
        cov_file = raw / f".coverage.{name}"
        event_log = raw / f"events_{name}.jsonl"
        if any("::" in item for item in files):
            expanded = expand_parameter_nodes(list(files))
            expected_nodes = [
                nid for nid in expanded if not all_expected_set or nid in all_expected_set
            ]
        else:
            fset = set(files)
            expected_nodes = [nid for nid in all_expected if nid.split("::")[0] in fset]
        shard_expected_nodes[name] = expected_nodes
        cwd = private_dir if name == "e2e018_021" else root
        is_victris = name.startswith("serial_no_trace_victris_")
        if is_owning:
            env_prefix = [
                "env",
                f"--chdir={cwd}",
                "--unset=PYTHONPATH",
                "JAX_PLATFORMS=cpu",
                "COVERAGE_CORE=sysmon",
                f"COVERAGE_FILE={cov_file}",
                f"COVERAGE_RCFILE={cov_ini}",
                f"CARNOT_9125_NODE_LOG={event_log}",
            ]
            cov_args = [f"--cov-config={cov_ini}", "--cov", "--cov-report="]
        else:
            env_prefix = [
                "env",
                f"--chdir={cwd}",
                "--unset=PYTHONPATH",
                "--unset=COVERAGE_RCFILE",
                "--unset=COVERAGE_FILE",
                "--unset=COVERAGE_CORE",
                "--unset=COVERAGE_PROCESS_START",
                "JAX_PLATFORMS=cpu",
                f"CARNOT_9125_NODE_LOG={event_log}",
            ]
            cov_args = ["--no-cov"]
        cmd = [
            *env_prefix,
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(root / "pyproject.toml"),
            f"--rootdir={root}",
            "-n0",
            "-o",
            "addopts=",
            "-p",
            "carnot.reporting.receipt_qualification_9125",
            *cov_args,
            "-q",
            *[str(root / rel) for rel in files],
        ]
        shards.append(
            {
                "name": name,
                "test_files": files,
                "expected_node_count": len(expected_nodes),
                "coverage_shard_path": str(cov_file) if is_owning else None,
                "event_log": str(event_log),
                "chdir": str(cwd),
                "deadline_s": deadline_s,
                "max_workers": 1 if is_victris else UNIFIED_MAX_WORKERS,
                "execution_pool": "serial_victris" if is_victris else "unified_parallel",
                "cmd": cmd,
            }
        )
    obligation_manifest["shard_expected_nodes"] = shard_expected_nodes
    scoped_targets = [str(root / rel) for rel in (*owned, *tests)]
    tail_checks = [
        (
            "outside_checkout_private_cli",
            [
                "env",
                f"--chdir={private_dir}",
                "--unset=PYTHONPATH",
                "COVERAGE_CORE=sysmon",
                f"COVERAGE_FILE={raw / '.coverage.outside_checkout_private_cli'}",
                f"COVERAGE_RCFILE={cov_ini}",
                sys.executable,
                "-m",
                "coverage",
                "run",
                f"--rcfile={cov_ini}",
                str(script),
                "--help",
            ],
        ),
        ("ruff_check", [sys.executable, "-m", "ruff", "check", *scoped_targets]),
        ("ruff_format", [sys.executable, "-m", "ruff", "format", "--check", *scoped_targets]),
        ("strict_mypy", [sys.executable, "-m", "mypy", "--strict", *scoped_targets]),
        (
            "spec_coverage",
            [
                sys.executable,
                str(root / "scripts" / "check_spec_coverage.py"),
                str(root / tests[0]),
            ],
        ),
    ]
    return {
        "private_dir": str(private_dir),
        "coverage_config": str(cov_ini),
        "shards": shards,
        "tail_checks": tail_checks,
        "required_check_names": [s["name"] for s in shards] + [name for name, _ in tail_checks],
    }


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Emit flushed progress lines at every phase boundary."""
    print(f"[exp9564] phase={phase} completed={completed} pending={pending}", flush=True)


def checksum(value: Json) -> str:
    """Compute canonical SHA256 excluding reproducibility_checksum."""
    return str(canonical_hash({k: v for k, v in value.items() if k != "reproducibility_checksum"}))


def check_gate(
    path: Path,
    field: str,
    expected: Any,
    observed: Any,
    name: str,
    upstream: str,
    sha256: str | None = None,
) -> Json:
    """Strict gate check distinguishing missing_file, missing_field, False, and 0."""
    passed = type(observed) is type(expected) and observed == expected
    return dict(
        check=name,
        upstream=upstream,
        path=str(path),
        sha256=sha256,
        artifact_field=field,
        op="==",
        expected=expected,
        observed=observed,
        passed=passed,
    )


def resources(raw: Path) -> list[Json]:
    """Check CPU, memory, git history access, and private free disk before dependent work."""
    limit = resource.getrlimit(resource.RLIMIT_AS)[0]
    free_bytes = shutil.disk_usage(raw).free
    git_ok = (
        subprocess.run(
            ["git", "cat-file", "-e", PRE_V793_GIT_BASELINE],
            cwd=ROOT,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    imports_ok = all(
        importlib.util.find_spec(n) is not None for n in ("pytest", "coverage", "yaml")
    )
    observed = dict(
        cpu_count=os.cpu_count(),
        memory_limit=limit,
        disk_free_bytes=free_bytes,
        git_history_accessible=git_ok,
        imports_available=imports_ok,
        private_mode=oct(raw.stat().st_mode & 0o777),
    )
    return [
        dict(resource=k, available=bool(ok), check_receipt=dict(observed=observed))
        for k, ok in [
            ("cpu", bool(observed["cpu_count"])),
            ("memory", limit == resource.RLIM_INFINITY or limit >= 256 * 1024**2),
            ("git_history", git_ok),
            ("private_free_disk", free_bytes >= 2 * 1024**3),
            ("imports", imports_ok),
        ]
    ]


def tracked_source_snapshot(root: Path = ROOT) -> dict[str, str]:
    """Hash all owned and modified tracked files so shard execution can verify zero in-flight edits."""
    snap: dict[str, str] = {}
    for rel in (*OWNED, *MODIFIED_TARGETS, TEST, CORPUS_TEST, "pyproject.toml"):
        target = root / rel
        snap[rel] = sha256_file(target) if target.is_file() else "missing_file"
    return snap


def verify_clean_tracked_snapshot(before: dict[str, str], after: dict[str, str]) -> Json:
    """Confirm no tracked owned or modified file mutated during shard measurement."""
    mutated = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    return dict(clean=len(mutated) == 0, mutated_files=mutated)


def authenticate(root: Path, raw: Path) -> Json:
    """Authenticate Exp9563, Exp9550, Exp9551, Exp9270, and host resources."""
    raw.mkdir(parents=True, exist_ok=True, mode=0o700)
    checks: list[Json] = []
    references: list[Json] = []
    upstreams: dict[str, Json] = {}
    for spec in UPSTREAM_SPECS:
        path = root / spec["relpath"]
        observed_sha = sha256_file(path) if path.is_file() else "missing_file"
        checks.append(
            check_gate(
                path,
                "sha256",
                spec["sha256"],
                observed_sha,
                "upstream_bytes",
                spec["upstream"],
                observed_sha if observed_sha != "missing_file" else None,
            )
        )
        payload = json.loads(path.read_bytes()) if checks[-1]["passed"] else None
        for field, expected in spec["fields"].items():
            obs = "missing_file" if payload is None else payload.get(field, "missing_field")
            checks.append(
                check_gate(
                    path,
                    field,
                    expected,
                    obs,
                    f"upstream_{field}",
                    spec["upstream"],
                    observed_sha if observed_sha != "missing_file" else None,
                )
            )
        if payload is not None:
            upstreams[spec["upstream"]] = payload
            references.append(
                dict(
                    path=str(path),
                    producer_path=str(path),
                    sha256=spec["sha256"],
                    imported_fields=sorted(spec["fields"]),
                )
            )
    res_rows = resources(raw)
    for row in res_rows:
        checks.append(
            check_gate(
                raw,
                row["resource"],
                True,
                row["available"],
                "resource_precondition",
                "current_host",
            )
        )
    return dict(
        checks=checks,
        references=references,
        upstreams=upstreams,
        resources=res_rows,
    )


def reproduce_and_verify_four_defects(raw: Path) -> list[Json]:
    """Verify negative reproduction evidence from Exp9551 and remediated checks for all 4 defects."""
    _ = raw
    control_dir = Path(tempfile.mkdtemp(prefix="carnot_9564_controls_", dir="/var/tmp"))
    exp9551 = json.loads((ROOT / UPSTREAM_SPECS[2]["relpath"]).read_bytes())
    cmds_9551 = {c["name"]: c for c in exp9551["validation_receipts"]["commands"]}

    # Defect 1: Non-owning --cov tracing & COVERAGE_RCFILE subprocess leak
    progress("defect_control_1_before")
    t1 = time.perf_counter()
    d1_neg = (
        "--cov" in cmds_9551["historical_module_2"]["argv"]
        and cmds_9551["historical_module_2"]["passed"] is False
        and "--cov" in cmds_9551["shard_consumers_v788_capstone_and_prefilter"]["argv"]
        and cmds_9551["shard_consumers_v788_capstone_and_prefilter"]["passed"] is False
    )
    d1_before_s = round(
        float(cmds_9551["historical_module_2"]["duration_s"])
        + float(cmds_9551["shard_consumers_v788_capstone_and_prefilter"]["duration_s"]),
        6,
    )
    scope_ctrl = build_remediated_union_scope(
        ROOT,
        control_dir / "scope_d1",
        {
            "original_node_ids": [],
            "v779_addition_ids": [],
            "affected_v780_v809_node_ids": [],
            "all_expected_node_ids": [],
        },
    )
    non_owning = [s for s in scope_ctrl["shards"] if s["name"] != "owned_tests"]
    d1_pos = all(
        "--no-cov" in s["cmd"]
        and "--cov" not in s["cmd"]
        and "--unset=COVERAGE_RCFILE" in s["cmd"]
        and "--unset=COVERAGE_FILE" in s["cmd"]
        and "--unset=COVERAGE_CORE" in s["cmd"]
        for s in non_owning
    )
    d1_ctrl_s = round(time.perf_counter() - t1, 6)

    # Defect 2: HEAVY_CONTRACT_MAX_WORKERS=2 pool starvation
    progress("defect_control_2_before")
    t2 = time.perf_counter()
    starved_names = (
        "historical_module_1",
        "historical_module_3",
        "historical_module_6",
        "historical_module_8",
        "historical_module_10",
        "historical_module_12",
        "shard_victris_serial",
    )
    d2_neg = all(
        cmds_9551[s]["passed"] is False and float(cmds_9551[s]["duration_s"]) < 1.0
        for s in starved_names
    )
    d2_before_s = round(float(exp9551["duration_s"]), 6)
    parallel_ctrl = [s for s in scope_ctrl["shards"] if s["execution_pool"] == "unified_parallel"]
    victris_ctrl = [s for s in scope_ctrl["shards"] if s["execution_pool"] == "serial_victris"]
    d2_pos = (
        UNIFIED_MAX_WORKERS == 8
        and len(victris_ctrl) == 10
        and all(s["max_workers"] == 8 for s in parallel_ctrl)
        and UNIFIED_LPT_ORDER[0] == "shard_target_corpus"
    )
    d2_ctrl_s = round(time.perf_counter() - t2, 6)

    # Defect 3: Monolithic heavy contract shards exceeding 1800s
    progress("defect_control_3_before")
    t3 = time.perf_counter()
    d3_neg = all(
        cmds_9551[s]["passed"] is False
        and cmds_9551[s]["timed_out"] is True
        and float(cmds_9551[s]["duration_s"]) >= 1800.0
        for s in ("historical_successor_v793", "shard_consumers_v809_contract")
    )
    d3_before_s = round(
        max(
            float(cmds_9551["historical_successor_v793"]["duration_s"]),
            float(cmds_9551["shard_consumers_v809_contract"]["duration_s"]),
        ),
        6,
    )
    part_report = verify_heavy_contract_partitions()
    d3_pos = bool(part_report["all_disjoint_and_complete"])
    d3_ctrl_s = round(time.perf_counter() - t3, 6)

    # Defect 4: shard_target_corpus 1800s ceiling in v788_corpus_prefilter.py
    progress("defect_control_4_before")
    t4 = time.perf_counter()
    d4_neg = (
        cmds_9551["shard_target_corpus"]["passed"] is False
        and cmds_9551["shard_target_corpus"]["timed_out"] is True
        and float(cmds_9551["shard_target_corpus"]["duration_s"]) >= 1800.0
    )
    d4_before_s = round(float(cmds_9551["shard_target_corpus"]["duration_s"]), 6)
    parity_report = v788_corpus_prefilter.run_parity_and_mutation_controls(
        v788_corpus_prefilter.load_av(), control_dir / "parity_d4"
    )
    d4_pos = (
        bool(parity_report["semantic_parity_exact"])
        and bool(parity_report["all_mutations_detected"])
        and TARGET_CORPUS_DEADLINE_S == 2400
    )
    d4_ctrl_s = round(time.perf_counter() - t4, 6)

    return [
        dict(
            defect_id="defect_1_non_owning_cov_rcfile_leak",
            negative_control_observed=bool(d1_neg),
            remediated_passed=bool(d1_pos),
            before_duration_s=d1_before_s,
            after_duration_s=d1_ctrl_s,
            affected_shards=[
                "shard_consumers_v788_capstone_and_prefilter",
                "historical_module_2",
            ],
        ),
        dict(
            defect_id="defect_2_two_worker_pool_starvation",
            negative_control_observed=bool(d2_neg),
            remediated_passed=bool(d2_pos),
            before_duration_s=d2_before_s,
            after_duration_s=d2_ctrl_s,
            affected_shards=[
                "historical_successor_v793_a",
                "historical_successor_v793_b",
                "shard_consumers_v809_contract_a",
                "shard_consumers_v809_contract_b",
            ],
        ),
        dict(
            defect_id="defect_3_monolithic_contract_shard_timeout",
            negative_control_observed=bool(d3_neg),
            remediated_passed=bool(d3_pos),
            before_duration_s=d3_before_s,
            after_duration_s=d3_ctrl_s,
            affected_shards=[
                "historical_successor_v793_a",
                "historical_successor_v793_b",
                "shard_consumers_v809_contract_a",
                "shard_consumers_v809_contract_b",
            ],
        ),
        dict(
            defect_id="defect_4_target_corpus_scan_throughput",
            negative_control_observed=bool(d4_neg),
            remediated_passed=bool(d4_pos),
            before_duration_s=d4_before_s,
            after_duration_s=d4_ctrl_s,
            affected_shards=["shard_target_corpus"],
        ),
    ]


def shard_commands(raw: Path) -> list[Json]:
    """Build exact per-shard subprocess commands with --no-cov and clean COVERAGE_RCFILE env."""
    raw.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv/bin/python")
    commands: list[Json] = []
    for spec in REMEDIATED_SHARD_SPECS:
        name = spec["name"]
        event_log = raw / f"events_{name}.jsonl"
        test_files = list(spec["test_files"])
        if any("::" in item for item in test_files):
            raw_nodes = list(test_files)
        else:
            raw_nodes = [nid for rel in test_files for nid in _module_function_nodes(rel)]
        expected_nodes = expand_parameter_nodes(raw_nodes)
        argv = [
            "env",
            f"--chdir={ROOT}",
            "--unset=PYTHONPATH",
            "--unset=COVERAGE_RCFILE",
            "--unset=COVERAGE_FILE",
            "--unset=COVERAGE_CORE",
            "--unset=COVERAGE_PROCESS_START",
            "JAX_PLATFORMS=cpu",
            f"CARNOT_9125_NODE_LOG={event_log}",
            py,
            "-m",
            "pytest",
            "-c",
            str(ROOT / "pyproject.toml"),
            f"--rootdir={ROOT}",
            "-n0",
            "-o",
            "addopts=",
            "-p",
            "carnot.reporting.receipt_qualification_9125",
            "--no-cov",
            "-q",
            *(["--capture=tee-sys"] if name == "shard_target_corpus" else []),
            *[str(ROOT / rel) for rel in test_files],
        ]
        commands.append(
            dict(
                name=name,
                defect_bucket=spec["defect_bucket"],
                test_files=test_files,
                event_log=str(event_log),
                chdir=str(ROOT),
                argv=argv,
                deadline_s=int(spec["deadline_s"]),
                max_workers=UNIFIED_MAX_WORKERS,
                frozen_nodes=raw_nodes,
                expected_nodes=expected_nodes,
            )
        )
    return commands


def tail_commands(raw: Path) -> list[Json]:
    """Build owned coverage test, outside-checkout CLI, Ruff, mypy, and spec-coverage commands."""
    raw.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv/bin/python")
    cov_ini = raw / "coverage_owned.ini"
    cov_ini.write_text(
        "[run]\nbranch = False\nparallel = True\ndata_file = "
        + str(raw / ".coverage.owned")
        + "\ninclude =\n"
        + "".join(f"    {ROOT / p}\n" for p in (*OWNED, *MODIFIED_TARGETS))
        + "[report]\nexclude_lines =\nomit =\n",
        encoding="utf-8",
    )
    private_dir = Path(tempfile.mkdtemp(prefix="carnot_9564_cli_", dir="/var/tmp"))
    private_out = private_dir / f"{NAME}.json"
    scoped = [str(ROOT / p) for p in (*OWNED, *MODIFIED_TARGETS, TEST, CORPUS_TEST)]
    return [
        dict(
            name="owned_tests",
            argv=[
                "env",
                f"COVERAGE_RCFILE={cov_ini}",
                f"COVERAGE_FILE={raw / '.coverage.owned'}",
                "COVERAGE_CORE=sysmon",
                "JAX_PLATFORMS=cpu",
                py,
                "-m",
                "coverage",
                "run",
                f"--rcfile={cov_ini}",
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                str(ROOT / TEST),
            ],
        ),
        dict(
            name="outside_checkout_private_cli",
            argv=[
                "env",
                f"--chdir={private_dir}",
                "--unset=PYTHONPATH",
                f"COVERAGE_RCFILE={cov_ini}",
                f"COVERAGE_FILE={raw / '.coverage.owned'}",
                "COVERAGE_CORE=sysmon",
                "JAX_PLATFORMS=cpu",
                py,
                "-m",
                "coverage",
                "run",
                f"--rcfile={cov_ini}",
                str(ROOT / CLI),
                "--date",
                "20261129",
                "--checks-only",
                "--output",
                str(private_out),
            ],
        ),
        dict(name="ruff_check", argv=[py, "-m", "ruff", "check", *scoped]),
        dict(name="ruff_format", argv=[py, "-m", "ruff", "format", "--check", *scoped]),
        dict(
            name="strict_mypy",
            argv=[
                py,
                "-m",
                "mypy",
                "--strict",
                "--follow-imports=silent",
                *(str(ROOT / p) for p in (*OWNED, *MODIFIED_TARGETS)),
            ],
        ),
        dict(
            name="spec_coverage",
            argv=[py, str(ROOT / "scripts/check_spec_coverage.py"), str(ROOT / TEST)],
        ),
        dict(
            name="e2e018_021",
            argv=[
                "env",
                "--unset=COVERAGE_RCFILE",
                "--unset=COVERAGE_FILE",
                "--unset=COVERAGE_CORE",
                "--unset=COVERAGE_PROCESS_START",
                "JAX_PLATFORMS=cpu",
                py,
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                str(ROOT / "tests/python/test_experiment_7891_v685_authority_lifecycle.py"),
                str(ROOT / "tests/python/test_restricted_decision_audit_8210.py"),
            ],
        ),
    ]


_parse_shard_events = prior_closure._parse_shard_events


def prepare(
    root: Path,
    raw: Path,
    run_date: str,
    *,
    execute_shards: bool = True,
    measurement_stop: float | None = None,
) -> Json:
    """Authenticate inputs, verify all 4 Exp9551 defect controls, and run targeted remediated shards."""
    progress("preconditions_before")
    start_ns = time.monotonic_ns()
    stop = measurement_stop or (time.monotonic() + 3300.0)
    auth = authenticate(root, raw)
    code_hashes = [
        ref(ROOT / p) for p in (*OWNED, *MODIFIED_TARGETS, CORPUS_TEST, "pyproject.toml")
    ]
    all_auth_ok = all(c["passed"] for c in auth["checks"])
    shards = shard_commands(raw) if all_auth_ok else []
    tails = tail_commands(raw)
    defect_rows = reproduce_and_verify_four_defects(raw) if all_auth_ok else []
    snap_before = tracked_source_snapshot(ROOT)
    progress(
        "preconditions_after", len(auth["checks"]), sum(not c["passed"] for c in auth["checks"])
    )
    shard_receipts: list[Json] = []
    if execute_shards and all_auth_ok:
        progress("shard_execution_before", 0, len(shards))

        def _run_one(spec: Json) -> Json:
            sname = spec["name"]
            progress(f"shard_start_{sname}")
            rem = max(1.0, stop - time.monotonic())
            deadline_cap = float(spec.get("deadline_s", SHARD_DEADLINE_S))
            receipt = dict(
                child(
                    sname,
                    spec["argv"],
                    raw / "shards",
                    deadline=min(deadline_cap, rem),
                    heartbeat=60,
                )
            )
            counts = _parse_shard_events(Path(spec["event_log"]), spec["expected_nodes"])
            events = [
                json.loads(line)
                for line in (
                    Path(spec["event_log"]).read_text().splitlines()
                    if Path(spec["event_log"]).exists()
                    else []
                )
                if line
            ]
            budget_ok = shard_budget_passed(sname, float(receipt["duration_s"]), events)
            if sname == "shard_target_corpus":
                prefix = "[exp9564] corpus_scan_result "
                summaries = [
                    json.loads(line.split(prefix, 1)[1])
                    for line in Path(receipt["stdout_path"]).read_text().splitlines()
                    if prefix in line
                ]
                summary = summaries[-1] if summaries else {}
                receipt["corpus_scan_summary"] = summary
                budget_ok = bool(
                    budget_ok
                    and summary.get("checked", 0) > 0
                    and summary.get("offenders") == []
                    and summary.get("unfinished_files") == 0
                    and summary.get("semantic_parity_exact") is True
                )
            receipt.update(
                defect_bucket=spec["defect_bucket"],
                test_files=spec["test_files"],
                event_log=spec["event_log"],
                **counts,
                budget_passed=budget_ok,
                passed=bool(
                    receipt["passed"]
                    and receipt["normal_exit"]
                    and not receipt["timed_out"]
                    and counts["completed_nodes"] > 0
                    and counts["failed_nodes"] == 0
                    and counts["error_nodes"] == 0
                    and counts["missing_nodes"] == 0
                    and not counts["foreign_nodes"]
                    and budget_ok
                ),
            )
            receipt["event_reference"] = ref(Path(spec["event_log"]))
            progress(f"shard_done_{sname}", int(receipt["passed"]), int(not receipt["passed"]))
            return receipt

        shard_receipts = execute_union_shards(shards, _run_one)
        progress(
            "shard_execution_after",
            sum(r["passed"] for r in shard_receipts),
            sum(not r["passed"] for r in shard_receipts),
        )
    snap_after = tracked_source_snapshot(ROOT)
    clean_checkout = verify_clean_tracked_snapshot(snap_before, snap_after)
    end_ns = time.monotonic_ns()
    current = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_validation_remediation",
        inference_substrate_details=dict(
            scope="V810 four-defect Exp9551 forward-union remediation and targeted shard verification; no model work"
        ),
        inference_substrate_class="no_model_load",
        execution_venue="host",
        started_monotonic_ns=start_ns,
        ended_monotonic_ns=end_ns,
    )
    atomic_json(raw / "current_work.json", current)
    work: Json = dict(
        root=str(root),
        raw=str(raw),
        run_date=run_date,
        start_ns=start_ns,
        end_ns=end_ns,
        duration_s=(end_ns - start_ns) / 1e9,
        checks=auth["checks"],
        references=auth["references"],
        resources=auth["resources"],
        defect_remediation_rows=defect_rows,
        clean_checkout_receipt=clean_checkout,
        heavy_contract_partitions=verify_heavy_contract_partitions(),
        shard_commands=shards,
        tail_commands=tails,
        shard_receipts=shard_receipts,
        code_config_hashes=code_hashes,
        current_work_reference=ref(raw / "current_work.json"),
    )
    atomic_json(raw / "work.json", work)
    return work


def modified_coverage(tracer: Coverage) -> Json:
    """Require every statement added in this task while retaining older gaps separately."""
    files = []
    for rel in MODIFIED_TARGETS:
        diff = subprocess.check_output(
            ["git", "diff", "--unified=0", "HEAD", "--", rel],
            cwd=ROOT,
            text=True,
        )
        added: set[int] = set()
        for start, count in re.findall(r"^@@ .* \+(\d+)(?:,(\d+))? @@", diff, re.MULTILINE):
            added.update(range(int(start), int(start) + int(count or 1)))
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / rel))
        selected = set(statements) & added
        files.append(
            dict(
                path=rel,
                statements=sorted(selected),
                missing=sorted(selected & set(missing)),
                excluded=sorted(added & set(excluded)),
                older_missing=sorted(set(missing) - added),
            )
        )
    total = sum(len(f["statements"]) for f in files)
    missing_total = sum(len(f["missing"]) for f in files)
    return dict(
        files=files,
        statement_percent=100.0 * (total - missing_total) / total if total else 100.0,
        missing_statements=missing_total,
        excluded_statements=sum(len(f["excluded"]) for f in files),
    )


def qualify(work: Json, verification_stop: float | None = None) -> Json:
    """Run owned coverage tests, outside-checkout CLI, Ruff, mypy, and spec coverage."""
    raw = Path(work["raw"])
    stop = verification_stop or (time.monotonic() + 1200.0)
    tail_receipts: list[Json] = []
    for spec in work["tail_commands"]:
        tname = spec["name"]
        progress(f"verify_{tname}_before")
        rem = max(1.0, stop - time.monotonic())
        tail_receipts.append(
            dict(
                child(
                    tname,
                    spec["argv"],
                    raw / "verification",
                    deadline=min(float(spec.get("deadline_s", 600.0)), rem),
                    heartbeat=60,
                )
            )
        )
        progress(f"verify_{tname}_after", int(tail_receipts[-1]["passed"]), 0)
    tracer = Coverage(
        config_file=str(raw / "coverage_owned.ini"), data_file=str(raw / ".coverage.owned")
    )
    progress("coverage_combine_before")
    try:
        tracer.combine(
            data_paths=[str(p) for p in raw.glob(".coverage.owned.*")],
            strict=True,
            keep=True,
        )
    except NoDataError:
        progress("coverage_absent_zero_credit")
    tracer.save()
    progress("coverage_combine_after")
    files: list[Json] = []
    for rel in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / rel))
        files.append(
            dict(
                path=rel,
                statements=sorted(statements),
                missing=sorted(missing),
                excluded=sorted(excluded),
            )
        )
    total = sum(len(f["statements"]) for f in files)
    missing_total = sum(len(f["missing"]) for f in files)
    excluded_total = sum(len(f["excluded"]) for f in files)
    pct = 100.0 * (total - missing_total) / total if total else 0.0
    modified = modified_coverage(tracer)
    return dict(
        checks=[*work.get("shard_receipts", []), *tail_receipts],
        shard_receipts=work.get("shard_receipts", []),
        tail_receipts=tail_receipts,
        test_reference=ref(ROOT / TEST),
        modified_statement_coverage=modified,
        owned_statement_coverage=dict(
            files=files,
            statement_percent=pct,
            missing_statements=missing_total,
            excluded_statements=excluded_total,
            data_reference=ref(raw / ".coverage.owned"),
        ),
    )


FIELD_PRINCIPLES: dict[str, str] = {
    "honest_verdict": "A terminal prefix must agree with its verdict class.",
    "verdict_class": "External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.",
    "gate_check_summary": "Every blocked result names its failed operand; missing evidence differs from an observed zero.",
    "preconditions_checked": "Unavailable resources cannot produce invented measurements.",
    "rows": "All comparative headlines must be reproducible from their independent units.",
    "per_unit_rows": "Per-unit rows mirror rows one-to-one for downstream audit consistency.",
    "sample_size_budget": "Siblings and repeated retention draws do not increase independent groups.",
    "verifier_is_oracle": "Only an executable exact oracle may be marked true; proxy and human-label checks stay false.",
    "claim_scope": "Exposed development panels and offline components cannot claim independent generalization.",
    "MODEL_SPECS": "Empty when no current model work is requested.",
    "inference_substrate_class": "Must come from the closed verifier set and match actual invocation evidence.",
    "requested_inference_substrate_class": "Historical upstream model labels remain provenance, not current task compute.",
    "inference_substrate": "Describe actual current compute without implying unrun live generation.",
    "model_invocation_counts": "Counts must balance and equal current-run receipt events.",
    "duration_s": "Monotonic elapsed seconds without sleep padding.",
    "random_seed": "Explicit seed for deterministic splits, bootstrap draws and simulations.",
    "reproducibility_checksum": "Canonical content hash over the reproducible payload.",
    "source_references": "Every consumed upstream artifact or raw source is hash-bound before reduction.",
    "code_config_hashes": "Implementation and test files are content-hashed at the measurement boundary.",
    "current_work_receipts": "Current work must be backed by process/event receipts.",
    "validation_receipts": "Every required check records command, exit code, elapsed time and log hash.",
    "owned_statement_coverage": "100 percent owned statement coverage with zero exclusions.",
    "required_checks_passed": "True only when every required check and coverage threshold passes.",
    "acceptance_gates": "Conjunctive gates prevent single-metric cherry-picking.",
    "union_remediation_ready_score": "All four Exp9551 forward-union defects, all targeted verification shards, prefilter parity, and 100 percent owned and modified coverage must pass.",
    "defect_remediation_rows": "Every closed Exp9551 union defect maps one-to-one to negative-control evidence, remediated verification, and before/after durations.",
    "remediated_shard_rows": "Every targeted verification shard must pass cleanly with zero censored nodes before Exp9565 runs the full union.",
    "heavy_contract_partitions": "Heavy contract suites split into balanced disjoint _a/_b node partitions with zero dropped or duplicated test nodes.",
    "clean_checkout_receipt": "No tracked owned or modified repository file may mutate while verification shards execute.",
}


def build(work: Json, validation: Json) -> Json:
    """Recompute all rows, sidecars, and conjunctive readiness gates from work and validation."""
    raw = Path(work["raw"])
    raw.mkdir(parents=True, exist_ok=True)
    blocked = not all(c["passed"] for c in work["checks"])
    defect_rows = deepcopy(work.get("defect_remediation_rows", []))
    shard_receipts = deepcopy(validation.get("shard_receipts", work.get("shard_receipts", [])))
    causes: list[tuple[str, list[str], int]] = [
        (
            "Non-owning validation shards received --cov and exported COVERAGE_RCFILE into historical test_private_real_cli subprocesses.",
            ["python/carnot/reporting/v810_union_remediation.py"],
            2,
        ),
        (
            "HEAVY_CONTRACT_MAX_WORKERS=2 starved six historical contract shards and shard_victris_serial until the 3300s deadline expired.",
            ["python/carnot/reporting/v810_union_remediation.py"],
            7,
        ),
        (
            "Monolithic unsplit v793 (20 functions) and v809 (33 functions) contract shards exceeded the 1800s per-shard cap under coverage tracing.",
            ["python/carnot/reporting/v810_union_remediation.py"],
            2,
        ),
        (
            "os.walk + Path.stat() enumeration, duplicate symlink target reads, 1MB buffer copies, and redundant SHA256 hashing caused shard_target_corpus to hit 1800.7s.",
            [
                "python/carnot/reporting/v788_corpus_prefilter.py",
                "python/carnot/reporting/v810_union_remediation.py",
            ],
            1,
        ),
    ]
    for drow, (cause, files, before_fail) in zip(defect_rows, causes, strict=bool(defect_rows)):
        affected = drow["affected_shards"]
        after = [r for r in shard_receipts if r["name"] in affected]
        after_dur = (
            round(max(float(r["duration_s"]) for r in after), 6)
            if after
            else drow.get("after_duration_s", 0.0)
        )
        drow.update(
            target_shards=affected,
            root_cause=cause,
            fix_files=files,
            before_failures=before_fail,
            after_duration_s=after_dur,
            after_failures=sum(r.get("failed_nodes", 0) + r.get("censored_nodes", 0) for r in after)
            if len(after) == len(affected)
            else None,
            passed=bool(
                drow["negative_control_observed"]
                and drow["remediated_passed"]
                and len(after) == len(affected)
                and all(r["passed"] for r in after)
            ),
        )
    all_checks = deepcopy(validation.get("checks", []))
    cov = validation.get("owned_statement_coverage", {})
    modified_cov = validation.get("modified_statement_coverage", {})
    cov_ok = (
        bool(cov.get("files"))
        and cov.get("statement_percent") == 100.0
        and cov.get("missing_statements", 0) == 0
        and cov.get("excluded_statements", 0) == 0
        and modified_cov.get("statement_percent") == 100.0
        and modified_cov.get("missing_statements", 0) == 0
        and modified_cov.get("excluded_statements", 0) == 0
    )
    clean_ok = bool(work.get("clean_checkout_receipt", {"clean": True}).get("clean", True))
    part_ok = bool(
        work.get("heavy_contract_partitions", {"all_disjoint_and_complete": True}).get(
            "all_disjoint_and_complete", True
        )
    )
    defects_ok = len(defect_rows) == 4 and all(
        r["negative_control_observed"] and r["remediated_passed"] for r in defect_rows
    )
    shards_ok = sorted(r["name"] for r in shard_receipts) == sorted(
        s["name"] for s in REMEDIATED_SHARD_SPECS
    ) and all(r["passed"] and r.get("budget_passed", False) for r in shard_receipts)
    required_names = [s["name"] for s in [*work["shard_commands"], *work["tail_commands"]]]
    checks_ok = (
        sorted(r["name"] for r in all_checks) == sorted(required_names)
        and all(r["passed"] for r in all_checks)
        and cov_ok
        and clean_ok
        and part_ok
    )
    ready = not blocked and defects_ok and shards_ok and checks_ok
    cls = "blocked" if blocked else "null" if ready else "disqualified"

    rows: list[Json] = []
    intended = 4 + len(REMEDIATED_SHARD_SPECS)
    if blocked:
        for idx in range(intended):
            rows.append(
                dict(
                    unit_id=f"remediation-unit-{idx:02d}",
                    qid=f"remediation-unit-{idx:02d}",
                    group="v810_union_remediation",
                    sibling=None,
                    arm="not_run",
                    condition="missing_prerequisite",
                    seed=SEED,
                    metric="remediation_unit_passed",
                    absolute_metric=None,
                    numerator=None,
                    denominator=0,
                    status="censored",
                    exclusion_reason=None,
                    censor_reason="failed_authenticated_prerequisite",
                )
            )
    else:
        for drow in defect_rows:
            ok = int(bool(drow["negative_control_observed"] and drow["remediated_passed"]))
            rows.append(
                dict(
                    unit_id=f"defect::{drow['defect_id']}",
                    qid=drow["defect_id"],
                    group="exp9551_union_defect_bucket",
                    sibling="defect_reproduction_and_fix",
                    arm="v810_union_defect_closure",
                    condition="negative_control_and_remediated_fix",
                    seed=SEED,
                    metric="union_defect_closed",
                    absolute_metric=float(ok),
                    numerator=ok,
                    denominator=1,
                    status="completed" if ok else "failed",
                    exclusion_reason=None,
                    censor_reason=None,
                )
            )
        for sspec in REMEDIATED_SHARD_SPECS:
            sname = sspec["name"]
            srec = next((r for r in shard_receipts if r["name"] == sname), None)
            ok = int(bool(srec and srec["passed"]))
            rows.append(
                dict(
                    unit_id=f"shard::{sname}",
                    qid=sname,
                    group=sspec["defect_bucket"],
                    sibling="remediated_validation_shard",
                    arm="v810_remediated_shard_execution",
                    condition="fresh_subprocess_clean_no_cov_env",
                    seed=SEED,
                    metric="shard_passed",
                    absolute_metric=float(ok) if srec is not None else None,
                    numerator=ok if srec is not None else None,
                    denominator=1,
                    status="completed" if ok else ("failed" if srec is not None else "censored"),
                    exclusion_reason=None,
                    censor_reason=None if srec is not None else "shards_not_executed",
                )
            )

    shard_sidecar_path = (
        raw / f"remediated_shard_rows_{canonical_hash(shard_receipts).split(':')[1][:16]}.json"
    )
    atomic_json(shard_sidecar_path, dict(rows=shard_receipts))
    val_sidecar_path = (
        raw / f"validation_receipts_{canonical_hash(all_checks).split(':')[1][:16]}.json"
    )
    atomic_json(
        val_sidecar_path,
        dict(
            checks=all_checks,
            owned_statement_coverage=cov,
            modified_statement_coverage=modified_cov,
            test_reference=validation.get("test_reference"),
        ),
    )
    return _assemble_payload(
        work=work,
        validation=validation,
        rows=rows,
        intended=intended,
        blocked=blocked,
        ready=ready,
        cls=cls,
        defects_ok=defects_ok,
        shards_ok=shards_ok,
        checks_ok=checks_ok,
        defect_rows=defect_rows,
        shard_receipts=shard_receipts,
        all_checks=all_checks,
        cov=cov,
        modified_cov=modified_cov,
        shard_sidecar_path=shard_sidecar_path,
        val_sidecar_path=val_sidecar_path,
    )


def _assemble_payload(
    *,
    work: Json,
    validation: Json,
    rows: list[Json],
    intended: int,
    blocked: bool,
    ready: bool,
    cls: str,
    defects_ok: bool,
    shards_ok: bool,
    checks_ok: bool,
    defect_rows: list[Json],
    shard_receipts: list[Json],
    all_checks: list[Json],
    cov: Json,
    modified_cov: Json,
    shard_sidecar_path: Path,
    val_sidecar_path: Path,
) -> Json:
    """Assemble the complete Exp9564 primary JSON payload and bind its canonical checksum."""
    raw = Path(work["raw"])
    completed = sum(r["status"] == "completed" for r in rows)
    failed = sum(r["status"] == "failed" for r in rows)
    censored = sum(r["status"] == "censored" for r in rows)
    verdict = (
        "complete_blocked_declared_gate" if blocked else f"complete_{cls}_v810_union_remediation"
    )

    value: Json = dict(
        schema="carnot.v810_union_remediation.v1",
        experiment_id=9564,
        task_id=TASK,
        milestone=MILESTONE,
        run_date=work["run_date"],
        honest_verdict=verdict,
        verdict_class=cls,
        gate_check_summary=work["checks"],
        preconditions_checked=work["resources"],
        rows=rows,
        per_unit_rows=rows,
        intended_count=intended,
        attempted_count=0 if blocked else (intended - censored),
        completed_count=completed,
        failed_count=failed,
        censored_count=censored,
        sample_size_budget=dict(
            intended=intended,
            attempted=0 if blocked else (intended - censored),
            completed=completed,
            failed=failed,
            censored=censored,
            effective_independent_groups=0,
        ),
        effective_independent_groups=0,
        independent_generalization_score=0,
        verifier_is_oracle=False,
        claim_scope=dict(
            exposure_scope="exposed_development",
            independent_generalization_score=0,
            allowed_claims=[
                "Closure of all four mechanical Exp9551 forward-union defects without weakening any assertion, coverage requirement, or 500 MB memory watchdog",
                "Fresh subprocess verification of all targeted remediated shards with --no-cov, unset COVERAGE_RCFILE, lossless scan_corpus speedup, and 100% owned and modified coverage",
            ],
            scope="Validation infrastructure remediation only; no model load, LLM generation, or independent scientific generalization claim.",
        ),
        MODEL_SPECS=[],
        model_invocation_status="not_requested",
        inference_substrate_class="blocked_no_run" if blocked else "no_model_load",
        requested_inference_substrate_class="no_model_load",
        inference_substrate="cpu_deterministic_validation_remediation",
        current_llm_invocations=0,
        generated_tokens=0,
        model_invocation_counts=dict(
            current_llm_invocations=0,
            loads_attempted=0,
            loads_completed=0,
            loads_failed=0,
            forward_calls=0,
            generated_tokens=0,
        ),
        duration_s=work["duration_s"],
        random_seed=SEED,
        source_references=work["references"],
        code_config_hashes=work["code_config_hashes"]
        + ([validation["test_reference"]] if validation.get("test_reference") else []),
        current_work_receipts=[work["current_work_reference"]],
        owned_statement_coverage=cov,
        validation_receipts=dict(
            check_count=len(all_checks),
            passed_count=sum(r["passed"] for r in all_checks),
            owned_statement_coverage=cov,
            modified_statement_coverage=modified_cov,
            sidecar_reference=ref(val_sidecar_path),
        ),
        required_checks_passed=bool(ready),
        acceptance_gates={
            k: dict(
                condition=cond,
                passed=bool(ok),
                principle="Conjunctive gates prevent single-metric cherry-picking.",
            )
            for k, (cond, ok) in {
                "upstream_preconditions": (
                    "Exp9563, Exp9550, Exp9551, Exp9270, and host resources authenticated",
                    not blocked,
                ),
                "four_union_defect_controls": (
                    "All four Exp9551 forward-union defect reproduction controls and fixes pass",
                    defects_ok,
                ),
                "remediated_shards": (
                    "All targeted remediated shards (shard_target_corpus, v788 capstone/prefilter, v781 capstone, split v793_a/b, split v809_a/b) pass",
                    shards_ok,
                ),
                "owned_validation_and_coverage": (
                    "100% owned and modified statement coverage, Ruff, mypy, spec coverage, and private CLI pass",
                    checks_ok,
                ),
            }.items()
        },
        union_remediation_ready_score=int(ready),
        defect_remediation_rows=defect_rows,
        heavy_contract_partitions=work.get(
            "heavy_contract_partitions", verify_heavy_contract_partitions()
        ),
        clean_checkout_receipt=work.get(
            "clean_checkout_receipt", {"clean": True, "mutated_files": []}
        ),
        remediated_shard_rows=dict(
            shard_count=len(shard_receipts),
            passed_count=sum(r["passed"] for r in shard_receipts),
            summary_rows=[
                dict(
                    name=r["name"],
                    shard_name=r["name"],
                    module_count=len(r["test_files"]),
                    completed=r.get("completed_nodes", 0),
                    failed=r.get("failed_nodes", 0),
                    missing=r.get("missing_nodes", 0),
                    censored=r.get("censored_nodes", 0),
                    defect_bucket=r.get("defect_bucket"),
                    passed=r["passed"],
                    exit_code=r["exit_code"],
                    duration_s=r["duration_s"],
                    completed_nodes=r.get("completed_nodes", 0),
                    failed_nodes=r.get("failed_nodes", 0),
                    error_nodes=r.get("error_nodes", 0),
                )
                for r in shard_receipts
            ],
            sidecar_reference=ref(shard_sidecar_path),
        ),
        work_reference=ref(raw / "work.json"),
    )
    value["field_principles"] = {
        k: FIELD_PRINCIPLES.get(
            k, "Exact retained operands and executed subprocess receipts govern this field."
        )
        for k in value
    }
    value["reproducibility_checksum"] = checksum(value)
    return value


def replay(path: Path) -> Json:
    """Verify sidecar hashes, operand hashes, and recomputed headlines in a fresh process."""
    raw_bytes = path.read_bytes()
    if len(raw_bytes) >= MAX_PRIMARY_BYTES:
        raise ValueError("primary_json_exceeds_10mb")
    value = json.loads(raw_bytes)
    if value.get("reproducibility_checksum") != checksum(value):
        raise ValueError("checksum_drift")
    for reference in [
        value["work_reference"],
        value["remediated_shard_rows"]["sidecar_reference"],
        value["validation_receipts"]["sidecar_reference"],
        *value["code_config_hashes"],
        *value["current_work_receipts"],
        *value["source_references"],
    ]:
        if ref(Path(reference["path"]))["sha256"] != reference["sha256"]:
            raise ValueError("operand_hash")
    work = json.loads(Path(value["work_reference"]["path"]).read_bytes())
    val_sidecar = json.loads(
        Path(value["validation_receipts"]["sidecar_reference"]["path"]).read_bytes()
    )
    shard_sidecar = json.loads(
        Path(value["remediated_shard_rows"]["sidecar_reference"]["path"]).read_bytes()
    )
    for receipt in val_sidecar["checks"]:
        for stream in ("stdout", "stderr"):
            if sha256_file(Path(receipt[stream + "_path"])) != receipt[stream + "_sha256"]:
                raise ValueError("validation_log_hash")
    for receipt in shard_sidecar["rows"]:
        reference = receipt["event_reference"]
        if sha256_file(Path(reference["path"])) != reference["sha256"]:
            raise ValueError("shard_evidence_hash")
    recomputed = build(
        work,
        dict(
            checks=val_sidecar["checks"],
            shard_receipts=shard_sidecar["rows"],
            owned_statement_coverage=val_sidecar["owned_statement_coverage"],
            modified_statement_coverage=val_sidecar["modified_statement_coverage"],
            test_reference=val_sidecar.get("test_reference"),
        ),
    )
    if recomputed != value:
        raise ValueError("reduction_drift")
    return dict(passed=True, replay_passed=True)


def validate(candidate: Path, raw: Path, stop: float | None = None) -> Json:
    """Run cold replay, scripts/adversarial_verify.py, and scripts/verdict_row_consistency_lint.py --strict."""
    replay(candidate)
    py = str(ROOT / ".venv/bin/python")
    checks = [
        dict(
            child(
                name,
                argv,
                raw,
                deadline=max(
                    0.001, min(300.0, (stop or (time.monotonic() + 300.0)) - time.monotonic())
                ),
                heartbeat=60,
            )
        )
        for name, argv in [
            (
                "cold_replay",
                [py, str(ROOT / CLI), "--date", "20261129", "--cold-replay", str(candidate)],
            ),
            (
                "adversarial",
                [py, str(ROOT / "scripts/adversarial_verify.py"), "--json", str(candidate)],
            ),
            (
                "strict_rows",
                [
                    py,
                    str(ROOT / "scripts/verdict_row_consistency_lint.py"),
                    "--strict",
                    str(candidate),
                ],
            ),
        ]
    ]
    return dict(passed=all(c["passed"] for c in checks), checks=checks)


def main(argv: list[str] | None = None) -> int:
    """Execute Exp9564 within bounded measurement, verification, and publication deadlines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261129")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / f"{NAME}.json")
    parser.add_argument("--cold-replay", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args(argv)
    progress("start_no_model_load")
    started = time.monotonic()
    heartbeat_stop = threading.Event()

    def heartbeat() -> None:
        while not heartbeat_stop.wait(60):
            progress("parent_heartbeat")

    heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    heartbeat_thread.start()
    try:
        if args.date != "20261129":
            raise ValueError("run_date")
        if args.cold_replay:
            print(json.dumps(replay(args.cold_replay)), flush=True)
            return 0
        if args.checks_only and args.output.resolve().is_relative_to(ROOT):
            raise ValueError("private_checks_require_external_output")
        raw = args.output.resolve().parent / "raw" / NAME / "invocations" / str(time.time_ns())
        work = prepare(
            args.root,
            raw,
            args.date,
            execute_shards=not args.checks_only,
            measurement_stop=started + 3300.0,
        )
        validation = {}
        if not args.checks_only and all(c["passed"] for c in work["checks"]):
            validation = qualify(work, verification_stop=started + 4500.0)
        atomic_json(raw / "validation.json", validation)
        value = build(work, validation)
        progress("publication_before")
        receipt = publish_primary(
            args.output,
            value,
            lambda p: validate(p, raw / "terminal", started + 4800.0),
        )
        progress("publication_after")
        print(json.dumps(receipt), flush=True)
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"[exp9564] refusal={exc}", flush=True)
        return 1
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join()
