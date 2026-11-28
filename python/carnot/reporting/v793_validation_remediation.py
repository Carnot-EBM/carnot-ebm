"""REQ-REPORT-9326-V793: Remediate all five Exp9271 validation shard defects.

Spec refs:
  REQ-REPORT-9326-V793
  SCENARIO-REPORT-9326-V793
  SCENARIO-REPORT-9326-V793-CONTROLS
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import resource
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from coverage import Coverage
from coverage.exceptions import NoDataError

import scripts.adversarial_verify as av
from carnot.reporting import (
    arc_mechanic_routing_9178,
    forward_qualification_9140,
    historical_contract_inputs,
    primary_publication,
    v780_capstone,
    v780_contract_evidence,
    v781_capstone,
    v781_contract_evidence,
    v783_contract,
    v789_forward_qualification,
    validation_schedule_9139,
    validation_schedule_runner_9139,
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
NAME = "experiment_9326_v793_validation_remediation"
TASK = "exp9326-validation-remediation"
MILESTONE = "2026.11.793"
SEED = 7939326
MAX_PRIMARY_BYTES = 10_485_760
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v793_validation_remediation_9326.py"
OWNED = [
    "python/carnot/reporting/v793_validation_remediation.py",
    CLI,
]
MODIFIED_TARGETS = [
    "python/carnot/reporting/count_validator_8567.py",
    "python/carnot/reporting/primary_publication.py",
    "python/carnot/reporting/validation_schedule_9139.py",
    "python/carnot/reporting/validation_schedule_runner_9139.py",
    "python/carnot/reporting/forward_qualification_9140.py",
    "python/carnot/reporting/v781_contract_evidence.py",
    "python/carnot/reporting/v782_contract_evidence.py",
    "python/carnot/reporting/v783_contract.py",
    "python/carnot/reporting/arc_mechanic_routing_9178.py",
    "python/carnot/reporting/v789_forward_qualification.py",
    "python/carnot/reporting/historical_contract_inputs.py",
    "scripts/adversarial_verify.py",
]
MODEL_SPECS: list[Json] = []

UPSTREAM_SPECS: tuple[dict[str, Any], ...] = (
    {
        "upstream": "exp9325-contract",
        "relpath": "results/experiment_9325_v793_contract.json",
        "sha256": "sha256:73d76058dd920005543c2fa396258a91aeb67733182d2c72aa81a7712a220de9",
        "fields": {
            "contract_ready_score": 1,
            "replay_authority_ready_score": 1,
            "required_checks_passed": True,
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
    {
        "upstream": "exp9271-forward-qualification",
        "relpath": "results/experiment_9271_v789_forward_qualification.json",
        "sha256": "sha256:6f593b2e0306410b78d9c5bd8cbf83e2147ce2cde04f205f3b0c6843427302c1",
        "fields": {
            "forward_validation_ready_score": 0,
            "verdict_class": "null",
        },
    },
)

BASELINE_DIR_REL = f"results/raw/{NAME}/historical_baselines"
HISTORICAL_BASELINE_SPECS: tuple[dict[str, str], ...] = (
    {
        "name": "primary_publication.py",
        "live_relpath": "python/carnot/reporting/primary_publication.py",
        "baseline_relpath": f"{BASELINE_DIR_REL}/primary_publication.py",
        "git_spec": "ca5b54da3afcad9061eb6effdd1c912451c811f0:python/carnot/reporting/primary_publication.py",
        "expected_sha256": "sha256:7fe8c6caa2725d68eeae612d2f4a17146b08afc29ff5a8003a4f1ad5f21d1310",
    },
    {
        "name": "validation_schedule_runner_9139.py",
        "live_relpath": "python/carnot/reporting/validation_schedule_runner_9139.py",
        "baseline_relpath": f"{BASELINE_DIR_REL}/validation_schedule_runner_9139.py",
        "git_spec": "57f256a8c2e4519081f4eb1969a91217b3a973b3:python/carnot/reporting/validation_schedule_runner_9139.py",
        "expected_sha256": "sha256:6c7dbcbcf95329a6c03f22538b7ac9c4f8575fabed71d9b68b8c082edf2ac5bb",
    },
    {
        "name": "adversarial_verify.py",
        "live_relpath": "scripts/adversarial_verify.py",
        "baseline_relpath": f"{BASELINE_DIR_REL}/adversarial_verify.py",
        "git_spec": "12fb5c20a47a110b65c0054f2ce48df10dbe7947:scripts/adversarial_verify.py",
        "expected_sha256": "sha256:232a887591efdb1f2b3e39e8f2c3b199bb10a9458ec713f7191ef33827f22a1f",
    },
    {
        "name": "experiment_9111_v777_forward_evidence.py",
        "live_relpath": "scripts/experiments/experiment_9111_v777_forward_evidence.py",
        "baseline_relpath": f"{BASELINE_DIR_REL}/experiment_9111_v777_forward_evidence.py",
        "git_spec": "12fb5c20a47a110b65c0054f2ce48df10dbe7947:scripts/experiments/experiment_9111_v777_forward_evidence.py",
        "expected_sha256": "sha256:df472898780fb30373596f5b5cbba225202900f0b051119f44ff799147ff5458",
    },
    {
        "name": "validation_schedule_9139.py",
        "live_relpath": "python/carnot/reporting/validation_schedule_9139.py",
        "baseline_relpath": f"{BASELINE_DIR_REL}/validation_schedule_9139.py",
        "git_spec": "57f256a8c2e4519081f4eb1969a91217b3a973b3:python/carnot/reporting/validation_schedule_9139.py",
        "expected_sha256": "sha256:818f12ad06625bcea1f1279047aefbea8e2944752120730d0a52a9b5fab0a814",
    },
    {
        "name": "forward_evidence_runner_9111.py",
        "live_relpath": "python/carnot/reporting/forward_evidence_runner_9111.py",
        "baseline_relpath": f"{BASELINE_DIR_REL}/forward_evidence_runner_9111.py",
        "git_spec": "57f256a8c2e4519081f4eb1969a91217b3a973b3:python/carnot/reporting/forward_evidence_runner_9111.py",
        "expected_sha256": "sha256:cb082c5d7263286b23a1b1f0f6a9a3b50fe7e57e6c67050e565da62640df0f25",
    },
    {
        "name": "test_v780_contract_9152.py",
        "live_relpath": "tests/python/test_v780_contract_9152.py",
        "baseline_relpath": f"{BASELINE_DIR_REL}/test_v780_contract_9152.py",
        "git_spec": "ca5b54da3afcad9061eb6effdd1c912451c811f0:tests/python/test_v780_contract_9152.py",
        "expected_sha256": "sha256:beeb094a698ac9919bb8b2a5565a01bcb2ed3415d29fad24d55f0934b1c8ff52",
    },
    {
        "name": "test_v781_contract_9166.py",
        "live_relpath": "tests/python/test_v781_contract_9166.py",
        "baseline_relpath": f"{BASELINE_DIR_REL}/test_v781_contract_9166.py",
        "git_spec": "ca5b54da3afcad9061eb6effdd1c912451c811f0:tests/python/test_v781_contract_9166.py",
        "expected_sha256": "sha256:2996f390e38028e6beeeb16100ddd2d0fd6d728da190e2f14ec023bf0a35d5a2",
    },
)

REMEDIATED_SHARD_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "e2e018_021",
        "defect_bucket": "defect_1_outside_checkout_import",
        "outside_checkout": True,
        "test_files": [
            "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
            "tests/python/test_restricted_decision_audit_8210.py",
        ],
    },
    {
        "name": "historical_module_0",
        "defect_bucket": "defect_2_historical_root_isolation",
        "outside_checkout": False,
        "test_files": ["tests/python/test_v780_capstone_9165.py"],
    },
    {
        "name": "historical_module_1",
        "defect_bucket": "defect_2_historical_root_isolation",
        "outside_checkout": False,
        "test_files": ["tests/python/test_v780_contract_9152.py"],
    },
    {
        "name": "historical_module_2",
        "defect_bucket": "defect_2_historical_root_isolation",
        "outside_checkout": False,
        "test_files": ["tests/python/test_v781_capstone_9179.py"],
    },
    {
        "name": "historical_module_3",
        "defect_bucket": "defect_2_historical_root_isolation",
        "outside_checkout": False,
        "test_files": ["tests/python/test_v781_contract_9166.py"],
    },
    {
        "name": "historical_module_4",
        "defect_bucket": "defect_2_historical_root_isolation",
        "outside_checkout": False,
        "test_files": ["tests/python/test_v781_queue_binding.py"],
    },
    {
        "name": "shard_consumers_v789",
        "defect_bucket": "defect_2_historical_root_isolation",
        "outside_checkout": False,
        "test_files": [
            "tests/python/test_v789_contract_9269.py",
            "tests/python/test_v789_corpus_prefilter_9270.py",
        ],
    },
    {
        "name": "shard_original_reporting_and_v779",
        "defect_bucket": "defect_3_historical_byte_pin_drift",
        "outside_checkout": False,
        "test_files": [
            "tests/python/test_count_validator_correction_8567.py",
            "tests/python/test_forward_evidence_9111.py",
            "tests/python/test_forward_evidence_runner_9111.py",
            "tests/python/test_invocation_provenance_9000.py",
            "tests/python/test_qwen_judge_9107.py",
            "tests/python/test_forward_qualification_9140.py",
            "tests/python/test_validation_schedule_9139.py",
        ],
    },
    {
        "name": "shard_v780_controls",
        "defect_bucket": "defect_3_historical_byte_pin_drift",
        "outside_checkout": False,
        "test_files": [
            "tests/python/test_primary_publication_7928.py",
            "tests/python/test_current_work_receipt.py",
            "tests/python/test_conductor_gates.py",
            "tests/python/test_validation_schedule_9153.py",
        ],
    },
    {
        "name": "shard_v781_v782_causal_and_lint",
        "defect_bucket": "defect_3_historical_byte_pin_drift",
        "outside_checkout": False,
        "test_files": [
            "tests/python/test_causal_validation_9167.py",
            "tests/python/test_causal_validation_9181.py",
            "tests/python/test_verdict_row_consistency_lint.py",
        ],
    },
    {
        "name": "shard_original_adversarial_a",
        "defect_bucket": "defect_4_substrate_precedence_and_v784_cli",
        "outside_checkout": False,
        "test_files": [
            "tests/python/test_adversarial_verify_absent_duration_2026_07_30.py",
            "tests/python/test_adversarial_verify_arc_self_solve.py",
            "tests/python/test_adversarial_verify_baseline_identity_tautology.py",
            "tests/python/test_adversarial_verify_blocked_verdict_duration_exemption.py",
            "tests/python/test_adversarial_verify_carveout_hardening.py",
            "tests/python/test_adversarial_verify_claim_provenance_6974.py",
            "tests/python/test_adversarial_verify_constraint_routing_stream_substrate.py",
            "tests/python/test_adversarial_verify_control_treatment_null.py",
            "tests/python/test_adversarial_verify_degenerate_controls.py",
            "tests/python/test_adversarial_verify_degenerate_separation.py",
            "tests/python/test_adversarial_verify_deterministic_smt_hint_validation_substrate.py",
            "tests/python/test_adversarial_verify_exact_source_fixture_7158.py",
            "tests/python/test_adversarial_verify_exp5895_no_llm_substrate.py",
            "tests/python/test_adversarial_verify_flips_gate_word_boundary.py",
            "tests/python/test_adversarial_verify_guards.py",
            "tests/python/test_adversarial_verify_hardening_4611.py",
            "tests/python/test_adversarial_verify_hardening_4623.py",
            "tests/python/test_adversarial_verify_hardening_4635.py",
            "tests/python/test_adversarial_verify_hardening_4647.py",
            "tests/python/test_adversarial_verify_hardening_4659.py",
        ],
    },
    {
        "name": "shard_consumers_v784",
        "defect_bucket": "defect_4_substrate_precedence_and_v784_cli",
        "outside_checkout": False,
        "test_files": [
            "tests/python/test_v784_contract_9208.py",
            "tests/python/test_v784_capstone_9221.py",
            "tests/python/test_label_ambiguity_9211.py",
        ],
    },
    {
        "name": "shard_v781_v782_arc_and_regressions",
        "defect_bucket": "defect_5_arc_routing_and_coverage_scope",
        "outside_checkout": False,
        "test_files": [
            "tests/python/test_arc_mechanic_routing_9178.py",
            "tests/python/test_arc_mechanic_routing_9192.py",
            "tests/python/test_hard_exit_learning_qualification_8206.py",
            "tests/python/test_experiment_4436_deepen_plus_primitive_consolidation.py",
            "tests/python/test_experiment_4444_generic_config_rule_verifier_operator.py",
            "tests/python/test_experiment_4445_generic_object_motion_world_model_operator.py",
            "tests/python/test_experiment_4456_generic_glyph_rewrite_operator.py",
            "tests/python/test_experiment_4469_generic_cast_grid_fsm_operator.py",
            "tests/python/test_experiment_4470_color_match_slot_operator_solve_sb26.py",
            "tests/python/test_experiment_4479_solve_re86.py",
            "tests/python/test_experiment_4537_reinduction_primitive_persist_transfer.py",
            "tests/python/test_experiment_4573_primitive_persist_transfer.py",
            "tests/python/test_experiment_4582_feature_router_transfer.py",
            "tests/python/test_experiment_4584_primitive_persist_transfer.py",
            "tests/python/test_experiment_4596_primitive_persist_transfer.py",
            "tests/python/test_experiment_4608_primitive_persist_transfer.py",
            "tests/python/test_experiment_4620_primitive_persist_transfer.py",
            "tests/python/test_experiment_4632_primitive_persist_transfer.py",
            "tests/python/test_experiment_4644_primitive_persist_transfer.py",
            "tests/python/test_experiment_4656_primitive_persist_transfer.py",
            "tests/python/test_experiment_4668_primitive_persist_transfer.py",
            "tests/python/test_experiment_4680_primitive_persist_transfer.py",
            "tests/python/test_experiment_4692_primitive_persist_transfer.py",
            "tests/python/test_experiment_4704_primitive_persist_transfer.py",
            "tests/python/test_experiment_4730_primitive_persist_transfer.py",
            "tests/python/test_experiment_4741_primitive_persist_transfer.py",
        ],
    },
    {
        "name": "historical_successor_v790",
        "defect_bucket": "defect_2_historical_root_isolation",
        "outside_checkout": False,
        "test_files": [
            "tests/python/test_v790_contract_9283.py",
        ],
    },
    {
        "name": "historical_successor_v791",
        "defect_bucket": "defect_2_historical_root_isolation",
        "outside_checkout": False,
        "test_files": [
            "tests/python/test_v791_contract_9297.py",
        ],
    },
    {
        "name": "historical_successor_v792",
        "defect_bucket": "defect_2_historical_root_isolation",
        "outside_checkout": False,
        "test_files": [
            "tests/python/test_v792_contract_9311.py",
        ],
    },
    {
        "name": "exp9270_corpus_prefilter_parity",
        "defect_bucket": "exp9270_lossless_corpus_prefilter_parity",
        "outside_checkout": False,
        "test_files": [
            "tests/python/test_v788_corpus_prefilter_9256.py",
            "tests/python/test_v789_corpus_prefilter_9270.py",
        ],
    },
)


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Emit flushed progress lines at every phase boundary."""
    print(f"[exp9326] phase={phase} completed={completed} pending={pending}", flush=True)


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


def ensure_historical_baselines(root: Path = ROOT) -> list[Json]:
    """Ensure immutable historical baseline snapshots exist and match their pinned SHA256s."""
    rows: list[Json] = []
    for spec in HISTORICAL_BASELINE_SPECS:
        target = root / spec["baseline_relpath"]
        live = root / spec["live_relpath"]
        expected = spec["expected_sha256"]
        commit_spec, relative_path = spec["git_spec"].split(":", 1)
        commit = subprocess.check_output(
            ["git", "rev-parse", commit_spec], cwd=ROOT, text=True
        ).strip()
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            data = subprocess.check_output(["git", "show", f"{commit}:{relative_path}"], cwd=ROOT)
            import hashlib

            if "sha256:" + hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("git_baseline_pin")
            target.write_bytes(data)
            target.chmod(0o444)
        observed = sha256_file(target) if target.is_file() else "missing_file"
        live_sha = sha256_file(live) if live.is_file() else "missing_file"
        rows.append(
            dict(
                name=spec["name"],
                relative_path=spec["live_relpath"],
                git_commit=commit,
                materialized_path=str(target),
                matched=observed == expected,
                live_path=str(live),
                live_sha256=live_sha,
                baseline_path=str(target),
                expected_sha256=expected,
                observed_sha256=observed,
                drifted_in_live_checkout=live_sha != expected,
                passed=observed == expected,
            )
        )
    return rows


def resources(raw: Path) -> list[Json]:
    """Check CPU, memory, git history access, and private free disk before dependent work."""
    limit = resource.getrlimit(resource.RLIMIT_AS)[0]
    free_bytes = shutil.disk_usage(raw).free
    git_ok = (
        subprocess.run(
            ["git", "cat-file", "-e", "12fb5c20a47a110b65c0054f2ce48df10dbe7947"],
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


def reproduce_and_verify_five_defects(raw: Path) -> list[Json]:
    """Run deterministic negative reproduction controls and remediated checks for all 5 defects."""
    control_dir = raw / "defect_controls"
    control_dir.mkdir(parents=True, exist_ok=True)
    progress("defect_control_1_before")
    # Defect 1: outside-checkout ImportError without repo ROOT on sys.path vs remediated import
    negative_import = subprocess.run(
        [
            "env",
            f"--chdir={control_dir}",
            "--unset=PYTHONPATH",
            str(ROOT / ".venv/bin/python"),
            "-c",
            "import scripts.conductor_gates",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    d1_neg = (
        negative_import.returncode != 0
        and "No module named 'scripts.conductor_gates'" in negative_import.stderr
    )
    (control_dir / "outside_checkout_negative.stderr").write_text(negative_import.stderr)
    d1_pos = (
        subprocess.run(
            [
                "env",
                f"--chdir={control_dir}",
                "--unset=PYTHONPATH",
                str(ROOT / ".venv/bin/python"),
                "-c",
                "import carnot.reporting.primary_publication as pp; "
                "assert hasattr(pp, 'evaluate_gates')",
            ],
            capture_output=True,
            text=True,
            check=False,
        ).returncode
        == 0
    )
    # Defect 2: V780/V781 live checkout drift vs isolated historical roots
    progress("defect_control_2_before")
    d2_neg = not all(
        c["passed"] for c in v780_contract_evidence.authority(ROOT)["checks"]
    ) and not all(c["passed"] for c in v781_contract_evidence.authority(ROOT)["checks"])
    iso780 = historical_contract_inputs.original_root(control_dir / "v780", 780, suite="contract")
    iso781 = historical_contract_inputs.original_root(control_dir / "v781", 781, suite="contract")
    d2_pos = all(c["passed"] for c in v780_contract_evidence.authority(iso780)["checks"]) and all(
        c["passed"] for c in v781_contract_evidence.authority(iso781)["checks"]
    )
    # Defect 3: historical byte-pin drift vs authenticated baseline resolution
    progress("defect_control_3_before")
    pins = ensure_historical_baselines(ROOT)
    d3_neg = all(p["drifted_in_live_checkout"] for p in pins)
    auth9139 = validation_schedule_9139.authenticate(ROOT, control_dir / "raw9139")
    rep9139 = validation_schedule_runner_9139.replay(
        ROOT / "results/experiment_9139_v779_validation_schedule.json"
    )
    d3_pos = (
        all(p["passed"] for p in pins)
        and all(c["passed"] for c in auth9139["checks"])
        and bool(rep9139["replay_passed"])
    )
    # Defect 4: 7158 substrate precedence + v784 cold_replay deadline headroom
    progress("defect_control_4_before")
    fixture_7158 = {
        "experiment": 7158,
        "honest_verdict": "complete: true_positive",
        "inference_substrate": "exact_source_fixture_construction",
        "inference_substrate_class": "cpu_exact_solver_or_simulator",
        "model_invoked": False,
        "duration_s": 0.42,
        "MODEL_SPECS": [],
    }
    floor_7158 = av.duration_floor_for_artifact(fixture_7158)
    other_solver = dict(fixture_7158, inference_substrate="custom_exact_solver_run")
    d4_neg = av.duration_floor_for_artifact(other_solver) == {
        "substrate": "cpu_exact_solver_or_simulator",
        "min_duration_s": av.NO_LLM_DECLARED_MIN_DURATION_S,
        "reason": "substrate_class",
    }
    d4_pos = floor_7158 == {
        "substrate": "exact_source_fixture_construction",
        "min_duration_s": av.DETERMINISTIC_VERIFIER_MIN_DURATION_S,
        "reason": "deterministic_verifier",
    } and 'name == "cold_replay"' in Path(v783_contract.__file__).read_text(encoding="utf-8")
    # Defect 5: ARC mechanic routing 124-row matrix + arc_solver_kit.py coverage scope
    progress("defect_control_5_before")
    insp_9178 = arc_mechanic_routing_9178.inspect(ROOT)
    rows_9178 = arc_mechanic_routing_9178.routing_rows(insp_9178["baseline_rows"])
    d5_neg = any(
        r["before"] != r["after"] for r in rows_9178 if r["recognized"] and not r["game_name"]
    )
    cov_flags = v789_forward_qualification.write_shard_coverage_config(control_dir, ROOT)
    d5_pos = (
        len(rows_9178) == 124
        and all(r["passed"] for r in rows_9178)
        and any("agentic" in f for f in cov_flags)
    )
    return [
        dict(
            defect_id="defect_1_outside_checkout_import",
            negative_control_observed=bool(d1_neg),
            remediated_passed=bool(d1_pos),
            affected_shards=["e2e018_021"],
        ),
        dict(
            defect_id="defect_2_historical_root_isolation",
            negative_control_observed=bool(d2_neg),
            remediated_passed=bool(d2_pos),
            affected_shards=[
                "historical_module_0",
                "historical_module_1",
                "historical_module_2",
                "historical_module_3",
                "historical_module_4",
                "shard_consumers_v789",
            ],
        ),
        dict(
            defect_id="defect_3_historical_byte_pin_drift",
            negative_control_observed=bool(d3_neg),
            remediated_passed=bool(d3_pos),
            affected_shards=[
                "shard_original_reporting_and_v779",
                "shard_v780_controls",
                "shard_v781_v782_causal_and_lint",
            ],
        ),
        dict(
            defect_id="defect_4_substrate_precedence_and_v784_cli",
            negative_control_observed=bool(d4_neg),
            remediated_passed=bool(d4_pos),
            affected_shards=["shard_original_adversarial_a", "shard_consumers_v784"],
        ),
        dict(
            defect_id="defect_5_arc_routing_and_coverage_scope",
            negative_control_observed=bool(d5_neg),
            remediated_passed=bool(d5_pos),
            affected_shards=["shard_v781_v782_arc_and_regressions"],
        ),
    ]


def authenticate(root: Path, raw: Path) -> Json:
    """Authenticate Exp9325, Exp9270, Exp9271, host resources, and historical baselines."""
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
    baselines = (
        ensure_historical_baselines(root)
        if root == ROOT and all(row["available"] for row in res_rows)
        else []
    )
    for brow in baselines:
        bpath = Path(brow["baseline_path"])
        checks.append(
            check_gate(
                bpath,
                "sha256",
                brow["expected_sha256"],
                brow["observed_sha256"],
                "historical_baseline_bytes",
                "git_history_baseline",
                brow["observed_sha256"] if brow["passed"] else None,
            )
        )
        if brow["passed"]:
            references.append(
                dict(
                    path=str(bpath),
                    producer_path=brow["live_path"],
                    sha256=brow["expected_sha256"],
                    imported_fields=["historical_baseline_snapshot"],
                )
            )
    return dict(
        checks=checks,
        references=references,
        upstreams=upstreams,
        resources=res_rows,
        historical_baseline_pins=baselines,
    )


def expand_parameter_nodes(nodes: list[str]) -> list[str]:
    """Require each declared parameter case when old manifests only named its function."""
    expanded = []
    for node in nodes:
        if "[" in node:
            expanded.append(node)
            continue
        module, name = node.split("::", 1)
        function = next(
            (
                f
                for f in ast.parse((ROOT / module).read_text()).body
                if isinstance(f, ast.FunctionDef) and f.name == name
            ),
            None,
        )
        decorators = function.decorator_list if function else []
        parameter = next(
            (
                d
                for d in decorators
                if isinstance(d, ast.Call)
                and isinstance(d.func, ast.Attribute)
                and d.func.attr == "parametrize"
            ),
            None,
        )
        if parameter is None:
            expanded.append(node)
        else:
            names = ast.literal_eval(parameter.args[0])
            names = [s.strip() for s in names.split(",")] if isinstance(names, str) else names
            values = ast.literal_eval(parameter.args[1])
            expanded.extend(
                node
                + "["
                + "-".join(
                    str(x)
                    if isinstance(x, (str, int, float, bool)) or x is None
                    else f"{names[j]}{index}"
                    for j, x in enumerate(v if len(names) > 1 else (v,))
                )
                + "]"
                for index, v in enumerate(values)
            )
    return list(dict.fromkeys(expanded))


def shard_commands(raw: Path) -> list[Json]:
    """Build exact per-shard subprocess commands with isolated .coverage.<shard> files."""
    private_dir = Path(tempfile.mkdtemp(prefix="carnot_9326_priv_", dir="/var/tmp"))
    v789_forward_qualification.write_shard_coverage_config(raw, ROOT)
    cov_ini = raw / "coverage_shards.ini"
    cov_ini.write_text(
        "[run]\nbranch = False\nparallel = True\npatch = subprocess\ninclude =\n"
        + "".join(
            f"    {ROOT / p}\n"
            for p in (*OWNED, *MODIFIED_TARGETS, "python/carnot/agentic/arc_solver_kit.py")
        )
        + "[report]\nexclude_lines =\nomit =\n"
    )
    cov_flags = [f"--cov-config={cov_ini}", "--cov", "--cov-report="]
    previous = json.loads((ROOT / UPSTREAM_SPECS[2]["relpath"]).read_bytes())
    node_meta = previous["node_completion_rows"][0]
    node_path = Path(node_meta["sidecar_path"])
    if sha256_file(node_path) != node_meta["sidecar_sha256"]:
        raise ValueError("original_node_manifest_hash")
    node_rows = json.loads(node_path.read_bytes())["node_completion_rows"]
    py = str(ROOT / ".venv/bin/python")
    commands: list[Json] = []
    for spec in REMEDIATED_SHARD_SPECS:
        name = spec["name"]
        cov_file = raw / f".coverage.{name}"
        event_log = raw / f"events_{name}.jsonl"
        cwd = private_dir if spec["outside_checkout"] else ROOT
        argv = [
            "env",
            f"--chdir={cwd}",
            "--unset=PYTHONPATH",
            "JAX_PLATFORMS=cpu",
            f"COVERAGE_FILE={cov_file}",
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
            *cov_flags,
            "-q",
            *[str(ROOT / rel) for rel in spec["test_files"]],
        ]
        commands.append(
            dict(
                name=name,
                defect_bucket=spec["defect_bucket"],
                test_files=list(spec["test_files"]),
                coverage_file=str(cov_file),
                event_log=str(event_log),
                chdir=str(cwd),
                argv=argv,
                expected_nodes=[r["node_id"] for r in node_rows if r["shard"] == name]
                or [
                    f"{rel}::{node.name}"
                    for rel in spec["test_files"]
                    for node in ast.parse((ROOT / rel).read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
                ],
            )
        )
    for command in commands:
        command["frozen_nodes"] = list(command["expected_nodes"])
        command["expected_nodes"] = expand_parameter_nodes(command["frozen_nodes"])
    return commands


def tail_commands(raw: Path) -> list[Json]:
    """Build owned coverage test, lint, type-check, spec-coverage, and private CLI commands."""
    py = str(ROOT / ".venv/bin/python")
    cov_ini = raw / "coverage_owned.ini"
    cov_ini.write_text(
        "[run]\nbranch = False\nparallel = True\npatch = subprocess\ndata_file = "
        + str(raw / ".coverage.owned")
        + "\ninclude =\n"
        + "".join(f"    {ROOT / p}\n" for p in OWNED)
        + "[report]\nexclude_lines =\nomit =\n",
        encoding="utf-8",
    )
    private_dir = Path(tempfile.mkdtemp(prefix="carnot_9326_cli_", dir="/var/tmp"))
    private_out = private_dir / f"{NAME}.json"
    scoped = [str(ROOT / p) for p in (*OWNED, *MODIFIED_TARGETS, TEST)]
    return [
        dict(
            name="owned_tests",
            argv=[
                "env",
                f"COVERAGE_RCFILE={cov_ini}",
                f"COVERAGE_FILE={raw / '.coverage.owned'}",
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
                "JAX_PLATFORMS=cpu",
                py,
                str(ROOT / CLI),
                "--date",
                "20261122",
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
                *(str(ROOT / p) for p in OWNED),
            ],
        ),
        dict(
            name="spec_coverage",
            argv=[py, str(ROOT / "scripts/check_spec_coverage.py"), str(ROOT / TEST)],
        ),
    ]


def _parse_shard_events(event_log: Path, expected: list[str]) -> Json:
    """Count completed, failed, and error nodes from CARNOT_9125_NODE_LOG."""
    by_node: dict[str, list[tuple[str, str]]] = {}
    for line in event_log.read_text(encoding="utf-8").splitlines() if event_log.is_file() else []:
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("when") in {"setup", "call", "teardown"}:
            by_node.setdefault(event["nodeid"], []).append((event["when"], event["outcome"]))
    completed = sum(
        sorted(phases) == [("call", "passed"), ("setup", "passed"), ("teardown", "passed")]
        for phases in by_node.values()
    )
    failed = sum(any(out == "failed" for _, out in phases) for phases in by_node.values())
    errors = len(by_node) - completed - failed
    missing = len(set(expected) - set(by_node))
    return dict(
        total_nodes=len(by_node),
        completed_nodes=completed,
        failed_nodes=failed,
        error_nodes=max(0, errors),
        missing_nodes=missing,
        censored_nodes=missing + max(0, errors),
        foreign_nodes=sorted(set(by_node) - set(expected)),
    )


def prepare(
    root: Path,
    raw: Path,
    run_date: str,
    *,
    execute_shards: bool = True,
    measurement_stop: float | None = None,
) -> Json:
    """Authenticate inputs, verify all 5 defect controls, and run all 14 remediated shards."""
    progress("preconditions_before")
    start_ns = time.monotonic_ns()
    stop = measurement_stop or (time.monotonic() + 3300.0)
    auth = authenticate(root, raw)
    code_hashes = [ref(ROOT / p) for p in (*OWNED, *MODIFIED_TARGETS, "pyproject.toml")]
    shards = shard_commands(raw) if all(c["passed"] for c in auth["checks"]) else []
    tails = tail_commands(raw)
    defect_rows = (
        reproduce_and_verify_five_defects(raw) if all(c["passed"] for c in auth["checks"]) else []
    )
    progress(
        "preconditions_after", len(auth["checks"]), sum(not c["passed"] for c in auth["checks"])
    )
    shard_receipts: list[Json] = []
    if execute_shards and all(c["passed"] for c in auth["checks"]):
        progress("shard_execution_before", 0, len(shards))

        def _run_one(spec: Json) -> Json:
            sname = spec["name"]
            progress(f"shard_start_{sname}")
            rem = max(1.0, stop - time.monotonic())
            receipt = dict(
                child(
                    sname,
                    spec["argv"],
                    raw / "shards",
                    deadline=min(1800.0, rem),
                    heartbeat=60,
                )
            )
            counts = _parse_shard_events(Path(spec["event_log"]), spec["expected_nodes"])
            cov_exists = Path(spec["coverage_file"]).is_file()
            receipt.update(
                defect_bucket=spec["defect_bucket"],
                test_files=spec["test_files"],
                coverage_file=spec["coverage_file"],
                coverage_exists=cov_exists,
                event_log=spec["event_log"],
                **counts,
                passed=bool(
                    receipt["passed"]
                    and receipt["normal_exit"]
                    and not receipt["timed_out"]
                    and cov_exists
                    and counts["completed_nodes"] > 0
                    and counts["failed_nodes"] == 0
                    and counts["error_nodes"] == 0
                    and counts["missing_nodes"] == 0
                    and not counts["foreign_nodes"]
                ),
            )
            receipt["event_reference"] = ref(Path(spec["event_log"]))
            receipt["coverage_reference"] = ref(Path(spec["coverage_file"]))
            progress(f"shard_done_{sname}", int(receipt["passed"]), int(not receipt["passed"]))
            return receipt

        with ThreadPoolExecutor(max_workers=4) as pool:
            by_name = {r["name"]: r for r in pool.map(_run_one, shards)}
        shard_receipts = [by_name[s["name"]] for s in shards]
        progress(
            "shard_execution_after",
            sum(r["passed"] for r in shard_receipts),
            sum(not r["passed"] for r in shard_receipts),
        )
    end_ns = time.monotonic_ns()
    current = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        inference_substrate="cpu_deterministic_validation_remediation",
        inference_substrate_details=dict(
            scope="V793 validation shard defect remediation and fresh subprocess verification; no model work"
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
        historical_baseline_pins=auth["historical_baseline_pins"],
        defect_remediation_rows=defect_rows,
        shard_commands=shards,
        tail_commands=tails,
        shard_receipts=shard_receipts,
        code_config_hashes=code_hashes,
        current_work_reference=ref(raw / "current_work.json"),
    )
    atomic_json(raw / "work.json", work)
    return work


def modified_coverage(tracer: Coverage) -> Json:
    """Require every added statement in modified modules, while retaining older coverage gaps."""
    files = []
    for rel in MODIFIED_TARGETS:
        diff = subprocess.check_output(
            ["git", "diff", "--unified=0", "--", rel], cwd=ROOT, text=True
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
                    deadline=min(600.0, rem),
                    heartbeat=60,
                )
            )
        )
        progress(f"verify_{tname}_after", int(tail_receipts[-1]["passed"]), 0)
    tracer = Coverage(
        config_file=str(raw / "coverage_owned.ini"), data_file=str(raw / ".coverage.owned")
    )
    try:
        tracer.combine(
            data_paths=[str(p) for p in raw.glob(".coverage.*") if p.name != ".coverage.owned"],
            strict=True,
            keep=True,
        )
    except NoDataError:
        progress("coverage_absent_zero_credit")
    tracer.save()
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
    "required_checks_passed": "True only when every required check and coverage threshold passes.",
    "acceptance_gates": "Conjunctive gates prevent single-metric cherry-picking.",
    "shard_remediation_ready_score": "Binary readiness gate for Exp9327 full validation union after all five Exp9271 defect buckets and all 13 previously-failing shards pass.",
    "defect_remediation_rows": "Every Exp9271 failure bucket must map to an exact reproduction control and verified fix.",
    "historical_baseline_pins": "Historical code snapshots must match their original pinned SHA256 digests from git history.",
    "remediated_shard_rows": "Every previously-failing Exp9271 shard must pass in a fresh subprocess with zero missing or failed nodes.",
}


def build(work: Json, validation: Json) -> Json:
    """Recompute all rows, sidecars, and conjunctive readiness gates from work and validation."""
    raw = Path(work["raw"])
    raw.mkdir(parents=True, exist_ok=True)
    blocked = not all(c["passed"] for c in work["checks"])
    defect_rows = deepcopy(work.get("defect_remediation_rows", []))
    shard_receipts = deepcopy(validation.get("shard_receipts", work.get("shard_receipts", [])))
    original = (
        json.loads((ROOT / UPSTREAM_SPECS[2]["relpath"]).read_bytes())
        if defect_rows
        else {"node_completion_rows": []}
    )
    before = {r["shard"]: r for r in original["node_completion_rows"]}
    causes = [
        (
            "The repository root was absent before importing scripts.conductor_gates.",
            ["python/carnot/reporting/primary_publication.py"],
        ),
        (
            "Historical suites read migrated queues or collided with completed deliverables.",
            [
                "python/carnot/reporting/historical_contract_inputs.py",
                "tests/python/test_v780_capstone_9165.py",
                "tests/python/test_v780_contract_9152.py",
                "tests/python/test_v781_capstone_9179.py",
                "tests/python/test_v781_contract_9166.py",
                "tests/python/test_v781_queue_binding.py",
                "tests/python/test_v789_contract_9269.py",
            ],
        ),
        (
            "Historical source references resolved to changed live checkout bytes.",
            [
                "python/carnot/reporting/validation_schedule_9139.py",
                "python/carnot/reporting/validation_schedule_runner_9139.py",
                "python/carnot/reporting/forward_qualification_9140.py",
            ],
        ),
        (
            "The generic substrate class hid the exact fixture declaration; cold replay inherited a short watchdog.",
            [
                "scripts/adversarial_verify.py",
                "python/carnot/reporting/v783_contract.py",
                "tests/python/test_v784_contract_9208.py",
            ],
        ),
        (
            "The matrix used a pre-promotion empty-game reference and omitted selector coverage.",
            [
                "python/carnot/reporting/arc_mechanic_routing_9178.py",
                "python/carnot/reporting/v789_forward_qualification.py",
            ],
        ),
    ]
    for drow, (cause, files) in zip(defect_rows, causes, strict=bool(defect_rows)):
        affected = drow["affected_shards"]
        after = [r for r in shard_receipts if r["name"] in affected]
        drow.update(
            target_shards=affected,
            root_cause=cause,
            fix_files=files,
            before_failures=sum(
                before[s]["failed"] + before[s]["missing"] + before[s]["censored"] for s in affected
            ),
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
        and modified_cov.get("excluded_statements", 0) == 0
    )
    defects_ok = len(defect_rows) == 5 and all(
        r["negative_control_observed"] and r["remediated_passed"] for r in defect_rows
    )
    shards_ok = len(shard_receipts) == len(REMEDIATED_SHARD_SPECS) and all(
        r["passed"] for r in shard_receipts
    )
    required_names = [s["name"] for s in [*work["shard_commands"], *work["tail_commands"]]]
    checks_ok = (
        sorted(r["name"] for r in all_checks) == sorted(required_names)
        and all(r["passed"] for r in all_checks)
        and cov_ok
    )
    ready = not blocked and defects_ok and shards_ok and checks_ok
    cls = "blocked" if blocked else "null" if ready else "disqualified"

    rows: list[Json] = []
    if blocked:
        for idx in range(5 + len(REMEDIATED_SHARD_SPECS)):
            rows.append(
                dict(
                    unit_id=f"remediation-unit-{idx:02d}",
                    qid=f"remediation-unit-{idx:02d}",
                    group="v793_validation_remediation",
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
                    group="exp9271_defect_bucket",
                    sibling="defect_reproduction_and_fix",
                    arm="v793_defect_remediation",
                    condition="negative_control_and_remediated_fix",
                    seed=SEED,
                    metric="defect_bucket_remediated",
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
                    arm="v793_remediated_shard_execution",
                    condition="fresh_subprocess_per_shard_coverage",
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

    completed = sum(r["status"] == "completed" for r in rows)
    failed = sum(r["status"] == "failed" for r in rows)
    censored = sum(r["status"] == "censored" for r in rows)
    intended = 5 + len(REMEDIATED_SHARD_SPECS)

    value: Json = dict(
        schema="carnot.v793_validation_remediation.v1",
        experiment_id=9326,
        task_id=TASK,
        milestone=MILESTONE,
        run_date=work["run_date"],
        honest_verdict=f"complete_{cls}_v793_validation_remediation",
        verdict_class=cls,
        gate_check_summary=work["checks"],
        preconditions_checked=work["resources"],
        rows=rows,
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
                "Remediation of all five Exp9271 mechanical validation shard defect buckets",
                "Fresh subprocess verification of all 13 previously-failing Exp9271 shards and Exp9270 prefilter parity",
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
                    "Exp9325, Exp9270, Exp9271, and host resources authenticated",
                    not blocked,
                ),
                "five_defect_controls": (
                    "All five Exp9271 defect reproduction controls and fixes pass",
                    defects_ok,
                ),
                "remediated_shards": (
                    "All 13 previously-failing Exp9271 shards and Exp9270 prefilter parity pass",
                    shards_ok,
                ),
                "owned_validation_and_coverage": (
                    "100% owned statement coverage, Ruff, mypy, spec coverage, and private CLI pass",
                    checks_ok,
                ),
            }.items()
        },
        shard_remediation_ready_score=int(ready),
        defect_remediation_rows=defect_rows,
        historical_baseline_pins=work["historical_baseline_pins"],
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
                    coverage_file=r.get("coverage_file"),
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
        for key in ("event_reference", "coverage_reference"):
            reference = receipt[key]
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
                [py, str(ROOT / CLI), "--date", "20261122", "--cold-replay", str(candidate)],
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
    """Execute Exp9326 within bounded measurement, verification, and publication deadlines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261122")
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
        if args.date != "20261122":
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
        print(f"[exp9326] refusal={exc}", flush=True)
        return 1
    finally:
        heartbeat_stop.set()
        heartbeat_thread.join()
