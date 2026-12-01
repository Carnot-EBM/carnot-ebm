"""REQ-REPORT-9632-V814 (REQ-REPORT-9520-V814, REQ-REPORT-9520-V812): retain producer authority, V789-V813 record, and explicit V814 outcomes."""

from copy import deepcopy
import gc
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
from typing import Any
from unittest.mock import patch

import yaml

from carnot.reporting import historical_contract_inputs as _digest_cache
from carnot.reporting import v776_capstone_evidence as history
from carnot.reporting import v783_capstone_evidence as prior
from carnot.reporting.current_work_receipt import canonical_hash as canonical_hash
from carnot.reporting.encoder_head_diagnosis_8972 import reference
from carnot.reporting.v749_contract_methods import encode
from carnot.reporting.v763_capstone_reduction import require
from carnot.reporting.v778_capstone_evidence import edge as edge
from carnot.reporting.v814_capstone_reduction import reduce as reduce

Json = dict[str, Any]
ROOT = prior.ROOT
CONFIG = "openspec/change-proposals/v814-capstone-inputs.json"
PROTOCOL = json.loads((ROOT / CONFIG).read_bytes())
PINS, TASK_PIN, TASKS = PROTOCOL["pins"], PROTOCOL["task_hash"], PROTOCOL["task_ids"]
SUFFIXES = [t.split("-", 1)[1] for t in TASKS]
_DIGESTS = _digest_cache._DIGESTS
_digest = _digest_cache._digest
_PROJECTED_CACHE: dict[str, Json] = _digest_cache._PROJECTED_CACHE
IMPORTED = {
    "experiment_id",
    "experiment",
    "task_id",
    "honest_verdict",
    "verdict_class",
    "blocked_at_layer",
    "required_checks_passed",
    "current_work_receipts",
    "protocol_references",
    "protocol_owner_rows",
    "historical_code_resolutions",
    "historical_outcomes",
    "outcome_rows",
    "retirement_recommendations",
    "preserved_v782_accounting",
    "preserved_v783_accounting",
    "preserved_v784_accounting",
    "preserved_v785_accounting",
    "preserved_v786_accounting",
    "preserved_v787_accounting",
    "preserved_v788_accounting",
    "preserved_v789_accounting",
    "preserved_v790_accounting",
    "preserved_v791_accounting",
    "preserved_v792_accounting",
    "preserved_v793_accounting",
    "preserved_v805_accounting",
    "preserved_v806_accounting",
    "preserved_v807_accounting",
    "preserved_v808_accounting",
    "preserved_v809_accounting",
    "preserved_v810_accounting",
    "preserved_v811_accounting",
    "preserved_v785_outcomes",
    "preserved_v786_outcomes",
    "preserved_v787_outcomes",
    "preserved_v788_outcomes",
    "preserved_v789_outcomes",
    "preserved_v790_outcomes",
    "preserved_v791_outcomes",
    "preserved_v792_outcomes",
    "preserved_v793_outcomes",
    "preserved_v805_outcomes",
    "preserved_v806_outcomes",
    "preserved_v807_outcomes",
    "preserved_v808_outcomes",
    "preserved_v809_outcomes",
    "preserved_v810_outcomes",
    "preserved_v811_outcomes",
    "preserved_v782_retirement",
    "preserved_v783_retirement",
    "preserved_v784_retirement",
    "preserved_v786_retirement",
    "preserved_v788_retirement",
    "preserved_v789_retirement",
    "preserved_v790_retirement",
    "preserved_v805_retirement",
    "preserved_v806_retirement",
    "preserved_v807_retirement",
    "preserved_v808_retirement",
    "preserved_v809_retirement",
    "preserved_v810_retirement",
    "preserved_v811_retirement",
    "previous_milestone_accounting",
    "current_milestone_accounting",
    "consumer_shard_rows",
    "full_task_objects",
    "censored_count",
    "preserved_v784",
    "preserved_v785",
    "preserved_v786",
    "preserved_v787",
    "preserved_v788",
    "preserved_v789",
    "preserved_v790",
    "preserved_v791",
    "preserved_v792",
    "preserved_v793",
    "preserved_v794_v804",
    "preserved_v805",
    "preserved_v806",
    "preserved_v807",
    "preserved_v808",
    "preserved_v809",
    "preserved_v810",
    "preserved_v811",
    "rows",
    "target_identifiability_rows",
    "target_identifiability_summary",
    "effective_independent_groups",
    "scientific_effect_measured",
    "estimator_control_rows",
    "spline_control_rows",
    "coverage_control_rows",
    "edge_control_rows",
    "ca_ocrc_control_rows",
    "provenance_summary",
    "candidate_counts",
    "arena_sim_installed",
    "heldout_matches_played",
    "heldout_summary",
    "heldout_rows",
    "archive_versions",
    "training_convergence_rows",
    "ensemble_calibration_rows",
    "selfplay_round_rows",
    "adaptation_round_rows",
    "belief_tracking_rows",
    "conformal_risk_rows",
    "td_calibration_rows",
    "corrupted_feedback_rows",
    "cfr_convergence_rows",
    "opponent_shift_rows",
    "regime_comparison_rows",
    "replay_audit_rows",
    "conformal_shadow_summary",
    "alternating_regret_rows",
    "bounded_convex_rows",
    "pcp_nuisance_cost_rows",
    "acr_routing_rows",
    "clean_env_direct_consumers_passed",
    "clean_env_regression",
    "coupled_shield_rows",
    "two_sided_ces_rows",
    "caelum_epistemic_rows",
    "carm_risk_mask_rows",
    "trace_eviction_rows",
    "stability_threshold_rows",
    "smoothed_small_set_rows",
    "false_abstention_rows",
    "ca_ocrc_delayed_rows",
    "universal_delayed_oco_rows",
    "blackwell_aci_rows",
    "semi_bandit_ocp_rows",
    "conformal_regret_rows",
    "lineage_record",
    "conformal_elo_rows",
    "preconditions_checked",
    "defect_remediation_rows",
    "remediated_shard_rows",
    "acceptance_gates",
    "experiments_completed",
    "tick_latency_rows",
    "site_rules_checks",
    "exp9256_historical_summary",
    "summary",
    "sample_size_budget",
    "node_completion_rows",
    "historical_input_roots",
    "label_ambiguity_protocol",
    "selective_deferral_protocol",
    "conformal_risk_protocol",
    "validation_obligations",
    "gates_evaluated",
}


def retain(path: Path, raw: Path, pin: str) -> Json:
    """Copy exact authenticated bytes; link multi-megabyte immutable blobs to avoid GB copies."""
    require(_digest(path) == pin, "source_bytes:" + str(path))
    target = raw / "retained" / pin.split(":")[1] / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    if path.stat().st_size >= 10_485_760:
        target.symlink_to(path.resolve())
    else:
        shutil.copyfile(path, target)
    resolved = target.resolve()
    stat = resolved.stat()
    _DIGESTS[(str(resolved), stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)] = pin
    return dict(reference(target), original_path=str(path))


def project(value: Json) -> Json:
    """Keep used operands small; retained complete producer bytes remain the authority."""
    result = {
        k: v
        for k, v in value.items()
        if k in IMPORTED or k.endswith(("_reference", "_ready_score"))
    }
    if isinstance(result.get("corpus_manifest_reference"), dict):
        result["corpus_manifest_reference"] = {
            k: v for k, v in result["corpus_manifest_reference"].items() if k != "ordered_paths"
        }
    exp_num = int(value.get("experiment_id") or value.get("experiment") or 0)
    gates = (
        value.get("gate_check_summary", [])
        if exp_num >= 9269 and exp_num not in {9282, 9296, 9506, 9520, 9534, 9548, 9562, 9576, 9590}
        else []
    )
    result["gate_check_summary"] = (
        gates
        if isinstance(gates, dict)
        else [r for r in gates if not isinstance(r, dict) or not r["passed"]]
    )
    if value.get("experiment_id") not in {
        9269,
        9283,
        9297,
        9311,
        9325,
        9493,
        9507,
        9521,
        9535,
        9549,
        9563,
        9577,
        9619,
    }:
        result.pop("validation_obligations", None)
    if value.get("experiment_id") not in {
        9222,
        9241,
        9255,
        9269,
        9283,
        9297,
        9311,
        9325,
        9493,
        9507,
        9521,
        9535,
        9549,
        9563,
        9577,
        9619,
    }:
        result.pop("full_task_objects", None)
    return result


def load_projected(path: Path) -> Json:
    """Cache projected producer dictionaries by exact stat and digest identity."""
    digest = f"{__name__}:{_digest(path)}"
    if digest not in _PROJECTED_CACHE:
        value = (
            _digest_cache.load_compact_primary(path, preserve_historical_roots=True)
            if path.name
            in {
                "experiment_9241_v787_contract.json",
                "experiment_9255_v788_contract.json",
                "experiment_9256_v788_corpus_prefilter.json",
            }
            else json.loads(path.read_text(encoding="utf-8"))
        )
        _PROJECTED_CACHE[digest] = project(value)
        del value
        gc.collect()
    return project(deepcopy(_PROJECTED_CACHE[digest]))


def check(path: Path, field: str, expected: Any, observed: Any, name: str) -> Json:
    """Strict operand types prevent absent evidence and false from becoming measured zero."""
    target = "20261130" if field == "run_date" else expected
    return dict(prior.check(path, field, target, observed, name), upstream=TASKS[-1])


def authenticate(root: Path, raw: Path) -> Json:
    """Copy only hash-matching sources and their original bindings before any reduction."""
    checks, snapshots, values, operands = [], {}, {}, {}
    for name, pin in PINS.items():
        path = root / name
        row = check(
            path, "sha256", pin, reference(path)["sha256"] or "missing_file", "source_bytes"
        )
        checks.append(row)
        if row["passed"]:
            snapshots[name] = retain(path, raw, pin)
    tasks = []
    if all(
        n in snapshots
        for n in [PROTOCOL["active"], "openspec/change-proposals/research-roadmap-vNEXT.md"]
    ):
        tasks = yaml.safe_load(Path(snapshots[PROTOCOL["active"]]["path"]).read_bytes())["tasks"]
        text = Path(
            snapshots["openspec/change-proposals/research-roadmap-vNEXT.md"]["path"]
        ).read_text()
        machine = yaml.safe_load(
            text.split("## Full machine-readable contract", 1)[1]
            .split("```yaml", 1)[1]
            .split("```", 1)[0]
        )["tasks"]
        table = [
            [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
            for line in text.split("## Task contract", 1)[1]
            .split("## Planning verification", 1)[0]
            .splitlines()
            if line.startswith("| ") and line.split("|")[1].strip().isdigit()
        ]
        matched = (
            "**Milestone:** 2026.11.814" in text
            and len(tasks) == len(machine) == len(table) == 14
            and all(
                t in (m, dict(m, prompt=encode(m["prompt"])))
                and table[i] == [str(i + 1), str(t["phase"]), t["id"], t["deliverable"]]
                for i, (t, m) in enumerate(zip(tasks, machine, strict=False))
            )
        )
        checks.append(check(root, "full_contract", True, matched, "full_contract"))
    checks.append(check(root, "task_hash", TASK_PIN, canonical_hash(tasks), "task_authority"))
    for name, ref in snapshots.items():
        if name.startswith("results/experiment_"):
            value = load_projected(Path(ref["path"]))
            number = int(Path(name).name.split("_")[1])
            identity = TASKS[number - 9619] if 9619 <= number < 9632 else f"prior:{number}"
            field = (
                "experiment"
                if value.get("blocked_at_layer") == "conductor_pre_gate"
                else "experiment_id"
            )
            checks.append(
                check(
                    root / name,
                    field,
                    number,
                    value.get(field, "missing_field"),
                    "producer_identity",
                )
            )
            values[identity] = dict(value=value, reference=ref, selected_name=name)
        elif name.startswith("results/operational_retro_2026_11_"):
            retro_val = json.loads(Path(ref["path"]).read_bytes())
            expected_completed = (
                4
                if name.endswith("_810.json")
                else 5
                if name.endswith("_809.json")
                else 3
                if name.endswith(("_805.json", "_806.json", "_807.json", "_808.json", "_811.json"))
                else 0
            )
            checks.append(
                check(
                    root / name,
                    "experiments_completed",
                    expected_completed,
                    retro_val.get("experiments_completed", "missing_field"),
                    "operational_retro_execution_count",
                )
            )
            if name.endswith("_813.json"):
                checks.append(
                    check(
                        root / name,
                        "timing_integrity_mismatch",
                        True,
                        retro_val.get("timing_integrity_mismatch", "missing_field"),
                        "operational_retro_timing_integrity_mismatch",
                    )
                )
    bindings = [
        r
        for entry in values.values()
        for key, item in entry["value"].items()
        if not (
            key == "work_reference"
            and entry["value"].get("experiment_id")
            in {
                9165,
                9179,
                9241,
                9255,
                9256,
                9268,
                9282,
                9283,
                9296,
                9297,
                9311,
                9325,
                9326,
                9493,
                9506,
                9507,
                9520,
                9521,
                9534,
                9535,
                9548,
                9549,
                9550,
                9562,
                9563,
                9564,
                9576,
                9577,
                9590,
            }
        )
        for r in (
            item
            if key == "current_work_receipts"
            else list(item.values())
            if key == "protocol_references" and isinstance(item, dict)
            else [item.get("node_completion_sidecar", {})]
            if key == "qualified_revision_reference" and isinstance(item, dict)
            else [item]
            if (
                key.endswith("_reference")
                or key in {"validation_obligations", "historical_input_roots"}
            )
            and isinstance(item, dict)
            else []
        )
        if isinstance(r, dict) and r.get("path") and r.get("sha256")
    ]
    for owner_key in [
        "prior:9208",
        "prior:9222",
        "prior:9241",
        "prior:9255",
        "prior:9269",
        "prior:9283",
        "prior:9297",
        "prior:9311",
        "prior:9325",
        "prior:9493",
        "prior:9507",
        "prior:9521",
        "prior:9535",
        "prior:9549",
        "prior:9563",
        "prior:9577",
        TASKS[0],
    ]:
        for owner_row in values.get(owner_key, {}).get("value", {}).get("protocol_owner_rows", []):
            bindings.extend([owner_row["owning_configuration"], owner_row["sidecar"]])
    old = values.get("prior:9193", {}).get("value", {})
    for prior_key, include_operands in [
        ("prior:9193", True),
        ("prior:9207", False),
        ("prior:9221", False),
        ("prior:9240", False),
    ]:
        prior_val = values.get(prior_key, {}).get("value", {})
        if prior_val:
            ref = prior_val["work_reference"]
            path = Path(ref["path"])
            gate = check(
                path,
                "sha256",
                ref["sha256"],
                reference(path)["sha256"] or "missing_file",
                "historical_work",
            )
            checks.append(gate)
            if gate["passed"]:
                with path.open("rb") as stream:
                    head = stream.read(2_000_000)
                historical = json.loads(head[: head.find(b',\n  "values": {')] + b"\n}\n")
                bindings.extend(historical["snapshots"].values())
                if include_operands:
                    bindings.extend([*historical["operands"].values(), *historical["code"]])
    for index, bound in enumerate(bindings):
        original = Path(bound["path"])
        if str(original) in operands:
            continue
        candidate = root / original.relative_to(ROOT) if original.is_relative_to(ROOT) else original
        path = candidate if candidate.exists() or not root.exists() else original
        row = check(
            path,
            "sha256",
            bound["sha256"],
            reference(path)["sha256"] or "missing_file",
            "producer_binding",
        )
        checks.append(row)
        if row["passed"]:
            operands[str(original)] = retain(path, raw, bound["sha256"])
        if index % 50 == 0:
            print(
                f"[exp9632] phase=authenticate completed={index} pending={len(bindings) - index}",
                flush=True,
            )
    for name in PROTOCOL["expected_absent"]:
        checks.append(
            check(
                root / name,
                "declared_primary",
                "missing_file",
                reference(root / name)["sha256"] or "missing_file",
                "frozen_primary_absence",
            )
        )
    limit = resource.getrlimit(resource.RLIMIT_AS)[0]
    resources: list[Json] = [
        dict(
            resource="private_disk",
            available=shutil.disk_usage(raw).free >= 2 * 1024**3,
            receipt=dict(
                free_bytes=shutil.disk_usage(raw).free, minimum_bytes=2 * 1024**3, path=str(raw)
            ),
        ),
        dict(
            resource="memory",
            available=limit == resource.RLIM_INFINITY or limit >= 256 * 1024**2,
            receipt=dict(
                rlimit_as=limit, meminfo=Path("/proc/meminfo").read_text().splitlines()[:3]
            ),
        ),
        dict(
            resource="cpu",
            available=bool(os.sched_getaffinity(0)),
            receipt=dict(
                affinity=sorted(os.sched_getaffinity(0)),
                rlimit_cpu=resource.getrlimit(resource.RLIMIT_CPU),
            ),
        ),
        dict(
            resource="imports",
            available=all(
                importlib.util.find_spec(n) is not None
                for n in ["yaml", "pytest", "coverage", "ruff", "mypy"]
            ),
            receipt=dict(modules=["yaml", "pytest", "coverage", "ruff", "mypy"]),
        ),
    ]
    checks.extend(
        check(raw, r["resource"], True, r["available"], "resource_precondition") for r in resources
    )
    return dict(
        checks=checks,
        snapshots=snapshots,
        values=dict(sorted(values.items())),
        operands=operands,
        tasks=tasks,
        preconditions_checked=resources,
        historical_code_resolutions=old.get("historical_code_resolutions", []),
    )


def outcomes(work: Json) -> list[Json]:
    """Scheduler pre-test skips, upstream-retired log skips and primaries stay distinct."""
    with patch.multiple(history, TASKS=TASKS, SUFFIXES=SUFFIXES, edge=edge):
        rows = history.outcomes(work)
    for index, row in enumerate(rows):
        row.update(experiment_id=9619 + index, primary_path=PROTOCOL["primary_paths"][index])
        if row["primary_status"] == "missing_file" and row["scheduler_events"]:
            row.update(
                disposition="authenticated_scheduler_log_skip",
                scheduler_honest_verdict=(
                    "skipped_pretest_timeout_self_heal_failed"
                    if not row["task"].get("gated_on")
                    else "blocked_upstream_retired"
                ),
            )
        row["accounting_evidence_reference"] = row["reference"] or work["snapshots"].get(
            "ops/conductor-log.md"
        )
        row["honest_verdict"] = row["honest_verdict"] or row["accounting_honest_verdict"]
        row["gate_operands"] = row["gate_check_summary"]
        for operand in row["gate_operands"]:
            operand["path"] = operand.get("path") or str(
                ROOT / PROTOCOL["primary_paths"][TASKS.index(operand["upstream"])]
            )
    return list(rows)
