"""REQ-REPORT-9591-V812: isolate V780-V811 replay custody, LPT-scheduled 48-shard qualification with split owned tests and non-owning --no-cov, compact sidecars, and V812 contract authentication."""

import ast
from collections.abc import Iterator
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml

from carnot.reporting import v811_contract_evidence as prior
from carnot.reporting.current_work_receipt import canonical_hash
from carnot.reporting.historical_contract_inputs import (
    PRESERVED_LINEAGE,
    authenticated,
    original_root,
)
from carnot.reporting.logit_methods_9126 import ref as ref
from carnot.reporting.v749_contract_methods import encode

Json = dict[str, Any]
ROOT = prior.ROOT
NAME, TASK = "experiment_9591_v812_contract", "exp9591-contract"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_v812_contract_9591.py"
CONFIG = "openspec/change-proposals/v812-contract-inputs.json"
FROZEN = json.loads((ROOT / CONFIG).read_bytes())
DESIGN, ACTIVE = "openspec/change-proposals/research-roadmap-vNEXT.md", "research-roadmap.yaml"
COLLISION_INPUTS = prior.COLLISION_INPUTS
OWNED = [
    "python/carnot/reporting/v812_contract_evidence.py",
    "python/carnot/reporting/v812_contract.py",
    "python/carnot/reporting/historical_contract_inputs.py",
    "python/carnot/reporting/v783_contract_evidence.py",
    CLI,
]
AFFECTED: list[str] = []
MODEL_SPECS: list[Json] = []
np = prior.np
HISTORICAL_BASE: Path


def progress(phase: str) -> None:
    """Flush boundaries so authentication and supervised validation remain observable."""
    print(f"[exp9591] phase={phase}", flush=True)


def check(path: Path, field: str, expected: Any, observed: Any, name: str) -> Json:
    """Retain strict types so absence, zero and false remain distinct operands."""
    return dict(prior.check(path, field, expected, observed, name), upstream=TASK)


def authority(root: Path) -> Json:
    """Compare complete ordered objects and reject occupied IDs before any activation."""
    tasks, rows, checks = [], [], []
    try:
        text = (root / DESIGN).read_text()
        section = text.split("## Full machine-readable contract", 1)[1]
        machine = (
            yaml.safe_load(section.split("```yaml", 1)[1].split("```", 1)[0])
            if "```yaml" in section
            else {}
        ) or {}
        if not isinstance(machine, dict):
            raise ValueError("embedded_yaml_object")
        machine_tasks = machine.get("tasks") if isinstance(machine.get("tasks"), list) else []
        queue = yaml.safe_load((root / ACTIVE).read_bytes())
        tasks = queue["tasks"]
        table = [
            [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
            for line in text.split("## Task contract", 1)[1]
            .split("## Full machine-readable", 1)[0]
            .splitlines()
            if line.startswith("| ") and line.split("|")[1].strip().isdigit()
        ]
        for name in [DESIGN, ACTIVE, *COLLISION_INPUTS]:
            checks.append(
                check(
                    root / name,
                    "sha256",
                    FROZEN["pins"][name],
                    ref(root / name)["sha256"] or "missing_file",
                    "contract_input",
                )
            )
        checks.append(
            check(
                root / ACTIVE,
                "milestone",
                ["2026.11.812"] * 2,
                [
                    queue.get("milestone", "missing_field"),
                    machine.get("milestone", "missing_field"),
                ],
                "milestone",
            )
        )
        checks.append(
            check(
                root / ACTIVE,
                "task_count",
                [14] * 3,
                list(map(len, [tasks, machine_tasks, table])),
                "task_count",
            )
        )
        for index in range(14):
            if index < len(tasks):
                task = tasks[index]
                if not isinstance(task, dict) or not isinstance(task.get("id"), str):
                    checks.append(
                        check(
                            root / ACTIVE,
                            f"tasks[{index}]",
                            "object_with_string_id",
                            task,
                            "task_object",
                        )
                    )
                    raise ValueError("malformed_task_object")
                original = machine_tasks[index] if index < len(machine_tasks) else {}
                required = [
                    "title",
                    "phase",
                    "deliverable",
                    "MODEL_SPECS",
                    "inference_substrate_class",
                    "prompt",
                ]
                missing = [
                    field for field in required if field not in task or field not in original
                ]
                for field in missing:
                    checks.append(
                        check(
                            root / ACTIVE,
                            f"tasks[{index}].{field}",
                            "present_in_both_objects",
                            "missing_field",
                            "complete_task_object",
                        )
                    )
                expected = (
                    dict(original, prompt=encode(original["prompt"]))
                    if original
                    else "missing_field"
                )
                checks.append(
                    check(root / ACTIVE, f"tasks[{index}]", expected, task, "ordered_task_object")
                )
                matched = (
                    not missing
                    and index < len(machine_tasks)
                    and index < len(table)
                    and task == expected
                    and table[index]
                    == [str(index + 1), str(task.get("phase")), task["id"], task["deliverable"]]
                    and task["id"].startswith(f"exp{9591 + index}-")
                )
                rows.append(
                    dict(
                        unit_id=task["id"],
                        group_id=task["id"],
                        qid=None,
                        sibling=None,
                        arm="full_task_contract",
                        condition="exact_authority",
                        seed=FROZEN["seed"],
                        metric="ordered_full_object_match",
                        absolute_metric=int(matched),
                        numerator=int(matched),
                        denominator=1,
                        status="completed" if matched else "failed",
                        exclusion_reason=None,
                        censor_reason=None,
                    )
                )
            else:
                slot_id = f"exp{9591 + index}"
                rows.append(
                    dict(
                        unit_id=slot_id,
                        group_id=slot_id,
                        qid=None,
                        sibling=None,
                        arm="full_task_contract",
                        condition="exact_authority",
                        seed=FROZEN["seed"],
                        metric="ordered_full_object_match",
                        absolute_metric=None,
                        numerator=None,
                        denominator=0,
                        status="censored",
                        exclusion_reason=None,
                        censor_reason="missing_task_in_active_queue",
                    )
                )
                checks.append(
                    check(root / ACTIVE, f"tasks[{index}]", slot_id, "missing_field", "task_slot")
                )
        checks.append(
            check(
                root / ACTIVE,
                "all_complete_objects",
                True,
                len(rows) == 14 and all(r["numerator"] == 1 for r in rows),
                "full_contract",
            )
        )
        archive = yaml.safe_load((root / COLLISION_INPUTS[0]).read_bytes())
        historical = [t["id"] for m in archive["milestones"] for t in m.get("tasks", [])]
        manifest = (root / COLLISION_INPUTS[1]).read_text()
        current = yaml.safe_load((root / "research-roadmap.yaml").read_bytes())
        for task in tasks:
            number = task["id"].split("-", 1)[0].removeprefix("exp")
            own_deliverables = {
                root / str(task.get("deliverable", "")),
                root
                / "results"
                / f"experiment_{task['id'].removeprefix('exp').replace('-', '_')}.json",
            }
            collisions = [s for s in historical if s.split("-", 1)[0] == "exp" + number]
            collisions += [
                str(p.relative_to(root))
                for p in (root / "results").glob(f"experiment_{number}_*.json")
                if p != root / "results" / (NAME + ".json")
                and not (root == ROOT and p in own_deliverables)
            ]
            collisions += (
                ["exclusion_manifest"]
                if any(s in manifest for s in [task["id"], "experiment_id: " + number + "\n"])
                else []
            )
            collisions += (
                ["current_queue"]
                if any(
                    t["id"].split("-", 1)[0] == "exp" + number and t != task
                    for t in current["tasks"]
                )
                else []
            )
            checks.append(
                check(
                    root / COLLISION_INPUTS[0],
                    task["id"] + ".collisions",
                    [],
                    collisions,
                    "id_availability",
                )
            )
    except (OSError, ValueError, KeyError, TypeError, IndexError, yaml.YAMLError) as error:
        observed = (
            "missing_file"
            if isinstance(error, FileNotFoundError)
            else "missing_field"
            if isinstance(error, KeyError)
            else str(error)
        )
        checks.append(
            check(
                Path(error.filename) if isinstance(error, FileNotFoundError) else root / ACTIVE,
                "full_task_objects",
                "14 exact ordered objects",
                observed,
                "authority",
            )
        )
    return dict(
        ready=bool(checks) and all(c["passed"] for c in checks),
        tasks=tasks,
        rows=rows,
        checks=checks,
    )


TABLES = [
    "validation_scope_manifest",
    "validation_obligations",
    "historical_input_roots",
    "previous_outcome_rows",
    "source_references",
    "gate_check_details",
]


def _table_chunks(value: Any, indent: int | None = None) -> Iterator[str]:
    """Encode inventory dictionaries in bounded pieces and let JSON batch their unit lists."""
    if isinstance(value, dict) and value and indent in (None, 0):
        child_indent = -1 if indent is None else indent + 1
        prefix = "\n" + "  " * (indent + 1) if indent is not None else ""
        yield "{" + prefix
        for index, key in enumerate(sorted(value)):
            if index:
                yield "," + prefix
            yield json.dumps(key) + (": " if indent is not None else ":")
            yield from _table_chunks(value[key], child_indent)
        yield ("\n" + "  " * indent if indent is not None else "") + "}"
    elif isinstance(value, list) and value:
        canonical = indent is None or indent < 0
        prefix = "" if canonical else "\n" + "  " * (indent + 1)
        yield "[" + prefix
        for index, item in enumerate(value):
            if index:
                yield "," + prefix
            yield from _table_chunks(item, -1 if canonical else indent + 1)
        yield ("" if canonical else "\n" + "  " * indent) + "]"
    elif indent is None or indent < 0:
        yield json.dumps(value, sort_keys=True, separators=(",", ":"))
    else:
        yield json.dumps(value, indent=2, sort_keys=True).replace("\n", "\n" + "  " * indent)


class _CarryList(dict[str, Any]):
    """In-memory intermediate table carrier across predecessor inspect frames."""

    def __iter__(self) -> Iterator[Any]:
        return iter(self["items"])


def _carry_table(_raw: Path, name: str, payload: Any) -> Any:
    """Skip redundant intermediate sidecar serialization before V812 writes final sidecars."""
    return _CarryList(items=payload) if name == "historical_input_roots" else payload


def compact_table(raw: Path, name: str, payload: Any) -> Json:
    """Stream complete tables so large inherited inventories do not double encoding memory."""
    digest = hashlib.sha256()
    for chunk in _table_chunks(payload):
        digest.update(chunk.encode("utf-8"))
    path = raw / (name + "_" + digest.hexdigest() + ".json")
    if path.is_file():
        encoded = hashlib.sha256()
        for chunk in _table_chunks(payload, 0):
            encoded.update(chunk.encode("utf-8"))
        encoded.update(b"\n")
        if ref(path)["sha256"] != "sha256:" + encoded.hexdigest():
            raise ValueError("compact_sidecar_drift:" + name)
    else:
        temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
        with temporary.open("w", encoding="utf-8") as stream:
            stream.writelines(_table_chunks(payload, 0))
            stream.write("\n")
        temporary.replace(path)
    summary = dict(ref(path), count=len(payload), current_qualification_credit=0)
    if isinstance(payload, dict):
        summary["unit_counts"] = {k: len(v) for k, v in payload.items() if isinstance(v, list)}
        summary["union_count"] = payload.get("union_count", 0)
    return summary


def compact_gate_row(row: Json) -> Json:
    """Summarize full-object expected/observed gate payloads by ID and canonical digest."""
    expected = row.get("expected")
    observed = row.get("observed")
    return dict(
        row,
        expected=(
            dict(id=expected.get("id"), sha256=canonical_hash(expected))
            if isinstance(expected, dict)
            else expected
        ),
        observed=(
            dict(id=observed.get("id"), sha256=canonical_hash(observed))
            if isinstance(observed, dict)
            else observed
        ),
    )


def _inspect(root: Path) -> Json:
    """Replay original checks under isolated V811 authority; offload bulky arrays to hashed sidecars."""
    from carnot.reporting.historical_contract_inputs import load_compact_primary

    progress("authenticate_inputs_before")
    contract = authority(root)
    with ExitStack() as stack:
        stack.enter_context(patch.object(prior, "HISTORICAL_BASE", HISTORICAL_BASE, create=True))
        owner = prior
        while hasattr(owner, "compact_table"):
            stack.enter_context(patch.object(owner, "compact_table", _carry_table))
            owner = owner.prior
        historical_root = (
            original_root(HISTORICAL_BASE / "v811", 811) if root.is_dir() else root / "absent"
        )
        inherited = prior.inspect(historical_root)
    inherited_checks = [c for c in inherited["checks"] if c not in inherited["contract"]["checks"]]
    checks = list(contract["checks"]) + inherited_checks
    values = {}
    references = []
    for name, pin in FROZEN["pins"].items():
        path = root / name
        row = check(path, "sha256", pin, ref(path)["sha256"] or "missing_file", "immutable_operand")
        checks.append(row)
        references.append(
            dict(
                path=str(path),
                sha256=pin,
                producer_path=str(path),
                imported_fields=["original_authority"],
            )
        )
        if row["passed"] and name.startswith(
            (
                "results/experiment_9270_",
                "results/experiment_9271_",
                "results/experiment_9296_",
                "results/experiment_9297_",
                "results/experiment_9298_",
                "results/experiment_9300_",
                "results/experiment_9311_",
                "results/experiment_9312_",
                "results/experiment_9314_",
                "results/experiment_9325_",
                "results/experiment_9326_",
                "results/experiment_9327_",
                "results/experiment_9493_",
                "results/experiment_9496_",
                "results/experiment_9506_",
                "results/experiment_9507_",
                "results/experiment_9508_",
                "results/experiment_9510_",
                "results/experiment_9520_",
                "results/experiment_9521_",
                "results/experiment_9522_",
                "results/experiment_9524_",
                "results/experiment_9534_",
                "results/experiment_9535_",
                "results/experiment_9536_",
                "results/experiment_9538_",
                "results/experiment_9548_",
                "results/experiment_9549_",
                "results/experiment_9550_",
                "results/experiment_9551_",
                "results/experiment_9552_",
                "results/experiment_9553_",
                "results/experiment_9562_",
                "results/experiment_9563_",
                "results/experiment_9564_",
                "results/experiment_9565_",
                "results/experiment_9566_",
                "results/experiment_9576_",
                "results/experiment_9577_",
                "results/experiment_9578_",
                "results/experiment_9580_",
                "results/experiment_9590_",
            )
        ):
            values[Path(name).name.split("_")[1]] = load_compact_primary(path)
    outcomes: Json = {}
    fields: dict[str, dict[str, Any]] = {
        "9577": dict(
            contract_ready_score=0,
            replay_authority_ready_score=0,
            source_ready_score=0,
            static_methods_ready_score=0,
            online_methods_ready_score=0,
            honest_verdict="complete_disqualified_v811_contract",
        ),
        "9578": dict(
            honest_verdict="blocked_gate_check_failed",
        ),
        "9580": dict(
            victris_v12_ready_score=0,
            honest_verdict="complete_disqualified_victris_v12_optimal_alt_regret",
        ),
        "9590": dict(
            reconciliation_ready_score=1,
        ),
    }
    for number, operands in fields.items():
        value = values.get(number, {})
        outcomes[number] = dict(honest_verdict=value.get("honest_verdict", "missing_file"))
        for field, expected in operands.items():
            observed = value.get(field, "missing_field" if value else "missing_file")
            path = next(
                root / p for p in FROZEN["pins"] if p.startswith(f"results/experiment_{number}_")
            )
            checks.append(check(path, field, expected, observed, "v811_historical_outcome"))
            outcomes[number][field] = observed
        if value.get("work_reference"):
            authenticated(value["work_reference"], read=False)
            references.append(dict(value["work_reference"], imported_fields=["historical_work"]))
    retro811_path = root / "results/operational_retro_2026_11_811.json"
    retro811_val = json.loads(retro811_path.read_bytes()) if retro811_path.is_file() else {}
    observed_811_completed = retro811_val.get(
        "experiments_completed",
        "missing_field" if retro811_val else "missing_file",
    )
    checks.append(
        check(
            retro811_path,
            "experiments_completed",
            3,
            observed_811_completed,
            "v811_historical_outcome",
        )
    )
    outcomes["operational_retro"] = dict(
        experiments_completed=observed_811_completed,
        milestone="2026.11.811",
    )
    preserved_lineage = {}
    for gen, entry in PRESERVED_LINEAGE.items():
        retro_path = root / f"results/operational_retro_2026_11_{gen}.json"
        retro_val = json.loads(retro_path.read_bytes()) if retro_path.is_file() else {}
        observed_completed = retro_val.get(
            "experiments_completed",
            "missing_field" if retro_val else "missing_file",
        )
        checks.append(
            check(
                retro_path,
                "experiments_completed",
                0,
                observed_completed,
                f"v{gen}_historical_outcome",
            )
        )
        preserved_lineage[str(gen)] = dict(entry, experiments_completed=observed_completed)
    for number, field, expected, tag in [
        ("9563", "contract_ready_score", 1, "v810_historical_outcome"),
        ("9563", "replay_authority_ready_score", 1, "v810_historical_outcome"),
        ("9563", "source_ready_score", 1, "v810_historical_outcome"),
        ("9563", "static_methods_ready_score", 1, "v810_historical_outcome"),
        ("9563", "online_methods_ready_score", 1, "v810_historical_outcome"),
        ("9564", "union_remediation_ready_score", 0, "v810_historical_outcome"),
        (
            "9564",
            "honest_verdict",
            "complete_disqualified_v810_union_remediation",
            "v810_historical_outcome",
        ),
        ("9565", "honest_verdict", "blocked_gate_check_failed", "v810_historical_outcome"),
        ("9566", "victris_v11_ready_score", 1, "v810_historical_outcome"),
        ("9576", "reconciliation_ready_score", 1, "v810_historical_outcome"),
        ("9549", "contract_ready_score", 1, "v809_historical_outcome"),
        ("9549", "replay_authority_ready_score", 1, "v809_historical_outcome"),
        ("9549", "source_ready_score", 1, "v809_historical_outcome"),
        ("9549", "static_methods_ready_score", 1, "v809_historical_outcome"),
        ("9549", "online_methods_ready_score", 1, "v809_historical_outcome"),
        ("9550", "shard_remediation_ready_score", 1, "v809_historical_outcome"),
        (
            "9550",
            "honest_verdict",
            "complete_null_v809_validation_closure",
            "v809_historical_outcome",
        ),
        ("9551", "forward_validation_ready_score", 0, "v809_historical_outcome"),
        (
            "9551",
            "honest_verdict",
            "complete_null_v809_forward_qualification",
            "v809_historical_outcome",
        ),
        ("9552", "victris_v10_ready_score", 1, "v809_historical_outcome"),
        ("9553", "honest_verdict", "blocked_gate_check_failed", "v809_historical_outcome"),
        ("9562", "reconciliation_ready_score", 1, "v809_historical_outcome"),
        ("9535", "contract_ready_score", 0, "v808_historical_outcome"),
        ("9535", "replay_authority_ready_score", 0, "v808_historical_outcome"),
        ("9535", "source_ready_score", 0, "v808_historical_outcome"),
        ("9535", "static_methods_ready_score", 0, "v808_historical_outcome"),
        ("9535", "online_methods_ready_score", 0, "v808_historical_outcome"),
        ("9536", "honest_verdict", "blocked_gate_check_failed", "v808_historical_outcome"),
        ("9538", "victris_v9_ready_score", 1, "v808_historical_outcome"),
        ("9548", "reconciliation_ready_score", 1, "v808_historical_outcome"),
        ("9521", "contract_ready_score", 0, "v807_historical_outcome"),
        ("9521", "replay_authority_ready_score", 0, "v807_historical_outcome"),
        ("9521", "source_ready_score", 0, "v807_historical_outcome"),
        ("9521", "static_methods_ready_score", 0, "v807_historical_outcome"),
        ("9521", "online_methods_ready_score", 0, "v807_historical_outcome"),
        ("9522", "honest_verdict", "blocked_gate_check_failed", "v807_historical_outcome"),
        ("9524", "victris_v8_ready_score", 1, "v807_historical_outcome"),
        ("9534", "reconciliation_ready_score", 1, "v807_historical_outcome"),
        ("9507", "contract_ready_score", 0, "v806_historical_outcome"),
        ("9507", "replay_authority_ready_score", 0, "v806_historical_outcome"),
        ("9507", "source_ready_score", 0, "v806_historical_outcome"),
        ("9507", "static_methods_ready_score", 0, "v806_historical_outcome"),
        ("9507", "online_methods_ready_score", 0, "v806_historical_outcome"),
        ("9508", "honest_verdict", "blocked_gate_check_failed", "v806_historical_outcome"),
        ("9510", "victris_v7_ready_score", 1, "v806_historical_outcome"),
        ("9520", "reconciliation_ready_score", 1, "v806_historical_outcome"),
        ("9493", "contract_ready_score", 0, "v805_historical_outcome"),
        ("9493", "replay_authority_ready_score", 0, "v805_historical_outcome"),
        ("9493", "source_ready_score", 0, "v805_historical_outcome"),
        ("9493", "static_methods_ready_score", 0, "v805_historical_outcome"),
        ("9493", "online_methods_ready_score", 0, "v805_historical_outcome"),
        ("9496", "victris_cfr_search_ready_score", 1, "v805_historical_outcome"),
        ("9506", "reconciliation_ready_score", 1, "v805_historical_outcome"),
        ("9325", "contract_ready_score", 1, "v793_historical_outcome"),
        ("9325", "replay_authority_ready_score", 1, "v793_historical_outcome"),
        ("9325", "source_ready_score", 1, "v793_historical_outcome"),
        ("9325", "static_methods_ready_score", 1, "v793_historical_outcome"),
        ("9325", "online_methods_ready_score", 1, "v793_historical_outcome"),
        (
            "9326",
            "honest_verdict",
            "complete_disqualified_v793_validation_remediation",
            "v793_historical_outcome",
        ),
        ("9326", "shard_remediation_ready_score", 0, "v793_historical_outcome"),
        ("9327", "honest_verdict", "blocked_gate_check_failed", "v793_historical_outcome"),
        ("9311", "contract_ready_score", 0, "v792_historical_outcome"),
        ("9311", "replay_authority_ready_score", 1, "v792_historical_outcome"),
        ("9311", "source_ready_score", 1, "v792_historical_outcome"),
        ("9311", "static_methods_ready_score", 1, "v792_historical_outcome"),
        ("9311", "online_methods_ready_score", 1, "v792_historical_outcome"),
        ("9312", "honest_verdict", "blocked_gate_check_failed", "v792_historical_outcome"),
        ("9314", "victris_td_calibration_ready_score", 1, "v792_historical_outcome"),
        ("9297", "contract_ready_score", 0, "v791_historical_outcome"),
        ("9297", "replay_authority_ready_score", 0, "v791_historical_outcome"),
        ("9298", "honest_verdict", "blocked_gate_check_failed", "v791_historical_outcome"),
        ("9300", "victris_conformal_belief_ready_score", 1, "v791_historical_outcome"),
        ("9296", "reconciliation_ready_score", 1, "v790_historical_outcome"),
        ("9270", "corpus_scan_ready_score", 1, "v789_historical_outcome"),
        ("9271", "forward_validation_ready_score", 0, "v789_historical_outcome"),
    ]:
        value = values.get(number, {})
        observed = value.get(field, "missing_field" if value else "missing_file")
        path = next(
            root / p for p in FROZEN["pins"] if p.startswith(f"results/experiment_{number}_")
        )
        checks.append(check(path, field, expected, observed, tag))
    for v_num, v_tag in [
        ("9580", "victris_optimal_alt_regret"),
        ("9566", "victris_constrained_rm"),
        ("9552", "victris_alternating_prm"),
        ("9538", "victris_imperfect_recall_rm"),
        ("9524", "victris_depth_limited_counter"),
        ("9510", "victris_consistent_exploitation"),
        ("9496", "victris_cfr_opponent_search"),
    ]:
        for reference in values.get(v_num, {}).get("source_references", []):
            authenticated(reference, read=False)
            references.append(dict(reference, imported_fields=[v_tag]))
        if values.get(v_num, {}).get("standalone_bundle_reference"):
            b_ref = values[v_num]["standalone_bundle_reference"]
            authenticated(b_ref, read=False)
            references.append(
                dict(
                    path=b_ref["path"],
                    sha256=b_ref["sha256"],
                    producer_path=b_ref["path"],
                    imported_fields=[v_tag + "_bundle"],
                )
            )
    for sidecar_key in ["corpus_manifest_reference", "scan_rows_sidecar_reference"]:
        if values.get("9270", {}).get(sidecar_key):
            authenticated(values["9270"][sidecar_key], read=False)
            references.append(
                dict(values["9270"][sidecar_key], imported_fields=["v789_corpus_prefilter"])
            )
    inherited.update(
        contract=contract,
        checks=checks,
        preserved_v811=outcomes,
        preserved_v794_v804=preserved_lineage,
    )
    prior_src_ref = inherited["source_references"]
    prior_sources = list(
        json.loads(Path(prior_src_ref["path"]).read_bytes())
        if isinstance(prior_src_ref, dict) and "path" in prior_src_ref
        else prior_src_ref
    )
    inherited["source_references"] = references + prior_sources
    prior_roots_ref = inherited["historical_input_roots"]
    roots = list(
        json.loads(Path(prior_roots_ref["path"]).read_bytes())
        if isinstance(prior_roots_ref, dict) and "path" in prior_roots_ref
        else prior_roots_ref
    )
    if historical_root.is_dir():
        late_roots = []
        for gen, suite_name, folder in [
            (811, "contract", "v811"),
            (811, "capstone", "v811_capstone"),
        ]:
            r_path = (
                historical_root
                if folder == "v811"
                else original_root(HISTORICAL_BASE / folder, gen, suite=suite_name)
            )
            late_roots.append(
                dict(
                    root=str(r_path),
                    **json.loads((r_path / "historical_inputs.json").read_bytes()),
                )
            )
        roots = roots + late_roots
    prior_ob_ref = inherited["validation_obligations"]
    obligations = dict(
        json.loads(Path(prior_ob_ref["path"]).read_bytes())
        if isinstance(prior_ob_ref, dict) and "path" in prior_ob_ref
        else prior_ob_ref
    )
    paths = [
        *OWNED,
        TEST,
        "tests/python/test_historical_contract_input_cache.py",
        CONFIG,
        "tests/python/test_v811_contract_9577.py",
        "tests/python/test_victris_optimal_alt_regret_9580.py",
        "tests/python/test_v811_capstone_9590.py",
        "tests/python/test_v810_contract_9563.py",
        "tests/python/test_v810_union_remediation_9564.py",
        "tests/python/test_victris_constrained_rm_9566.py",
        "tests/python/test_v810_capstone_9576.py",
        "tests/python/test_v809_contract_9549.py",
        "tests/python/test_v809_validation_closure_9550.py",
        "tests/python/test_v809_forward_qualification_9551.py",
        "tests/python/test_victris_alternating_prm_9552.py",
        "tests/python/test_v809_capstone_9562.py",
        "tests/python/test_v808_contract_9535.py",
        "tests/python/test_victris_imperfect_recall_rm_9538.py",
        "tests/python/test_v808_capstone_9548.py",
        "tests/python/test_v807_contract_9521.py",
        "tests/python/test_victris_depth_limited_counter_9524.py",
        "tests/python/test_v807_capstone_9534.py",
        "tests/python/test_v806_contract_9507.py",
        "tests/python/test_victris_consistent_exploitation_9510.py",
        "tests/python/test_v806_capstone_9520.py",
        "tests/python/test_v805_contract_9493.py",
        "tests/python/test_victris_cfr_opponent_search_9496.py",
        "tests/python/test_v805_capstone_9506.py",
        "tests/python/test_v793_contract_9325.py",
        "tests/python/test_v793_validation_remediation_9326.py",
        "tests/python/test_v792_contract_9311.py",
        "tests/python/test_victris_td_calibration_9314.py",
        "tests/python/test_v791_contract_9297.py",
        "tests/python/test_victris_conformal_belief_9300.py",
        "tests/python/test_v790_contract_9283.py",
        "tests/python/test_v790_capstone_9296.py",
        "tests/python/test_victris_ensemble_selfplay_9286.py",
        "tests/python/test_v789_contract_9269.py",
        "tests/python/test_v789_capstone_9282.py",
        "tests/python/test_victris_epo_trainer_9272.py",
        "tests/python/test_v789_corpus_prefilter_9270.py",
        "tests/python/test_v789_forward_qualification_9271.py",
        "tests/python/test_v788_corpus_prefilter_9256.py",
        "tests/python/test_causal_validation_9181.py",
    ]
    obligations["affected_v812_paths"] = paths
    obligations["affected_v812_code_test_hashes"] = [ref(ROOT / p) for p in paths]
    obligations["affected_v812_node_assertions"] = [
        dict(
            node_id=p + "::" + node.name,
            sha256=canonical_hash(ast.dump(node, include_attributes=False)),
            producer_reference=ref(ROOT / p),
            current_qualification_credit=0,
        )
        for p in paths
        if p.startswith("tests/")
        for node in ast.parse((ROOT / p).read_bytes()).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    ]
    obligations["required_by"] = [
        "exp9592-union-remediation",
        "exp9593-forward-qualification",
    ]
    raw = HISTORICAL_BASE.parent
    raw.mkdir(parents=True, exist_ok=True, mode=0o700)
    inherited["validation_obligations"] = compact_table(raw, "validation_obligations", obligations)
    summary = compact_table(raw, "historical_input_roots", roots)
    summary["suites"] = [
        dict(generation=r["generation"], suite=r["suite"], root=r["root"], count=len(r["rows"]))
        for r in roots
    ]
    summary["preserved_lineage"] = preserved_lineage
    inherited["historical_input_roots"] = summary
    non_contract = all(r["passed"] for r in checks if r not in contract["checks"])
    inherited["replay_ready"] = bool(non_contract and len(roots) == 35)
    for key in ["source_ready", "static_ready", "online_ready"]:
        inherited[key] = bool(inherited[key] and non_contract)
    for ref_key, suffix in [
        ("victris_harness_reference", "experiment_9258_v788_victris_energy_bot.json"),
        ("corpus_prefilter_reference", "experiment_9270_v789_corpus_prefilter.json"),
        (
            "victris_ensemble_selfplay_reference",
            "experiment_9286_v790_victris_ensemble_selfplay.json",
        ),
        (
            "victris_conformal_belief_reference",
            "experiment_9300_v791_victris_conformal_belief_bot.json",
        ),
        (
            "victris_td_calibration_reference",
            "experiment_9314_v792_victris_td_calibration_replay.json",
        ),
        ("v793_contract_reference", "experiment_9325_v793_contract.json"),
        (
            "victris_cfr_search_reference",
            "experiment_9496_v805_victris_cfr_opponent_search.json",
        ),
        ("v805_capstone_reference", "experiment_9506_v805_capstone.json"),
        (
            "victris_consistent_exploitation_reference",
            "experiment_9510_v806_victris_consistent_exploitation.json",
        ),
        ("v806_capstone_reference", "experiment_9520_v806_capstone.json"),
        (
            "victris_depth_limited_counter_reference",
            "experiment_9524_v807_victris_depth_limited_counter.json",
        ),
        ("v807_capstone_reference", "experiment_9534_v807_capstone.json"),
        (
            "victris_imperfect_recall_rm_reference",
            "experiment_9538_v808_victris_imperfect_recall_rm.json",
        ),
        ("v808_capstone_reference", "experiment_9548_v808_capstone.json"),
        (
            "v809_validation_closure_reference",
            "experiment_9550_v809_validation_closure.json",
        ),
        (
            "v809_forward_qualification_reference",
            "experiment_9551_v809_forward_qualification.json",
        ),
        (
            "victris_alternating_prm_reference",
            "experiment_9552_v809_victris_alternating_prm.json",
        ),
        ("v809_capstone_reference", "experiment_9562_v809_capstone.json"),
        ("v810_contract_reference", "experiment_9563_v810_contract.json"),
        (
            "v810_union_remediation_reference",
            "experiment_9564_v810_union_remediation.json",
        ),
        (
            "victris_constrained_rm_reference",
            "experiment_9566_v810_victris_constrained_rm.json",
        ),
        ("v810_capstone_reference", "experiment_9576_v810_capstone.json"),
        ("v811_contract_reference", "experiment_9577_v811_contract.json"),
        (
            "victris_optimal_alt_regret_reference",
            "experiment_9580_v811_victris_optimal_alt_regret.json",
        ),
        ("v811_capstone_reference", "experiment_9590_v811_capstone.json"),
    ]:
        inherited["protocol_references"][ref_key] = next(
            r for r in references if r["path"].endswith(suffix)
        )
    full_prev_rows = inherited["previous_outcome_rows"]
    inherited["previous_outcome_rows_reference"] = compact_table(
        raw, "previous_outcome_rows", full_prev_rows
    )
    inherited["previous_outcome_rows"] = [
        {k: v for k, v in r.items() if k not in {"gate_check_summary", "gate_operands", "task"}}
        for r in full_prev_rows
    ]
    inherited["source_references"] = compact_table(
        raw, "source_references", inherited["source_references"]
    )
    inherited["protocol_references"]["gate_check_details"] = compact_table(
        raw, "gate_check_details", checks
    )
    progress("authenticate_inputs_after")
    return dict(inherited)


def inspect(root: Path) -> Json:
    """An unavailable external producer is blocked with its exact failed operand."""
    try:
        return _inspect(root)
    except (OSError, ValueError, KeyError) as error:
        result = _inspect(root / "absent")
        name = str(error).partition("historical_input_drift:")[2]
        path = Path(name) if name else root
        observed = (
            "missing_field"
            if isinstance(error, KeyError)
            else ref(path)["sha256"] or "missing_file"
        )
        result["checks"].append(
            check(
                path,
                str(error.args[0]),
                "authenticated_original_bytes",
                observed,
                "external_authority",
            )
        )
        return result
