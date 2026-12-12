"""Authenticate V852 evidence without turning missing science into a measured result."""

from datetime import UTC, datetime
import json
from pathlib import Path
import re
from typing import Any

from carnot.reporting.v836_capstone import checksum, read, ref, resolve, table
from carnot.reporting.v842_capstone_evidence import model_provenance

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
MILESTONE, POLICY = "2026.12.852", "current_milestone_only_v1"
NAME = "experiment_10130_v852_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v852_capstone_10130.py"
CONFIG = "openspec/change-proposals/v852-capstone-inputs.json"
OWNED = [
    "python/carnot/reporting/v852_capstone_evidence.py",
    "python/carnot/reporting/v852_capstone.py",
    CLI,
]
CONFIG_PIN: str | None = "sha256:bacf1f35752d649317e6bd96a42e38b114930795bdae3aa0449b95b4f11f3ddb"
PINS = {
    "prior": "sha256:1e39cdd96a5d3ba514c99d4c7a66c87de8539905f82b708061faf498b91d6ec2",
    "prior_manifest": "sha256:8c57769e27259861b234d00006bece8702bda6c671220a9beefa45a128d72eff",
}
TASK_IDS = [
    "exp10117-contract",
    "exp10118-mmlu-cohort-authority",
    "exp10119-victris-hallufield-cpr-funkanlite-fes",
    "exp10120-ragtruth-summary-rust-parity",
    "exp10121-ragtruth-qa-rust-parity",
    "exp10122-mmlu-logits-a",
    "exp10123-mmlu-logits-b",
    "exp10124-mmlu-logits-c",
    "exp10125-mmlu-admission",
    "exp10126-mmlu-prospective-energy",
    "exp10127-mmlu-shifted-self-learning",
    "exp10128-mmlu-decision-audit",
    "exp10129-twenty-benchmark-regime-synthesis",
    "exp10130-capstone",
]
SUMMARY_SOURCES = dict(
    victris_summary=10119,
    ragtruth_summary_rust_parity_summary=10120,
    ragtruth_qa_rust_parity_summary=10121,
    mmlu_science_summary=10128,
    twenty_benchmark_synthesis_summary=10129,
)
CONTINUATION = dict(
    parity="Require cais/mmlu 30-head pure-Rust parity. Preserve Summary 28+4 and QA 29+5 qualified receipts. Require zero unsafe blocks.",
    native_cost="Measure native cais/mmlu C2 complete-service cost. Include adaptation, verification, persistence, and service work. Keep timing descriptive.",
    authority="Seal the next unexposed verification authority, such as Qwen/ProcessBench. Keep pretraining exposure unknown. Never reuse exposed TEST300 labels.",
    science="Retain cais/mmlu TEST300 nulls, span and severity limits, and multiplicity controls. Infer no efficacy from qualification.",
    synthesis="Retain all 20 benchmarks and 5420 TEST items. Preserve dependent cohorts, missing cells, regime strata, and sensitivity limits.",
    victris="Retain the Victris v53 offline null. Require external heldout matches within the external 1000 ms reply budget.",
    publication="Require stable G1-G4 and independent replication. Administrative readiness establishes no scientific efficacy.",
)


def progress(phase: str) -> None:
    """Flush progress so a waiting child cannot hide a stalled run."""
    print(f"{datetime.now(UTC).isoformat()} [exp10130] phase={phase}", flush=True)


def outcome(task: Json) -> tuple[Json, Json]:
    """Bind producer identities to pinned bytes; diagnostics supply no missing measurements."""
    number, reference = task["experiment_id"], task["reference"]
    value: Json = {}
    diagnostic: Json = {}
    identities: list[str] = []
    issues: list[str] = []
    failed: list[Json] = []
    disposition = "missing"
    try:
        if reference["sha256"] is None:
            if Path(reference["path"]).exists():
                raise ValueError("missing_input_appeared")
            if task.get("diagnostic_reference"):
                diagnostic = read(task["diagnostic_reference"])
                if (
                    type(diagnostic.get("experiment")) is not int
                    or diagnostic["experiment"] != number
                    or diagnostic.get("schema") != "blocked_gate_check_v1"
                    or diagnostic.get("status") != "blocked"
                ):
                    raise ValueError("blocker_identity")
                disposition = "blocked"
        else:
            loaded = read(reference)
            if not isinstance(loaded, dict):
                raise ValueError("non_object_outcome")
            value = loaded
            identities = [
                key
                for key, expected in dict(
                    experiment_id=number,
                    task_id=task["task_id"],
                    milestone=MILESTONE,
                    gate_policy=POLICY,
                ).items()
                if type(value.get(key)) is not type(expected) or value.get(key) != expected
            ]
            if type(value.get("random_seed")) is not int:
                identities.append("random_seed")
            if not re.fullmatch(
                r"sha256:[0-9a-f]{64}", str(value.get("reproducibility_checksum", ""))
            ):
                identities.append("reproducibility_checksum")
            gates = value.get("gate_check_summary", [])
            checks = gates.get("checks", []) if isinstance(gates, dict) else gates
            failed = (
                [r for r in checks if isinstance(r, dict) and r.get("passed") is False]
                if isinstance(checks, list)
                else []
            )
            if isinstance(gates, dict) and gates.get("complete") is False:
                failed.append(dict(name="producer_complete", passed=False))
            if number == 10119 and value.get("external_1000ms_budget_passed") is False:
                failed.append(dict(name="external_reply_budget", passed=False, limit_ms=1000))
            disposition = {
                "positive": "passed",
                "circular_positive": "passed",
                "null": "null",
                "blocked": "blocked",
                "partial": "blocked",
            }.get(str(value.get("verdict_class")), "disqualified")
            if (
                failed
                or value.get("status") == "blocked"
                or str(value.get("honest_verdict", "")).startswith("blocked_")
            ):
                disposition = "blocked"
            if identities or value.get("flagged_adversarial") or value.get("corrigendum_pending"):
                disposition = "disqualified"
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        issues.append(str(error))
        disposition = "disqualified"
    if not value:
        identities = [
            "milestone",
            "task_id",
            "experiment_id",
            "random_seed",
            "reproducibility_checksum",
            "gate_policy",
        ]
    row = dict(
        experiment_id=number,
        task_id=task["task_id"],
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=value.get("random_seed"),
        reproducibility_checksum=value.get("reproducibility_checksum"),
        reference=reference,
        diagnostic_reference=task.get("diagnostic_reference"),
        reported_identity={
            k: value.get(k)
            for k in ("milestone", "task_id", "experiment_id", "random_seed", "gate_policy")
        },
        checksum_authentication_basis="producer_declared_sha256_bound_to_pinned_bytes",
        identity_basis="producer" if value else "contract_slot_only_no_producer_identity",
        producer_authenticated=bool(value) and not identities and not issues,
        identity_issues=identities,
        authentication_issues=issues,
        disposition=disposition,
        reported_verdict_class=value.get("verdict_class"),
        verdict_class=value.get("verdict_class")
        if disposition in ("passed", "null")
        else "blocked"
        if disposition in ("missing", "blocked")
        else "disqualified",
        honest_verdict=value.get(
            "honest_verdict", diagnostic.get("honest_verdict", "blocked_missing_producer")
        ),
        target_model=model_provenance(value),
        scientific_success_inferred=False,
        upstream_blocker=dict(
            failed_checks=failed,
            diagnostic=diagnostic,
            reported_verdict_class=value.get("verdict_class"),
            honest_verdict=value.get("honest_verdict"),
            blocker=value.get("blocker"),
        ),
    )
    return row, value


def science_summaries(values: dict[int, Json], rows: list[Json], raw: Path) -> Json:
    """Keep full claims in sidecars; only qualified producers supply admitted measurements."""
    summaries: Json = {}
    for name, number in SUMMARY_SOURCES.items():
        row, reported = rows[number - 10117], values[number]
        admitted = row["producer_authenticated"] and row["disposition"] in ("passed", "null")
        measured = reported if admitted else {}
        scalars = {
            k: x
            for k, x in measured.items()
            if not isinstance(x, (dict, list))
            and not k.endswith("_score")
            and len(json.dumps(x)) < 4096
        }
        summaries[name] = dict(
            scalars,
            source_experiment=number,
            disposition=row["disposition"],
            source_reference=row["reference"],
            measured_summary_reference=table(raw, name, measured),
            reported_summary_reference=table(raw, name + "_reported", reported),
            measured_outcome_available=bool(measured),
            target_model=model_provenance(measured),
            scientific_success_inferred=False,
            current_measurement=False,
            gate_policy=POLICY,
            qualification_observed=bool(admitted and row["disposition"] == "passed"),
        )
        progress(f"summary_{number}_after")
    summaries["victris_summary"].update(generation=53, external_reply_budget_ms=1000)
    summaries["ragtruth_summary_rust_parity_summary"].update(
        intended_head_count=28, intended_token_head_count=4, required_unsafe_count=0
    )
    summaries["ragtruth_qa_rust_parity_summary"].update(
        intended_head_count=29, intended_token_head_count=5, required_unsafe_count=0
    )
    summaries["mmlu_science_summary"].update(
        dataset="cais/mmlu",
        intended_test_sample_size=300,
        intended_item_head_count=30,
        dependency_outcomes=rows[1:2] + rows[5:12],
        claim_scope="Keep audit nulls, span and severity limits, and multiplicity controls. Qualification establishes no efficacy.",
    )
    summaries["twenty_benchmark_synthesis_summary"].update(
        intended_benchmark_count=20,
        intended_total_sealed_test_items=5420,
        intended_c0_k=13,
        intended_c3_k=7,
        aggregation_only=True,
        label_access_count=0,
        dependency_caveats=[
            "Keep dependent cohorts, missing cells, regime strata, and sensitivity limits. Infer no independent replication."
        ],
    )
    return summaries


def inspect(config_path: Path, raw: Path) -> Json:
    """Retain every slot and history reference without running historical producers."""
    progress("authentication_before")
    config_ref = ref(config_path)
    if CONFIG_PIN is not None and config_ref["sha256"] != CONFIG_PIN:
        raise ValueError("manifest_drift")
    config = read(config_ref)
    tasks = config["tasks"]
    if (
        config["milestone"] != MILESTONE
        or config["gate_policy"] != POLICY
        or type(config["random_seed"]) is not int
        or config["random_seed"] != 10130
        or config["historical_inputs_read_only"] is not True
        or type(config["historical_lineage_count"]) is not int
        or config["historical_lineage_count"] != 63
        or [h["generation"] for h in config["history"]] != list(range(789, 852))
        or [t["experiment_id"] for t in tasks] != list(range(10117, 10131))
        or any(type(t["experiment_id"]) is not int for t in tasks)
        or [t["task_id"] for t in tasks] != TASK_IDS
        or tasks[-1]["reference"] is not None
    ):
        raise ValueError("contract_drift")
    for key, expected in PINS.items():
        if config["anchors"][key]["sha256"] != expected:
            raise ValueError("anchor_drift: " + key)
    sources = [
        config_ref,
        *config["anchors"].values(),
        *(r for h in config["history"] for r in h["sources"].values()),
        *(ref(ROOT / p) for p in [*OWNED, TEST]),
    ]
    issues, rows, values = [], [], {}
    for index, reference in enumerate(sources):
        try:
            resolve(reference)
        except (OSError, ValueError) as error:
            issues.append(dict(reference=reference, error=str(error)))
        if index % 20 == 0:
            progress(f"lineage_{index}_of_{len(sources)}")
    for task in tasks[:-1]:
        progress(f"outcome_{task['experiment_id']}_before")
        row, value = outcome(task)
        rows.append(row)
        values[task["experiment_id"]] = value
        issues.extend(
            dict(experiment_id=task["experiment_id"], error=x) for x in row["authentication_issues"]
        )
        progress(f"outcome_{task['experiment_id']}_after")
    summaries = science_summaries(values, rows, raw)
    identity = dict(
        experiment_id=10130,
        task_id=TASK_IDS[-1],
        milestone=MILESTONE,
        gate_policy=POLICY,
        random_seed=10130,
        verdict_class="null",
        honest_verdict="identity_only_pending_owned_checks",
        target_model="not_applicable_no_model_load",
        code_references={p: ref(ROOT / p) for p in [*OWNED, TEST]},
    )
    identity["reproducibility_checksum"] = checksum(identity)
    self_row, _ = outcome(
        dict(
            experiment_id=10130,
            task_id=TASK_IDS[-1],
            reference=table(raw, "capstone_identity", identity),
        )
    )
    work = dict(
        config_reference=config_ref,
        raw=str(raw.absolute()),
        outcomes=rows,
        self_identity_row=self_row,
        summaries=summaries,
        identity_issues=[r for r in rows if r["identity_issues"]],
        authentication_issues=issues,
        historical_lineage_count=63,
        preserved_v851_anchors=config["anchors"],
        sidecars=dict(
            lineage=table(raw, "lineage", config["history"]), sources=table(raw, "sources", sources)
        ),
    )
    work["work_reference"] = table(raw, "work", work)
    progress("authentication_after_all_14_slots_retained")
    return work
