"""Authenticate V841 outcomes while keeping missing science and historical bytes honest."""

from pathlib import Path
from typing import Any

from carnot.reporting.v836_capstone import ManifestCache, ref, resolve, table

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
MILESTONE, POLICY = "2026.12.841", "current_milestone_only_v1"
NAME = "experiment_9978_v841_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v841_capstone_9978.py"
CONFIG = "openspec/change-proposals/v841-capstone-inputs.json"
OWNED = [
    "python/carnot/reporting/v841_capstone_evidence.py",
    "python/carnot/reporting/v841_capstone.py",
    CLI,
]
CONFIG_PIN: str | None = "sha256:1c0015dc32808c8f5973ab6c23c29e09a5c227c065c59a097a7814e93cce2d6b"
TASK_IDS = [
    "exp9965-contract",
    "exp9966-acl-cohort-authority",
    "exp9967-pad1024-runtime-determinism",
    "exp9968-victris-counterfactual-cgm-ebr",
    "exp9969-acl-logits-a",
    "exp9970-acl-logits-b",
    "exp9971-acl-logits-c",
    "exp9972-acl-admission",
    "exp9973-acl-prospective-energy",
    "exp9974-acl-shifted-self-learning",
    "exp9975-acl-decision-audit",
    "exp9976-acl-complete-cost",
    "exp9977-acl-rust-parity",
    "exp9978-capstone",
]
PINNED = dict(
    prior="sha256:55a476f942e695d9ff2fd2b188b324e3df96f36072eca4bfb163eb35c9c33f09",
    prior_manifest="sha256:1b559d392ca2440222e63b457d2c64e802e7be738ccc472a63467bb8668ff05c",
    design="sha256:f4a4564ff746eb6b6cbdd1381190e531c5490b7e875fac5776878824f9573e9d",
    queue="sha256:a9122706a5625836669e7bbc57fc64335da0de535bf2c027b17ee69e096654eb",
)
SUMMARY_FIELDS = dict(
    pad1024_runtime_summary=9967,
    acl_cohort_and_shards_summary=9966,
    acl_science_summary=9975,
    twelve_benchmark_mycelium_summary=9975,
    shifted_learning_summary=9974,
    acl_cost_summary=9976,
    acl_rust_parity_summary=9977,
    victris_summary=9968,
)


def progress(phase: str) -> None:
    """Flush boundaries so supervision can distinguish active work from a stalled child."""
    print(f"[exp9978] phase={phase}", flush=True)


def outcome(task: Json, cache: ManifestCache) -> tuple[Json, Json]:
    """Authenticate producer identity before admitting claims; diagnostics are not outcomes."""
    number, reference = task["experiment_id"], task["reference"]
    value: Json = {}
    identities: list[str] = []
    authentication: list[str] = []
    diagnostic: Json = {}
    disposition = "missing"
    try:
        if reference["sha256"] is None:
            if Path(reference["path"]).exists():
                raise ValueError("missing_input_appeared")
            if task.get("diagnostic_reference"):
                diagnostic = cache.read(task["diagnostic_reference"])
                if (
                    type(diagnostic.get("experiment")) is not int
                    or diagnostic["experiment"] != number
                    or diagnostic.get("schema") != "blocked_gate_check_v1"
                    or diagnostic.get("status") != "blocked"
                ):
                    raise ValueError("blocker_identity")
                disposition = "blocked"
        else:
            loaded = cache.read(reference)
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
            gates = value.get("gate_check_summary", [])
            failed = (
                gates.get("complete") is False
                if isinstance(gates, dict)
                else any(isinstance(c, dict) and c.get("passed") is False for c in gates)
            )
            reported = value.get("verdict_class")
            blocked = (
                value.get("status") == "blocked"
                or failed
                or str(value.get("honest_verdict", "")).startswith("blocked_")
            )
            disposition = (
                "disqualified"
                if identities
                or reported == "disqualified"
                or value.get("flagged_adversarial") is True
                or value.get("corrigendum_pending") is True
                else "blocked"
                if blocked
                else {
                    "positive": "passed",
                    "circular_positive": "passed",
                    "null": "null",
                    "partial": "blocked",
                    "blocked": "blocked",
                }.get(str(reported), "disqualified")
            )
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        authentication.append(str(error))
        disposition = "disqualified"
    verdict = (
        value.get("verdict_class")
        if disposition in ("passed", "null")
        else "blocked"
        if disposition in ("blocked", "missing")
        else "disqualified"
    )
    row = dict(
        experiment_id=number,
        task_id=task["task_id"],
        milestone=MILESTONE,
        reference=reference,
        reported_experiment_id=value.get("experiment_id"),
        reported_task_id=value.get("task_id"),
        reported_milestone=value.get("milestone"),
        reported_verdict_class=value.get("verdict_class"),
        verdict_class=verdict,
        honest_verdict=value.get(
            "honest_verdict", diagnostic.get("honest_verdict", "blocked_missing_producer")
        ),
        producer_authenticated=bool(value) and not identities and not authentication,
        identity_basis="producer" if value else "contract_slot_only_no_producer_identity",
        identity_issues=identities,
        authentication_issues=authentication,
        disposition=disposition,
        diagnostic_reference=task.get("diagnostic_reference"),
        conductor_blocker=diagnostic,
        gate_policy=POLICY,
        reported_gate_policy=value.get("gate_policy"),
        target_model=value.get("target_model", "unknown_missing_producer"),
        producer_flags_checked=True,
        producer_flags={
            k: value.get(k)
            for k in (
                "flagged_adversarial",
                "flagged_adversarial_provenance",
                "corrigendum_pending",
            )
        },
        reported_readiness={k: v for k, v in value.items() if k.endswith("_score")},
        scientific_success_inferred=False,
    )
    return row, value


def inspect(config_path: Path, raw: Path, *, cache: ManifestCache | None = None) -> Json:
    """Retain every slot and authenticate 52 generations without executing historical producers."""
    progress("authority_before")
    cache = cache or ManifestCache()
    config_ref = ref(config_path)
    if CONFIG_PIN is not None and config_ref["sha256"] != CONFIG_PIN:
        raise ValueError("manifest_drift")
    config = cache.read(config_ref)
    tasks, history = config["tasks"], config["history"]
    if (
        config["milestone"] != MILESTONE
        or config["gate_policy"] != POLICY
        or config["seed"] != 9978
        or [t["experiment_id"] for t in tasks] != list(range(9965, 9979))
        or any(type(t["experiment_id"]) is not int for t in tasks)
        or [t["task_id"] for t in tasks] != TASK_IDS
        or [h["generation"] for h in history] != list(range(789, 841))
    ):
        raise ValueError("contract_drift")
    for key, expected in PINNED.items():
        if config["anchors"][key]["sha256"] != expected:
            raise ValueError("anchor_drift: " + key)
    sources = [
        config_ref,
        *config["anchors"].values(),
        *(r for h in history for r in h["sources"].values()),
    ]
    issues = []
    for index, reference in enumerate(sources):
        try:
            resolve(reference)
        except (OSError, ValueError) as error:
            issues.append(dict(reference=reference, error=str(error)))
        if index % 20 == 0:
            progress(f"lineage_{index}_of_{len(sources)}")
    rows, values = [], {}
    for task in tasks[:-1]:
        progress(f"outcome_{task['experiment_id']}_before")
        row, value = outcome(task, cache)
        rows.append(row)
        values[task["experiment_id"]] = value
        issues.extend(
            dict(experiment_id=task["experiment_id"], error=x) for x in row["authentication_issues"]
        )
        progress(f"outcome_{task['experiment_id']}_after")
    summaries = science_summaries(values, rows, raw)
    sources.extend(
        t["reference"] for t, r in zip(tasks[:-1], rows, strict=True) if r["producer_authenticated"]
    )
    sources.extend(t["diagnostic_reference"] for t in tasks[:-1] if t.get("diagnostic_reference"))
    sources.extend(ref(ROOT / name) for name in [*OWNED, TEST])
    work = dict(
        config_reference=config_ref,
        raw=str(raw.absolute()),
        outcomes=rows,
        summaries=summaries,
        sidecars=dict(
            lineage=table(raw, "lineage", history), sources=table(raw, "sources", sources)
        ),
        identity_issues=[
            dict(experiment_id=r["experiment_id"], issues=r["identity_issues"])
            for r in rows
            if r["identity_issues"]
        ],
        authentication_issues=issues,
        historical_lineage_count=len(history),
        preserved_v840_anchors=config["anchors"],
    )
    work["work_reference"] = table(raw, "work", work)
    progress("authority_after")
    return work


def science_summaries(values: dict[int, Json], rows: list[Json], raw: Path) -> Json:
    """Keep complete producer measurements hashed; missing operands remain unknown."""
    summaries = {
        name: dict(
            source_experiment=n,
            disposition=rows[n - 9965]["disposition"],
            measurements=table(raw, name, values[n]),
            gate_policy=POLICY,
            target_model=values[n].get("target_model", "unknown_missing_producer"),
            current_measurement=False,
            scientific_success_inferred=False,
        )
        for name, n in SUMMARY_FIELDS.items()
    }
    summaries["pad1024_runtime_summary"].update(
        intended_L_pad=1024,
        qualification_observed=rows[2]["producer_authenticated"],
        blocker=rows[2]["conductor_blocker"],
        claim_scope="No runtime qualification, determinism, GPU or parity claim without admitted Exp9967 evidence.",
    )
    summaries["acl_cohort_and_shards_summary"].update(
        shards=rows[4:7],
        admission_disposition=rows[7]["disposition"],
        shard_measurements=[table(raw, f"shard_{n}", values[n]) for n in (9969, 9970, 9971)],
        eligibility_blocker=values[9966].get("blocking_reason"),
    )
    synthesis = values[9975]
    summaries["twelve_benchmark_mycelium_summary"].update(
        intended_benchmark_count=12,
        intended_total_sealed_test_items=3500,
        intended_mycelium_k=3,
        benchmark_count=synthesis.get("benchmark_count"),
        total_sealed_test_items=synthesis.get("total_sealed_test_items"),
        mycelium_k=synthesis.get("mycelium_k"),
        aggregation_only=True,
        scientific_limitations=synthesis.get("scientific_limitations"),
        claim_scope="Descriptive pooling only; missing ACL audit and synthesis are unknown, not a win. Dependent cohorts and certification assumptions require independent replication.",
    )
    summaries["victris_summary"].update(
        {
            k: values[9968].get(k)
            for k in (
                "heldout_matches_played",
                "arena_strength_established",
                "external_reply_budget_ms",
                "external_1000ms_budget_passed",
            )
        }
    )
    summaries["acl_cost_summary"]["timings_affect_gate"] = False
    return summaries


def authenticate_tree(value: Any) -> None:
    """Authenticate nested receipts without interpreting historical code as executable input."""
    if isinstance(value, dict):
        if value.get("sha256") and "path" in value:
            resolve(value)
        else:
            for child in value.values():
                authenticate_tree(child)
    elif isinstance(value, list):
        for child in value:
            authenticate_tree(child)
