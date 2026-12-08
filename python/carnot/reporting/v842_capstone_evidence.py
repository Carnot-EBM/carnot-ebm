"""Authenticate V842 outcomes while keeping missing science and historical bytes honest."""

from pathlib import Path
from typing import Any

from carnot.reporting.v836_capstone import ManifestCache, ref, resolve, table

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
MILESTONE, POLICY = "2026.12.842", "current_milestone_only_v1"
NAME = "experiment_9992_v842_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v842_capstone_9992.py"
CONFIG = "openspec/change-proposals/v842-capstone-inputs.json"
OWNED = [
    "python/carnot/reporting/v842_capstone_evidence.py",
    "python/carnot/reporting/v842_capstone.py",
    CLI,
]
CONFIG_PIN: str | None = "sha256:5e5df4ae265b0c68441e7db85f4576fb1bc3ace6e81f4a1670f8c59e38c4d089"
TASK_IDS = [
    "exp9979-contract",
    "exp9980-acl-cohort-authority",
    "exp9981-pad1024-runtime-determinism",
    "exp9982-victris-upocp-olcp-cpc-shars",
    "exp9983-acl-logits-a",
    "exp9984-acl-logits-b",
    "exp9985-acl-logits-c",
    "exp9986-acl-admission",
    "exp9987-acl-prospective-energy",
    "exp9988-acl-shifted-self-learning",
    "exp9989-acl-decision-audit",
    "exp9990-acl-complete-cost",
    "exp9991-acl-rust-parity",
    "exp9992-capstone",
]
PINNED = {
    "design": "sha256:546dd6ff13604ddd76eb269f05a2640fd81e29fbe57788ccff5dde914e57e6c0",
    "prior": "sha256:b5b52871af5f57c4a90e440498856a79490c5e3d30760373402a1b7b996d38d9",
    "prior_manifest": "sha256:1c0015dc32808c8f5973ab6c23c29e09a5c227c065c59a097a7814e93cce2d6b",
    "queue": "sha256:25ed2e2a23826826ccee6cd2dd22f209f59105b35ebf2ab121dd6549a7eb8ea2",
    "retro": "sha256:154715af08daf29d0e08e6484918c26e8147c3f08cdacdbdc2987c51bb24e52f",
}

SUMMARY_FIELDS = dict(
    pad1024_runtime_summary=9981,
    acl_cohort_and_shards_summary=9980,
    acl_science_summary=9989,
    twelve_benchmark_mycelium_summary=9989,
    shifted_learning_summary=9988,
    acl_cost_summary=9990,
    acl_rust_parity_summary=9991,
    victris_summary=9982,
)


def progress(phase: str) -> None:
    """Flush boundaries so supervision can distinguish active work from a stalled child."""
    print(f"[exp9992] phase={phase}", flush=True)


def model_provenance(value: Json) -> Any:
    """Keep model identity here; the sealed producer retains its invocation claims."""
    reported = value.get("target_model", "unknown_missing_producer")
    return (
        {k: v for k, v in reported.items() if k in ("hf_id", "sha256", "quantization", "name")}
        if isinstance(reported, dict)
        else reported
    )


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
        target_model=model_provenance(value),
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
    """Retain every slot and authenticate 53 generations without executing historical producers."""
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
        or config["seed"] != 9992
        or [t["experiment_id"] for t in tasks] != list(range(9979, 9993))
        or any(type(t["experiment_id"]) is not int for t in tasks)
        or [t["task_id"] for t in tasks] != TASK_IDS
        or [h["generation"] for h in history] != list(range(789, 842))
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
        preserved_v841_anchors=config["anchors"],
    )
    work["work_reference"] = table(raw, "work", work)
    progress("authority_after")
    return work


def science_summaries(values: dict[int, Json], rows: list[Json], raw: Path) -> Json:
    """Keep complete producer measurements hashed; missing operands remain unknown."""
    summaries = {
        name: dict(
            source_experiment=n,
            disposition=rows[n - 9979]["disposition"],
            measurements=table(raw, name, values[n]),
            gate_policy=POLICY,
            target_model=model_provenance(values[n]),
            current_measurement=False,
            scientific_success_inferred=False,
        )
        for name, n in SUMMARY_FIELDS.items()
    }
    summaries["pad1024_runtime_summary"].update(
        intended_L_pad=1024,
        qualification_observed=rows[2]["producer_authenticated"]
        and rows[2]["disposition"] == "passed",
        qualified_runtime_config_pad1024_reference=table(
            raw,
            "qualified_runtime_config_pad1024",
            values[9981].get("qualified_runtime_config_pad1024"),
        ),
        selected_rung_id=values[9981].get("selected_rung_id"),
        oom_count=values[9981].get("oom_count"),
        vram_summary=values[9981].get("vram_summary"),
        cpu_reference_parity_summary=values[9981].get("cpu_reference_parity_summary"),
        producer_invocation_counts_reference=table(
            raw, "upstream_runtime_invocation_counts", values[9981].get("model_invocation_counts")
        ),
        blocker=rows[2]["conductor_blocker"],
        claim_scope="No runtime qualification, determinism, GPU or parity claim without admitted Exp9981 evidence.",
    )
    summaries["acl_cohort_and_shards_summary"].update(
        shards=rows[4:7],
        admission_disposition=rows[7]["disposition"],
        shard_measurements=[table(raw, f"shard_{n}", values[n]) for n in (9983, 9984, 9985)],
        eligibility_blocker=values[9980].get("blocking_reason"),
    )
    synthesis = values[9989].get("twelve_benchmark_mycelium_meta_update", {})
    summaries["twelve_benchmark_mycelium_summary"].update(
        intended_benchmark_count=12,
        intended_total_sealed_test_items=3500,
        intended_mycelium_k=3,
        benchmark_count=synthesis.get("benchmark_count"),
        total_sealed_test_items=synthesis.get("total_sealed_test_items"),
        mycelium_k=synthesis.get("grounded_long_form_synthesis", {}).get("benchmark_count"),
        grounded_long_form_synthesis=synthesis.get("grounded_long_form_synthesis"),
        pooled_random_effects=synthesis.get("pooled_random_effects"),
        synthesis_reference=table(raw, "twelve_benchmark_meta_update", synthesis),
        dependency_caveats=[
            "Descriptive pooling of dependent cohorts; independent replication and sampling assumptions remain open."
        ],
        aggregation_only=True,
        scientific_limitations=synthesis.get("scientific_limitations"),
        claim_scope="Descriptive pooling only; missing ACL audit and synthesis are unknown, not a win. Dependent cohorts and certification assumptions require independent replication.",
    )
    summaries["victris_summary"].update(
        {
            k: values[9982].get(k)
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
