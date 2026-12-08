"""Authenticate V840 evidence and preserve upstream scientific boundaries without rerunning it."""

from pathlib import Path
from typing import Any

from carnot.reporting.v836_capstone import ManifestCache, ref, resolve, table

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
MILESTONE, POLICY = "2026.12.840", "current_milestone_only_v1"
NAME = "experiment_9964_v840_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v840_capstone_9964.py"
CONFIG = "openspec/change-proposals/v840-capstone-inputs.json"
OWNED = [
    "python/carnot/reporting/v840_capstone_evidence.py",
    "python/carnot/reporting/v840_capstone.py",
    CLI,
]
CONFIG_PIN: str | None = "sha256:1b559d392ca2440222e63b457d2c64e802e7be738ccc472a63467bb8668ff05c"
TASK_IDS = [
    "exp9952-contract",
    "exp9953-victris-monotone-corrupted-ocp",
    "exp9954-mmlupro-logits-a",
    "exp9955-mmlupro-logits-b",
    "exp9956-mmlupro-logits-c",
    "exp9957-mmlupro-admission",
    "exp9958-mmlupro-prospective-energy",
    "exp9959-mmlupro-shifted-self-learning",
    "exp9960-mmlupro-decision-audit",
    "exp9961-mmlupro-complete-cost",
    "exp9962-mmlupro-rust-parity",
    "exp9963-eleven-benchmark-regime-synthesis",
    "exp9964-capstone",
]
PINNED = {
    "prior": "sha256:d46ab3a7ab955ae576c49b93f13ed38666169b4c2d3d1034c628dc17af4caed0",
    "prior_manifest": "sha256:7054275eef5cba5c177d7d56bb28e65459c722556f8c39f96c4ca9b237dc2ec7",
    "contract_manifest": "sha256:546ef7ce74b1ac951585b037c34183744e8a113c6e136b2f75ca3251d158e996",
    "historical_module": "sha256:80792d39d2a0d069f87c8dd14d86dfdcd8a793c5c344ce57cb2b49179bb03c6c",
}
SUMMARY_FIELDS = dict(
    mmlupro_cohort_and_shards_summary=9952,
    eleven_benchmark_synthesis_summary=9963,
    mmlupro_science_summary=9960,
    shifted_learning_summary=9959,
    mmlupro_cost_summary=9961,
    mmlupro_rust_parity_summary=9962,
    victris_summary=9953,
)


def progress(phase: str) -> None:
    """Flush phase boundaries while expensive child output is retained in receipts."""
    print(f"[exp9964] phase={phase}", flush=True)


def outcome(task: Json, cache: ManifestCache) -> tuple[Json, Json]:
    """Authenticate each present slot before allowing its identity or claims into the reduction."""
    number, reference = task["experiment_id"], task["reference"]
    value: Json = {}
    issues: list[str] = []
    disposition = "missing"
    diagnostic: Json = {}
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
            gates = value.get("gate_check_summary", [])
            gate_failed = (
                gates.get("complete") is False
                if isinstance(gates, dict)
                else any(
                    isinstance(check, dict) and check.get("passed") is False for check in gates
                )
            )
            issues = [
                key
                for key, expected in dict(
                    experiment_id=number,
                    task_id=task["task_id"],
                    milestone=MILESTONE,
                    gate_policy=POLICY,
                ).items()
                if type(value.get(key)) is not type(expected) or value.get(key) != expected
            ]
            reported = value.get("verdict_class")
            blocked = (
                value.get("status") == "blocked"
                or value.get("flagged_adversarial") is True
                or str(value.get("honest_verdict", "")).startswith("blocked_")
                or gate_failed
            )
            disposition = (
                "disqualified"
                if issues
                or reported == "disqualified"
                or value.get("flagged_adversarial") is True
                or value.get("corrigendum_pending") is True
                else "blocked"
                if blocked
                else {
                    "positive": "passed",
                    "null": "null",
                    "blocked": "blocked",
                    "partial": "blocked",
                    "disqualified": "disqualified",
                }.get(str(reported), "disqualified")
            )
    except (OSError, ValueError, KeyError, TypeError) as error:
        issues.append("authentication: " + str(error))
        disposition = "disqualified"
    row = dict(
        experiment_id=number,
        task_id=task["task_id"],
        milestone=MILESTONE,
        reference=reference,
        reported_experiment_id=value.get("experiment_id"),
        reported_task_id=value.get("task_id"),
        reported_milestone=value.get("milestone"),
        reported_verdict_class=value.get("verdict_class"),
        verdict_class="blocked"
        if value.get("verdict_class") == "partial"
        else value.get("verdict_class", "blocked"),
        honest_verdict=value.get("honest_verdict", "blocked_missing_producer"),
        producer_authenticated=bool(value) and not issues,
        producer_present=reference["sha256"] is not None,
        identity_basis="producer" if value else "contract_slot_only_no_producer_identity",
        diagnostic_reference=task.get("diagnostic_reference"),
        conductor_blocker=diagnostic,
        identity_issues=issues,
        disposition=disposition,
        readiness={k: v for k, v in value.items() if k.endswith("_score")},
        gate_policy=POLICY,
        blocked_diagnostic={
            k: value[k]
            for k in (
                "blocked_reason",
                "failed_upstream",
                "failed_field",
                "flagged_adversarial",
                "flagged_adversarial_provenance",
                "corrigendum_pending",
            )
            if k in value
        },
        producer_flags_checked=True,
        producer_flags={
            k: value.get(k)
            for k in (
                "flagged_adversarial",
                "flagged_adversarial_provenance",
                "corrigendum_pending",
            )
        },
        reported_gate_policy=value.get("gate_policy"),
        scientific_success_inferred=False,
    )
    return row, value


def inspect(config_path: Path, raw: Path, *, cache: ManifestCache | None = None) -> Json:
    """Retain all thirteen slots even when producers are absent, blocked or scientifically null."""
    progress("v840_authority_before")
    cache = cache or ManifestCache()
    config_ref = ref(config_path)
    if CONFIG_PIN is not None and config_ref["sha256"] != CONFIG_PIN:
        raise ValueError("manifest_drift")
    config = cache.read(config_ref)
    cache.read(config_ref)
    tasks, history = config["tasks"], config["history"]
    if (
        config["milestone"] != MILESTONE
        or config["gate_policy"] != POLICY
        or config["seed"] != 9964
        or [t["experiment_id"] for t in tasks] != list(range(9952, 9965))
        or any(type(t["experiment_id"]) is not int for t in tasks)
        or [t["task_id"] for t in tasks] != TASK_IDS
        or [h["generation"] for h in history] != list(range(789, 840))
    ):
        raise ValueError("contract_drift")
    for key, expected in PINNED.items():
        reference = config
        for part in key.split("."):
            reference = reference[part]
        if reference["sha256"] != expected:
            raise ValueError("anchor_drift: " + key)
    sources = [
        config_ref,
        config["prior"],
        config["prior_manifest"],
        config["contract_manifest"],
        config["historical_module"],
        *config["contracts"].values(),
    ]
    sources.extend(r for h in history for r in h["sources"].values())
    issues = []
    for index, reference in enumerate(sources):
        try:
            resolve(reference)
        except (OSError, ValueError) as error:
            issues.append(dict(reference=reference, error=str(error)))
        if index % 20 == 0:
            progress(f"v840_lineage_{index}_of_{len(sources)}")
    rows, values = [], {}
    for task in tasks[:-1]:
        progress(f"v840_outcome_{task['experiment_id']}_before")
        row, value = outcome(task, cache)
        rows.append(row)
        values[task["experiment_id"]] = value
        progress(f"v840_outcome_{task['experiment_id']}_after")
    summaries = science_summaries(values, rows, raw, issues)
    sources.extend(
        t["reference"]
        for t in tasks[:-1]
        if t["reference"]["sha256"] and not rows[t["experiment_id"] - 9952]["identity_issues"]
    )
    sources.extend(t["diagnostic_reference"] for t in tasks[:-1] if t.get("diagnostic_reference"))
    sources.extend(ref(ROOT / name) for name in [*OWNED, TEST])
    sidecars = dict(lineage=table(raw, "lineage", history), sources=table(raw, "sources", sources))
    work = dict(
        config_reference=config_ref,
        raw=str(raw.absolute()),
        outcomes=rows,
        summaries=summaries,
        sidecars=sidecars,
        authentication_issues=issues,
        identity_issues=[
            dict(experiment_id=r["experiment_id"], issues=r["identity_issues"])
            for r in rows
            if r["identity_issues"]
        ],
        preserved_v839_reference=config["prior"],
        preserved_v839_design_reference=config["contracts"]["design"],
        preserved_v839_queue_reference=config["contracts"]["queue"],
        historical_lineage_count=len(history),
    )
    work["work_reference"] = table(raw, "work", work)
    progress("v840_authority_after")
    return work


def science_summaries(
    values: dict[int, Json], rows: list[Json], raw: Path, issues: list[Json]
) -> Json:
    """Keep missing science unknown and retain full producer evidence for later audits."""
    summaries = {
        name: dict(
            source_experiment=n,
            disposition=rows[n - 9952]["disposition"],
            measurements=table(raw, name, values[n]),
            gate_policy=POLICY,
            current_measurement=False,
            scientific_success_inferred=False,
            reported_science_operands={k: v for k, v in values[n].items() if k.endswith("_score")},
            producer_flags=rows[n - 9952]["producer_flags"],
        )
        for name, n in SUMMARY_FIELDS.items()
    }
    audit = values[9960]
    science = summaries["mmlupro_science_summary"]
    science.update(
        {
            k: audit.get(k)
            for k in (
                "independent_generalization_score",
                "prospective_energy_increment_score",
                "shifted_learning_signal_score",
                "pure_cal_primary_fst_certified_alpha01_score",
                "scientific_limitations",
            )
        }
    )
    for key in (
        "evidence_length_tertile_slices",
        "transfer_10source_metrics",
        "paired_bootstrap_contrasts",
        "online_bootstrap_contrasts",
        "reasoning_vs_factual_transfer_contrast",
        "per_domain_slices_8",
        "pure_cal240_primary_first_fst_cp_test300",
        "pure_cal240_clift_test300",
        "touckan_summary",
        "pure_cal240_dscp_test300",
        "pure_cal240_hgcrc_test300",
        "pure_cal240_csa_test300",
        "pure_cal240_eclosure_test300",
    ):
        science[key] = table(raw, key, audit.get(key, {}))
    science.update(
        dataset="TIGER-Lab/MMLU-Pro expert domains",
        sampling_assumptions_established=False,
        source_regime_count=10,
        domains=[
            "law",
            "economics",
            "health",
            "psychology",
            "biology",
            "history",
            "philosophy",
            "business",
        ],
        calibration_alpha=0.10,
        claim_scope="Unavailable audits are unknown. FST-CP, DS-CP, HGCRC, CSA, CLIFT and e-Closure have distinct risk targets; selected-cohort exchangeability is unestablished.",
    )
    synthesis = values[9963]
    summaries["eleven_benchmark_synthesis_summary"].update(
        benchmark_count=synthesis.get("benchmark_count"),
        total_sealed_test_items=synthesis.get("total_sealed_test_items"),
        scientific_limitations=synthesis.get("scientific_limitations"),
        aggregation_only=True,
        claim_scope="Descriptive eleven-benchmark synthesis; no population transfer, independent replication or target certificate inferred",
        **{
            key: table(raw, key, synthesis.get(key))
            for key in (
                "pooled_random_effects_summary",
                "mycelium_regime_stratification",
                "leave_one_benchmark_out_summary",
                "transfer_matrix_summary",
                "online_learning_regime_summary",
                "conformal_certification_regime_summary",
            )
        },
    )
    assets = []
    if cohort_ref := values[9952].get("retained_exp9940_reference"):
        try:
            values[9940] = ManifestCache().read(cohort_ref)
            assets.append(cohort_ref)
        except (OSError, ValueError) as error:
            issues.append(dict(reference=cohort_ref, error=str(error)))
    for n in (9940, 9952, 9954, 9955, 9956):
        for key in (
            "public_roster_reference",
            "role_seal_reference",
            "shard_A_reference",
            "shard_B_reference",
            "shard_C_reference",
            "shard_features_reference",
            "raw_pairs_manifest_reference",
            "token_traces_reference",
        ):
            if isinstance(reference := values.get(n, {}).get(key), dict):
                try:
                    resolve(reference)
                    assets.append(reference)
                except (OSError, ValueError) as error:
                    issues.append(dict(reference=reference, error=str(error)))
    summaries["mmlupro_cohort_and_shards_summary"].update(
        authenticated_assets=assets,
        source_experiments=[9940, 9954, 9955, 9956],
        shards=rows[2:5],
        zero_gpu_audit_ready=all(r["disposition"] == "passed" for r in rows[2:5]),
        admission_disposition=rows[5]["disposition"],
    )
    online = values[9959]
    summaries["shifted_learning_summary"].update(
        source="V833 PRMBench and V838 NLI-FEVER warm starts",
        target="MMLU-Pro",
        claim_scope="TAUTOLOGY-clean cross-domain reasoning-versus-factual shifts; no learning efficacy inferred from readiness or absent evidence",
        kan_cl_evidence=table(raw, "kan_cl", online.get("kan_cl_summary", {})),
        warm_start_comparison=table(
            raw, "warm_start_comparison", online.get("warm_start_comparison_summary", {})
        ),
        exit73_recovery=table(raw, "exit73_recovery", online.get("exit73_recovery_summary", {})),
        label_access_audit=table(raw, "label_access_audit", online.get("label_access_audit", {})),
    )
    cost = values[9961]
    summaries["mmlupro_cost_summary"].update(
        prep_reuse_ab_summary=table(raw, "shared_prep_ab", cost.get("prep_reuse_ab_summary", {})),
        timings_affect_gate=False,
        claim_scope="Unavailable service/adaptation inventory cannot establish cost or hardware efficacy; shared-prep A/B timing remains descriptive",
    )
    summaries["mmlupro_rust_parity_summary"].update(
        {
            k: values[9962].get(k)
            for k in (
                "unsafe_block_count",
                "decision_agreement_rate",
                "max_abs_prob_diff_all_heads",
                "head_count",
                "item_count",
            )
        }
    )
    summaries["mmlupro_rust_parity_summary"]["claim_scope"] = (
        "Require qualified zero-unsafe numerical/decision parity; no efficacy or hardware acceleration inferred"
    )
    summaries["victris_summary"].update(
        {
            k: values[9953].get(k)
            for k in (
                "heldout_matches_played",
                "arena_strength_established",
                "external_reply_budget_ms",
                "external_1000ms_budget_passed",
            )
        }
    )
    summaries["victris_summary"]["version"] = "v41 monotone multi-alpha and corrupted-feedback OCP"
    return summaries


def authenticate_tree(value: Any) -> None:
    """Authenticate nested sidecar receipts without importing historical code or trusting filenames."""
    if isinstance(value, dict):
        if value.get("sha256") and "path" in value:
            resolve(value)
        else:
            for child in value.values():
                authenticate_tree(child)
    elif isinstance(value, list):
        for child in value:
            authenticate_tree(child)
