"""Authenticate V839 evidence and preserve upstream scientific boundaries without rerunning it."""

from pathlib import Path
from typing import Any

from carnot.reporting.v836_capstone import ManifestCache, ref, resolve, table

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
MILESTONE, POLICY = "2026.12.839", "current_milestone_only_v1"
NAME = "experiment_9951_v839_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v839_capstone_9951.py"
CONFIG = "openspec/change-proposals/v839-capstone-inputs.json"
OWNED = [
    "python/carnot/reporting/v839_capstone_evidence.py",
    "python/carnot/reporting/v839_capstone.py",
    CLI,
]
CONFIG_PIN: str | None = "sha256:7054275eef5cba5c177d7d56bb28e65459c722556f8c39f96c4ca9b237dc2ec7"
TASK_IDS = [
    "exp9939-contract",
    "exp9940-mmlupro-cohort-authority",
    "exp9941-victris-clift-crc-routing",
    "exp9942-mmlupro-logits-a",
    "exp9943-mmlupro-logits-b",
    "exp9944-mmlupro-logits-c",
    "exp9945-mmlupro-admission",
    "exp9946-mmlupro-prospective-energy",
    "exp9947-mmlupro-shifted-self-learning",
    "exp9948-mmlupro-decision-audit",
    "exp9949-mmlupro-complete-cost",
    "exp9950-mmlupro-rust-parity",
    "exp9951-capstone",
]
PINNED = {
    "prior": "sha256:612e134b758f9b10e944a8d019b7dd7d5ac729ca73570757148ac08282b7f119",
    "contracts.design": "sha256:4075fda5b8759a9101de6e6fb73bca0052cf17ef45aeb4188e1d09e2e8fd2e32",
    "contracts.queue": "sha256:a7c50ac8e5672f7845815f1350f30af92d3ccf3c791ba7b88b3abe094513ce58",
    "historical_module": "sha256:80792d39d2a0d069f87c8dd14d86dfdcd8a793c5c344ce57cb2b49179bb03c6c",
}
SUMMARY_FIELDS = dict(
    mmlupro_cohort_and_shards_summary=9940,
    mmlupro_science_summary=9948,
    shifted_learning_summary=9947,
    mmlupro_cost_summary=9949,
    mmlupro_rust_parity_summary=9950,
    victris_summary=9941,
)


def progress(phase: str) -> None:
    """Flush phase boundaries while expensive child output is retained in receipts."""
    print(f"[exp9951] phase={phase}", flush=True)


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
    progress("v839_authority_before")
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
        or config["seed"] != 9951
        or [t["experiment_id"] for t in tasks] != list(range(9939, 9952))
        or any(type(t["experiment_id"]) is not int for t in tasks)
        or [t["task_id"] for t in tasks] != TASK_IDS
        or [h["generation"] for h in history] != list(range(789, 839))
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
            progress(f"v839_lineage_{index}_of_{len(sources)}")
    rows, values = [], {}
    for task in tasks[:-1]:
        progress(f"v839_outcome_{task['experiment_id']}_before")
        row, value = outcome(task, cache)
        rows.append(row)
        values[task["experiment_id"]] = value
        progress(f"v839_outcome_{task['experiment_id']}_after")
    summaries = science_summaries(values, rows, raw, issues)
    sources.extend(
        t["reference"]
        for t in tasks[:-1]
        if t["reference"]["sha256"] and not rows[t["experiment_id"] - 9939]["identity_issues"]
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
        preserved_v838_reference=config["prior"],
        preserved_v838_design_reference=config["contracts"]["design"],
        preserved_v838_queue_reference=config["contracts"]["queue"],
        historical_lineage_count=len(history),
    )
    work["work_reference"] = table(raw, "work", work)
    progress("v839_authority_after")
    return work


def science_summaries(
    values: dict[int, Json], rows: list[Json], raw: Path, issues: list[Json]
) -> Json:
    """Keep missing science unknown and retain full producer evidence for later audits."""
    summaries = {
        name: dict(
            source_experiment=n,
            disposition=rows[n - 9939]["disposition"],
            measurements=table(raw, name, values[n]),
            gate_policy=POLICY,
            current_measurement=False,
            scientific_success_inferred=False,
            reported_science_operands={k: v for k, v in values[n].items() if k.endswith("_score")},
            producer_flags=rows[n - 9939]["producer_flags"],
        )
        for name, n in SUMMARY_FIELDS.items()
    }
    audit = values[9948]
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
        "cross_domain_reasoning_vs_factual_transfer_contrast",
        "domain_slices",
        "pure_cal240_primary_first_fst_cp_test300",
        "clift_summary",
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
    assets = []
    for n in (9940, 9942, 9943, 9944):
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
            if isinstance(reference := values[n].get(key), dict):
                try:
                    resolve(reference)
                    assets.append(reference)
                except (OSError, ValueError) as error:
                    issues.append(dict(reference=reference, error=str(error)))
    summaries["mmlupro_cohort_and_shards_summary"].update(
        authenticated_assets=assets,
        source_experiments=[9940, 9942, 9943, 9944],
        shards=rows[3:6],
        zero_gpu_audit_ready=all(r["disposition"] == "passed" for r in rows[3:6]),
        admission_disposition=rows[6]["disposition"],
    )
    online = values[9947]
    summaries["shifted_learning_summary"].update(
        source="V833 PRMBench and V838 NLI-FEVER warm starts",
        target="MMLU-Pro",
        claim_scope="TAUTOLOGY-clean cross-domain reasoning-versus-factual shifts; no learning efficacy inferred from readiness or absent evidence",
        kan_cl_evidence=table(raw, "kan_cl", online.get("kan_cl_regularization_summary", {})),
        warm_start_comparison=table(
            raw, "warm_start_comparison", online.get("warm_start_comparison", {})
        ),
        exit73_recovery=table(raw, "exit73_recovery", online.get("exit73_recovery_summary", {})),
        label_access_audit=table(raw, "label_access_audit", online.get("label_access_audit", {})),
    )
    cost = values[9949]
    summaries["mmlupro_cost_summary"].update(
        prep_reuse_ab_summary=table(raw, "shared_prep_ab", cost.get("prep_reuse_ab_summary", {})),
        timings_affect_gate=False,
        claim_scope="Unavailable service/adaptation inventory cannot establish cost or hardware efficacy; shared-prep A/B timing remains descriptive",
    )
    summaries["mmlupro_rust_parity_summary"].update(
        {
            k: values[9950].get(k)
            for k in (
                "rust_unsafe_blocks_count",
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
            k: values[9941].get(k)
            for k in (
                "heldout_matches_played",
                "arena_strength_established",
                "external_reply_budget_ms",
                "external_1000ms_budget_passed",
            )
        }
    )
    summaries["victris_summary"]["version"] = "v40 CLIFT/CRC routing"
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
