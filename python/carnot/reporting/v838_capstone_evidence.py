"""Authenticate V838 evidence and preserve upstream scientific boundaries without rerunning it."""

from pathlib import Path
from typing import Any

from carnot.reporting.v836_capstone import ManifestCache, ref, resolve, table

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
MILESTONE, POLICY = "2026.12.838", "current_milestone_only_v1"
NAME = "experiment_9938_v838_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v838_capstone_9938.py"
CONFIG = "openspec/change-proposals/v838-capstone-inputs.json"
OWNED = [
    "python/carnot/reporting/v838_capstone_evidence.py",
    "python/carnot/reporting/v838_capstone.py",
    CLI,
]
CONFIG_PIN: str | None = "sha256:8fd9484b779f069446876595994d0c5a3d7b1ea9826da5e78283d92c2493cf13"
TASK_IDS = [
    "exp9926-contract",
    "exp9927-nlifever-cohort-authority",
    "exp9928-victris-hgcrc-csa-cfgshift",
    "exp9929-nlifever-logits-a",
    "exp9930-nlifever-logits-b",
    "exp9931-nlifever-logits-c",
    "exp9932-nlifever-admission",
    "exp9933-nlifever-prospective-energy",
    "exp9934-nlifever-shifted-self-learning",
    "exp9935-nlifever-decision-audit",
    "exp9936-nlifever-complete-cost",
    "exp9937-nlifever-rust-parity",
    "exp9938-capstone",
]
PINNED = {
    "prior": "sha256:d17b88ce89727c53afcd244de3fa47e08f7b73ad400a63c8479f57d49108c887",
    "contracts.design": "sha256:5e6afe8a2a4fb174805b921d564f5d13ed24f56eb4d3f6c7a6ef8a240cd2d5ca",
    "contracts.queue": "sha256:18156e04471178c04f2c326c96ce18d29eff809f564bdc369f21eab3385e9c4e",
    "historical_module": "sha256:80792d39d2a0d069f87c8dd14d86dfdcd8a793c5c344ce57cb2b49179bb03c6c",
}
SUMMARY_FIELDS = dict(
    nlifever_cohort_and_shards_summary=9927,
    nlifever_science_summary=9935,
    shifted_learning_summary=9934,
    nlifever_cost_summary=9936,
    nlifever_rust_parity_summary=9937,
    victris_summary=9928,
)


def progress(phase: str) -> None:
    """Flush phase boundaries while expensive child output is retained in receipts."""
    print(f"[exp9938] phase={phase}", flush=True)


def outcome(task: Json, cache: ManifestCache) -> tuple[Json, Json]:
    """Authenticate each present slot before allowing its identity or claims into the reduction."""
    number, reference = task["experiment_id"], task["reference"]
    value: Json = {}
    issues: list[str] = []
    disposition = "missing"
    try:
        if reference["sha256"] is None:
            if Path(reference["path"]).exists():
                raise ValueError("missing_input_appeared")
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
        else value.get("verdict_class"),
        honest_verdict=value.get("honest_verdict"),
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
    progress("v838_authority_before")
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
        or config["seed"] != 9938
        or [t["experiment_id"] for t in tasks] != list(range(9926, 9939))
        or any(type(t["experiment_id"]) is not int for t in tasks)
        or [t["task_id"] for t in tasks] != TASK_IDS
        or [h["generation"] for h in history] != list(range(789, 838))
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
            progress(f"v838_lineage_{index}_of_{len(sources)}")
    rows, values = [], {}
    for task in tasks[:-1]:
        progress(f"v838_outcome_{task['experiment_id']}_before")
        row, value = outcome(task, cache)
        rows.append(row)
        values[task["experiment_id"]] = value
        progress(f"v838_outcome_{task['experiment_id']}_after")
    summaries = science_summaries(values, rows, raw, issues)
    sources.extend(
        t["reference"]
        for t in tasks[:-1]
        if t["reference"]["sha256"] and not rows[t["experiment_id"] - 9926]["identity_issues"]
    )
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
        preserved_v837_reference=config["prior"],
        preserved_v837_design_reference=config["contracts"]["design"],
        preserved_v837_queue_reference=config["contracts"]["queue"],
        historical_lineage_count=len(history),
    )
    work["work_reference"] = table(raw, "work", work)
    progress("v838_authority_after")
    return work


def science_summaries(
    values: dict[int, Json], rows: list[Json], raw: Path, issues: list[Json]
) -> Json:
    """Retain complete evidence in sidecars while exposing the claims and limits needed to plan V839."""
    summaries = {
        name: dict(
            source_experiment=n,
            disposition=rows[n - 9926]["disposition"],
            measurements=table(raw, name, values[n]),
            gate_policy=POLICY,
            current_measurement=False,
            scientific_success_inferred=False,
            reported_science_operands={k: v for k, v in values[n].items() if k.endswith("_score")},
            producer_flags=rows[n - 9926]["producer_flags"],
        )
        for name, n in SUMMARY_FIELDS.items()
    }
    audit = values[9935]
    science = summaries["nlifever_science_summary"]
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
        "transfer_9source_metrics",
        "paired_bootstrap_contrasts",
        "online_bootstrap_contrasts",
        "cross_regime_extrinsic_vs_contradiction_transfer_contrast",
        "physics_enriched_secondary_contrast",
        "pure_cal240_primary_first_fst_cp_test300",
        "pure_cal240_dscp_test300",
        "pure_cal240_hgcrc_test300",
        "pure_cal240_csa_test300",
        "pure_cal240_eclosure_test300",
        "lane_a_certification_test300",
    ):
        science[key] = table(raw, key, audit.get(key, {}))
    science.update(
        dataset="NLI-FEVER extrinsic grounding",
        sampling_assumptions_established=False,
        source_regime_count=9,
        transfer_head_count=10,
        cross_regime_sources={"summ": "V835 Summ", "fever": "V831 FEVER"},
        calibration_alpha=0.10,
        calibration_claim_scope="Pure-CAL240 Primary-First FST-CP, DS-CP, HGCRC, CSA and e-Closure have distinct risk/FDR targets; selected-cohort exchangeability is unestablished",
    )
    assets = []
    for n in (9927, 9929, 9930, 9931):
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
    summaries["nlifever_cohort_and_shards_summary"].update(
        authenticated_assets=assets, source_experiments=[9927, 9929, 9930, 9931], shards=rows[3:6]
    )
    online = values[9934]
    summaries["shifted_learning_summary"].update(
        source="V835 Summ and V831 FEVER warm starts",
        target="NLI-FEVER",
        claim_scope="TAUTOLOGY-clean shifted self-learning; no efficacy inferred from readiness",
        kan_cl_evidence=table(raw, "kan_cl", online.get("kan_cl_regularization_summary", {})),
        warm_start_comparison=table(
            raw, "warm_start_comparison", online.get("warm_start_comparison", {})
        ),
        exit73_recovery=table(raw, "exit73_recovery", online.get("exit73_recovery_summary", {})),
        label_access_audit=table(raw, "label_access_audit", online.get("label_access_audit", {})),
    )
    cost = values[9936]
    summaries["nlifever_cost_summary"].update(
        prep_reuse_ab_summary=table(raw, "shared_prep_ab", cost.get("prep_reuse_ab_summary", {})),
        native_service_summary={
            k: cost.get(k)
            for k in (
                "native_decision_parity_rate",
                "native_max_abs_prob_diff",
                "all_prep_tensors_equal",
                "prep_reuse_max_abs_diff",
                "process_count",
                "total_live_forwards",
            )
        },
        timings_affect_gate=False,
        claim_scope="Producer disqualification remains binding; shared-prep A/B is descriptive, not a randomized speed or hardware efficacy result",
    )
    summaries["nlifever_rust_parity_summary"].update(
        {
            k: values[9937].get(k)
            for k in (
                "rust_unsafe_blocks_count",
                "decision_agreement_rate",
                "max_abs_prob_diff_all_heads",
                "head_count",
                "item_count",
            )
        }
    )
    summaries["nlifever_rust_parity_summary"]["claim_scope"] = (
        "Numerical/decision parity only; no efficacy or hardware acceleration inferred"
    )
    summaries["victris_summary"].update(
        {
            k: values[9928].get(k)
            for k in (
                "heldout_matches_played",
                "arena_strength_established",
                "external_reply_budget_ms",
                "external_1000ms_budget_passed",
            )
        }
    )
    summaries["victris_summary"]["version"] = "v39 HGCRC/CSA/CFG-shift"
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
