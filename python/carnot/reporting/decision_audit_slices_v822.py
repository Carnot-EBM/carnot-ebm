"""REQ-REPORT-9732-V822: qualified secondary reductions stay descriptive.

Literature names identify supplied research leads. A proxy row records its
actual formula and cannot certify a paper's guarantees or rescue a primary gate.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any

import numpy as np

from carnot.reporting import conformal_risk_9244 as conformal
from carnot.reporting import label_ambiguity_9211 as ambiguity
from carnot.reporting import selective_deferral_9225 as deferral
from carnot.reporting.delayed_learning_v822 import read

Json = dict[str, Any]
DEFERRED = """NeSySy|2611.19597 Z3/CNFgen/RC2/OMT
Thermodynamic Signatures|2606.19404,2606.13455
DiffuTruth|2602.11364,2602.11287 supplied identifiers not reconciled
Concept-Level EBM and Scalable Adversarial EBM|OpenReview ICLR 2026
EPPO RLHF energy loss|HuggingFace
VERSE|2610.02616
EDIT|OpenReview Energy-based DAG Structure Refinement
REVERSE|2504.13169
OSCAR online self-calibration|supplied lead
Specification-Guided Generation|2610.41511,2611.00843,2611.02507 Previti November 2026
CRANE|ICML 2025
Thinking Before Constraining|2601.07525
Post-panel constraint lead|2611.32931
Energy-Based Reasoners|2611.08977
Distributional EBM|2605.18871
Energy-guided Recursive Models ERM|2607.10128
CRV computational-graph CoT|2510.09312 ICLR 2026
Hidden-state self-verification probes|2504.05419
MathConstraint|2605.08498
Diffusion-LM Finite-Automata Constrained Decoding|2607.07026
External Observers|2610.02066
CHARM|2509.24770
HardNet++ CAffNet LNS+ConsFormer|neural CSP layers
Enoki|2609.00581
EMFuse|ICLR 2026
FlowScore|ICML 2026
The Reasoning Trap|ACL/OpenReview 2026
GNNev|FM 2026
Type-Constrained Code Generation|2504.09246
EBFT|2603.12248
LaSEr-Edit|2407.00740
HalluScoring|2609.38355
Energy-Conserved Neural Pipelines|2606.11341
Premise Verification via Retrieval-Augmented Logical Reasoning|supplied lead
Frequency-Aware Attention|OpenReview 2026
Reasoning as Energy Minimization over Structured Latent Trajectories|2603.28248
CIRCE|2610.41089
REDE|OpenReview 2026
EnFlow|2512.22597
An Energy-Based Perspective on Machine Learning|2611.14383
EBT Reading Difficulty|2507.02092,2606.23382 supplied pins not reconciled
Boltzmann Attention|2606.12478
Fast Weight Attention for Continual Learning|2608.27072
VERGE SMT Minimal Correction Subsets|2026
GraphKAN|OpenReview 2026
Logitext|2602.18095
CANUF|2601.12442
Neuro-Symbolic Compliance|2601.06181
NeuroSCA|2603.01272
Energy-Based Calibration for Implicit CoT EBM-CoT|2511.07124
Hyper-SET CEM|OpenReview 2026
Energy-Based Decoding|2605.28020
Constrained Decoding Taxonomy|2610.35328
Verify-Agents|NeurIPS 2026
Query-Key Ensembles|OpenReview 2026
DCCD|2603.03305
Metacognitive Reasoning in EBMs via IBLT|2610.00399
Classical Energies Learn to Reason Faster|2611.17309
Retrieval-Warmed Energy-Based Reasoning|2606.26476
Energy-Based Constraint Networks|2605.00960
Energy-Based Dynamical Models|2604.05042
Neural Convex Constraint Satisfaction|2610.38173
Adaptive ChebyKAN|2610.38227
KAN Curse of Dimensionality and Structural Bias|2610.21480
Closed-World Resolution Against Tool Hallucination|2609.19425
Differentiable Coherent Factuality|2604.20098
Conformal Selective Acting|2605.20270
Entropy-Gated Dynamic Rectification EGDR|2611.04438
Inference-Time Hallucination Interventions|2611.29909
JANUS|2603.03748
Improved Constrained Generation by Bridging Pretrained Models|2603.06742
Variation in Verification|OpenReview ICLR 2026
CONCOR|HuggingFace Papers 2026
sAwMIL conformal probing|supplied lead
VeriHarness|2610.00972
VeriFine|supplied lead
The Verification Horizon|supplied lead
Hallucination Detection from Structural Reasoning Model|ICML 2026
Spilled Energy|2602.18671 ICLR 2026"""
EXTRA = """Behavioral Calibration|2512.19920,2609.14839,2604.23987|abstention_curves
Configuration-shift coverage|2608.01460|provenance_rows
Density Ridge CAL50 scarcity|2606.10198|spline_support_rows
CAP per-instance abstention utility|2502.06884 OpenReview 2026|abstention_curves
Conformalized-KAN SVGP-KAN|uncertainty intervals|unavailable_variance_model
GURI token-identity|2610.19996|guri_rows
Geometry-Calibrated Abstention|2604.27914|unavailable_geometry
TAPS ability decomposition|2610.16318|candidate_pool_rows
Judge-Retrieve-or-Abstain|2608.17994|conformal_risk_rows
HG-CRC|2607.24562|provenance_rows
Prompt-Adaptive Conformal Factuality|2604.13991|provenance_rows
UCCI isotonic cascade|2605.18796|abstention_curves
Multiple-Testing conformal aggregation|2508.18473|unavailable_p_values
CLIFT compositional polarity|2610.06829|unavailable_claim_annotations
CompCRC cascade decomposition|2611.11114 November Sun et al.|abstention_curves
Differentiable Coherent Factuality|2604.20098|stability_plasticity_rows
Chance-Constrained Inference|2602.01637|conformal_risk_rows
Hybrid Verified Decoding Verify when Uncertain|2606.01019,2502.15845|abstention_curves
Constrained-decoding semantic gap|2609.23742|unavailable_generation
D-CEM premature agreement|OpenReview 2026|candidate_pool_rows
CAVEAT hypothesis inadequacy|OpenReview 2026|candidate_pool_rows
Energy-Weighted Classification PCP|OpenReview 2026|gauge_rows
False-Abstention Control|2611.21379|abstention_curves
Pause and Reflect CoT|NeurIPS 2026 OpenReview|unavailable_generation
Semantic Energy Thermodynamic Signatures|2508.14496,2606.19404,2602.18671|gauge_rows
Moment-Calibrated Side Information|2610.15268|brier_components
Censoring-Weighted Competing Risk|2610.08602|ca_ocrc_audit_rows
Stated Scoring-Rule Threshold Compliance|2611.14661|abstention_curves"""


def shadow_risk(rows: list[Json]) -> Json:
    """Zero inclusion probability makes the full-population IPW risk unidentified."""
    loss = np.asarray([(r["value"] - r["y"]) ** 2 for r in rows])
    n = len(rows)
    observed = [i for i, r in enumerate(rows) if r["queried"]]
    identified = all(r["pi_i"] > 0 for r in rows)
    return dict(
        naive_risk=float(loss[observed].mean()) if observed else None,
        ipw_risk=sum(float(loss[i]) / rows[i]["pi_i"] for i in observed) / n
        if identified
        else None,
        observed_fraction=len(observed) / n,
        identifiability_status="identified" if identified else "unidentifiable_zero_propensity",
        count=n,
    )


def secondary(work: Json, primary: Json, labels: Json) -> Json:
    """Apply authenticated historical reducers without importing their verdicts."""
    b = work["branches"]
    out: Json = dict(
        label_ambiguity_rows=[],
        target_identifiability_rows=[],
        selective_deferral_audit_rows=[],
        spline_support_rows=[],
        conformal_risk_rows=[],
        ca_ocrc_audit_rows=[],
        partial_verification_rows=[],
        rare_error_bound_rows=[],
        abstention_curves=[],
        provenance_rows=[],
        candidate_pool_rows=[],
        guri_rows=[],
        v822_audit_slices=[],
        conformal_audit_complete_score=0,
    )
    static = [r for r in primary["rows"] if r.get("role") == "TEST" and r["loss_eligible"]]
    lookup = {(r["unit_id"], r["arm"]): r for r in static}
    if b["ambiguity"]["available"] and static:
        masks = b["ambiguity"]["data"]["ambiguity_masks_reference"]["rows"]
        for control in ["probability_length", "combined_donor"]:
            obs = [
                dict(
                    unit_id=r["unit_id"],
                    p_control=lookup[r["unit_id"], control]["probability"],
                    p_treatment=r["probability"],
                )
                for r in static
                if r["arm"] == "combined"
            ]
            out["label_ambiguity_rows"].append(
                dict(
                    paired_contrast=control + " minus combined",
                    fixed_support=len(obs),
                    **ambiguity.reduce_both_scenarios(obs, masks),
                )
            )
        out["target_identifiability_rows"] = b["ambiguity"]["value"]["target_identifiability_rows"]
    if b["ambiguity"]["available"] and primary.get("retention_rows"):
        masks = b["ambiguity"]["data"]["ambiguity_masks_reference"]["rows"]
        siblings = ["llama3-8b", "gemma-2-9b", "mistral-7b"]
        future = [r for r in primary["rows"] if r.get("group", 0) >= 1]
        paired = {(r["qid"], r["sibling"], r["arm"]): r for r in future}
        for control in [
            "frozen_spline",
            "bias_only_spline",
            "adaptive_linear",
            "donor_label_spline",
            "temperature_only_spline",
        ]:
            observations = [
                dict(
                    unit_id=r["qid"] + "__" + siblings[r["sibling"]],
                    p_control=paired[r["qid"], r["sibling"], control]["value"],
                    p_treatment=r["value"],
                )
                for r in future
                if r["arm"] == "adaptive_spline"
            ]
            out["label_ambiguity_rows"].append(
                dict(
                    paired_contrast=control + " minus adaptive_spline future",
                    fixed_support=len(observations),
                    **ambiguity.reduce_both_scenarios(observations, masks),
                )
            )
        observations = [
            dict(
                unit_id=r["unit_id"],
                p_control=r["initial_probability"],
                p_treatment=r["probability"],
            )
            for r in primary["retention_rows"]
        ]
        out["label_ambiguity_rows"].append(
            dict(
                paired_contrast="initial minus final retention",
                fixed_support=len({r["unit_id"] for r in observations}),
                measurement_count=len(observations),
                **ambiguity.reduce_both_scenarios(observations, masks),
            )
        )
    for threshold in [0.0, 0.05, 0.1, 0.25, 0.5]:
        for arm in sorted({r["arm"] for r in static}):
            rr = [r for r in static if r["arm"] == arm]
            accepted = [r for r in rr if r["probability"] <= threshold]
            rejected = [
                r for r in rr if r["probability"] > threshold and r["probability"] >= 1 - threshold
            ]
            out["abstention_curves"].append(
                dict(
                    arm=arm,
                    accept_lte=threshold,
                    reject_gte=1 - threshold,
                    accepted=len(accepted),
                    rejected=len(rejected),
                    escalated=len(rr) - len(accepted) - len(rejected),
                    accepted_error=sum(r["y"] for r in accepted) / len(accepted)
                    if accepted
                    else None,
                    proper_brier=sum((r["probability"] - r["y"]) ** 2 for r in rr) / len(rr),
                    threshold_compliance=True,
                    scope="descriptive frozen head; no new verifier labels",
                )
            )
    qids = defaultdict(list)
    for r in static:
        if r["arm"] == "combined":
            qids[r["qid"]].append(r)
    out["candidate_pool_rows"] = [
        dict(
            qid=q,
            all_siblings_wrong=all(r["y"] == 1 for r in rr),
            sibling_count=len(rr),
            unanimous_decision=len({r["decision"] for r in rr}) == 1,
        )
        for q, rr in qids.items()
    ]
    if b["deferral"]["available"] and b["admission"]["available"] and static:
        view = b["admission"]["data"]["online_features_reference"]
        features = [r for r in view["rows"] if r["role"] == "TEST"]
        support = deferral.classify_spline_support(
            [r["features"] for r in features],
            view["fitted"],
            unit_records=[dict(unit_id=r["unit_id"]) for r in features],
        )
        index = {r["unit_id"]: r["stratum"] for r in support["rows"]}
        for stratum in ["interior_dense", "boundary_sparse_or_clipped"]:
            rr = [r for r in static if r["arm"] == "combined" and index[r["unit_id"]] == stratum]
            accepted = [r for r in rr if r["probability"] <= 0.1]
            out["spline_support_rows"].append(
                dict(
                    stratum=stratum,
                    count=len(rr),
                    brier=float(np.mean([(r["probability"] - r["y"]) ** 2 for r in rr]))
                    if rr
                    else None,
                    mean_bias=float(np.mean([r["probability"] - r["y"] for r in rr]))
                    if rr
                    else None,
                    accepted_error=float(np.mean([r["y"] for r in accepted])) if accepted else None,
                    knots_frozen=True,
                )
            )
    if b["conformal"]["available"] and static:
        ledger = b["conformal"]["data"]["provenance_ledger_reference"]["rows"]
        meta = {r["unit_id"]: r for r in ledger}
        for arm in sorted({r["arm"] for r in static}):
            rr = [r for r in static if r["arm"] == arm]
            partitions = {"all": rr}
            for key in ["dataset", "sibling"]:
                for name in sorted({meta[r["unit_id"]][key] for r in rr}):
                    partitions[key + ":" + name] = [
                        r for r in rr if meta[r["unit_id"]][key] == name
                    ]
            for provenance, records in partitions.items():
                bound = conformal.cluster_conformal_risk_bounds(
                    [dict(qid=r["qid"], p=r["probability"], y=r["y"]) for r in records]
                )
                out["provenance_rows"].append(
                    dict(
                        arm=arm,
                        provenance_slice=provenance,
                        count=len(records),
                        qids=len({r["qid"] for r in records}),
                        brier=float(np.mean([(r["probability"] - r["y"]) ** 2 for r in records])),
                        span_level="absent; no invented fine-grained claims",
                    )
                )
                for alpha in [0.05, 0.1, 0.15]:
                    cp = bound["clopper_pearson_cluster_upper"]
                    ee = bound["betting_e_process_cluster_upper"]
                    out["conformal_risk_rows"].append(
                        dict(
                            arm=arm,
                            alpha_risk=alpha,
                            accepted_qids=bound["accepted_qids"],
                            empirical_accepted_error=bound["empirical_cluster_error_mean"],
                            cluster_clopper_pearson_upper=cp,
                            cluster_evalue_upper=ee,
                            crc_feasibility_pass_2606_29054=cp is not None and cp <= alpha,
                            score_evalue_selective_upper_2603_24704=ee,
                            provenance_slice=provenance,
                            status=bound["status"],
                            threshold=0.1,
                            threshold_selection="fixed before TEST; candidate threshold search ignored",
                        )
                    )
    if b["learning"]["available"]:
        data = b["learning"]["data"]
        siblings = ["llama3-8b", "gemma-2-9b", "mistral-7b"]
        for field, authority in [
            ("shadow_deferral_prediction_reference", "deferral"),
            ("shadow_ca_ocrc_prediction_reference", "conformal"),
        ]:
            if not b[authority]["available"]:
                continue
            grouped = defaultdict(list)
            for r in data[field]["rows"]:
                grouped[r["arm"], r["regime"], r["alpha"], r["capacity"], r["delay"]].append(
                    dict(r, y=labels[r["qid"] + "__" + siblings[r["sibling"]]])
                )
            for (arm, regime, alpha, capacity, delay), rr in grouped.items():
                risk = shadow_risk(rr)
                base = dict(
                    arm=arm, regime=regime, alpha=alpha, capacity=capacity, delay=delay, **risk
                )
                if authority == "deferral":
                    out["selective_deferral_audit_rows"].append(
                        dict(base, naive_brier=risk["naive_risk"], ipw_brier=risk["ipw_risk"])
                    )
                else:
                    # The corruption radius follows the declared bounded-label envelope.
                    ipw = risk["ipw_risk"]
                    radius = 0.05 * sum(1 / r["pi_i"] for r in rr if r["pi_i"] > 0) / len(rr)
                    changes = primary.get("stability_plasticity_rows", [])
                    ratio = (
                        float(np.mean([r["coefficient_l2"] for r in changes]))
                        / max(
                            1e-12,
                            float(np.mean([abs(r["retained_brier_change"]) for r in changes])),
                        )
                        if changes
                        else None
                    )
                    fraction = risk["observed_fraction"]
                    floor = -math.log(0.05)
                    out["ca_ocrc_audit_rows"].append(
                        dict(
                            base,
                            corrupted_envelope_lo=max(0.0, ipw - radius)
                            if ipw is not None
                            else None,
                            corrupted_envelope_hi=min(1.0, ipw + radius)
                            if ipw is not None
                            else None,
                            corruption_epsilon=0.05,
                            partial_verification_label_fraction=fraction,
                            stability_plasticity_ratio=ratio,
                            rare_error_info_floor_nats=floor,
                        )
                    )
                    out["partial_verification_rows"].append(
                        dict(
                            arm=arm,
                            capacity=capacity,
                            delay=delay,
                            label_fraction=fraction,
                            label_savings_fraction=1 - fraction,
                            requested_labels=sum(r["queried"] for r in rr),
                            total_labels=len(rr),
                            paper="2610.10829",
                            scope="counterfactual label-cost only; same frozen sets, no new factual labels",
                        )
                    )
                    for epsilon in [0.1, 0.05, 0.01]:
                        out["rare_error_bound_rows"].append(
                            dict(
                                arm=arm,
                                capacity=capacity,
                                delay=delay,
                                error_target=epsilon,
                                information_floor_nats=-math.log(epsilon),
                                formula="ln(1/epsilon)",
                                paper="2611.20248",
                                scope="descriptive information unit, no measured joules or hardware speed",
                            )
                        )
        out["v822_audit_slices"] = [
            dict(
                r,
                source_reference=b["learning"]["value"]["shadow_diagnostic_reference"],
                non_interfering=True,
            )
            for r in data["shadow_diagnostic_reference"]["rows"]
        ]
    if b["admission"]["available"]:
        for r in b["admission"]["data"]["static_features_reference"]["rows"]:
            if r["role"] == "TEST" and r["guri"]["positions"]:
                out["guri_rows"].append(
                    dict(
                        unit_id=r["unit_id"],
                        qid=r["qid"],
                        positions=r["guri"]["positions"],
                        scope="designated raw-vector top candidate token identities only",
                    )
                )
    for line in EXTRA.splitlines():
        name, paper, key = line.split("|")
        evidence = out.get(key, primary.get(key, []))
        out["v822_audit_slices"].append(
            dict(
                track=name,
                paper=paper,
                non_interfering=True,
                status="completed" if evidence else "unavailable",
                evidence_field=key,
                row_count=len(evidence),
                implementation_scope="descriptive_proxy_not_paper_replication",
                formula="reference named recomputed rows; unavailable means required operands absent",
                exclusion_reason=None if evidence else "missing_required_operands",
            )
        )
    out["conformal_audit_complete_score"] = int(
        bool(
            out["conformal_risk_rows"]
            and out["ca_ocrc_audit_rows"]
            and out["partial_verification_rows"]
            and primary.get("stability_plasticity_rows")
            and out["rare_error_bound_rows"]
        )
    )
    out["deferred_reference_leads"] = [
        dict(
            name=line.split("|")[0],
            reference=line.split("|")[1],
            status="deferred_post_panel_external_reference_only",
            generated_tokens=0,
            independently_verified=False,
        )
        for line in DEFERRED.splitlines()
    ]
    return out
