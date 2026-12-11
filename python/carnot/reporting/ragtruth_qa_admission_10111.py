"""Admit public RAGTruth QA logits with measured custody and no evaluator access.

Frozen-logit features are diagnostics. Admission establishes numerical integrity;
it does not measure detection accuracy or reproduce trained paper detectors.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any

from coverage import Coverage
import numpy as np

from carnot.reporting.acl_admission_9986 import derive, pool, topk
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.gsmplus_admission_9880 import difference
from carnot.reporting.halueval_admission_9788 import NAMES, blind, publish, ref, require
from carnot.reporting.mmlupro_admission_9957 import ADDITIONS
from carnot.reporting.mmlupro_admission_9957 import features as baseline_features
from carnot.reporting.mmlupro_admission_9957 import semantic, trace_values
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.summ_cohort_authority_9888 import document_hash
from carnot.reporting.tool_admission_9919 import SPILL_ALIGNMENT, validate_features
from carnot.testing.code_importers import code_importers
from carnot.reporting.ragtruth_qa_cohort_authority_10104 import PUBLIC_FIELDS, lexical_coverage

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10111, "exp10111-ragtruth-qa-admission", "2026.12.851"
NAME = "experiment_10111_v851_ragtruth_qa_admission"
POLICY = "current_milestone_only_v1"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v851_ragtruth_qa_admission_10111.py"
SPEC = "openspec/capabilities/v851-ragtruth-qa-admission-10111/spec.md"
OWNED = ["python/carnot/reporting/ragtruth_qa_admission_10111.py", CLI]
MODEL_ID = "unsloth/Qwen3.8-27B-GGUF"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PUBLIC_PIN = "sha256:916ce8c0cfaa91495ca0246bf08aa71fcdcd25584fdb9d1d90f56a1cd2a2be23"
CONFIG_PIN = "sha256:7b0224d7ccf5bb919791a73a3108fc307c1d94e6d3c0228ca39958e9fa013c5e"
PINS = {
    10104: (
        "results/experiment_10104_v851_ragtruth_qa_cohort_authority.json",
        "sha256:5d5e612c8f91308e5eab0645ef6491ec6fea48e612daca87d6ca3f8fdfcc2fc2",
    ),
    10108: (
        "results/experiment_10108_v851_ragtruth_qa_logits_a.json",
        "sha256:f29080e5423fc9b03b45fd642c3579c5635b110b1c276ee0634cfadf709c249a",
    ),
    10109: (
        "results/experiment_10109_v851_ragtruth_qa_logits_b.json",
        "sha256:b2cea26a662fb661542aa1bdc77eb906e9e28f6997e9364f6ebbb9bd0f1d2c1c",
    ),
    10110: (
        "results/experiment_10110_v851_ragtruth_qa_logits_c.json",
        "sha256:6c91bc5c2155c080f34626ae5544d90858f9478d24fd3377be1eb1167758387c",
    ),
}


QA_NAMES = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "ast_importers",
    "owned_pytest",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA_NAMES,
]
VIEW_FIELDS = dict(
    full="admitted_dataset_reference",
    static="static_view_reference",
    online="online_view_reference",
    traces="token_view_reference",
)
POOL_NAMES = ["mean", "std", "p95", "mean_abs", "p95_abs", "last"]
SIGNAL_NAMES = [
    "cgm_grounding",
    "free_energy",
    "top_two_margin",
    "spill",
    "contextual_residual",
    "prefix_drift",
]
CRITICAL_NAMES = [
    "local_log_prob_drop",
    "entropy_surge",
    "topk_margin_collapse",
    "contrastive_energy_spike",
    "windowed_local_gradient_proxy",
    "critical_token_attribution",
]
METHOD = (
    "Frozen-logit diagnostics use no labels or trained detector. "
    "Symmetric CGM uses the smallest shared top-five rival. "
    "Semantic Energy uses vocabulary free energy without semantic clustering. "
    "Spilled Energy uses the same-pass terminal normalizer. "
    "CORTEX uses uniform causal scalar residuals without attention. "
    "GURI uses top-five identity and margin stability. "
    "SHARS uses causal prefix drift. Yamada-Arase uses causal answer predictability. "
    "PACE fits public-input covariance on TRAIN240 only. "
    "CAELUM uses binary answer-probability Jensen-Shannon divergence, mean pass entropy, and geometric mean answer probability. "
    "No semantic ensemble or conformal calibration runs. "
    "Critical-token diagnostics follow https://arxiv.org/abs/2612.12952 in scope only. "
    "They use positive backward changes in NLL, entropy, and contrastive energy, plus positive margin decreases. "
    "The gradient proxy averages absolute NLL and energy changes over five trailing tokens. "
    "The attribution score sums these five nonnegative proxies. First changes are zero. "
    "No recurrent classifier, SHAP, LIME, or detection accuracy is measured. "
    "Rank gaps use four adjacent differences from five ranks, following https://arxiv.org/abs/2612.12950. "
    "Lexical retrieval coverage follows https://arxiv.org/abs/2610.22615 in scope only. "
    "Public word recall does not measure semantic drift or factual support."
)


def progress(message: str) -> None:
    """Flush phase boundaries so long native calls remain observable."""
    print(f"[exp10111] phase={message} timestamp={datetime.now(UTC).isoformat()}", flush=True)


def clock_state(began: float | None = None, started_at: str | None = None) -> Json:
    """Accept the runner-entry clock established before heavy imports."""
    return dict(
        began=time.monotonic() if began is None else began,
        started_at=started_at or datetime.now(UTC).isoformat(),
        boundary=0.0,
        phases={},
    )


def mark(clock: Json, name: str) -> None:
    """Append one closed disjoint span; published spans never change."""
    require(name not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any, clock: Json) -> None:
    """Keep native reductions and subprocess waits visible every 45 seconds."""
    while not stop.wait(45):
        progress(f"heartbeat elapsed_s={time.monotonic() - clock['began']:.1f}")


def read(receipt: Json) -> Any:
    """Reject evaluator paths before hashing, including resolved symlink targets."""
    path = Path(receipt["path"])
    require(
        not any(
            any(word in s.lower() for word in ("label", "vault", "evaluator"))
            for s in (*path.parts, *path.resolve().parts)
        ),
        "private_access_forbidden",
    )
    require(sha256_file(path) == receipt["sha256"], "evidence_hash_drift")
    return (
        np.load(path, mmap_mode="r", allow_pickle=False)
        if path.suffix == ".npy"
        else json.loads(path.read_bytes())
    )


def source(root: Path) -> Json:
    """Bind the sealed public roster to all three collectors without following private receipts."""
    progress("input_authentication_before")
    refs = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: read(r) for n, r in refs.items()}
    for n, artifact in artifacts.items():
        task = (
            "exp10104-ragtruth-qa-cohort-authority"
            if n == 10104
            else f"exp{n}-ragtruth-qa-logits-{'abc'[n - 10108]}"
        )
        require(
            type(artifact["experiment_id"]) is int
            and artifact["experiment_id"] == n
            and artifact["task_id"] == task
            and artifact["milestone"] == MILESTONE,
            "source_identity_drift",
        )
        require(
            artifact["target_model"]["hf_id"] == MODEL_ID
            and artifact["target_model"]["sha256"] == MODEL_HASH,
            "target_model_drift",
        )
    authority = artifacts[10104]
    require(
        authority["evaluator_vault_unopened"] is True
        and authority["prior_exposure_overlap_count"] == 0,
        "authority_drift",
    )
    public_ref = authority["public_roster_reference"]
    require(public_ref["sha256"] == PUBLIC_PIN, "public_pin_drift")
    public = [{k: r[k] for k in PUBLIC_FIELDS} for r in read(public_ref)["rows"]]
    seal = read(authority["role_seal_reference"])
    require(
        seal["public_roster_reference"] == public_ref
        and seal["shard_roster_references"] == authority["shard_roster_references"]
        and seal["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"],
        "seal_drift",
    )
    references = [*refs.values(), public_ref, authority["role_seal_reference"]]
    shards = []
    config = read(artifacts[10108]["work_reference"])["config"]
    require(
        canonical_hash(config) == CONFIG_PIN
        and config["pad_length"] == 1024
        and config["generated_tokens"] == 0
        and config["execution_mode"] == "dual_pass"
        and config["cuda_device_index"] == 1
        and config["reset_method"] == "memory_clear"
        and config["llama_kwargs"]["n_batch"] == config["llama_kwargs"]["n_ubatch"] == 512
        and config["env_vars"]["CUDA_VISIBLE_DEVICES"] == "1",
        "runtime_drift",
    )
    for i, letter in enumerate("abc"):
        progress(f"authenticate_shard_{letter}_before")
        artifact = artifacts[10108 + i]
        mapping = dict(
            work="work_reference",
            features="shard_output_reference",
            raw="raw_npy_manifest_reference",
            traces="token_trace_reference",
            runtime="runtime_reference",
        )
        shard = {key: read(artifact[field]) for key, field in mapping.items()}
        references.extend(artifact[field] for field in mapping.values())
        roster_ref = authority["shard_roster_references"][letter]
        roster = [{k: r[k] for k in PUBLIC_FIELDS} for r in read(roster_ref)["rows"]]
        references.append(roster_ref)
        runtime = shard["runtime"]
        require(
            shard["work"]["roster"] == roster == public[200 * i : 200 * (i + 1)]
            and public_ref in shard["work"]["source_references"]
            and roster_ref in shard["work"]["source_references"]
            and shard["work"]["config"] == config
            and shard["features"]["rows"] == runtime["rows"]
            and shard["raw"]["rows"] == runtime["raw_pairs"]
            and shard["traces"]["rows"] == runtime["token_traces"]
            and runtime["error"] is None
            and artifact["blocker"] is None
            and runtime["label_access_count"]
            == artifact["label_access_count"]
            == artifact["generated_tokens"]
            == 0
            and artifact["shard_spec"]
            == dict(
                slice_start=200 * i,
                slice_end=200 * (i + 1),
                item_count=200,
                collection_forwards=400,
                planned_forwards=402,
                spot_check_forwards=2,
                raw_pair_count=20,
            )
            and artifact["total_live_forwards"] == 402
            and artifact["raw_pair_count"] == 20
            and artifact["checkpoint_resume_max_abs_diff"] == 0.0
            and artifact["spot_check_max_abs_logit_error"] == 0.0
            and runtime["evaluator_vault_opened"] is False
            and shard["work"]["label_access_count"] == 0,
            "shard_binding_drift",
        )
        shards.append(shard)
        progress(f"authenticate_shard_{letter}_after items=200 raw_pairs=20")
    progress("input_authentication_after")
    return dict(
        root=str(root),
        public=public,
        shards=shards,
        config=config,
        source_references=references,
        target_model=dict(
            authority["target_model"],
            role="pinned_upstream_gguf_provenance",
            inference_invoked=False,
            inference_weights_loaded=False,
            weights_loaded_for_inference=False,
        ),
    )


def symmetric_cgm(signals: Json, candidates: Json, tokens: list[int]) -> Json:
    """Choose the smallest shared rival so exchanging passes only changes the sign."""
    result: Json = dict(
        energy_margin_t=[], probability_control_t=[], available_mask=[], rival_token_ids=[]
    )
    for t, answer in enumerate(tokens):
        c, u = candidates["conditional"], candidates["unconditional"]
        shared = sorted((set(c["token_ids"][t]) & set(u["token_ids"][t])) - {answer})
        result["available_mask"].append(bool(shared))
        result["rival_token_ids"].append(shared[0] if shared else None)
        energy = probability = 0.0
        if shared:
            i, j = c["token_ids"][t].index(shared[0]), u["token_ids"][t].index(shared[0])
            ec = -signals["nll_cond_t"][t] - signals["free_energy_cond_t"][t]
            eu = -signals["nll_uncond_t"][t] - signals["free_energy_uncond_t"][t]
            energy = (ec - c["logits"][t][i]) - (eu - u["logits"][t][j])
            probability = (np.exp(-signals["nll_cond_t"][t]) - c["probabilities"][t][i]) - (
                np.exp(-signals["nll_uncond_t"][t]) - u["probabilities"][t][j]
            )
        result["energy_margin_t"].append(float(energy))
        result["probability_control_t"].append(float(probability))
    return result


def critical_tokens(signals: Json) -> Json:
    """Compute causal token proxies without classifier weights or labels."""
    vectors = [
        np.asarray(signals[k], dtype=np.float64)
        for k in ["nll_cond_t", "entropy_cond_t", "top1_top2_margin_cond_t", "delta_E_tok_ctx_t"]
    ]
    require(
        len({v.shape for v in vectors}) == 1
        and all(v.ndim == 1 and len(v) and np.isfinite(v).all() for v in vectors),
        "critical_signal_drift",
    )
    changes = [np.diff(v, prepend=v[0]) for v in vectors]
    nll, entropy, margin, energy = changes
    gradient = np.abs(nll) + np.abs(energy)
    windowed = np.asarray([gradient[max(0, t - 4) : t + 1].mean() for t in range(len(gradient))])
    components = [
        np.maximum(nll, 0),
        np.maximum(entropy, 0),
        np.maximum(-margin, 0),
        np.maximum(energy, 0),
        windowed,
    ]
    return {
        name + "_t": values.tolist()
        for name, values in zip(
            CRITICAL_NAMES, [*components, np.sum(components, axis=0)], strict=True
        )
    }


def enrich(rows: list[Json], traces: list[Json], public: list[Json]) -> Json:
    """Fit public-input shift references on TRAIN only; labels stay outside this process."""
    covariates = np.asarray(
        [
            [
                np.log1p(r["answer_start"]),
                np.log1p(r["answer_start_uncond"]),
                np.log1p(len(r["context"].encode("utf-8"))),
                np.log1p(len(r["answer"].encode("utf-8"))),
                len(set(r["tokens_cond"][: r["answer_start"]])) / r["answer_start"],
            ]
            for r in public
        ],
        dtype=np.float64,
    )
    train = covariates[:240]
    mean = train.mean(axis=0)
    covariance = np.cov(train, rowvar=False, ddof=0) + np.eye(5) * 1e-6
    inverse = np.linalg.inv(covariance)
    diagonal_inverse = np.diag(1 / np.diag(covariance))
    centered = covariates - mean
    relative = np.einsum("ij,jk,ik->i", centered, inverse - diagonal_inverse, centered)
    require(np.isfinite(relative).all(), "pace_nonfinite")
    for i, (row, trace) in enumerate(zip(rows, traces, strict=True)):
        row["input_covariates"] = covariates[i].tolist()
        row["pace_relative_mahalanobis"] = float(relative[i])
        signals, diagnostic = trace, trace["diagnostics"]
        coverage = lexical_coverage(
            public[i]["question"], public[i]["passages"], public[i]["answer"]
        )
        require(coverage == public[i]["lexical_retrieval_coverage"], "retrieval_coverage_drift")
        diagnostic["retrieval_coverage"] = coverage
        for name, score in coverage.items():
            row["features"]["retrieval_" + name] = [score]
        for mode in ["conditional", "unconditional"]:
            gaps = np.asarray(trace[mode + "_rank_gaps_t"], dtype=np.float64)
            for rank in range(4):
                row["features"][mode + "_rank_gap_" + str(rank + 1)] = pool(gaps[:, rank])
        critical = critical_tokens(signals)
        diagnostic["critical_tokens"] = critical
        for name in CRITICAL_NAMES:
            row["features"][name] = pool(np.asarray(critical[name + "_t"], dtype=np.float64))
        predictability = np.exp(-np.asarray(signals["nll_cond_t"], dtype=np.float64))
        diagnostic["yamada_arase_predictability_t"] = predictability.tolist()
        row["features"]["input_predictability"] = pool(predictability)
        unconditional = np.exp(-np.asarray(signals["nll_uncond_t"], dtype=np.float64))
        probabilities = np.clip(np.asarray([predictability, unconditional]), 1e-15, 1 - 1e-15)
        mixture = probabilities.mean(axis=0)
        pass_entropy = -(
            probabilities * np.log(probabilities) + (1 - probabilities) * np.log1p(-probabilities)
        )
        mixture_entropy = -(mixture * np.log(mixture) + (1 - mixture) * np.log1p(-mixture))
        epistemic = np.maximum(mixture_entropy - pass_entropy.mean(axis=0), 0.0)
        aleatoric = (
            np.asarray(signals["entropy_cond_t"], dtype=np.float64)
            + np.asarray(signals["entropy_uncond_t"], dtype=np.float64)
        ) / 2
        matchability = np.sqrt(predictability * unconditional)
        diagnostic["caelum"] = dict(
            epistemic_t=epistemic.tolist(),
            aleatoric_t=aleatoric.tolist(),
            matchability_t=matchability.tolist(),
            fixed_lambda=1.0,
            weight_t=(1 + aleatoric + epistemic).tolist(),
            log_dominance_ratio_t=np.log((epistemic + 1e-12) / (aleatoric + 1e-12)).tolist(),
        )
        for name, values in [
            ("epistemic", epistemic),
            ("aleatoric", aleatoric),
            ("matchability", matchability),
        ]:
            row["features"]["caelum_" + name + "_proxy"] = pool(values)
        paired = symmetric_cgm(signals, trace["top5"], trace["answer_token_ids"])
        diagnostic["cgm"] = paired
        available = np.asarray(paired["available_mask"])
        for field, source_field in [
            ("cgm_energy", "energy_margin_t"),
            ("cgm_probability_control", "probability_control_t"),
        ]:
            values = (
                np.asarray(paired[source_field])[available] if available.any() else np.array([0.0])
            )
            row["features"].pop(field, None)
            row["features"]["symmetric_" + field] = pool(values)
        row["features"]["cgm_semantic_energy"] = row["features"]["symmetric_cgm_energy"]
        row["features"]["cgm_prob_control"] = row["features"]["symmetric_cgm_probability_control"]
    drift = {}
    shifts = {}
    for role in ["TRAIN240", "CAL180", "TEST180"]:
        indices = [i for i, row in enumerate(rows) if row["static_role"] == role]
        values = covariates[indices]
        shifts[role] = dict(
            mean=values.mean(axis=0).tolist(),
            std=values.std(axis=0).tolist(),
            standardized_mean_shift=(
                (values.mean(axis=0) - mean) / np.sqrt(np.diag(covariance))
            ).tolist(),
            relative_mahalanobis_quantiles=np.quantile(
                relative[indices], [0.05, 0.5, 0.95]
            ).tolist(),
        )
        drift[role] = dict(
            terminal_prefix_drift_mean=float(
                np.mean([traces[i]["diagnostics"]["prefix_energy_drift_t"][-1] for i in indices])
            ),
            max_absolute_prefix_drift=float(
                max(
                    abs(v)
                    for i in indices
                    for v in traces[i]["diagnostics"]["prefix_energy_drift_t"]
                )
            ),
        )
    return dict(
        rank_gap_feature_summary=dict(
            reference="https://arxiv.org/abs/2612.12950",
            item_count=len(rows),
            top_k=5,
            gap_count=4,
            token_count=sum(r["answer_token_count"] for r in rows),
            definition="g_r=logp_(r)-logp_(r+1), r=1..4",
            trained_attribution_measured=False,
            pooled_feature_means={
                mode: [
                    float(np.mean([r["features"][mode + "_rank_gap_" + str(k)][0] for r in rows]))
                    for k in range(1, 5)
                ]
                for mode in ["conditional", "unconditional"]
            },
        ),
        retrieval_coverage_feature_summary=dict(
            reference="https://arxiv.org/abs/2610.22615",
            item_count=len(rows),
            label_access_count=0,
            method="Unicode normalized word recall from public passages.",
            factual_support_measured=False,
            split_means={
                role: {
                    key: float(
                        np.mean(
                            [
                                r["features"]["retrieval_" + key][0]
                                for r in rows
                                if r["static_role"] == role
                            ]
                        )
                    )
                    for key in ["question_word_recall", "answer_word_recall"]
                }
                for role in ["TRAIN240", "CAL180", "TEST180"]
            },
        ),
        critical_token_feature_summary=dict(
            reference="https://arxiv.org/abs/2612.12952",
            item_count=len(rows),
            token_count=sum(r["answer_token_count"] for r in rows),
            feature_names=CRITICAL_NAMES,
            window_tokens=5,
            trained_attribution_measured=False,
            label_access_count=0,
            pooled_feature_means={
                name: float(np.mean([r["features"][name][0] for r in rows]))
                for name in CRITICAL_NAMES
            },
        ),
        shars_prefix_drift_summary=drift,
        config_shift_feature_summary=dict(
            reference_role="TRAIN240",
            covariate_names=[
                "log_context_prefix_tokens",
                "log_answer_only_prefix_tokens",
                "log_context_utf8_bytes",
                "log_answer_utf8_bytes",
                "context_prefix_token_diversity",
            ],
            covariance_ridge=1e-6,
            reference_mean=mean.tolist(),
            reference_covariance=covariance.tolist(),
            split_statistics=shifts,
            runtime_configuration_count=1,
            configuration_perturbation_measured=False,
            conformal_coverage_measured=False,
        ),
    )


def stream(rows: list[Json]) -> Json:
    """Balance public answer-length rank strata without opening class labels."""
    ranked = sorted(rows, key=lambda r: (r["answer_token_count"], r["selection_order"]))
    groups = dict(
        zip(["short", "medium", "long"], [ranked[:80], ranked[80:160], ranked[160:]], strict=True)
    )
    blocks: list[Json] = []
    for b in range(8):
        selected = [
            dict(r, answer_length_stratum=g)
            for g, group in groups.items()
            for r in group[10 * b : 10 * (b + 1)]
        ]
        blocks.append(
            dict(
                block_id=b,
                fit_blocks=list(range(b)),
                stratum_counts=dict(Counter(r["answer_length_stratum"] for r in selected)),
                rows=[dict(r, stream_order=30 * b + j) for j, r in enumerate(selected)],
            )
        )
    require(len({r["item_id"] for b in blocks for r in b["rows"]}) == 240, "stream_drift")
    return dict(
        stream_role="STREAM240",
        block_size=30,
        block_count=8,
        label_delay_blocks=1,
        balance_basis="public_answer_length_rank_tertiles",
        class_balance_measured=False,
        blocks=blocks,
    )


def rank_vectors(candidates: Json, signals: Json) -> Json:
    """Compute four adjacent gaps from five descending float64 scores."""
    result: Json = {}
    for mode, short in [("conditional", "cond"), ("unconditional", "uncond")]:
        scores = np.asarray(candidates[mode]["logits"], dtype=np.float64)
        normalizer = np.asarray(signals["free_energy_" + short + "_t"], dtype=np.float64)
        require(scores.shape == (len(normalizer), 5), "rank_gap_shape")
        result[mode + "_top5_log_probs_t"] = (scores + normalizer[:, None]).tolist()
        result[mode + "_rank_gaps_t"] = (scores[:, :-1] - scores[:, 1:]).tolist()
    return result


def raw_check(pair: Json, value: Json, tokens: list[int]) -> float:
    """Rebuild every retained numerical family using independent float64 reducers."""
    c, u = [read(pair[k]) for k in ["conditional", "unconditional"]]
    require(
        c.dtype == u.dtype == np.dtype("float32")
        and c.shape == u.shape
        and c.ndim == 2
        and c.shape[0] == len(tokens) + 1,
        "raw_shape_or_dtype_drift",
    )
    actual = baseline_features(c, u, tokens, "AB")
    maximum = difference(actual, {k: value[k] for k in actual})
    rebuilt = {}
    for mode, raw in [("conditional", c), ("unconditional", u)]:
        z = np.asarray(raw[:-1], dtype=np.float64)
        k = min(10, z.shape[1])
        ids = np.argpartition(z, -k, axis=1)[:, -k:]
        scores = np.take_along_axis(z, ids, axis=1)
        ids = np.take_along_axis(ids, np.lexsort((ids, -scores), axis=1), axis=1)
        scores = np.take_along_axis(z, ids, axis=1)
        rebuilt[mode] = dict(
            token_ids=ids.tolist(),
            logits=scores.tolist(),
            probabilities=np.exp(
                scores + np.asarray(actual["token_potentials"][mode]["M_t"])[:, None]
            ).tolist(),
        )
    maximum = max(maximum, difference(rebuilt, topk(value, 10)))
    gray = value["gray_box_stability"]
    for mode, head in rebuilt.items():
        scores = np.asarray(head["logits"], dtype=np.float64)
        maximum = max(
            maximum,
            difference((scores[:, :1] - scores).tolist(), gray[mode]["topk_margin_from_top1_t"]),
        )
    maximum = max(
        maximum,
        difference(
            [
                len(set(a) & set(b)) / len(set(a) | set(b))
                for a, b in zip(
                    rebuilt["conditional"]["token_ids"],
                    rebuilt["unconditional"]["token_ids"],
                    strict=True,
                )
            ],
            gray["topk_jaccard_t"],
        ),
        difference(
            np.abs(
                np.asarray(actual["semantic_energy"]["conditional"]["top1_top2_margin_t"])
                - np.asarray(actual["semantic_energy"]["unconditional"]["top1_top2_margin_t"])
            ).tolist(),
            gray["top1_top2_margin_abs_delta_t"],
        ),
    )
    candidates = {
        m: {k: [row[:5] for row in v] for k, v in head.items()} for m, head in rebuilt.items()
    }
    expected_signals, signals = trace_values(actual), trace_values(value)
    matrices, diagnostic = derive(expected_signals, candidates, tokens)
    observed, observed_diagnostic = derive(signals, topk(value), tokens)
    maximum = max(
        maximum,
        difference(matrices, observed),
        difference(diagnostic, observed_diagnostic),
        difference(
            symmetric_cgm(expected_signals, candidates, tokens),
            symmetric_cgm(signals, topk(value), tokens),
        ),
    )
    expected_rank = rank_vectors(candidates, expected_signals)
    maximum = max(maximum, difference(expected_rank, {k: value[k] for k in expected_rank}))
    require(maximum <= 1e-12, "raw_recompute_drift")
    return maximum


def admit(work: Json, clock: Json) -> Json:
    """Verify every public identity, byte partition and retained raw pair."""
    public = work["public"]
    blind(public)
    require(
        len(public)
        == len({r["item_id"] for r in public})
        == len({r["context_sha256"] for r in public})
        == len({r["source_id"] for r in public})
        == 600,
        "population_drift",
    )
    require(len(work["shards"]) == 3, "shard_count_drift")
    merged = [r["item_id"] for shard in work["shards"] for r in shard["features"]["rows"]]
    require(
        merged == [r["item_id"] for r in public] and len(set(merged)) == 600, "shard_merge_drift"
    )
    progress("float64_recomputation_before pairs=60")
    rows, traces, recomputed, units = [], [], [], []
    for i, shard in enumerate(work["shards"]):
        progress(f"shard_{i}_alignment_before")
        table, frozen, raw = [shard[k]["rows"] for k in ["features", "traces", "raw"]]
        require(
            len(table) == len(frozen) == 200
            and len(raw) == 20
            and [p["selection_order"] for p in raw] == list(range(200 * i, 200 * (i + 1), 10)),
            "shard_coverage_drift",
        )
        for j, (row, trace) in enumerate(zip(table, frozen, strict=True)):
            require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
            order = 200 * i + j
            identity, tokens, value = public[order], row["token_ids"], row["features"]
            require(
                row["item_id"]
                == trace["item_id"]
                == identity["item_id"]
                == f"ragtruth:{identity['source_row_id']}"
                and row["selection_order"]
                == trace["selection_order"]
                == identity["selection_order"]
                == order
                and identity["context_sha256"] == document_hash(identity["context"])
                and identity["static_role"]
                == ("TRAIN240" if order < 240 else "CAL180" if order < 420 else "TEST180")
                and row["status"] == "completed",
                "identity_drift",
            )
            a, u, n = [
                identity[k] for k in ["answer_start", "answer_start_uncond", "answer_token_count"]
            ]
            require(
                0
                < a
                < a + n
                == len(identity["tokens_cond"])
                == identity["total_tokens_cond"]
                <= 1024
                and 0
                < u
                < u + n
                == len(identity["tokens_uncond"])
                == identity["total_tokens_uncond"]
                <= 1024
                and identity["tokens_cond"][a:]
                == identity["tokens_uncond"][u:]
                == tokens
                == trace["answer_token_ids"]
                and len(tokens) == n,
                "token_identity_drift",
            )
            core = {
                k: v
                for k, v in value.items()
                if k
                in [
                    "localized_contrastive_energy",
                    "probability_length_rich",
                    "raw_energy",
                    "token_potentials",
                    "delta_prm",
                    "pacr",
                    "tail_span",
                    "concor",
                ]
            }
            validate_features(core, n)
            difference(value, value)
            signals = trace_values(value)
            require(
                difference(signals, {k: trace[k] for k in signals}) <= 1e-12
                and topk(value) == topk(trace)
                and trace["gray_box_stability"] == value["gray_box_stability"]
                and trace["offset_basis"] == "half-open UTF-8 answer bytes"
                and trace["contrastive_grounding_gain_t"] == value["concor"]["gain_t"]
                and trace["trace_dtype"] == "float64"
                and trace["spill_alignment"] == SPILL_ALIGNMENT
                and trace["attribution_target"] == "https://arxiv.org/abs/2612.12950"
                and trace["attribution_computed"] is False
                and trace["input_side_predictability"] == value["evidence_alignment"]
                and trace["token_contrastive_energy_t"] == signals["delta_E_tok_ctx_t"]
                and all(
                    trace[mode + "_log_probs_t"] == [-v for v in signals["nll_" + short + "_t"]]
                    and trace[mode + "_entropy_t"] == signals["entropy_" + short + "_t"]
                    and trace[mode + "_top1_top2_margin_t"]
                    == signals["top1_top2_margin_" + short + "_t"]
                    for mode, short in [("conditional", "cond"), ("unconditional", "uncond")]
                ),
                "trace_drift",
            )
            ranks = rank_vectors(topk(value), signals)
            require(
                difference(ranks, {k: value[k] for k in ranks}) <= 1e-12
                and difference(ranks, {k: trace[k] for k in ranks}) <= 1e-12
                and value["rank_gap_top_k"] == trace["rank_gap_top_k"] == 5
                and value["rank_gap_reference"]
                == trace["rank_gap_reference"]
                == "https://arxiv.org/abs/2612.12950"
                and trace["rank_gap_definition"] == "g_r=logp_(r)-logp_(r+1), r=1..4",
                "rank_gap_drift",
            )
            evidence_key = "evidence_alignment"
            evidence = value[evidence_key]
            expected_probability = np.exp(
                -np.asarray(signals["nll_cond_t"], dtype=np.float64)
            ).tolist()
            probability_key = "predictability_t"
            gain_key = "log_predictability_gain_t"
            require(
                difference(evidence[probability_key], expected_probability) <= 1e-12
                and difference(evidence[gain_key], value["concor"]["gain_t"]) <= 1e-12
                and trace[evidence_key] == evidence,
                "predictability_drift",
            )
            offsets, encoded = trace["answer_byte_offsets"], identity["answer"].encode("utf-8")
            require(
                len(offsets) == n
                and all(
                    len(s) == 2
                    and all(type(v) is int for v in s)
                    and s[0] == (offsets[t - 1][1] if t else 0)
                    and s[0] < s[1] <= len(encoded)
                    for t, s in enumerate(offsets)
                )
                and offsets[-1][1] == len(encoded)
                and trace["start_byte"] == [s[0] for s in offsets]
                and trace["end_byte"] == [s[1] for s in offsets],
                "byte_offset_drift",
            )
            if j % 10 == 0:
                pair = raw[j // 10]
                require(
                    pair["item_id"] == row["item_id"] and pair["selection_order"] == order,
                    "raw_identity_drift",
                )
                progress(f"raw_pair_{order}_cold_recompute_before")
                diff = raw_check(pair, value, tokens)
                progress(f"raw_pair_{order}_cold_recompute_after max_abs_recompute_diff={diff}")
                recomputed.append(
                    dict(pair, shard="ABC"[i], max_abs_recompute_diff=diff, status="completed")
                )
                if len(recomputed) % 15 == 0:
                    progress(
                        f"raw_pairs_complete={len(recomputed)}/60 max_abs_recompute_diff={diff}"
                    )
            matrices, diagnostic = derive(signals, topk(value), tokens)
            matrices.update(
                {
                    k: value[k]
                    for k in [
                        "localized_contrastive_energy",
                        "probability_length_rich",
                        "raw_energy",
                        "energy_donor",
                        "legacy_raw_energy",
                        "localized_energy_summary_11",
                    ]
                }
            )
            matrices.update(semantic(signals))
            shared = {
                k: identity[k]
                for k in [
                    "item_id",
                    "selection_order",
                    "static_role",
                    "context_sha256",
                    "source_id",
                    "answer_token_count",
                ]
            }
            rows.append(dict(shared, features=matrices))
            traces.append(
                dict(
                    shared,
                    answer_token_ids=tokens,
                    answer_byte_offsets=offsets,
                    **signals,
                    **ranks,
                    top5=topk(value),
                    diagnostics=diagnostic,
                )
            )
        units.append(
            dict(
                shard="ABC"[i],
                item_count=200,
                raw_npy_pairs_verified=20,
                label_access_count=0,
                status="completed",
            )
        )
        progress(f"shard_{i}_authentication_recompute_features_after")
    progress("shards_verified items=600 unique_item_ids=600 raw_pairs=60")
    progress("float64_recomputation_after pairs=60")
    summaries = enrich(rows, traces, public)
    progress("feature_derivation_after")
    static = dict(
        splits={
            r: dict(rows=[x for x in rows if x["static_role"] == r])
            for r in ["TRAIN240", "CAL180", "TEST180"]
        }
    )
    return dict(
        **summaries,
        rows=rows,
        duplicate_item_id_count=0,
        duplicate_source_id_count=0,
        missing_item_count=0,
        recompute_rows=recomputed,
        shard_rows=units,
        token_trace_verified_count=len(traces),
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in recomputed),
        full=dict(
            rows=rows,
            feature_names=dict(
                **NAMES,
                **ADDITIONS,
                **dict.fromkeys(CRITICAL_NAMES, POOL_NAMES),
                **{
                    mode + "_rank_gap_" + str(rank): POOL_NAMES
                    for mode in ["conditional", "unconditional"]
                    for rank in range(1, 5)
                },
                retrieval_question_word_recall=["recall"],
                retrieval_answer_word_recall=["recall"],
                energy_donor=NAMES["localized_contrastive_energy"],
                legacy_raw_energy=NAMES["raw_energy"],
                localized_energy_summary_11=NAMES["localized_contrastive_energy"][:11],
                cgm_semantic_energy=POOL_NAMES,
                cgm_prob_control=POOL_NAMES,
                energy=[f"{s}_{p}" for s in SIGNAL_NAMES for p in POOL_NAMES],
                probability_control=[
                    f"{s}_{p}"
                    for s in [
                        "cgm_log_probability_gain",
                        "nll",
                        "top_two_probability_margin",
                        "nll_spill_control",
                        "nll_contextual_residual",
                        "nll_prefix_drift",
                    ]
                    for p in POOL_NAMES
                ],
                symmetric_cgm_energy=POOL_NAMES,
                symmetric_cgm_probability_control=POOL_NAMES,
                input_predictability=POOL_NAMES,
                caelum_epistemic_proxy=POOL_NAMES,
                caelum_aleatoric_proxy=POOL_NAMES,
                caelum_matchability_proxy=POOL_NAMES,
            ),
            uncertainty_scope=dict(
                risk_certified=False,
                labels_used=False,
                reference="https://arxiv.org/abs/2611.10738",
                epistemic="Binary answer-probability Jensen-Shannon divergence across two contexts.",
                aleatoric="Mean vocabulary entropy across the two contexts.",
                matchability="Geometric mean answer probability across the two contexts.",
                semantic_ensemble_measured=False,
                conformal_calibration_run=False,
            ),
            methodology=METHOD,
        ),
        static=static,
        online=stream(static["splits"]["TRAIN240"]["rows"]),
        traces=dict(rows=traces, offset_basis="half-open UTF-8 answer bytes"),
    )


def envelope(work: Json, clock: Json) -> Json:
    """Carry explicit identity, model provenance and closed clock spans on views."""
    return dict(
        experiment_id=EXPERIMENT,
        random_seed=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        target_model=work["target_model"],
        MODEL_SPECS=[],
        inference_substrate="cpu_authenticated_frozen_logits_float64_reduction",
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        label_access_count=0,
        evaluator_vault_opened=False,
        evaluator_vault_unopened=True,
        generated_tokens=0,
        runner_identity=dict(
            cli=CLI, pid=os.getpid(), executable=sys.executable, host=platform.node()
        ),
        phase_timing_basis="append-only disjoint monotonic spans since runner entry",
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at_utc=clock["started_at"],
            ended_at_utc=datetime.now(UTC).isoformat(),
            wall_time_s=clock["boundary"],
            started_monotonic_s=clock["began"],
            ended_monotonic_s=clock["began"] + clock["boundary"],
        ),
        task_clock_reference=dict(
            clock="time.monotonic", origin_s=clock["began"], utc_origin=clock["started_at"]
        ),
    )


def serialize_views(work: Json, data: Json, raw: Path, clock: Json) -> None:
    """Hash full, sealed static, streaming and token views after derivation."""
    refs = {}
    for key, field in VIEW_FIELDS.items():
        progress("serialize_" + key + "_before")
        path = raw / (key + ".json")
        value = dict(data[key], **envelope(work, clock))
        atomic_json(path, dict(value, reproducibility_checksum=canonical_hash(value)))
        refs[field] = ref(path)
        progress("serialize_" + key + "_after")
    data["view_references"] = refs
    progress("view_sealing_after")


def qualify(raw: Path, clock: Json | None = None) -> tuple[list[Json], Json]:
    """Run owned gates and all AST-discovered tests importing either owned module."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("ast_importers_before")
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
    checks = [
        dict(
            name="ast_importers", passed=True, observed=consumers, tests=tests, method="python_AST"
        )
    ]
    progress("ast_importers_after")
    py = str(ROOT / ".venv/bin/python")
    commands = [
        (
            "owned_pytest",
            [
                "env",
                "COVERAGE_FILE=" + str(raw / "coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=/dev/null",
                "--include=" + ",".join(OWNED),
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                *tests,
            ],
        ),
        ("ruff", [py, "-m", "ruff", "check", *OWNED, *tests]),
        ("format", [py, "-m", "ruff", "format", "--check", *OWNED, *tests]),
        (
            "mypy",
            [
                py,
                "-m",
                "mypy",
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                "--ignore-missing-imports",
                *OWNED,
            ],
        ),
        ("spec", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    for name, argv in commands:
        progress(name + "_before")
        checks.append(command(name, argv, raw / "logs", 300))
        progress(name + "_after passed=" + str(checks[-1]["passed"]))
    progress("owned_statement_coverage_before")
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
    cov.set_option("report:exclude_lines", [])
    cov.load()
    files: list[Json] = []
    for path in OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), missing=missing, excluded=excluded)
        )
    total = sum(r["statements"] for r in files)
    missing_total = sum(len(r["missing"]) for r in files)
    coverage = dict(
        percent_covered=100 * (total - missing_total) / total if total else 0.0,
        excluded=sum(len(r["excluded"]) for r in files),
        per_file=files,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after percent=" + str(coverage["percent_covered"]))
    return checks, coverage


def verifier_check(report: Json, timed_out: bool, exit_code: int) -> bool:
    """Accept only loaded clean/info reports with explicit zero severe counts."""
    return bool(
        not timed_out
        and report.get("loaded") is True
        and report.get("max_severity", 99) <= 0
        and report.get("warning_count", 1) == report.get("critical_count", 1) == 0
        and all(f.get("severity") == "info" for f in report.get("flags", []))
        and "TAUTOLOGY" not in json.dumps(report.get("flags", [])).upper()
        and exit_code in (0, 1)
    )


def qa(candidate: Path, raw: Path, clock: Json | None = None) -> list[Json]:
    """Run standalone replay, unified adversarial verification and strict row lint."""
    cold = (
        'import os,runpy;os.chdir("/tmp");runpy.run_path('
        + repr(str(ROOT / CLI))
        + ',run_name="__main__")'
    )
    jobs = [
        ("cold_replay", ["-I", "-c", cold, "--verify", str(candidate)]),
        ("verifier_check", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
        ("row_lint", ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)]),
    ]
    checks = []
    for name, argv in jobs:
        progress(name + "_before")
        result = command(
            name,
            ["env", "--unset=PYTHONPATH", str(ROOT / ".venv/bin/python"), "-u", *argv],
            raw,
            300,
        )
        if name == "verifier_check":
            try:
                reports = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())[
                    "reports"
                ]
                for report in reports:
                    for severity in ["warning", "critical"]:
                        report.setdefault(
                            severity + "_count",
                            sum(f.get("severity") == severity for f in report["flags"]),
                        )
                result["verifier_report"] = dict(reports=reports)
                result["passed"] = bool(reports) and all(
                    verifier_check(r, result["timed_out"], result["exit_code"]) for r in reports
                )
            except (OSError, ValueError, KeyError, TypeError):
                result["passed"] = False
        checks.append(result)
        progress(name + "_after passed=" + str(result["passed"]))
        if clock is not None and name in ("cold_replay", "row_lint"):
            mark(clock, "cold_replay" if name == "cold_replay" else "artifact_gates")
    return checks


def health_run(raw: Path) -> Json:
    """Run repository health once after gates; retain failures without a gate vote."""
    began = time.monotonic()
    receipts = []
    for name, argv, timeout in [
        (
            "historical_e2e",
            [
                str(ROOT / ".venv/bin/pytest"),
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            120,
        ),
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 180),
    ]:
        progress(name + "_before")
        receipts.append(
            command(name, argv, raw, min(timeout, max(1, 300 - (time.monotonic() - began))))
        )
        progress(name + "_after")
    failures = [
        line
        for receipt in receipts
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    return dict(
        ran=[r["argv"] for r in receipts],
        receipts=receipts,
        passed=[r["name"] for r in receipts if r["passed"]],
        failed=[r["name"] for r in receipts if not r["passed"]],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        failure_details=failures,
        wall_time_s=sum(r["wall_time_s"] for r in receipts),
        cap_s=300,
        affects_gate=False,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Only completed current-milestone checks affect admission readiness."""
    return int(
        len(data.get("rows", [])) == data.get("token_trace_verified_count") == 600
        and len(data.get("recompute_rows", [])) == 60
        and data.get("max_abs_recompute_diff", float("inf")) <= 1e-12
        and len(checks) == len(REQUIRED)
        and {r["name"] for r in checks} == set(REQUIRED)
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
    )


def claims(work: Json, data: Json, checks: list[Json], coverage: Json) -> Json:
    """Rebuild the exact task identity and numerical headline values during replay."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    return dict(
        experiment_id=EXPERIMENT,
        random_seed=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v851_ragtruth_qa_admission",
        ragtruth_qa_admission_ready_score=score,
        admitted_item_count=len(data["rows"]),
        duplicate_item_id_count=data["duplicate_item_id_count"],
        duplicate_source_id_count=data["duplicate_source_id_count"],
        missing_item_count=data["missing_item_count"],
        unique_source_count=len({r["source_id"] for r in data["rows"]}),
        recomputed_raw_pair_count=len(data["recompute_rows"]),
        raw_npy_pairs_recomputed=len(data["recompute_rows"]),
        cold_recompute_max_abs_error=data["max_abs_recompute_diff"],
        cold_recompute_pair_count=len(data["recompute_rows"]),
        cold_recompute_max_abs_diff=data["max_abs_recompute_diff"],
        rank_gap_feature_summary=data["rank_gap_feature_summary"],
        retrieval_coverage_feature_summary=data["retrieval_coverage_feature_summary"],
        critical_token_feature_summary=data["critical_token_feature_summary"],
        raw_pair_count=len(data["recompute_rows"]),
        verified_raw_pair_count=len(data["recompute_rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        label_access_count=0,
        target_model=work["target_model"],
        MODEL_SPECS=[],
        inference_substrate="cpu_authenticated_frozen_logits_float64_reduction",
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        generated_tokens=0,
        scientific_efficacy_measured=False,
        evaluator_vault_unopened=True,
        evaluator_vault_opened=False,
        nan_count=0,
        inf_count=0,
        shars_prefix_drift_summary=data["shars_prefix_drift_summary"],
        config_shift_feature_summary=data["config_shift_feature_summary"],
        split_counts={k: len(v["rows"]) for k, v in data["static"]["splits"].items()},
        rows=data["recompute_rows"] + data["shard_rows"],
        per_unit_rows=data["recompute_rows"] + data["shard_rows"],
        qualified_runtime_config_pad1024=work["config"],
        methodology=METHOD,
    )


def code_references() -> list[Json]:
    """Bind owned code and directly reused numerical definitions to publication."""
    return [
        ref(ROOT / p)
        for p in [
            *OWNED,
            TEST,
            SPEC,
            "python/carnot/reporting/acl_admission_9986.py",
            "python/carnot/reporting/ragtruth_qa_cohort_authority_10104.py",
            "python/carnot/reporting/mmlupro_admission_9957.py",
            "python/carnot/reporting/tool_admission_9919.py",
            "python/carnot/reporting/gsmplus_admission_9880.py",
            "python/carnot/reporting/summ_admission_9893.py",
            "python/carnot/reporting/halueval_admission_9788.py",
            "python/carnot/reporting/current_work_receipt.py",
            "python/carnot/testing/code_importers.py",
        ]
    ]


def build(
    work: Json,
    data: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    raw: Path,
    date: str,
    clock: Json,
) -> Json:
    """Prepare a sealed artifact with immutable spans and explicit task timestamps."""
    return dict(
        envelope(work, clock),
        **{
            k: v
            for k, v in claims(work, data, checks, coverage).items()
            if k not in envelope(work, clock)
        },
        run_date=date,
        duration_s=clock["boundary"],
        source_root=work["root"],
        source_references=work["source_references"],
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        code_references=code_references(),
        run_id=raw.name,
        task_classification="synthesis_only",
        **data["view_references"],
    )


def replay(path: Path) -> Json:
    """Rebuild numerical evidence and views rather than trusting rehashed totals."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for receipt in value["code_references"]:
            require(sha256_file(Path(receipt["path"])) == receipt["sha256"], "code_hash_drift")
        work = source(Path(value["source_root"]))
        require(value["source_references"] == work["source_references"], "source_reference_drift")
        data = admit(work, clock_state())
        for key, field in VIEW_FIELDS.items():
            sidecar = read(value[field])
            require({k: sidecar[k] for k in data[key]} == data[key], "view_drift")
            require(
                sidecar["target_model"] == work["target_model"]
                and sidecar["label_access_count"] == 0
                and sidecar["experiment_id"] == EXPERIMENT
                and sidecar["task_id"] == TASK
                and sidecar["milestone"] == MILESTONE
                and sidecar["gate_policy"] == POLICY
                and all(
                    value["phase_timings_s"].get(k) == v
                    for k, v in sidecar["phase_timings_s"].items()
                ),
                "view_provenance_drift",
            )
        expected = claims(
            work, data, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        require(
            type(value["random_seed"]) is int
            and type(value["experiment_id"]) is int
            and all(value.get(k) == v for k, v in expected.items())
            and value["health_run"]["affects_gate"] is False,
            "aggregate_drift",
        )
        boundary = 0.0
        for span in sorted(value["phase_timings_s"].values(), key=lambda s: s["start_s"]):
            require(
                span["start_s"] == boundary
                and span["end_s"] >= boundary
                and span["duration_s"] == span["end_s"] - boundary,
                "phase_drift",
            )
            boundary = span["end_s"]
        require(
            boundary == value["duration_s"]
            and value["task_clock_reference"]["clock"] == "time.monotonic"
            and bool(value["task_timestamps"]["started_at_utc"]),
            "clock_drift",
        )
        return dict(passed=True, admitted_item_count=600, raw_pair_count=60, label_access_count=0)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    """Measure, qualify, check bounded health once, then atomically publish."""
    clock = clock if clock is not None else clock_state()
    progress("runner_start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261211", choices=["20261211"])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", "--replay", "--cold-replay", type=Path)
    args = parser.parse_args(argv)
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop, clock), daemon=True)
    thread.start()
    try:
        if args.verify:
            outcome = replay(args.verify)
            print(json.dumps(outcome), flush=True)
            return int(not outcome["passed"])
        mark(clock, "launch")
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        progress("public_authentication_before")
        work = source(ROOT)
        mark(clock, "input_load")
        progress("raw_recompute_before")
        data = admit(work, clock)
        require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
        serialize_views(work, data, raw, clock)
        mark(clock, "compute")
        progress("owned_qualification_before")
        checks, coverage = qualify(raw / "checks", clock)
        mark(clock, "owned_gates")
        candidate = raw / "candidate.json"
        health: Json = dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        )
        for stage in ["preflight", "qualified"]:
            progress(stage + "_before")
            publish(candidate, build(work, data, checks, coverage, health, raw, args.date, clock))
            checks[:] = [r for r in checks if r["name"] not in QA_NAMES] + qa(
                candidate, raw / "qa" / stage, clock if stage == "qualified" else None
            )
            progress(stage + "_after")
        progress("health_run_before")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        progress("publication_before")
        mark(clock, "publication")
        value = build(work, data, checks, coverage, health, raw, args.date, clock)
        require(value["ragtruth_qa_admission_ready_score"] == 1, "owned_gate_failed")
        require(time.monotonic() - clock["began"] < 4800, "publication_safety_timeout")
        require(len(json.dumps(value).encode("utf-8")) < 10_000_000, "primary_size_limit")
        publish(args.output, value)
        progress(
            f"FINAL {value['honest_verdict']} items={value['admitted_item_count']} raw_pairs={value['raw_pair_count']} labels=0 coverage={coverage['percent_covered']}"
        )
        return 0
    finally:
        stop.set()
        thread.join()
