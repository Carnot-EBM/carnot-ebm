"""Admit public CodeAgent logits with measured custody and no evaluator access.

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

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 10039, "exp10039-codeagent-admission", "2026.12.846"
NAME = "experiment_10039_v846_codeagent_admission"
POLICY = "current_milestone_only_v1"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v846_codeagent_admission_10039.py"
SPEC = "openspec/capabilities/v846-codeagent-admission-10039/spec.md"
OWNED = ["python/carnot/reporting/codeagent_admission_10039.py", CLI]
MODEL_ID = "unsloth/Qwen3.8-27B-GGUF"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PUBLIC_PIN = "sha256:469b5cf061665543a00cfdffe6fd97f5320258b19461427f69cd8109c5552a84"
CONFIG_PIN = "sha256:f9a9b7d1e9d870bf9b917339d4e480640e86847a5ac769bd45818768b1cfa713"
PINS = {
    10034: (
        "results/experiment_10034_v846_codeagent_cohort_authority.json",
        "sha256:6bf942cf4b03f02503bc93e31e71aac36c7b858cc0751554b420231bf4b11abb",
    ),
    10036: (
        "results/experiment_10036_v846_codeagent_logits_a.json",
        "sha256:ca19eb821828666003e9871123301aa0787ff164a6e3fbfb288ebf3744507a58",
    ),
    10037: (
        "results/experiment_10037_v846_codeagent_logits_b.json",
        "sha256:2f896369dfff15a982474aa608d696496f838f037267014ea24aa5bd9231fbd1",
    ),
    10038: (
        "results/experiment_10038_v846_codeagent_logits_c.json",
        "sha256:c2bc06b344a6ba420cfa7d40e71e7272d271007815fc22e9336657ed0f4fce23",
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
    full="admitted_features_reference",
    static="split_views_reference",
    online="stream_view_reference",
    traces="admitted_token_traces_reference",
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
METHOD = (
    "Label-free frozen-logit diagnostics only. CGM grounding is answer-logit gain versus "
    "log-probability gain, with shared-top5-rival pairwise CGM on available positions. "
    "Semantic Energy is vocabulary free energy and top-two margin without semantic clustering. "
    "Spilled Energy includes the same-pass terminal normalizer. CORTEX is a uniform causal "
    "scalar residual without attention. Dispersion is population vocabulary-energy std, "
    "not an attention-Laplacian Fes descriptor. Prefix accumulation is inspired by SHARS / "
    "Streaming Long-CoT; no rejection sampling, reasoning generation or efficacy evaluation. "
    "GURI-inspired top-five identity/margin diagnostics use no trained representation. "
    "Yamada-Arase (2608.15804) uses causal predictability here, not a trained masked encoder. "
    "PACE relative Mahalanobis uses TRAIN180 public-input covariance versus its diagonal baseline. "
    "Configuration shift (2608.01460) is descriptive split sensitivity at one fixed runtime, "
    "not a configuration perturbation experiment or a conformal coverage measurement. "
    "STREAM180 balances public answer-length rank tertiles; labels remain unopened."
)


def progress(message: str) -> None:
    """Flush phase boundaries so long native calls remain observable."""
    print("[exp10039] " + message, flush=True)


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
    """Follow pinned public evidence only; evaluator references remain opaque."""
    progress("input_authentication_before")
    refs = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: read(r) for n, r in refs.items()}
    for n, a in artifacts.items():
        task = (
            "exp10034-codeagent-cohort-authority"
            if n == 10034
            else f"exp{n}-codeagent-logits-{'abc'[n - 10036]}"
        )
        require(
            type(a["experiment_id"]) is int
            and a["experiment_id"] == n
            and a["task_id"] == task
            and a["milestone"] == MILESTONE,
            "source_identity_drift",
        )
        require(
            a["target_model"]["hf_id"] == MODEL_ID and a["target_model"]["sha256"] == MODEL_HASH,
            "target_model_drift",
        )
    authority = artifacts[10034]
    require(
        authority["evaluator_vault_unopened"] is True
        and authority["prior_exposure_overlap_count"] == 0,
        "authority_drift",
    )
    public_ref = authority["public_roster_reference"]
    require(public_ref["sha256"] == PUBLIC_PIN, "public_pin_drift")
    public = read(public_ref)["rows"]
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
    config = artifacts[10036]["qualified_runtime_config_pad1024"]
    require(
        canonical_hash(config) == CONFIG_PIN
        and config["pad_length"] == 1024
        and config["generated_tokens"] == 0
        and config["execution_mode"] == "dual_pass"
        and config["cuda_device_index"] == 1,
        "runtime_drift",
    )
    shards = []
    for i, letter in enumerate("abc"):
        progress(f"authenticate_shard_{letter}_before")
        a = artifacts[10036 + i]
        mapping = dict(
            work="work_reference",
            features="shard_features_reference",
            raw="raw_pairs_manifest_reference",
            traces="token_traces_reference",
            runtime="runtime_reference",
        )
        shard = {k: read(a[f]) for k, f in mapping.items()}
        references.extend(a[f] for f in mapping.values())
        roster_ref = authority["shard_roster_references"][letter]
        roster = read(roster_ref)["rows"]
        references.append(roster_ref)
        rt = shard["runtime"]
        require(
            shard["work"]["roster"] == roster == public[170 * i : 170 * (i + 1)]
            and public_ref in shard["work"]["source_references"]
            and shard["work"]["config"] == a["qualified_runtime_config_pad1024"] == config
            and shard["features"]["rows"] == rt["rows"]
            and shard["raw"]["rows"] == rt["raw_pairs"]
            and shard["traces"]["rows"] == rt["token_traces"]
            and rt["error"] is None
            and rt["label_access_count"] == a["label_access_count"] == a["generated_tokens"] == 0
            and a["shard_spec"]
            == dict(
                shard_id=letter.upper(),
                slice_start=170 * i,
                slice_end=170 * (i + 1),
                slice_range=f"{170 * i}:{170 * (i + 1)}",
            )
            and a["collection_forward_count"] == 340
            and a["item_count"] == 170
            and a["raw_pair_count"] == 17
            and a["measurement_error"] is None
            and a["spot_check_max_abs_logit_error"] == 0.0,
            "shard_binding_drift",
        )
        shards.append(shard)
        progress(f"authenticate_shard_{letter}_after items=170 raw_pairs=17")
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


def enrich(rows: list[Json], traces: list[Json], public: list[Json]) -> Json:
    """Fit public-input shift references on TRAIN only; labels stay outside this process."""
    covariates = np.asarray(
        [
            [
                np.log1p(r["answer_start"]),
                np.log1p(r["answer_start_uncond"]),
                np.log1p(len(r["context"].encode("utf-8"))),
                np.log1p(len(r["question"].encode("utf-8"))),
                len(set(r["tokens_cond"][: r["answer_start"]])) / r["answer_start"],
            ]
            for r in public
        ],
        dtype=np.float64,
    )
    train = covariates[:180]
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
        predictability = np.exp(-np.asarray(signals["nll_cond_t"], dtype=np.float64))
        diagnostic["yamada_arase_predictability_t"] = predictability.tolist()
        row["features"]["input_predictability"] = pool(predictability)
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
    for role in ["TRAIN180", "CAL150", "TEST180"]:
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
        shars_prefix_drift_summary=drift,
        config_shift_feature_summary=dict(
            reference_role="TRAIN180",
            covariate_names=[
                "log_context_prefix_tokens",
                "log_question_prefix_tokens",
                "log_context_utf8_bytes",
                "log_question_utf8_bytes",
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
        zip(["short", "medium", "long"], [ranked[:60], ranked[60:120], ranked[120:]], strict=True)
    )
    blocks: list[Json] = []
    for b in range(6):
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
    require(len({r["item_id"] for b in blocks for r in b["rows"]}) == 180, "stream_drift")
    return dict(
        stream_role="STREAM180",
        block_size=30,
        block_count=6,
        label_delay_blocks=1,
        balance_basis="public_answer_length_rank_tertiles",
        class_balance_measured=False,
        blocks=blocks,
    )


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
        == 510,
        "population_drift",
    )
    progress("shard_merge_before")
    require(len(work["shards"]) == 3, "shard_count_drift")
    merged = [r["item_id"] for shard in work["shards"] for r in shard["features"]["rows"]]
    require(
        merged == [r["item_id"] for r in public] and len(set(merged)) == 510, "shard_merge_drift"
    )
    progress("shard_merge_after items=510 duplicates=0")
    progress("float64_recomputation_before pairs=51")
    progress("feature_derivation_before")
    rows, traces, recomputed, units = [], [], [], []
    for i, shard in enumerate(work["shards"]):
        progress(f"shard_{i}_alignment_before")
        table, frozen, raw = [shard[k]["rows"] for k in ["features", "traces", "raw"]]
        require(
            len(table) == len(frozen) == 170
            and len(raw) == 17
            and [p["selection_order"] for p in raw] == list(range(170 * i, 170 * (i + 1), 10)),
            "shard_coverage_drift",
        )
        for j, (row, trace) in enumerate(zip(table, frozen, strict=True)):
            require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
            order = 170 * i + j
            identity, tokens, value = public[order], row["token_ids"], row["features"]
            require(
                row["item_id"]
                == trace["item_id"]
                == identity["item_id"]
                == f"lettucedetect-code-agent:{identity['source_split']}:{identity['source_row_id']}"
                and row["selection_order"]
                == trace["selection_order"]
                == identity["selection_order"]
                == order
                and identity["context_sha256"] == document_hash(identity["context"])
                and identity["static_role"]
                == ("TRAIN180" if order < 180 else "CAL150" if order < 330 else "TEST180")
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
                and trace["trace_dtype"] == "float64"
                and trace["spill_alignment"] == SPILL_ALIGNMENT
                and trace["contrastive_grounding_gain_t"] == value["concor"]["gain_t"],
                "trace_drift",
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
                diff = raw_check(pair, value, tokens)
                recomputed.append(
                    dict(pair, shard="ABC"[i], max_abs_recompute_diff=diff, status="completed")
                )
                if len(recomputed) % 5 == 0:
                    progress(
                        f"raw_pairs_complete={len(recomputed)}/51 max_abs_recompute_diff={diff}"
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
                    top5=topk(value),
                    diagnostics=diagnostic,
                )
            )
        units.append(
            dict(
                shard="ABC"[i],
                item_count=170,
                raw_npy_pairs_verified=17,
                label_access_count=0,
                status="completed",
            )
        )
        progress(f"shard_{i}_authentication_recompute_features_after")
    progress("shards_verified items=510 unique_item_ids=510 raw_pairs=51")
    progress("float64_recomputation_after pairs=51")
    summaries = enrich(rows, traces, public)
    progress("feature_derivation_after")
    static = dict(
        splits={
            r: dict(rows=[x for x in rows if x["static_role"] == r])
            for r in ["TRAIN180", "CAL150", "TEST180"]
        }
    )
    return dict(
        **summaries,
        rows=rows,
        recompute_rows=recomputed,
        shard_rows=units,
        token_trace_verified_count=len(traces),
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in recomputed),
        full=dict(
            rows=rows,
            feature_names=dict(
                **NAMES,
                **ADDITIONS,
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
            ),
            methodology=METHOD,
        ),
        static=static,
        online=stream(static["splits"]["TRAIN180"]["rows"]),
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
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        label_access_count=0,
        evaluator_vault_opened=False,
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
        atomic_json(path, dict(data[key], **envelope(work, clock)))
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
        ("repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], 480),
    ]:
        progress(name + "_before")
        receipts.append(command(name, argv, raw, timeout))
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
        affects_gate=False,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Only completed current-milestone checks affect admission readiness."""
    return int(
        len(data.get("rows", [])) == data.get("token_trace_verified_count") == 510
        and len(data.get("recompute_rows", [])) == 51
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
        honest_verdict="complete_" + verdict + "_v846_codeagent_admission",
        codeagent_admission_ready_score=score,
        item_count=len(data["rows"]),
        token_trace_count=data["token_trace_verified_count"],
        raw_pair_recompute_count=len(data["recompute_rows"]),
        cold_recompute_max_abs_diff=data["max_abs_recompute_diff"],
        raw_pair_count=len(data["recompute_rows"]),
        verified_raw_pair_count=len(data["recompute_rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        label_access_count=0,
        target_model=work["target_model"],
        MODEL_SPECS=[],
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
            "python/carnot/reporting/wiki_admission_10011.py",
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
        return dict(passed=True, admitted_item_count=510, raw_pair_count=51, label_access_count=0)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    """Measure, qualify, check bounded health once, then atomically publish."""
    clock = clock if clock is not None else clock_state()
    progress("runner_start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261210", choices=["20261210"])
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", "--replay", type=Path)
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
        require(value["codeagent_admission_ready_score"] == 1, "owned_gate_failed")
        require(time.monotonic() - clock["began"] < 4800, "publication_safety_timeout")
        publish(args.output, value)
        progress(
            f"FINAL {value['honest_verdict']} items={value['item_count']} raw_pairs={value['raw_pair_count']} labels=0 coverage={coverage['percent_covered']}"
        )
        return 0
    finally:
        stop.set()
        thread.join()
