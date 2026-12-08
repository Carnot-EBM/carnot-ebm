"""Admit public ACL logits with measured custody and no evaluator access.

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

from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file
from carnot.reporting.gsmplus_admission_9880 import difference
from carnot.reporting.halueval_admission_9788 import blind, publish, ref, require
from carnot.reporting.mmlupro_admission_9957 import features as baseline_features
from carnot.reporting.mmlupro_admission_9957 import trace_values
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.summ_cohort_authority_9888 import document_hash
from carnot.reporting.tool_admission_9919 import SPILL_ALIGNMENT, validate_features
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT, TASK, MILESTONE = 9986, "exp9986-acl-admission", "2026.12.842"
NAME = "experiment_9986_v842_acl_admission"
POLICY = "current_milestone_only_v1"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v842_acl_admission_9986.py"
SPEC = "openspec/capabilities/v842-acl-admission-9986/spec.md"
OWNED = ["python/carnot/reporting/acl_admission_9986.py", CLI]
MODEL_ID = "unsloth/Qwen3.8-27B-GGUF"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PUBLIC_PIN = "sha256:99451b9a99341f0bf64214997207731f2d8e2cdc60840c1cba44c08bb4c4278f"
CONFIG_PIN = "sha256:f9a9b7d1e9d870bf9b917339d4e480640e86847a5ac769bd45818768b1cfa713"
PINS = {
    9980: (
        "results/experiment_9980_v842_acl_cohort_authority.json",
        "sha256:c6db9adff9d610e544fb20891fd3cc6cb377acd26e90e9408169bd93a8cc757f",
    ),
    9983: (
        "results/experiment_9983_v842_acl_logits_a.json",
        "sha256:2d6c9e7d36bc98f5916e222686e402e550ce07cb5590666828c33f28eda3f91d",
    ),
    9984: (
        "results/experiment_9984_v842_acl_logits_b.json",
        "sha256:656648649a40441d7b5d63d4634f136a8ff3c9d7120dcdd6d16359b330c3048f",
    ),
    9985: (
        "results/experiment_9985_v842_acl_logits_c.json",
        "sha256:6e2d6ca9b091012163189a3f7467c0a279a5c3fbad2d2ba04dcce01cc7798b7e",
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
    online="online_stream_view_reference",
    traces="token_trace_view_reference",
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
    "STREAM300 balances public answer-length rank tertiles, not evaluator classes."
)


def progress(message: str) -> None:
    """Flush phase boundaries so long native calls remain observable."""
    print("[exp9986] " + message, flush=True)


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
            "label" in s.lower() or "vault" in s.lower()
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
    """Follow only a fixed whitelist of authenticated public receipts."""
    refs = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: read(r) for n, r in refs.items()}
    for n, a in artifacts.items():
        task = (
            "exp9980-acl-cohort-authority" if n == 9980 else f"exp{n}-acl-logits-{'abc'[n - 9983]}"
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
    authority = artifacts[9980]
    public_ref = authority["public_roster_reference"]
    require(public_ref["sha256"] == PUBLIC_PIN, "public_pin_drift")
    public = read(public_ref)["rows"]
    seal = read(authority["role_seal_reference"])
    require(
        seal["public_roster_reference"] == public_ref
        and seal["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"]
        and authority["prior_exposure_overlap_count"] == 0,
        "seal_drift",
    )
    references = [*refs.values(), public_ref, authority["role_seal_reference"]]
    config = artifacts[9983]["qualified_runtime_config_pad1024"]
    require(
        canonical_hash(config) == CONFIG_PIN
        and config["pad_length"] == 1024
        and config["generated_tokens"] == 0
        and config["execution_mode"] == "dual_pass",
        "runtime_drift",
    )
    shards = []
    for i in range(3):
        progress(f"authenticate_shard_{i}_before")
        a = artifacts[9983 + i]
        mapping = dict(
            work="work_reference",
            features="shard_features_reference",
            raw="raw_npy_manifest_reference",
            traces="token_traces_reference",
            runtime="runtime_reference",
        )
        s = {k: read(a[f]) for k, f in mapping.items()}
        references.extend(a[f] for f in mapping.values())
        rt = s["runtime"]
        require(
            s["work"]["roster"] == public[280 * i : 280 * (i + 1)]
            and public_ref in s["work"]["source_references"]
            and s["work"]["config"] == a["qualified_runtime_config_pad1024"] == config
            and s["features"]["rows"] == rt["rows"]
            and s["raw"]["rows"] == rt["raw_pairs"]
            and s["traces"]["rows"] == rt["token_traces"]
            and rt["error"] is None
            and rt["label_access_count"] == a["label_access_count"] == a["generated_tokens"] == 0
            and a["item_count"] == 280
            and a["raw_npy_pair_count"] == 28
            and a["measurement_error"] is None
            and a["spot_check_max_abs_logit_error"] == 0.0,
            "shard_binding_drift",
        )
        shards.append(s)
        progress(f"authenticate_shard_{i}_after")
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


def topk(value: Json, k: int = 5) -> Json:
    """Normalize both frozen schemas using a shared top-five budget."""
    old = "gray_box_stability" in value
    source_value = value["gray_box_stability" if old else "topk"]
    names = (
        ["topk_token_ids_t", "topk_logits_t", "topk_probabilities_t"]
        if old
        else ["token_ids", "logits", "probabilities"]
    )
    return {
        mode: {
            key: [row[:k] for row in source_value[mode][name]]
            for key, name in zip(["token_ids", "logits", "probabilities"], names, strict=True)
        }
        for mode in ["conditional", "unconditional"]
    }


def residual(values: Any) -> Any:
    """Subtract the uniform preceding-token mean, with zero first predecessor."""
    previous = np.concatenate(([0.0], np.cumsum(values[:-1], dtype=np.float64)))
    return values - previous / np.maximum(1, np.arange(len(values)))


def pool(values: Any) -> list[float]:
    """Use the same six pooling operators for every energy and probability head."""
    return [
        float(v)
        for v in [
            values.mean(),
            values.std(),
            np.quantile(values, 0.95),
            abs(values).mean(),
            np.quantile(abs(values), 0.95),
            values[-1],
        ]
    ]


def derive(trace: Json, candidates: Json, tokens: list[int]) -> tuple[Json, Json]:
    """Build paired matrices and causal prefix/identity diagnostics without labels."""
    s = {k: np.asarray(v, dtype=np.float64) for k, v in trace.items()}
    require(
        len({v.shape for v in s.values()}) == 1
        and all(v.ndim == 1 and len(v) and np.isfinite(v).all() for v in s.values()),
        "signal_drift",
    )
    ec, eu = [
        np.asarray(candidates[m]["logits"], dtype=np.float64)
        for m in ["conditional", "unconditional"]
    ]
    pc, pu = [
        np.asarray(candidates[m]["probabilities"], dtype=np.float64)
        for m in ["conditional", "unconditional"]
    ]
    require(
        ec.shape == eu.shape == pc.shape == pu.shape
        and ec.shape == (len(s["nll_cond_t"]), 5)
        and all(np.isfinite(v).all() for v in [ec, eu, pc, pu]),
        "candidate_shape_drift",
    )
    de = s["delta_E_tok_ctx_t"]
    dn = s["nll_cond_t"] - s["nll_uncond_t"]
    scale = np.arange(1, len(de) + 1)
    prefix_e, prefix_n = np.cumsum(de), np.cumsum(dn)
    drift_e, drift_n = prefix_e / scale - de[0], prefix_n / scale - dn[0]
    energy = [
        -de,
        s["free_energy_cond_t"],
        s["top1_top2_margin_cond_t"],
        s["spilled_energy_cond_t"],
        residual(de),
        drift_e,
    ]
    probability = [
        -dn,
        s["nll_cond_t"],
        pc[:, 0] - pc[:, 1],
        s["nll_cond_t"],
        residual(dn),
        drift_n,
    ]
    # The shared rival excludes the answer; unavailable positions retain an explicit mask.
    cgm_e, cgm_p, mask, rivals, overlaps = [], [], [], [], []
    ids_c, ids_u = [candidates[m]["token_ids"] for m in ["conditional", "unconditional"]]
    answer_c = -s["nll_cond_t"] - s["free_energy_cond_t"]
    answer_u = -s["nll_uncond_t"] - s["free_energy_uncond_t"]
    for t, (a, b) in enumerate(zip(ids_c, ids_u, strict=True)):
        common = [token for token in a if token in b and token != tokens[t]]
        overlaps.append(len(set(a) & set(b)) / len(set(a) | set(b)))
        mask.append(bool(common))
        rival = common[0] if common else None
        rivals.append(rival)
        i, j = (a.index(rival), b.index(rival)) if rival is not None else (0, 0)
        cgm_e.append(float((answer_c[t] - ec[t, i]) - (answer_u[t] - eu[t, j])) if common else 0.0)
        cgm_p.append(
            float(
                (np.exp(-s["nll_cond_t"][t]) - pc[t, i])
                - (np.exp(-s["nll_uncond_t"][t]) - pu[t, j])
            )
            if common
            else 0.0
        )
    available = np.asarray(mask)
    pair_e = np.asarray(cgm_e)[available] if available.any() else np.array([0.0])
    pair_p = np.asarray(cgm_p)[available] if available.any() else np.array([0.0])
    matrices = dict(
        energy=[x for v in energy for x in pool(v)],
        probability_control=[x for v in probability for x in pool(v)],
        cgm_energy=pool(pair_e),
        cgm_probability_control=pool(pair_p),
    )
    difference(matrices, matrices)
    diagnostic = dict(
        prefix_energy_sum_t=prefix_e.tolist(),
        prefix_probability_sum_t=prefix_n.tolist(),
        prefix_energy_mean_t=(prefix_e / scale).tolist(),
        prefix_probability_mean_t=(prefix_n / scale).tolist(),
        prefix_energy_drift_t=drift_e.tolist(),
        prefix_probability_drift_t=drift_n.tolist(),
        gray_box=dict(
            top5_jaccard_t=overlaps,
            margin_abs_delta_t=abs((ec[:, 0] - ec[:, 1]) - (eu[:, 0] - eu[:, 1])).tolist(),
            probability_margin_abs_delta_t=abs(
                (pc[:, 0] - pc[:, 1]) - (pu[:, 0] - pu[:, 1])
            ).tolist(),
        ),
        cgm=dict(
            energy_margin_t=cgm_e,
            probability_control_t=cgm_p,
            available_mask=mask,
            rival_token_ids=rivals,
            available_position_count=sum(mask),
        ),
    )
    return matrices, diagnostic


def raw_check(pair: Json, value: Json, tokens: list[int], shard: int) -> float:
    """Cold-reduce all vocabulary rows in float64, independently of collectors."""
    c, u = [read(pair[k]) for k in ["conditional", "unconditional"]]
    require(c.dtype == u.dtype == np.dtype("float32"), "raw_dtype_drift")
    actual = baseline_features(c, u, tokens, "AB")
    maximum = difference(actual, {k: value[k] for k in actual})
    observed = topk(value, 10 if shard == 0 else 5)
    rebuilt = {}
    for mode, raw in [("conditional", c), ("unconditional", u)]:
        z = np.asarray(raw[:-1], dtype=np.float64)
        k = 10 if shard == 0 else 5
        if shard == 0:
            ids = np.argpartition(z, -k, axis=1)[:, -k:]
            scores = np.take_along_axis(z, ids, axis=1)
            ids = np.take_along_axis(ids, np.lexsort((ids, -scores), axis=1), axis=1)
        else:
            ids = np.sort(np.argpartition(-z, k - 1, axis=1)[:, :k], axis=1)
            ids = np.take_along_axis(
                ids, np.argsort(-np.take_along_axis(z, ids, axis=1), axis=1, kind="stable"), axis=1
            )
        scores = np.take_along_axis(z, ids, axis=1)
        rebuilt[mode] = dict(
            token_ids=ids.tolist(),
            logits=scores.tolist(),
            probabilities=np.exp(
                scores + np.asarray(actual["token_potentials"][mode]["M_t"])[:, None]
            ).tolist(),
        )
    maximum = max(maximum, difference(rebuilt, observed))
    if shard:
        idx = np.arange(len(tokens))
        competitors = np.array(c[:-1], dtype=np.float64)
        competitors[idx, tokens] = -np.inf
        rival = competitors.argmax(axis=1)
        c64, u64 = np.asarray(c, dtype=np.float64), np.asarray(u, dtype=np.float64)
        margin = (
            (c64[idx, tokens] - c64[idx, rival]) - (u64[idx, tokens] - u64[idx, rival])
        ).tolist()
        maximum = max(
            maximum,
            difference(margin, value["concor_candidate_margin"]["margin_t"]),
            difference(rival.tolist(), value["concor_candidate_margin"]["competitor_token_ids"]),
        )
    require(maximum <= 1e-12, "raw_recompute_drift")
    return maximum


def stream(rows: list[Json]) -> Json:
    """Balance public answer-length rank strata without opening class labels."""
    ranked = sorted(rows, key=lambda r: (r["answer_token_count"], r["selection_order"]))
    groups = dict(
        zip(["short", "medium", "long"], [ranked[:100], ranked[100:200], ranked[200:]], strict=True)
    )
    blocks: list[Json] = []
    for b in range(10):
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
    require(len({r["item_id"] for b in blocks for r in b["rows"]}) == 300, "stream_drift")
    return dict(
        stream_role="STREAM300",
        block_size=30,
        block_count=10,
        label_delay_blocks=1,
        balance_basis="public_answer_length_rank_tertiles",
        class_balance_measured=False,
        blocks=blocks,
    )


def admit(work: Json, clock: Json) -> Json:
    """Verify every public identity, byte partition and retained raw pair."""
    public = work["public"]
    blind(public)
    require(
        len(public)
        == len({r["item_id"] for r in public})
        == len({r["context_sha256"] for r in public})
        == 840,
        "population_drift",
    )
    rows, traces, recomputed, units = [], [], [], []
    for i, shard in enumerate(work["shards"]):
        progress(f"shard_{i}_alignment_before")
        table, frozen, raw = [shard[k]["rows"] for k in ["features", "traces", "raw"]]
        require(
            len(table) == len(frozen) == 280
            and len(raw) == 28
            and [p["selection_order"] for p in raw] == list(range(280 * i, 280 * (i + 1), 10)),
            "shard_coverage_drift",
        )
        for j, (row, trace) in enumerate(zip(table, frozen, strict=True)):
            require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
            order = 280 * i + j
            identity, tokens, value = public[order], row["token_ids"], row["features"]
            require(
                row["item_id"]
                == trace["item_id"]
                == identity["item_id"]
                == f"lettucedetect-acl:{identity['source_split']}:{identity['source_row_id']}"
                and row["selection_order"]
                == trace["selection_order"]
                == identity["selection_order"]
                == order
                and identity["context_sha256"] == document_hash(identity["context"])
                and identity["static_role"]
                == ("TRAIN300" if order < 300 else "CAL240" if order < 540 else "TEST300")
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
                and trace["trace_dtype"] == "float64"
                and trace["spill_alignment"] == SPILL_ALIGNMENT,
                "trace_drift",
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
                diff = raw_check(pair, value, tokens, i)
                recomputed.append(
                    dict(pair, shard="ABC"[i], max_abs_recompute_diff=diff, status="completed")
                )
                if len(recomputed) % 14 == 0:
                    mark(clock, "raw_reduction_and_trace_batch_" + str(len(recomputed)))
                    progress(
                        f"raw_pairs_complete={len(recomputed)}/84 max_abs_recompute_diff={diff}"
                    )
            matrices, diagnostic = derive(signals, topk(value), tokens)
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
                item_count=280,
                raw_npy_pairs_verified=28,
                label_access_count=0,
                status="completed",
            )
        )
        mark(clock, f"shard_{i}_authentication_recompute_features")
    static = dict(
        splits={
            r: dict(rows=[x for x in rows if x["static_role"] == r])
            for r in ["TRAIN300", "CAL240", "TEST300"]
        }
    )
    return dict(
        rows=rows,
        recompute_rows=recomputed,
        shard_rows=units,
        token_trace_verified_count=len(traces),
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in recomputed),
        full=dict(
            rows=rows,
            feature_names=dict(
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
                cgm_energy=POOL_NAMES,
                cgm_probability_control=POOL_NAMES,
            ),
            methodology=METHOD,
        ),
        static=static,
        online=stream(static["splits"]["TRAIN300"]["rows"]),
        traces=dict(rows=traces, offset_basis="half-open UTF-8 answer bytes"),
    )


def envelope(work: Json, clock: Json) -> Json:
    """Carry explicit identity, model provenance and closed clock spans on views."""
    return dict(
        experiment_id=EXPERIMENT,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        target_model=work["target_model"],
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        label_access_count=0,
        runner_identity=dict(
            cli=CLI, pid=os.getpid(), executable=sys.executable, host=platform.node()
        ),
        phase_timing_basis="append-only disjoint monotonic spans since runner entry",
        phase_timings_s=deepcopy(clock["phases"]),
        task_timestamps=dict(
            started_at=clock["started_at"],
            ended_at=datetime.now(UTC).isoformat(),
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
        mark(clock, "serialize_" + key)
    data["view_references"] = refs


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
        if clock is not None:
            mark(clock, name)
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
        if clock is not None:
            mark(clock, raw.name + "_" + name)
    return checks


def health_run(raw: Path) -> Json:
    """Run repository health once after gates; retain failures without a gate vote."""
    receipt = command(
        "repository_health", [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"], raw, 600
    )
    failures = [
        line
        for key in ["stdout_reference", "stderr_reference"]
        for line in Path(receipt[key]["path"]).read_text(errors="replace").splitlines()
        if line.startswith(("FAILED ", "ERROR ", "E "))
    ]
    return dict(
        ran=[receipt["argv"]],
        receipts=[receipt],
        passed=["repository_health"] if receipt["passed"] else [],
        failed=[] if receipt["passed"] else ["repository_health"],
        timeouts=["repository_health"] if receipt["timed_out"] else [],
        failure_details=failures,
        wall_time_s=receipt["wall_time_s"],
        affects_gate=False,
    )


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Only completed current-milestone checks affect admission readiness."""
    return int(
        len(data.get("rows", [])) == data.get("token_trace_verified_count") == 840
        and len(data.get("recompute_rows", [])) == 84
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
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        verdict_class=verdict,
        honest_verdict="complete_" + verdict + "_v842_acl_admission",
        acl_admission_ready_score=score,
        admitted_item_count=len(data["rows"]),
        recomputed_raw_pair_count=len(data["recompute_rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        token_trace_verified_count=data["token_trace_verified_count"],
        label_access_count=0,
        target_model=work["target_model"],
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        verifier_is_oracle=False,
        generated_tokens=0,
        scientific_efficacy_measured=False,
        evaluator_vault_unopened=True,
        nan_count=0,
        inf_count=0,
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
        random_seed=9986,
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
            type(value["experiment_id"]) is int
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
            and bool(value["task_timestamps"]["started_at"]),
            "clock_drift",
        )
        return dict(
            passed=True, admitted_item_count=840, recomputed_raw_pair_count=84, label_access_count=0
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None, clock: Json | None = None) -> int:
    """Measure, qualify, check bounded health once, then atomically publish."""
    clock = clock if clock is not None else clock_state()
    progress("runner_start")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261208", choices=["20261208"])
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
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        progress("public_authentication_before")
        work = source(ROOT)
        mark(clock, "public_authentication")
        progress("raw_recompute_before")
        data = admit(work, clock)
        require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
        mark(clock, "admission_complete")
        serialize_views(work, data, raw, clock)
        progress("owned_qualification_before")
        checks, coverage = qualify(raw / "checks", clock)
        mark(clock, "owned_qualification")
        candidate = raw / "candidate.json"
        health: Json = dict(ran=[], failed=[], timeouts=[], affects_gate=False)
        for stage in ["preflight", "qualified"]:
            progress(stage + "_before")
            publish(candidate, build(work, data, checks, coverage, health, raw, args.date, clock))
            checks[:] = [r for r in checks if r["name"] not in QA_NAMES] + qa(
                candidate, raw / "qa" / stage
            )
            mark(clock, stage + "_qa")
        progress("health_run_before")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        progress("publication_before")
        mark(clock, "publication_preparation")
        value = build(work, data, checks, coverage, health, raw, args.date, clock)
        publish(args.output, value)
        progress(
            f"FINAL {value['honest_verdict']} items={value['admitted_item_count']} raw_pairs={value['recomputed_raw_pair_count']} labels=0 coverage={coverage['percent_covered']}"
        )
        return int(not value["acl_admission_ready_score"])
    finally:
        stop.set()
        thread.join()
