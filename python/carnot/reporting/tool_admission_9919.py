"""Admit sealed tool-output features without opening evaluator annotations.

Independent float64 reductions establish custody and numerical consistency.
The diagnostic views make no claim about predictive or localization accuracy.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, UTC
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

from carnot.reporting import halueval_admission_9788 as base
from carnot.reporting import summ_admission_9893 as prior
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
)
from carnot.reporting.fever_admission_9836 import health_run
from carnot.reporting.halueval_admission_9797 import authenticate
from carnot.reporting.pad512_runtime_9774 import ENV
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.tool_cohort_authority_9914 import PUBLIC_FIELDS
from carnot.reporting.summ_cohort_authority_9888 import document_hash, TERTILES
from carnot.reporting.v829_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = base.ROOT
NAME = "experiment_9919_v837_tool_admission"
TASK = "exp9919-tool-admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v837_tool_admission_9919.py"
SPEC = "openspec/capabilities/v837-tool-admission-9919/spec.md"
OWNED = ["python/carnot/reporting/tool_admission_9919.py", CLI]
POLICY = "current_milestone_only_v1"
SUBSTRATE = "no_model_load_v837_tool_admission"
MILESTONE = "2026.12.837"
MODEL_ID, MODEL_HASH = prior.MODEL_ID, prior.MODEL_HASH
PINS = {
    9914: (
        "results/experiment_9914_v837_tool_cohort_authority.json",
        "sha256:41c4e78298f94a126b471d696b6e736e48fe4c171985acc56cc16639e2963c1d",
    ),
    9916: (
        "results/experiment_9916_v837_tool_logits_a.json",
        "sha256:d5ba0198f9fdca097e4213c072b19e112909090a1d9ccbf52118e97301c64f2f",
    ),
    9917: (
        "results/experiment_9917_v837_tool_logits_b.json",
        "sha256:93ad9825333ed9bea4d119e103f4a563765a256e5c20c093fa6311a4edcae704",
    ),
    9918: (
        "results/experiment_9918_v837_tool_logits_c.json",
        "sha256:d0e996a5d31a410c2f7feeeb5227e1b4e34e48451cc62091aadc5b1dfe55245c",
    ),
}
TEMPLATES = dict(
    conditional="Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:\n{answer}",
    unconditional="Question:\n{question}\n\nAnswer:\n{answer}",
    L_pad=512,
    add_bos=False,
    special=False,
)
WINDOW_RULE = "Fixed nonoverlapping 8-answer-token windows, final short window retained; positive iff overlaps gold characters"
OFFSET_BASIS = "half-open UTF-8 bytes in answer"
VIEW_FIELDS = dict(
    full="admitted_dataset_reference",
    static="static_view_reference",
    online="online_stream_reference",
    traces="token_traces_admitted_reference",
)
QA_NAMES = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "owned_pytest",
    "ast_importers",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA_NAMES,
]
difference = prior.difference
clock_state = prior.clock_state


def progress(message: str) -> None:
    """Flush observable boundaries so slow checks cannot look like a stalled task."""
    print("[exp9919] " + message, flush=True)


def mark(clock: Json, name: str) -> None:
    """Close each span at the next span's start to prevent double-counted work."""
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any, clock: Json) -> None:
    """Keep native reductions and subprocess waits visible during long calls."""
    while not stop.wait(45):
        progress(f"heartbeat elapsed_s={time.monotonic() - clock['began']:.1f}")


def source(root: Path) -> Json:
    """Authenticate only public sidecars so even hashing cannot open the vault."""
    refs = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: base.read(r) for n, r in refs.items()}
    for number, artifact in artifacts.items():
        task = (
            "exp9914-tool-cohort-authority"
            if number == 9914
            else f"exp{number}-tool-logits-{'abc'[number - 9916]}"
        )
        base.require(
            type(artifact["experiment_id"]) is int
            and artifact["experiment_id"] == number
            and artifact["task_id"] == task
            and artifact["milestone"] == MILESTONE,
            "artifact_identity_drift",
        )
    authority = artifacts[9914]
    fields = [
        "public_roster_reference",
        "protocol_reference",
        "role_seal_reference",
        "inventory_reference",
        *[f"shard_{s}_reference" for s in "ABC"],
    ]
    references = [*refs.values(), *[authority[k] for k in fields]]
    public, protocol, seal, inventory, *rosters = [base.read(authority[k]) for k in fields]
    base.require(
        seal["public_roster_reference"] == authority["public_roster_reference"]
        and seal["protocol_reference"] == authority["protocol_reference"]
        and seal["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"]
        and not set(inventory["overlap_context_ids"]).intersection(
            r["context_sha256"] for r in public["rows"]
        )
        and authority["exposure_overlap_count"] == 0,
        "role_or_exposure_drift",
    )
    base.require(
        authority["public_roster_contains_no_labels_or_taxonomy"] is True
        and protocol["templates"] == TEMPLATES
        and protocol["localization"]["temporal_window_size"] == 5
        and protocol["localization"]["energy_features"] == ENERGY_FEATURES
        and protocol["localization"]["probability_features"] == PROBABILITY_FEATURES,
        "protocol_drift",
    )
    target = authority["target_model"]
    base.require(
        target["hf_id"] == MODEL_ID
        and target["sha256"] == MODEL_HASH
        and target["inference_invoked"] is False,
        "model_provenance_drift",
    )
    config = artifacts[9916]["qualified_runtime_config_pad512"]
    base.require(
        config["pad_length"] == 512
        and config["cuda_device_index"] == 1
        and config["rung_id"] == base.RUNG
        and config["env_vars"] == ENV
        and config["execution_mode"] == "single_pass"
        and config["reset_method"] == "memory_clear"
        and config["generated_tokens"] == 0
        and config["llama_kwargs"]["flash_attn"] is True
        and config["llama_kwargs"]["n_batch"] == config["llama_kwargs"]["n_ubatch"] == 512,
        "runtime_config_drift",
    )
    shards = []
    for i, letter in enumerate("ABC"):
        progress(f"authenticate_shard_{letter}_before")
        artifact = artifacts[9916 + i]
        mapping = dict(
            work="work_reference",
            features="shard_features_reference",
            raw="raw_pairs_manifest_reference",
            runtime="runtime_reference",
            traces="token_traces_reference",
        )
        shard = {k: base.read(artifact[f]) for k, f in mapping.items()}
        references.extend(artifact[f] for f in mapping.values())
        work, runtime = shard["work"], shard["runtime"]
        base.require(
            work["binding"] == canonical_hash({k: v for k, v in work.items() if k != "binding"}),
            "work_binding_drift",
        )
        base.require(
            work["roster"] == rosters[i]["rows"] == public["rows"][300 * i : 300 * (i + 1)]
            and work["protocol"]
            == dict(
                templates=TEMPLATES,
                features={k: v for k, v in base.NAMES.items() if k != "raw_energy"},
            )
            and work["config"] == config
            and shard["features"]["feature_names"] == base.NAMES
            and shard["features"]["rows"] == runtime["rows"]
            and shard["raw"]["rows"] == runtime["raw_pairs"]
            and shard["traces"]["rows"] == runtime["token_traces"]
            and shard["traces"]["offset_basis"] == OFFSET_BASIS
            and runtime["error"] is None
            and runtime["label_access_count"] == 0,
            "sidecar_binding_drift",
        )
        base.require(
            artifact["label_access_count"] == artifact["generated_tokens"] == 0
            and artifact["spot_check_max_abs_logit_error"] == 0.0
            and artifact["item_count"] == artifact["token_trace_item_count"] == 300
            and artifact["forward_count"] == 600
            and artifact["measurement_error"] is None
            and artifact["raw_pair_count"] == 30
            and artifact["evaluator_vault_opened"] is False
            and artifact["target_model"]["hf_id"] == MODEL_ID
            and artifact["target_model"]["sha256"] == MODEL_HASH
            and artifact["qualified_runtime_config_pad512"] == config,
            "shard_measurement_drift",
        )
        shards.append(shard)
        progress(f"authenticate_shard_{letter}_after")
    return dict(
        root=str(root),
        public=public,
        protocol=protocol,
        shards=shards,
        config=config,
        source_references=references,
        target_model=dict(
            target,
            role="pinned_upstream_gguf_provenance",
            inference_invoked=False,
            inference_weights_loaded=False,
        ),
    )


SPILL_ALIGNMENT = "D_t=E_tok_t-M_(t+1); final normalizer is post-answer, same pass"
TRACE_KEYS = ["delta_E_tok_ctx_t", "delta_M_ctx_t", "delta_D_ctx_t", "nll_cond_t", "entropy_cond_t"]
ENERGY_FEATURES = [
    "delta_E_tok_ctx_t",
    "delta_M_ctx_t",
    "delta_D_ctx_t",
    "local_w5_mean_delta_E_tok_ctx_t",
    "local_w5_max_delta_E_tok_ctx_t",
    "within_item_z_delta_E_tok_ctx_t",
]
PROBABILITY_FEATURES = [
    "nll_cond_t",
    "entropy_cond_t",
    "local_w5_mean_nll_cond_t",
    "local_w5_max_nll_cond_t",
    "within_item_z_nll_cond_t",
    "local_w5_mean_entropy_cond_t",
]


def features(conditional: Any, unconditional: Any, tokens: list[int]) -> Json:
    """Cold-reduce the terminal row too, so every token has same-pass spill."""
    base.require(
        np.shape(conditional)[0] == np.shape(unconditional)[0] == len(tokens) + 1,
        "terminal_logit_alignment_drift",
    )
    value = prior.features(conditional[:-1], unconditional[:-1], tokens)
    potentials = value["token_potentials"]
    for mode, raw in [("conditional", conditional), ("unconditional", unconditional)]:
        z = np.asarray(raw, dtype=np.float64)
        base.require(np.isfinite(z).all(), "nonfinite_terminal_logits")
        next_z = z[1:]
        maximum = next_z.max(axis=1)
        next_lse = maximum + np.log(np.exp(next_z - maximum[:, None]).sum(axis=1))
        potentials[mode]["D_t"] = (-z[:-1][np.arange(len(tokens)), tokens] + next_lse).tolist()
    potentials["ctx"]["D_t"] = (
        np.asarray(potentials["conditional"]["D_t"])
        - np.asarray(potentials["unconditional"]["D_t"])
    ).tolist()
    value.update(prior.diagnostics(potentials))
    return value


def validate_features(value: Json, count: int) -> None:
    """Validate full token spill while retaining historical item-feature semantics."""
    potentials = value["token_potentials"]
    base.require(
        all(len(p["D_t"]) == count for p in potentials.values()), "token_spill_shape_drift"
    )
    trimmed = dict(
        value, token_potentials={mode: dict(p, D_t=p["D_t"][:-1]) for mode, p in potentials.items()}
    )
    trimmed.update(prior.diagnostics(trimmed["token_potentials"]))
    prior.validate_features(trimmed, count)
    difference(value, value)
    base.require(
        difference(
            potentials["ctx"]["D_t"],
            (
                np.asarray(potentials["conditional"]["D_t"])
                - np.asarray(potentials["unconditional"]["D_t"])
            ).tolist(),
        )
        <= 1e-12,
        "token_spill_contrast_drift",
    )
    expected = prior.diagnostics(potentials)
    base.require(
        difference({k: value[k] for k in expected}, expected) <= 1e-12, "span_or_concor_drift"
    )


def temporal(trace: Json) -> Json:
    """Apply identical clipped windows and population normalization to each signal."""
    result: Json = {}
    for key in TRACE_KEYS:
        values = np.asarray(trace[key], dtype=np.float64)
        for mode in ["causal", "local"]:
            windows = [
                values[
                    max(0, t - (4 if mode == "causal" else 2)) : t + 1
                    if mode == "causal"
                    else min(len(values), t + 3)
                ]
                for t in range(len(values))
            ]
            result[f"{mode}_w5_mean_{key}"] = [float(v.mean()) for v in windows]
            result[f"{mode}_w5_max_{key}"] = [float(v.max()) for v in windows]
        std = float(values.std())
        result["within_item_z_" + key] = (
            (values - values.mean()) / std if std else np.zeros_like(values)
        ).tolist()
    return result


def trace_values(value: Json) -> Json:
    """Use sealed token potentials, rather than rounded item summaries, for traces."""
    p = value["token_potentials"]
    return dict(
        delta_E_tok_ctx_t=p["ctx"]["E_tok_t"],
        delta_M_ctx_t=p["ctx"]["M_t"],
        delta_D_ctx_t=p["ctx"]["D_t"],
        nll_cond_t=p["conditional"]["nll_t"],
        entropy_cond_t=p["conditional"]["entropy_t"],
    )


def recompute(work: Json) -> Json:
    """Cold-reduce every archived pair; no collector or model is invoked."""
    began = time.monotonic()
    public = work["public"]["rows"]
    base.blind(public)
    base.require(
        len(public)
        == len({r["item_id"] for r in public})
        == len({r["instance_id"] for r in public})
        == len({r["context_sha256"] for r in public})
        == 900
        and [r["selection_order"] for r in public] == list(range(900))
        and all(r["context_sha256"] == document_hash(r["context"]) for r in public),
        "population_drift",
    )
    categories = dict(Counter(r["answer_length_tertile"] for r in public))
    base.require(categories == dict.fromkeys(TERTILES, 300), "tertile_drift")
    rows, recomputed, units = [], [], []
    trace_maximum = 0.0
    for index, shard in enumerate(work["shards"]):
        expected = public[300 * index : 300 * (index + 1)]
        table, raw = shard["features"]["rows"], shard["raw"]["rows"]
        base.require(
            shard["work"]["roster"] == expected
            and len(table) == len(shard["traces"]["rows"]) == 300
            and len(raw) == 30
            and [r["selection_order"] for r in raw]
            == list(range(300 * index, 300 * (index + 1), 10)),
            "shard_coverage_drift",
        )
        for j, (row, identity) in enumerate(zip(table, expected, strict=True)):
            base.require(time.monotonic() - began < 3300, "measurement_safety_timeout")
            base.blind(row)
            order, tokens = identity["selection_order"], row["token_ids"]
            a, b, x, y = [
                identity[k]
                for k in ["answer_start", "answer_end", "answer_start_uncond", "answer_end_uncond"]
            ]
            base.require(
                set(identity) == PUBLIC_FIELDS
                and row["item_id"]
                == identity["item_id"]
                == f"lettucedetect-tool-output:{identity['source_split']}:{identity['source_row_id']}"
                and row["selection_order"] == order
                and row["status"] == "completed"
                and identity["static_role"]
                == ("TRAIN360" if order < 360 else "CAL240" if order < 600 else "TEST300")
                and identity["source_split"] == "train"
                and identity["shard"] == "ABC"[index]
                and 0
                < a
                < b
                == len(identity["tokens_cond"])
                == identity["total_tokens_cond"]
                <= 512
                and 0
                < x
                < y
                == len(identity["tokens_uncond"])
                == identity["total_tokens_uncond"]
                <= 512
                and identity["tokens_cond"][a:b] == identity["tokens_uncond"][x:y] == tokens
                and len(tokens) == identity["answer_token_count"] >= 1,
                "identity_or_token_drift",
            )
            validate_features(row["features"], len(tokens))
            rows.append(
                dict(
                    {
                        k: identity[k]
                        for k in [
                            "item_id",
                            "selection_order",
                            "context_sha256",
                            "instance_id",
                            "static_role",
                            "answer_length_tertile",
                            "answer_token_count",
                        ]
                    },
                    features=row["features"],
                )
            )
            if j % 10 == 0:
                pair = raw[j // 10]
                base.require(
                    pair["item_id"] == row["item_id"] and pair["selection_order"] == order,
                    "raw_identity_drift",
                )
                c, u = [base.read(pair[k]) for k in ["conditional", "unconditional"]]
                base.require(c.dtype == u.dtype == np.dtype("float32"), "raw_dtype_drift")
                base.require(
                    base.tensor_hash(c) == row["conditional_sha256"]
                    and base.tensor_hash(u) == row["unconditional_sha256"],
                    "raw_tensor_hash_drift",
                )
                actual = features(c, u, tokens)
                diffs = {k: difference(actual[k], row["features"][k]) for k in actual}
                maximum = max(diffs.values())
                trace_diff = difference(
                    trace_values(actual),
                    {k: shard["traces"]["rows"][j][k] for k in trace_values(actual)},
                )
                base.require(maximum <= 1e-12 and trace_diff <= 1e-12, "raw_recompute_drift")
                trace_maximum = max(trace_maximum, trace_diff)
                recomputed.append(
                    dict(
                        item_id=row["item_id"],
                        selection_order=order,
                        shard="ABC"[index],
                        max_abs_recompute_diff=maximum,
                        max_abs_token_trace_recompute_diff=trace_diff,
                        feature_diffs=diffs,
                        conditional=pair["conditional"],
                        unconditional=pair["unconditional"],
                        status="completed",
                    )
                )
                if len(recomputed) % 15 == 0:
                    progress(
                        f"raw_pairs_complete={len(recomputed)}/90 max_abs_recompute_diff={maximum}"
                    )
        units.append(
            dict(
                shard="ABC"[index],
                item_count=300,
                raw_npy_pairs_verified=30,
                label_access_count=0,
                unit_type="shard",
                status="completed",
            )
        )
    base.require(len(recomputed) == 90, "raw_pair_coverage_drift")
    return dict(
        rows=rows,
        recompute_rows=recomputed,
        shard_rows=units,
        tertile_counts=categories,
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in recomputed),
        max_abs_token_trace_recompute_diff=trace_maximum,
    )


def align_traces(work: Json, data: Json) -> None:
    """Check byte partitions without decoding individual tokens that split UTF-8."""
    traces = []
    for shard in work["shards"]:
        for identity, row, trace in zip(
            shard["work"]["roster"], shard["features"]["rows"], shard["traces"]["rows"], strict=True
        ):
            base.blind(trace)
            tokens, offsets = row["token_ids"], trace["answer_byte_offsets"]
            base.require(
                isinstance(offsets, list)
                and all(isinstance(span, list) and len(span) == 2 for span in offsets),
                "byte_offset_schema_drift",
            )
            expected = dict(
                item_id=row["item_id"],
                selection_order=row["selection_order"],
                answer_token_ids=tokens,
                answer_byte_offsets=offsets,
                start_byte=[v[0] for v in offsets],
                end_byte=[v[1] for v in offsets],
                trace_dtype="float64",
                spill_alignment=SPILL_ALIGNMENT,
                **trace_values(row["features"]),
            )
            base.require(
                difference(trace, expected) <= 1e-12 and len(offsets) == len(tokens),
                "token_trace_drift",
            )
            encoded = identity["answer"].encode("utf-8")
            cursor = 0
            pieces = []
            for span in offsets:
                base.require(
                    isinstance(span, list) and len(span) == 2 and all(type(v) is int for v in span),
                    "byte_offset_schema_drift",
                )
                start, end = span
                base.require(
                    start == cursor and start < end <= len(encoded), "answer_byte_alignment_drift"
                )
                pieces.append(encoded[start:end])
                cursor = end
            base.require(
                cursor == len(encoded) and b"".join(pieces).decode("utf-8") == identity["answer"],
                "answer_byte_alignment_drift",
            )
            scores = row["features"]["token_potentials"]["ctx"]["nll_t"]
            windows = [
                dict(
                    start_token=i,
                    end_token=min(i + 8, len(tokens)),
                    start_byte=offsets[i][0],
                    end_byte=offsets[min(i + 8, len(tokens)) - 1][1],
                    score=float(np.mean(scores[i : i + 8])),
                )
                for i in range(0, len(tokens), 8)
            ]
            traces.append(
                dict(
                    trace,
                    temporal_features=temporal(trace),
                    answer_utf8_sha256=canonical_hash(list(encoded)),
                    diagnostic_only=True,
                    tokenhd_palimpsest=dict(
                        diagnostic_only=True,
                        score="logp(unconditional)-logp(conditional); higher means hallucinated",
                        span_windows=windows,
                    ),
                )
            )
    base.require(len(traces) == 900, "trace_coverage_drift")
    data["token_trace_verified_count"] = len(traces)
    data["traces"] = dict(
        offset_basis=OFFSET_BASIS,
        localization=work["protocol"]["localization"],
        temporal_rule="causal [max(0,t-4),t+1); centered [max(0,t-2),min(T,t+3)); population z-score, constant=0",
        rows=traces,
    )


def views(work: Json, data: Json) -> None:
    """Preserve sealed roles and stream order so later fitting cannot change custody."""
    rows = data["rows"]
    splits = {
        role: [r for r in rows if r["static_role"] == role]
        for role in ["TRAIN360", "CAL240", "TEST300"]
    }
    base.require([len(v) for v in splits.values()] == [360, 240, 300], "split_coverage_drift")
    identities = work["public"]["rows"][:360]
    base.require(
        [r["stream_order"] for r in identities] == list(range(360))
        and [r["stream_block"] for r in identities] == [i // 30 for i in range(360)],
        "stream_drift",
    )
    stream = [
        dict(r, online_role="STREAM360", stream_order=i, stream_block=i // 30)
        for i, r in enumerate(splits["TRAIN360"])
    ]
    data.update(
        full=dict(feature_names=base.NAMES, rows=rows),
        static=dict(feature_names=base.NAMES, splits=splits),
        online=dict(
            feature_names=base.NAMES,
            stream_role="STREAM360",
            protocol=dict(block_size=30, block_count=12, label_delay_blocks=1),
            blocks=[
                dict(
                    block_id=i,
                    fit_blocks=list(range(i)),
                    release="predict entire block before evaluator label release",
                    rows=stream[30 * i : 30 * (i + 1)],
                )
                for i in range(12)
            ],
        ),
    )


def serialize_views(work: Json, data: Json, raw: Path) -> None:
    """Finish data movement and view writing before measuring owned validation."""
    references = {}
    for key, field in VIEW_FIELDS.items():
        atomic_json(raw / (key + ".json"), data[key])
        references[field] = base.ref(raw / (key + ".json"))
    atomic_json(
        raw / "work.json", dict(root=work["root"], source_references=work["source_references"])
    )
    data["view_references"] = dict(references, work_reference=base.ref(raw / "work.json"))


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate owned statements plus every existing test that imports owned code."""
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
        progress(name + "_after")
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
        data_reference=base.ref(raw / "coverage") if (raw / "coverage").exists() else None,
    )
    checks.append(
        dict(
            name="owned_statement_coverage",
            passed=bool(total) and missing_total == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    return checks, coverage


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Missing owned checks fail closed; health and elapsed time have no gate vote."""
    return int(
        len(data.get("rows", [])) == 900
        and len(data.get("recompute_rows", [])) == 90
        and data.get("max_abs_recompute_diff", float("inf")) <= 1e-12
        and data.get("max_abs_token_trace_recompute_diff", float("inf")) <= 1e-12
        and data.get("token_trace_verified_count") == 900
        and len(checks) == len(REQUIRED)
        and {r["name"] for r in checks} == set(REQUIRED)
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
    )


def claims(work: Json, data: Json, checks: list[Json], coverage: Json) -> Json:
    """Derive public claims again during replay instead of trusting rehashed totals."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    return dict(
        experiment_id=9919,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        inference_substrate=SUBSTRATE,
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=work["target_model"],
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9919,
        task_classification="synthesis_only",
        honest_verdict="complete_" + verdict + "_v837_tool_admission",
        verdict_class=verdict,
        tool_admission_ready_score=score,
        item_count=len(data["rows"]),
        train_count=360,
        cal_count=240,
        test_count=300,
        raw_pair_count=len(data["recompute_rows"]),
        raw_pairs_recomputed=len(data["recompute_rows"]),
        max_abs_token_recompute_diff=data["max_abs_token_trace_recompute_diff"],
        unique_instance_id_count=len({r["instance_id"] for r in data["rows"]}),
        instance_id_overlap_count=0,
        raw_npy_pairs_verified=len(data["recompute_rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        max_abs_token_trace_recompute_diff=data["max_abs_token_trace_recompute_diff"],
        token_trace_verified_count=data["token_trace_verified_count"],
        label_access_count=0,
        evaluator_vault_opened=False,
        tertile_counts=data["tertile_counts"],
        split_counts={k: len(v) for k, v in data["static"]["splits"].items()},
        unique_context_count=len({r["context_sha256"] for r in data["rows"]}),
        rows=data["recompute_rows"] + data["shard_rows"],
        per_unit_rows=data["recompute_rows"] + data["shard_rows"],
        qualified_runtime_config_pad512=work["config"],
        diagnostic_schema=dict(
            concor="Contrastive Grounding Margin: mean(-delta_nll_ctx_t); diagnostic only",
            TokenHD_PALIMPSEST=dict(
                diagnostic_only=True,
                window_tokens=8,
                final_short_window_retained=True,
                gold_spans_accessed=False,
                efficacy_measured=False,
            ),
        ),
        preconditions_checked=dict(
            public_seal_authenticated=True,
            exact_900_item_coverage=True,
            evaluator_labels_unopened=True,
            archived_raw_pairs_authenticated=True,
            training_started=False,
        ),
        sample_size_budget=dict(
            planned_items=900,
            planned_raw_pairs=90,
            model_loads=0,
            training_steps=0,
            measurement_safety_timeout_s=3300,
            health_safety_timeout_s=120,
        ),
    )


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
    """Record process provenance and disjoint spans without rewriting large views."""
    runner = dict(cli=CLI, executable=sys.executable, pid=os.getpid(), host=platform.node())
    phases = dict(clock["phases"])
    end = time.monotonic() - clock["began"]
    phases["publication"] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    return dict(
        claims(work, data, checks, coverage),
        run_date=date,
        duration_s=end,
        runner_identity=runner,
        task_started_at=clock["started_at"],
        task_ended_at=datetime.now(UTC).isoformat(),
        task_started_monotonic_s=clock["began"],
        task_ended_monotonic_s=clock["began"] + end,
        phase_timings_s=phases,
        phase_timing_basis="disjoint monotonic elapsed spans since task-local start; seconds; publication ends at final payload preparation before atomic canonical commit",
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        verifier_check=next((r for r in checks if r["name"] == "verifier_check"), {}),
        outside_checkout_cold_replay=next((r for r in checks if r["name"] == "cold_replay"), {}),
        source_references=work["source_references"],
        **data["view_references"],
        admitted_views_reference={
            k: data["view_references"][VIEW_FIELDS[k]] for k in ["full", "static", "online"]
        },
        token_trace_views_reference=data["view_references"][VIEW_FIELDS["traces"]],
        code_references=[
            base.ref(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                SPEC,
                "python/carnot/reporting/summ_admission_9893.py",
                "python/carnot/reporting/gsmplus_admission_9880.py",
                "python/carnot/reporting/halueval_admission_9788.py",
                "python/carnot/reporting/tool_cohort_authority_9914.py",
            ]
        ],
        current_work_receipts=[
            build_current_work_receipt(
                run_id=raw.name,
                owner_pid=os.getpid(),
                events=[],
                inference_substrate=SUBSTRATE,
                inference_substrate_class="no_model_load",
                execution_venue="host",
                inference_substrate_details=dict(
                    operation="authenticated_archived_tensor_reduction", generated_tokens=0
                ),
                started_monotonic_ns=clock["started_ns"],
                ended_monotonic_ns=time.monotonic_ns(),
            )
        ],
        methodology="Authenticate pinned Exp9914 and Exp9916–Exp9918 public manifests and all 90 raw float32 dual-pass NPY pairs. Independently reduce the full vocabulary in float64, comparing item summaries and five token trace arrays, including same-pass terminal spill within 1e-12. Derive symmetric causal/centered five-token local mean/max and within-item population z-scores, preserving the preregistered six-feature energy and probability heads (arXiv:2608.18115 inspiration; no efficacy replication). Verify all 900 unique SWE instances and UTF-8 answer byte partitions, CONCOR and diagnostic TokenHD/PALIMPSEST eight-token windows. Publish sealed TRAIN360/CAL240/TEST300 and STREAM360 in twelve blocks of thirty. No model load, inference, generation, training or label access. Integrity only; no efficacy claim.",
    )


def replay(path: Path) -> Json:
    """Rebuild all evidence so rehashing a changed summary cannot legitimize it."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        base.require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for ref in value["code_references"]:
            authenticate(ref)
        stored = base.read(value["work_reference"])
        work = source(Path(stored["root"]))
        base.require(
            stored == dict(root=work["root"], source_references=work["source_references"])
            and value["source_references"] == work["source_references"],
            "work_source_drift",
        )
        data = recompute(work)
        align_traces(work, data)
        views(work, data)
        for key, field in VIEW_FIELDS.items():
            base.require(base.read(value[field]) == data[key], "view_drift")
        expected = claims(
            work, data, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        base.require(
            type(value["experiment_id"]) is int
            and all(value.get(k) == v for k, v in expected.items())
            and value["health_run"].get("affects_gate") is False,
            "aggregate_drift",
        )
        return dict(
            passed=True,
            raw_npy_pairs_verified=len(data["recompute_rows"]),
            token_trace_verified_count=data["token_trace_verified_count"],
            label_access_count=0,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Check private candidates, then record bounded health before canonical commit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261207")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", "--replay", type=Path)
    args = parser.parse_args(argv)
    clock = clock_state()
    stop = threading.Event()
    thread = threading.Thread(target=heartbeat, args=(stop, clock), daemon=True)
    thread.start()
    try:
        if args.verify:
            outcome = replay(args.verify)
            print(json.dumps(outcome), flush=True)
            return int(not outcome["passed"])
        if args.date != "20261207":
            parser.error("date must be 20261207")
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        atomic_json(
            raw / "task-timestamps.json",
            dict(
                task_started_at=clock["started_at"],
                task_started_monotonic_s=clock["began"],
                status="started",
            ),
        )
        progress("auth_before")
        work = source(ROOT)
        mark(clock, "auth")
        progress("raw_recompute_before")
        data = recompute(work)
        mark(clock, "raw_recompute")
        progress("temporal_features_before")
        align_traces(work, data)
        views(work, data)
        base.require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
        mark(clock, "temporal_features")
        progress("view_publish_before")
        serialize_views(work, data, raw)
        mark(clock, "view_publish")
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks")
        candidate = raw / "candidate.json"
        py = str(ROOT / ".venv/bin/python")
        health: Json = dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        )
        for stage in ["preflight", "qualified"]:
            progress(stage + "_before")
            base.publish(
                candidate, build(work, data, checks, coverage, health, raw, args.date, clock)
            )
            for name, arguments in [
                ("cold_replay", [str(ROOT / CLI), "--verify", str(candidate)]),
                ("verifier_check", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
                (
                    "row_lint",
                    ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
                ),
            ]:
                progress(name + "_before")
                receipt = command(
                    name,
                    ["env", "--unset=PYTHONPATH", py, "-u", *arguments],
                    raw / "qa" / stage,
                    300,
                )
                if name == "verifier_check":
                    receipt = verifier_check(receipt)
                    receipt["max_severity"] = max(
                        [
                            0,
                            *[
                                r["max_severity"]
                                for r in receipt.get("verifier_report", {}).get("reports", [])
                            ],
                        ]
                    )
                    receipt["passed"] = receipt["passed"] and receipt["max_severity"] == 0
                checks[:] = [r for r in checks if r["name"] != name] + [receipt]
                progress(name + "_after")
            progress(stage + "_after")
        mark(clock, "owned_gates")
        progress("health_run_before")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        progress("publication_before")
        value = build(work, data, checks, coverage, health, raw, args.date, clock)
        base.require(
            type(value["experiment_id"]) is int
            and value["experiment_id"] == 9919
            and value["task_id"] == TASK
            and value["milestone"] == MILESTONE,
            "publication_identity_drift",
        )
        base.publish(args.output, value)
        atomic_json(
            raw / "task-timestamps.json",
            {
                k: v
                for k, v in value.items()
                if k.startswith("task_")
                or k in {"phase_timings_s", "phase_timing_basis", "duration_s"}
            },
        )
        progress(
            "publication_after "
            + value["honest_verdict"]
            + f" items={value['item_count']} raw_pairs={value['raw_pair_count']} traces={value['token_trace_verified_count']} labels={value['label_access_count']}"
        )
        return int(not value["tool_admission_ready_score"])
    finally:
        stop.set()
        thread.join()
