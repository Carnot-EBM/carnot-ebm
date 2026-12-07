"""Admit frozen NLI-FEVER evidence without opening labels or loading a model.

Float64 replay establishes custody and numerical agreement. The two new heads
are trace-derived diagnostics; this admission measures no predictive efficacy.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any
import unicodedata

from coverage import Coverage
import numpy as np

from carnot.reporting import halueval_admission_9788 as base
from carnot.reporting import tool_admission_9919 as reference
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.fever_admission_9836 import health_run
from carnot.reporting.halueval_admission_9797 import authenticate
from carnot.reporting.pad512_runtime_9774 import ENV
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.v829_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = base.ROOT
NAME = "experiment_9932_v838_nlifever_admission"
TASK = "exp9932-nlifever-admission"
MILESTONE = "2026.12.838"
POLICY = "current_milestone_only_v1"
SUBSTRATE = "no_model_load_v838_nlifever_admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v838_nlifever_admission_9932.py"
SPEC = "openspec/capabilities/v838-nlifever-admission-9932/spec.md"
OWNED = ["python/carnot/reporting/nlifever_admission_9932.py", CLI]
MODEL_ID, MODEL_HASH = reference.MODEL_ID, reference.MODEL_HASH
PINS = {
    9927: (
        "results/experiment_9927_v838_nlifever_cohort_authority.json",
        "sha256:14a03a571c2d6ee1696922e9006bfbdf501072b740758b6a8107eb882934d62f",
    ),
    9929: (
        "results/experiment_9929_v838_nlifever_logits_a.json",
        "sha256:d8c3ea9d81188bee9cf7608a177233a7150899407efbcf3f15c09cc57cbb52cb",
    ),
    9930: (
        "results/experiment_9930_v838_nlifever_logits_b.json",
        "sha256:cdf8140a74bd3f687ff9aba4a2fd7980f066bc43609e1c03082bb1c80da8f606",
    ),
    9931: (
        "results/experiment_9931_v838_nlifever_logits_c.json",
        "sha256:4a9817f0e96fdee81155115a23d58efddcbfd201757afff4351d9aca891f4213",
    ),
}
TEMPLATES = dict(
    conditional="Evidence:\n{evidence}\n\nClaim:\n{claim}",
    unconditional="Claim:\n{claim}",
    L_pad=512,
    max_tokens=500,
    add_bos=False,
    special=False,
)
OFFSET_BASIS = "half-open UTF-8 claim bytes"
FEATURE_NAMES = dict(
    base.NAMES,
    energy_donor=base.NAMES["localized_contrastive_energy"],
    legacy_raw_energy=base.NAMES["raw_energy"],
    localized_energy_summary_11=base.NAMES["localized_contrastive_energy"][:11],
)
FEATURE_NAMES.pop("raw_energy")
ADDITIONS = dict(
    temporal_bipartite_energy=[
        "max_w3_delta_E_tok",
        "mean_w3_delta_E_tok",
        "delta_D_ctx_peak",
        "delta_D_ctx_mean",
        "bipartite_entropy_production_mean",
        "grounding_energy_std",
        "within_claim_z_max_delta_E",
    ],
    temporal_bipartite_prob_control=[
        "max_w3_nll_cond",
        "mean_w3_nll_cond",
        "max_w3_entropy_cond",
        "mean_w3_entropy_cond",
        "nll_cond_peak",
        "nll_cond_std",
        "within_claim_z_max_nll_cond",
    ],
)
VIEW_FIELDS = {
    k: k + "_reference" for k in ["admitted_features", "stream_view", "temporal_bipartite_features"]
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


def progress(message: str) -> None:
    """Flush boundaries while reductions and checks run."""
    print("[exp9932] " + message, flush=True)


def document_hash(text: str) -> str:
    """Match Exp9927's normalized Unicode text encoded as canonical JSON."""
    normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    encoded = json.dumps(normalized, ensure_ascii=False, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def clock_state() -> Json:
    """Initialize solely from this runner's entry, never from an earlier file."""
    return dict(
        began=time.monotonic(), started_at=datetime.now(UTC).isoformat(), boundary=0.0, phases={}
    )


def mark(clock: Json, name: str) -> None:
    """Append a closed interval without changing any earlier interval."""
    base.require(name not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any, clock: Json) -> None:
    """Keep native calls observable at least every 45 seconds."""
    while not stop.wait(45):
        progress(f"heartbeat elapsed_s={time.monotonic() - clock['began']:.1f}")


def source(root: Path) -> Json:
    """Follow only explicit public references; evaluator metadata is never followed."""
    refs = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: base.read(r) for n, r in refs.items()}
    for n, artifact in artifacts.items():
        task = (
            "exp9927-nlifever-cohort-authority"
            if n == 9927
            else f"exp{n}-nlifever-logits-{'abc'[n - 9929]}"
        )
        base.require(
            type(artifact["experiment_id"]) is int
            and artifact["experiment_id"] == n
            and artifact["task_id"] == task
            and artifact["milestone"] == MILESTONE,
            "artifact_identity_drift",
        )
    authority = artifacts[9927]
    fields = [
        "public_roster_reference",
        "protocol_reference",
        "role_seal_reference",
        "inventory_reference",
        *[f"shard_{s}_reference" for s in "ABC"],
    ]
    public, protocol, seal, inventory, *rosters = [base.read(authority[k]) for k in fields]
    references = [*refs.values(), *[authority[k] for k in fields]]
    base.require(
        all(seal[k] == authority[k] for k in [fields[0], fields[1], *fields[4:]])
        and seal["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"]
        and authority["exposure_overlap_count"] == 0
        and not set(inventory["overlap_item_ids"]).intersection(
            r["item_id"] for r in public["rows"]
        ),
        "seal_or_exposure_drift",
    )
    base.require(
        authority["public_roster_contains_no_labels"] is True
        and protocol["templates"] == TEMPLATES
        and protocol["temporal_arms"] == list(ADDITIONS),
        "protocol_drift",
    )
    target = authority["target_model"]
    base.require(
        target["hf_id"] == MODEL_ID
        and target["sha256"] == MODEL_HASH
        and target["inference_invoked"] is False,
        "model_provenance_drift",
    )
    config = artifacts[9929]["qualified_runtime_config_pad512"]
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
        artifact = artifacts[9929 + i]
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
            and work["config"] == config
            and shard["features"]["feature_names"] == FEATURE_NAMES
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
            and artifact["item_count"] == 300
            and artifact["raw_pair_count"] == 30
            and artifact["measurement_error"] is None
            and artifact["spot_check_max_abs_logit_error"] == 0.0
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


def features(conditional: Any, unconditional: Any, tokens: list[int]) -> Json:
    """Use the independent float64 admission reducer, never the collection reducer."""
    value = reference.features(conditional, unconditional, tokens)
    return dict(
        value,
        energy_donor=value["localized_contrastive_energy"],
        legacy_raw_energy=value["raw_energy"],
        localized_energy_summary_11=value["localized_contrastive_energy"][:11],
    )


def trace_values(value: Json) -> Json:
    """Include both unconditional signals in the existing five-signal trace."""
    p = value["token_potentials"]["unconditional"]
    return dict(
        reference.trace_values(value), nll_uncond_t=p["nll_t"], entropy_uncond_t=p["entropy_t"]
    )


def temporal(trace: Json) -> Json:
    """Pool identical complete windows and population z-scores for both heads."""
    signals = {
        k: np.asarray(v, dtype=np.float64)
        for k, v in trace.items()
        if k
        in [
            "delta_E_tok_ctx_t",
            "delta_D_ctx_t",
            "nll_cond_t",
            "entropy_cond_t",
            "entropy_uncond_t",
        ]
    }
    base.require(
        len(signals) == 5
        and len({len(v) for v in signals.values()}) == 1
        and all(v.ndim == 1 and len(v) > 0 and np.isfinite(v).all() for v in signals.values()),
        "temporal_signal_drift",
    )
    e, d, n, h, u = [
        signals[k]
        for k in [
            "delta_E_tok_ctx_t",
            "delta_D_ctx_t",
            "nll_cond_t",
            "entropy_cond_t",
            "entropy_uncond_t",
        ]
    ]

    def windows(v: Any) -> list[float]:
        means = np.asarray([v[i : i + 3].mean() for i in range(max(1, len(v) - 2))])
        return [float(means.max()), float(means.mean())]

    def zmax(v: Any) -> float:
        return float((v.max() - v.mean()) / v.std()) if v.std() else 0.0

    return dict(
        temporal_bipartite_energy=[
            *windows(e),
            float(d.max()),
            float(d.mean()),
            float((u - h).mean()),
            float(e.std()),
            zmax(e),
        ],
        temporal_bipartite_prob_control=[
            *windows(n),
            *windows(h),
            float(n.max()),
            float(n.std()),
            zmax(n),
        ],
    )


def admit(work: Json) -> Json:
    """Verify all frozen rows, cold-reduce 90 pairs, and preserve sealed roles."""
    began = time.monotonic()
    public = work["public"]["rows"]
    base.blind(public)
    base.require(
        len(public) == len({r["cid"] for r in public}) == len({r["item_id"] for r in public}) == 900
        and [r["selection_order"] for r in public] == list(range(900)),
        "population_or_cid_overlap_drift",
    )
    rows, recomputed, additions, units = [], [], [], []
    for index, shard in enumerate(work["shards"]):
        expected = public[300 * index : 300 * (index + 1)]
        table, raw, traces = (
            shard["features"]["rows"],
            shard["raw"]["rows"],
            shard["traces"]["rows"],
        )
        base.require(
            shard["work"]["roster"] == expected
            and len(table) == len(traces) == 300
            and len(raw) == 30
            and [r["selection_order"] for r in raw]
            == list(range(300 * index, 300 * (index + 1), 10)),
            "shard_coverage_drift",
        )
        for j, (identity, row, trace) in enumerate(zip(expected, table, traces, strict=True)):
            base.require(time.monotonic() - began < 3300, "measurement_safety_timeout")
            base.blind(row)
            base.blind(trace)
            tokens, order = row["token_ids"], identity["selection_order"]
            a, b, x, y = [
                identity[k]
                for k in ["answer_start", "answer_end", "answer_start_uncond", "answer_end_uncond"]
            ]
            base.require(
                row["item_id"]
                == identity["item_id"]
                == f"nli_fever:{identity['source_split']}:{identity['source_row_id']}"
                and row["selection_order"] == order
                and row["status"] == "completed"
                and identity["shard"] == "ABC"[index]
                and identity["static_role"]
                == ("TRAIN360" if order < 360 else "CAL240" if order < 600 else "TEST300")
                and identity["source_split"] == ("train" if order < 600 else "dev")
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
                and len(tokens) == identity["answer_token_count"] >= 1
                and identity["claim_sha256"] == document_hash(identity["claim"])
                and identity["evidence_sha256"] == document_hash(identity["evidence"]),
                "identity_or_token_drift",
            )
            value = row["features"]
            core = {
                k: v
                for k, v in value.items()
                if k not in ["energy_donor", "legacy_raw_energy", "localized_energy_summary_11"]
            }
            reference.validate_features(core, len(tokens))
            base.require(
                value["energy_donor"] == value["localized_contrastive_energy"]
                and value["legacy_raw_energy"] == value["raw_energy"]
                and value["localized_energy_summary_11"]
                == value["localized_contrastive_energy"][:11],
                "feature_alias_drift",
            )
            offsets = trace["claim_byte_offsets"]
            frozen = dict(
                item_id=row["item_id"],
                selection_order=order,
                claim_token_ids=tokens,
                answer_token_ids=tokens,
                claim_byte_offsets=offsets,
                answer_byte_offsets=offsets,
                start_byte=[s[0] for s in offsets],
                end_byte=[s[1] for s in offsets],
                trace_dtype="float64",
                spill_alignment=reference.SPILL_ALIGNMENT,
                **trace_values(value),
            )
            base.require(
                reference.difference(trace, frozen) <= 1e-12 and len(offsets) == len(tokens),
                "token_trace_drift",
            )
            encoded = identity["claim"].encode("utf-8")
            base.require(
                all(
                    len(s) == 2
                    and all(type(v) is int for v in s)
                    and 0 <= s[0] < s[1] <= len(encoded)
                    and s[0] == (offsets[k - 1][1] if k else 0)
                    for k, s in enumerate(offsets)
                )
                and offsets[-1][1] == len(encoded),
                "claim_byte_alignment_drift",
            )
            if j % 10 == 0:
                pair = raw[j // 10]
                base.require(
                    pair["item_id"] == row["item_id"] and pair["selection_order"] == order,
                    "raw_identity_drift",
                )
                c, u = [base.read(pair[k]) for k in ["conditional", "unconditional"]]
                base.require(
                    c.dtype == u.dtype == np.dtype("float32")
                    and base.tensor_hash(c) == row["conditional_sha256"]
                    and base.tensor_hash(u) == row["unconditional_sha256"],
                    "raw_tensor_drift",
                )
                actual = features(c, u, tokens)
                diff = reference.difference(actual, value)
                td = reference.difference(
                    trace_values(actual), {k: trace[k] for k in trace_values(actual)}
                )
                base.require(diff <= 1e-12 and td <= 1e-12, "raw_recompute_drift")
                recomputed.append(
                    dict(
                        item_id=row["item_id"],
                        selection_order=order,
                        shard="ABC"[index],
                        max_abs_recompute_diff=diff,
                        max_abs_token_recompute_diff=td,
                        conditional=pair["conditional"],
                        unconditional=pair["unconditional"],
                        status="completed",
                    )
                )
                if len(recomputed) % 15 == 0:
                    progress(
                        f"raw_pairs_complete={len(recomputed)}/90 max_abs_recompute_diff={diff}"
                    )
            shared = {
                k: identity[k]
                for k in [
                    "item_id",
                    "cid",
                    "selection_order",
                    "static_role",
                    "evidence_length_tertile",
                    "answer_token_count",
                ]
            }
            rows.append(dict(shared, features=dict(value)))
        units.append(
            dict(
                shard="ABC"[index],
                item_count=300,
                raw_npy_pairs_verified=30,
                label_access_count=0,
                status="completed",
            )
        )
    progress("raw_recompute_after; temporal_bipartite_derivation_before")
    base.require(len(recomputed) == 90, "raw_pair_coverage_drift")
    frozen_traces = [t for s in work["shards"] for t in s["traces"]["rows"]]
    for row, trace in zip(rows, frozen_traces, strict=True):
        shared = {k: v for k, v in row.items() if k != "features"}
        additions.append(dict(shared, features=temporal(trace)))
        row["features"].update(
            {
                k: row["features"][b] + additions[-1]["features"][k]
                for k, b in zip(
                    ADDITIONS,
                    ["localized_contrastive_energy", "probability_length_rich"],
                    strict=True,
                )
            }
        )
    splits = {
        role: [r for r in rows if r["static_role"] == role]
        for role in ["TRAIN360", "CAL240", "TEST300"]
    }
    base.require(
        [len(v) for v in splits.values()] == [360, 240, 300]
        and [r["stream_order"] for r in public[:360]] == list(range(360))
        and [r["stream_block"] for r in public[:360]] == [i // 30 for i in range(360)],
        "split_or_stream_drift",
    )
    names = dict(
        FEATURE_NAMES,
        **{
            k: base.NAMES[b] + v
            for (k, v), b in zip(
                ADDITIONS.items(),
                ["localized_contrastive_energy", "probability_length_rich"],
                strict=True,
            )
        },
    )
    data = dict(
        rows=rows,
        recompute_rows=recomputed,
        shard_rows=units,
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in recomputed),
        max_abs_token_recompute_diff=max(r["max_abs_token_recompute_diff"] for r in recomputed),
        admitted_features=dict(feature_names=names, splits=splits, rows=rows),
        temporal_bipartite_features=dict(
            feature_names=ADDITIONS,
            rows=additions,
            window_rule="all complete contiguous width-3 window means; short claim once",
            z_rule="population ddof=0; constant=0",
            entropy_production="mean(entropy_uncond_t - entropy_cond_t); signed nats; trace proxy, not semantic SEP",
        ),
        stream_view=dict(
            stream_role="STREAM360",
            protocol=dict(block_size=30, block_count=12, label_delay_blocks=1),
            blocks=[
                dict(
                    block_id=i,
                    fit_blocks=list(range(i)),
                    rows=[
                        dict(r, stream_order=j, stream_block=i)
                        for j, r in enumerate(
                            splits["TRAIN360"][30 * i : 30 * (i + 1)], start=30 * i
                        )
                    ],
                )
                for i in range(12)
            ],
        ),
    )
    progress("temporal_bipartite_derivation_after")
    return data


def serialize_views(work: Json, data: Json, raw: Path, clock: Json) -> None:
    """Hash public sidecars with runner provenance and already closed phase spans."""
    progress("sidecar_hashing_before")
    refs = {}
    for key, field in VIEW_FIELDS.items():
        data[key].update(
            target_model=work["target_model"],
            phase_timings_s=deep_phases(clock),
            phase_timing_basis="closed disjoint monotonic spans since runner entry",
            label_access_count=0,
        )
        path = raw / (key + ".json")
        atomic_json(path, data[key])
        refs[field] = base.ref(path)
    path = raw / "work.json"
    atomic_json(path, dict(root=work["root"], source_references=work["source_references"]))
    data["view_references"] = dict(refs, work_reference=base.ref(path))
    progress("sidecar_hashing_after")


def deep_phases(clock: Json) -> Json:
    """Copy closed spans so later phase appends cannot alter earlier snapshots."""
    return {k: dict(v) for k, v in clock["phases"].items()}


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Execute owned checks and all existing test modules that import this code."""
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
            passed=bool(total) and missing_total == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after")
    return checks, coverage


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Only complete owned checks and numerical custody determine readiness."""
    return int(
        len(data.get("rows", [])) == 900
        and len(data.get("recompute_rows", [])) == 90
        and data.get("max_abs_recompute_diff", float("inf")) <= 1e-12
        and data.get("max_abs_token_recompute_diff", float("inf")) <= 1e-12
        and len(checks) == len(REQUIRED)
        and {r["name"] for r in checks} == set(REQUIRED)
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
    )


def claims(work: Json, data: Json, checks: list[Json], coverage: Json) -> Json:
    """Rederive public aggregates for publication and independent cold replay."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    return dict(
        experiment_id=9932,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        inference_substrate=SUBSTRATE,
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=work["target_model"],
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9932,
        task_classification="synthesis_only",
        honest_verdict="complete_" + verdict + "_v838_nlifever_admission",
        verdict_class=verdict,
        nlifever_admission_ready_score=score,
        admitted_item_count=len(data["rows"]),
        item_count=len(data["rows"]),
        recomputed_raw_pair_count=len(data["recompute_rows"]),
        raw_pair_count=len(data["recompute_rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        max_abs_token_recompute_diff=data["max_abs_token_recompute_diff"],
        label_access_count=0,
        evaluator_labels_unopened=True,
        unique_cid_count=len({r["cid"] for r in data["rows"]}),
        cross_shard_cid_overlap_count=0,
        token_trace_verified_count=len(data["rows"]),
        split_counts={k: len(v) for k, v in data["admitted_features"]["splits"].items()},
        rows=data["recompute_rows"] + data["shard_rows"],
        per_unit_rows=data["recompute_rows"] + data["shard_rows"],
        qualified_runtime_config_pad512=work["config"],
        temporal_addition_names=ADDITIONS,
        sample_size_budget=dict(
            planned_items=900,
            planned_raw_pairs=90,
            model_loads=0,
            measurement_safety_timeout_s=3300,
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
    """Record runner-entry clocks and source custody without reopening any vault."""
    return dict(
        claims(work, data, checks, coverage),
        run_date=date,
        duration_s=clock["boundary"],
        runner_identity=dict(
            cli=CLI,
            executable=sys.executable,
            pid=os.getpid(),
            host=platform.node(),
            run_id=raw.name,
        ),
        task_started_at=clock["started_at"],
        task_started_monotonic_s=clock["began"],
        phase_timings_s=deep_phases(clock),
        phase_timing_basis="append-only disjoint closed monotonic spans since runner entry; final span ends before atomic canonical commit",
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        verifier_check=next((r for r in checks if r["name"] == "verifier_check"), {}),
        source_references=work["source_references"],
        **data["view_references"],
        code_references=[
            base.ref(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                SPEC,
                "python/carnot/reporting/tool_admission_9919.py",
                "python/carnot/reporting/summ_admission_9893.py",
                "python/carnot/reporting/gsmplus_admission_9880.py",
                "python/carnot/reporting/halueval_admission_9788.py",
            ]
        ],
        methodology="Authenticate pinned Exp9927 and Exp9929-9931 public sidecars. Cold-reduce all 90 float32 dual-pass NPY pairs in float64 using the independent admission reducer, comparing complete canonical features and seven token traces within 1e-12. Preserve 900 unique cids, sealed TRAIN360/CAL240/TEST300 and twelve STREAM360 blocks. Append seven matched width-three temporal additions per arm from frozen claim traces. Signed mean unconditional-minus-conditional entropy is a bipartite-inspired trace proxy (https://arxiv.org/abs/2512.05156), not semantic SEP. Temporal pooling inspiration: https://arxiv.org/abs/2608.18115. No model load, extra GPU passes, labels, fitting, generation, or efficacy claim.",
    )


def replay(path: Path) -> Json:
    """Rebuild all data so rehashed tampering cannot legitimate changed claims."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        base.require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for receipt in value["code_references"]:
            authenticate(receipt)
        stored = base.read(value["work_reference"])
        work = source(Path(stored["root"]))
        base.require(
            stored == dict(root=work["root"], source_references=work["source_references"])
            and value["source_references"] == work["source_references"],
            "work_source_drift",
        )
        data = admit(work)
        for key, field in VIEW_FIELDS.items():
            sidecar = base.read(value[field])
            base.require(
                sidecar["target_model"] == work["target_model"]
                and sidecar["label_access_count"] == 0
                and all(
                    value["phase_timings_s"].get(k) == v
                    for k, v in sidecar["phase_timings_s"].items()
                ),
                "sidecar_provenance_drift",
            )
            expected = {
                k: v
                for k, v in sidecar.items()
                if k
                not in [
                    "target_model",
                    "label_access_count",
                    "phase_timings_s",
                    "phase_timing_basis",
                ]
            }
            base.require(expected == data[key], "view_drift")
        expected_claims = claims(
            work, data, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        base.require(
            type(value["experiment_id"]) is int
            and all(value.get(k) == v for k, v in expected_claims.items())
            and value["health_run"].get("affects_gate") is False,
            "aggregate_drift",
        )
        boundary = 0.0
        for span in sorted(value["phase_timings_s"].values(), key=lambda s: s["start_s"]):
            base.require(
                span["start_s"] == boundary
                and span["end_s"] >= boundary
                and span["duration_s"] == span["end_s"] - boundary,
                "phase_timing_drift",
            )
            boundary = span["end_s"]
        base.require(boundary == value["duration_s"], "phase_duration_drift")
        return dict(
            passed=True, admitted_item_count=900, recomputed_raw_pair_count=90, label_access_count=0
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Validate private candidates, run bounded health, then commit the result."""
    clock = clock_state()
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261207")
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
        if args.date != "20261207":
            parser.error("date must be 20261207")
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        progress("shard_authentication_before")
        work = source(ROOT)
        mark(clock, "shard_authentication")
        progress("raw_recompute_before")
        data = admit(work)
        base.require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
        mark(clock, "admission")
        serialize_views(work, data, raw, clock)
        mark(clock, "sidecar_hashing")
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
            cold = (
                "import os,runpy;os.chdir('/tmp');runpy.run_path("
                + repr(str(ROOT / CLI))
                + ",run_name='__main__')"
            )
            for name, arguments in [
                ("cold_replay", ["-I", "-c", cold, "--verify", str(candidate)]),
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
        mark(clock, "publication_preparation")
        value = build(work, data, checks, coverage, health, raw, args.date, clock)
        base.require(
            type(value["experiment_id"]) is int
            and value["experiment_id"] == 9932
            and value["task_id"] == TASK
            and value["milestone"] == MILESTONE,
            "publication_identity_drift",
        )
        base.publish(args.output, value)
        progress(
            f"publication_after {value['honest_verdict']} items={value['admitted_item_count']} raw_pairs={value['recomputed_raw_pair_count']} labels={value['label_access_count']} coverage={coverage['percent_covered']}"
        )
        return int(not value["nlifever_admission_ready_score"])
    finally:
        stop.set()
        thread.join()
