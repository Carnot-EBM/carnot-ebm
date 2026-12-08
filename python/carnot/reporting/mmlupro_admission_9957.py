"""Authenticate frozen MMLU-Pro evidence without loading weights or reading labels.

Cold float64 reductions establish numerical custody. The matched seven-value
views are diagnostics and do not establish hallucination-detection efficacy.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from datetime import UTC, datetime
from copy import deepcopy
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
from carnot.reporting import tool_admission_9919 as reference
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.fever_admission_9836 import health_run
from carnot.reporting.halueval_admission_9797 import authenticate
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9957_v840_mmlupro_admission"
TASK = "exp9957-mmlupro-admission"
MILESTONE = "2026.12.840"
POLICY = "current_milestone_only_v1"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v840_mmlupro_admission_9957.py"
SPEC = "openspec/capabilities/v840-mmlupro-admission-9957/spec.md"
OWNED = ["python/carnot/reporting/mmlupro_admission_9957.py", CLI]
MODEL_ID, MODEL_HASH = reference.MODEL_ID, reference.MODEL_HASH
PUBLIC_PIN = "sha256:da3eaf3e6a24e2592655432726542082fd3dca9477c7e6dc175b045d3a19896b"
PINS = {
    9940: (
        "results/experiment_9940_v839_mmlupro_cohort_authority.json",
        "sha256:0d079174c6e4559be2fcb7deb499ef1c956e33a845245613952926142c72cd4a",
    ),
    9954: (
        "results/experiment_9954_v840_mmlupro_logits_a.json",
        "sha256:5c3a47954d3739362dc09e2ae3f81bb3adae4c0b2e38de8ff4cef5b4e4185fa5",
    ),
    9955: (
        "results/experiment_9955_v840_mmlupro_logits_b.json",
        "sha256:34143f15a5a38362879216ea98e0bd2ad8cd4b1b97710acfd926b55bdf58b764",
    ),
    9956: (
        "results/experiment_9956_v840_mmlupro_logits_c.json",
        "sha256:c5665f2272ca7b1f1f4754c7bf3b6e0aec3ef1680e57e886391bc67fc7c11e06",
    ),
}
ROLES = ["TRAIN360", "CAL240", "TEST300"]
DOMAINS = [
    "biology",
    "business",
    "economics",
    "health",
    "history",
    "law",
    "philosophy",
    "psychology",
]
FEATURE_NAMES = dict(
    base.NAMES,
    energy_donor=base.NAMES["localized_contrastive_energy"],
    legacy_raw_energy=base.NAMES["raw_energy"],
    localized_energy_summary_11=base.NAMES["localized_contrastive_energy"][:11],
)
FEATURE_NAMES.pop("raw_energy")
ADDITIONS = dict(
    semantic_residual_energy=[
        "penultimate_free_energy",
        "penultimate_top1_top2_margin",
        "mean_abs_spilled_energy",
        "p95_abs_spilled_energy",
        "contextual_residual_mean",
        "contextual_residual_std",
        "free_energy_dispersion",
    ],
    semantic_residual_prob_control=[
        "penultimate_nll",
        "penultimate_entropy",
        "mean_abs_nll",
        "p95_abs_nll",
        "contextual_residual_mean",
        "contextual_residual_std",
        "nll_dispersion",
    ],
)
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
    admitted_features="admitted_features_reference",
    stream360="stream360_reference",
    token_traces_union="token_traces_union_reference",
)
METHOD = (
    "Authenticate pinned Exp9940 public roster and Exp9954-9956 public evidence. "
    "Independently cold-reduce 90 float32 logit pairs in float64; tolerance 1e-12. "
    "Semantic Energy https://arxiv.org/abs/2508.14496: vocabulary-logit free energy "
    "and top1/top2 margin; no semantic clustering or hidden-layer extraction. "
    "Spilled Energy https://arxiv.org/abs/2602.18671: E_tok[t]-M[t+1], including terminal row. "
    "CORTEX June 2026 https://arxiv.org/abs/2606.31033: frozen-logit scalar adaptation; "
    "conditional-minus-unconditional token energy minus uniform causal predecessor mean; "
    "first predecessor mean zero. No attention weights, hidden states, classifier fitting "
    "or label-persistence smoothing. Matched probability control uses NLL contrasts. "
    "Free-energy dispersion https://arxiv.org/abs/2606.19404: population std of vocabulary "
    "free energy at temperature 1; zero attention-Laplacian hooks, no Laplacian spectrum, "
    "spectral form factor or original Fes detector. Seven matched pooling operators per "
    "head. No model load, inference, generation, labels or efficacy measurement."
)


def progress(message: str) -> None:
    """Flush progress so native reductions cannot appear to be stalled."""
    print("[exp9957] " + message, flush=True)


def clock_state() -> Json:
    """Start at runner entry so preparation never inherits an earlier task clock."""
    return dict(
        began=time.monotonic(), started_at=datetime.now(UTC).isoformat(), boundary=0.0, phases={}
    )


def mark(clock: Json, name: str) -> None:
    """Close a disjoint span without changing any previously published span."""
    base.require(name not in clock["phases"], "duplicate_phase")
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any, clock: Json) -> None:
    """Keep subprocess waits and native calls visible at least every 45 seconds."""
    while not stop.wait(45):
        progress(f"heartbeat elapsed_s={time.monotonic() - clock['began']:.1f}")


def source(root: Path) -> Json:
    """Follow only explicit public references; evaluator references remain opaque."""
    refs = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: base.read(r) for n, r in refs.items()}
    for n, a in artifacts.items():
        task = (
            "exp9940-mmlupro-cohort-authority"
            if n == 9940
            else f"exp{n}-mmlupro-logits-{'abc'[n - 9954]}"
        )
        base.require(
            type(a["experiment_id"]) is int
            and a["experiment_id"] == n
            and a["task_id"] == task
            and a["milestone"] == ("2026.12.839" if n == 9940 else MILESTONE),
            "artifact_identity_drift",
        )
    authority = artifacts[9940]
    base.require(
        authority["public_roster_reference"]["sha256"] == PUBLIC_PIN
        and authority["public_roster_contains_no_labels"] is True,
        "public_roster_pin_drift",
    )
    public = base.read(authority["public_roster_reference"])["rows"]
    seal = base.read(authority["role_seal_reference"])
    base.require(
        seal["public_roster_sha256"] == PUBLIC_PIN
        and seal["roles_sealed_timestamp_ns"]
        == authority["roles_sealed_timestamp_ns"]
        < authority["label_materialization_timestamp_ns"]
        and authority["prior_exposure_overlap_count"] == 0,
        "role_seal_drift",
    )
    target = authority["target_model"]
    base.require(
        target["hf_id"] == MODEL_ID
        and target["sha256"] == MODEL_HASH
        and target["inference_invoked"] is False,
        "model_pin_drift",
    )
    references = [
        *refs.values(),
        authority["public_roster_reference"],
        authority["role_seal_reference"],
    ]
    config = artifacts[9954]["qualified_runtime_config_pad512"]
    shards = []
    for index, letter in enumerate("ABC"):
        progress("authenticate_shard_" + letter + "_before")
        a = artifacts[9954 + index]
        mapping = dict(
            work="work_reference",
            features="shard_features_reference",
            raw="raw_pairs_manifest_reference",
            runtime="runtime_reference",
            traces="token_traces_reference",
        )
        shard = {k: base.read(a[field]) for k, field in mapping.items()}
        references.extend(a[field] for field in mapping.values())
        w, rt = shard["work"], shard["runtime"]
        base.require(
            w["binding"] == canonical_hash({k: v for k, v in w.items() if k != "binding"}),
            "work_binding_drift",
        )
        base.require(
            authority["public_roster_reference"] in w["source_references"]
            and w["config"] == a["qualified_runtime_config_pad512"] == config
            and config["pad_length"] == 512
            and config["generated_tokens"] == 0,
            "source_or_config_drift",
        )
        base.require(
            shard["features"]["feature_names"] == FEATURE_NAMES
            and shard["features"]["rows"] == rt["rows"]
            and shard["raw"]["rows"] == rt["raw_pairs"]
            and shard["traces"]["rows"] == rt["token_traces"]
            and rt["error"] is None
            and rt["label_access_count"] == 0,
            "sidecar_binding_drift",
        )
        base.require(
            a["item_count"] == 300
            and a["raw_pair_count"] == 30
            and a["label_access_count"] == a["generated_tokens"] == 0
            and a["spot_check_max_abs_logit_error"] == 0.0
            and a["target_model"]["hf_id"] == MODEL_ID
            and a["target_model"]["sha256"] == MODEL_HASH,
            "shard_measurement_drift",
        )
        shards.append(shard)
        progress("authenticate_shard_" + letter + "_after")
    return dict(
        root=str(root),
        public=public,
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


def features(conditional: Any, unconditional: Any, tokens: list[int], schema: str) -> Json:
    """Use the independent admission reducer and retain each shard's frozen schema."""
    value = reference.features(conditional, unconditional, tokens)
    value.update(
        energy_donor=value["localized_contrastive_energy"],
        legacy_raw_energy=value["raw_energy"],
        localized_energy_summary_11=value["localized_contrastive_energy"][:11],
    )
    semantic = {}
    for mode, raw in [("conditional", conditional), ("unconditional", unconditional)]:
        z = np.asarray(raw[:-1], dtype=np.float64)
        top = np.partition(z, -2, axis=1)[:, -2:]
        margin = top[:, 1] - top[:, 0]
        energy = value["token_potentials"][mode]["M_t"]
        extra = (
            dict(
                penultimate_logit_free_energy=energy[-1],
                logit_source="final vocabulary projection before softmax; no hidden-layer activations",
            )
            if schema == "C"
            else dict(
                penultimate_free_energy=energy[-1], penultimate_top1_top2_margin=float(margin[-1])
            )
        )
        semantic[mode] = dict(free_energy_t=energy, top1_top2_margin_t=margin.tolist(), **extra)
    value["diagnostics" if schema == "C" else "semantic_energy"] = semantic
    return value


def trace_values(value: Json) -> Json:
    """Normalize both upstream trace schemas using their bound token potentials."""
    p = value["token_potentials"]
    semantic = value["semantic_energy"] if "semantic_energy" in value else value["diagnostics"]
    return dict(
        reference.trace_values(value),
        nll_uncond_t=p["unconditional"]["nll_t"],
        entropy_uncond_t=p["unconditional"]["entropy_t"],
        free_energy_cond_t=semantic["conditional"]["free_energy_t"],
        free_energy_uncond_t=semantic["unconditional"]["free_energy_t"],
        top1_top2_margin_cond_t=semantic["conditional"]["top1_top2_margin_t"],
        top1_top2_margin_uncond_t=semantic["unconditional"]["top1_top2_margin_t"],
        spilled_energy_cond_t=p["conditional"]["D_t"],
        spilled_energy_uncond_t=p["unconditional"]["D_t"],
    )


def residual(values: Any) -> Any:
    """Use a uniform preceding-token mean because frozen logits contain no attention."""
    previous = np.concatenate(([0.0], np.cumsum(values[:-1], dtype=np.float64)))
    return values - previous / np.maximum(1, np.arange(len(values)))


def semantic(trace: Json) -> Json:
    """Apply identical pooling to energy signals and the matched probability control."""
    signals = {
        k: np.asarray(v, dtype=np.float64)
        for k, v in trace.items()
        if k
        in [
            "free_energy_cond_t",
            "top1_top2_margin_cond_t",
            "spilled_energy_cond_t",
            "delta_E_tok_ctx_t",
            "nll_cond_t",
            "entropy_cond_t",
            "nll_uncond_t",
        ]
    }
    base.require(
        len(signals) == 7
        and len({v.shape for v in signals.values()}) == 1
        and all(v.ndim == 1 and len(v) and np.isfinite(v).all() for v in signals.values()),
        "semantic_signal_drift",
    )
    result = {}
    for name, keys in zip(
        ADDITIONS,
        [
            (
                "free_energy_cond_t",
                "top1_top2_margin_cond_t",
                "spilled_energy_cond_t",
                "delta_E_tok_ctx_t",
            ),
            ("nll_cond_t", "entropy_cond_t", "nll_cond_t", "nll_cond_t"),
        ],
        strict=True,
    ):
        primary, secondary, spill, contrast = [signals[k] for k in keys]
        if name.endswith("prob_control"):
            contrast = contrast - signals["nll_uncond_t"]
        r = residual(contrast)
        result[name] = [
            float(v)
            for v in [
                primary[-1],
                secondary[-1],
                abs(spill).mean(),
                np.quantile(abs(spill), 0.95, method="linear"),
                r.mean(),
                r.std(),
                primary.std(),
            ]
        ]
    return result


def stream(rows: list[Json]) -> Json:
    """Preserve all sealed training items while balancing each thirty-item block."""
    queues = {d: deque(r for r in rows if r["domain"] == d) for d in DOMAINS}
    blocks = []
    for i in range(12):
        extras = set(sorted(DOMAINS, key=lambda d: (-len(queues[d]), d))[:6])
        selected = [queues[d].popleft() for d in DOMAINS for _ in range(3 + (d in extras))]
        blocks.append(
            dict(
                block_id=i,
                fit_blocks=list(range(i)),
                domain_counts=dict(Counter(r["domain"] for r in selected)),
                rows=[
                    dict(r, stream_order=30 * i + j, stream_block=i) for j, r in enumerate(selected)
                ],
            )
        )
    base.require(not any(queues.values()), "stream_population_drift")
    return dict(
        stream_role="STREAM360",
        protocol=dict(block_size=30, block_count=12, domain_count=8, label_delay_blocks=1),
        blocks=blocks,
    )


def admit(work: Json) -> Json:
    """Authenticate every row and cold-reduce every archived pair without labels."""
    began = time.monotonic()
    public = work["public"]
    base.blind(public)
    base.require(
        len(public)
        == len({r["item_id"] for r in public})
        == len({r["question_id"] for r in public})
        == 900,
        "population_or_duplicate_drift",
    )
    rows: list[Json] = []
    traces: list[Json] = []
    recomputed: list[Json] = []
    units: list[Json] = []
    for index, shard in enumerate(work["shards"]):
        table, raw, frozen_traces, roster = [
            shard[k]["rows"] if k != "work" else shard[k]["roster"]
            for k in ["features", "raw", "traces", "work"]
        ]
        base.require(
            len(table) == len(frozen_traces) == len(roster) == 300
            and len(raw) == 30
            and [p["selection_order"] for p in raw]
            == list(range(index * 300, (index + 1) * 300, 10)),
            "shard_coverage_drift",
        )
        for j, (row, frozen, prepared) in enumerate(zip(table, frozen_traces, roster, strict=True)):
            base.require(time.monotonic() - began < 3300, "measurement_safety_timeout")
            order = index * 300 + j
            identity = public[order]
            base.blind(row)
            base.blind(frozen)
            tokens = row["token_ids"]
            role = "TRAIN360" if order < 360 else "CAL240" if order < 600 else "TEST300"
            base.require(
                all(prepared.get(k) == v for k, v in identity.items())
                and prepared["selection_order"]
                == row["selection_order"]
                == frozen["selection_order"]
                == order
                and prepared["item_id"]
                == row["item_id"]
                == frozen["item_id"]
                == identity["item_id"]
                == f"mmlupro:{identity['question_id']}"
                and identity["shard_id"] == "ABC"[index]
                and identity["role"] == role
                and identity["domain"] in DOMAINS
                and row["status"] == "completed",
                "identity_or_role_drift",
            )
            a, b = identity["answer_token_span"]["conditional"]
            x, y = identity["answer_token_span"]["unconditional"]
            base.require(
                0 < a < b == identity["token_counts"]["conditional"] <= 512
                and 0 < x < y == identity["token_counts"]["unconditional"] <= 512
                and b - a == y - x == len(tokens) == identity["token_counts"]["answer"]
                and frozen["answer_token_ids"] == tokens
                and all(type(t) is int and t >= 0 for t in tokens),
                "token_alignment_drift",
            )
            if "tokens_cond" in prepared:
                base.require(
                    prepared["tokens_cond"][a:b] == prepared["tokens_uncond"][x:y] == tokens
                    and len(prepared["tokens_cond"]) == b
                    and len(prepared["tokens_uncond"]) == y,
                    "literal_token_drift",
                )
            value = row["features"]
            core = {
                k: v
                for k, v in value.items()
                if k
                not in [
                    "energy_donor",
                    "legacy_raw_energy",
                    "localized_energy_summary_11",
                    "semantic_energy",
                    "diagnostics",
                ]
            }
            reference.validate_features(core, len(tokens))
            reference.difference(value, value)
            base.require(
                value["energy_donor"] == value["localized_contrastive_energy"]
                and value["legacy_raw_energy"] == value["raw_energy"]
                and value["localized_energy_summary_11"]
                == value["localized_contrastive_energy"][:11],
                "feature_alias_drift",
            )
            signals = trace_values(value)
            observed = dict(frozen)
            if index == 2:
                diagnostics = observed.pop("semantic_energy_diagnostics")
                for mode, suffix in [("conditional", "cond"), ("unconditional", "uncond")]:
                    observed["free_energy_" + suffix + "_t"] = diagnostics[mode]["free_energy_t"]
                    observed["top1_top2_margin_" + suffix + "_t"] = diagnostics[mode][
                        "top1_top2_margin_t"
                    ]
                base.require(
                    observed.pop("claim_token_ids") == tokens
                    and observed.pop("claim_byte_offsets") == frozen["answer_byte_offsets"],
                    "claim_alias_drift",
                )
            base.require(
                reference.difference(signals, {k: observed[k] for k in signals}) <= 1e-12
                and frozen["trace_dtype"] == "float64"
                and frozen["spill_alignment"] == reference.SPILL_ALIGNMENT,
                "token_trace_drift",
            )
            offsets = frozen["answer_byte_offsets"]
            base.require(
                len(offsets) == len(tokens)
                and all(
                    len(s) == 2
                    and all(type(v) is int for v in s)
                    and 0 <= s[0] < s[1] <= len(identity["answer_text"].encode())
                    and s[0] == (offsets[k - 1][1] if k else 0)
                    for k, s in enumerate(offsets)
                )
                and offsets[-1][1] == len(identity["answer_text"].encode())
                and frozen["start_byte"] == [s[0] for s in offsets]
                and frozen["end_byte"] == [s[1] for s in offsets],
                "answer_byte_alignment_drift",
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
                actual = features(c, u, tokens, "C" if index == 2 else "AB")
                diff = reference.difference(actual, value)
                td = reference.difference(trace_values(actual), signals)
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
                k: identity[k] for k in ["item_id", "question_id", "role", "domain", "shard_id"]
            }
            shared["selection_order"] = order
            rows.append(
                dict(shared, features={k: value[k] for k in FEATURE_NAMES} | semantic(signals))
            )
            traces.append(
                dict(
                    shared,
                    answer_token_ids=tokens,
                    answer_byte_offsets=offsets,
                    trace_dtype="float64",
                    spill_alignment=reference.SPILL_ALIGNMENT,
                    **signals,
                )
            )
        units.append(
            dict(
                shard="ABC"[index],
                item_count=300,
                raw_npy_pairs_verified=30,
                label_access_count=0,
                status="completed",
            )
        )
    base.require(len(rows) == 900 and len(recomputed) == 90, "union_coverage_drift")
    static: dict[str, Json] = {
        role: dict(role=role, rows=[r for r in rows if r["role"] == role]) for role in ROLES
    }
    base.require([len(s["rows"]) for s in static.values()] == [360, 240, 300], "static_role_drift")
    counts = {
        role: dict(Counter(r["domain"] for r in view["rows"])) for role, view in static.items()
    }
    data = dict(
        rows=rows,
        recompute_rows=recomputed,
        shard_rows=units,
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in recomputed),
        max_abs_token_recompute_diff=max(r["max_abs_token_recompute_diff"] for r in recomputed),
        admitted_features=dict(
            feature_names=FEATURE_NAMES | ADDITIONS, rows=rows, methodology=METHOD
        ),
        static_views=static,
        stream360=stream(static["TRAIN360"]["rows"]),
        token_traces_union=dict(offset_basis="half-open UTF-8 answer bytes", rows=traces),
        domain_counts_by_role=counts,
    )
    progress("raw_recompute_and_feature_derivation_after")
    return data


def serialize_views(work: Json, data: Json, raw: Path, clock: Json) -> None:
    """Hash feature and trace views with immutable closed provenance spans."""
    progress("write_admitted_views_before")
    refs = {}
    for key, field in VIEW_FIELDS.items():
        sidecar = dict(
            data[key],
            target_model=work["target_model"],
            label_access_count=0,
            phase_timings_s=deepcopy(clock["phases"]),
            phase_timing_basis="closed disjoint monotonic spans since runner entry",
        )
        path = raw / (key + ".json")
        atomic_json(path, sidecar)
        refs[field] = base.ref(path)
    refs["static_views_reference"] = {}
    for role, value in data["static_views"].items():
        path = raw / (role + ".json")
        atomic_json(path, value)
        refs["static_views_reference"][role] = base.ref(path)
    data["view_references"] = refs
    progress("admitted_feature_views_and_STREAM360_written")


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run owned code and every importing test, with zero coverage exclusions."""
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
            passed=bool(total) and missing_total == 0 and coverage["excluded"] == 0,
            observed=coverage,
        )
    )
    progress("owned_statement_coverage_after percent=" + str(coverage["percent_covered"]))
    return checks, coverage


def verifier_check(result: Json) -> Json:
    """Accept clean and info-only evidence while rejecting crashes and severe flags."""
    try:
        report = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())
        reports = report["reports"]
        result["passed"] = bool(
            not result["timed_out"]
            and result["exit_code"] in (0, 1)
            and len(reports) >= 1
            and all(
                bool(r.get("loaded"))
                and int(r.get("max_severity", 99)) <= 0
                and all(f.get("severity") == "info" for f in r.get("flags", []))
                for r in reports
            )
        )
        result["verifier_report"] = report
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        result["passed"] = False
    return result


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Historical health and measured wall time never enter this admission gate."""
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
    """Rebuild headline values so changed claims cannot pass cold replay."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    return dict(
        experiment_id=9957,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        inference_substrate="no_model_load_v840_mmlupro_admission",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=work["target_model"],
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9957,
        task_classification="synthesis_only",
        honest_verdict="complete_" + verdict + "_v840_mmlupro_admission",
        verdict_class=verdict,
        mmlupro_admission_ready_score=score,
        item_count=len(data["rows"]),
        raw_pair_recompute_count=len(data["recompute_rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        max_abs_token_recompute_diff=data["max_abs_token_recompute_diff"],
        label_access_count=0,
        duplicate_item_count=0,
        missing_item_count=0,
        nan_count=0,
        inf_count=0,
        evaluator_labels_unopened=True,
        attention_laplacian_hook_count=0,
        hidden_state_hook_count=0,
        domain_counts_by_role=data["domain_counts_by_role"],
        split_counts={r: len(v["rows"]) for r, v in data["static_views"].items()},
        rows=data["recompute_rows"] + data["shard_rows"],
        per_unit_rows=data["recompute_rows"] + data["shard_rows"],
        semantic_feature_names=ADDITIONS,
        qualified_runtime_config_pad512=work["config"],
        methodology=METHOD,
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
    """Bind measured phases and custody references to the exact owned identity."""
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
        phase_timings_s=deepcopy(clock["phases"]),
        phase_timing_basis="append-only disjoint closed monotonic spans since runner entry; final span ends before atomic canonical commit",
        health_run=health,
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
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
    )


def replay(path: Path) -> Json:
    """Rebuild all numerical evidence and views, rejecting rehashed tampering."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        base.require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for receipt in value["code_references"]:
            authenticate(receipt)
        work = source(ROOT)
        base.require(
            value["source_references"] == work["source_references"], "source_reference_drift"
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
        for role, receipt in value["static_views_reference"].items():
            base.require(base.read(receipt) == data["static_views"][role], "static_view_drift")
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
        return dict(passed=True, item_count=900, raw_pair_recompute_count=90, label_access_count=0)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Run private validation, then bounded health, before canonical publication."""
    clock = clock_state()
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
        cold = (
            'import os,runpy;os.chdir("/tmp");runpy.run_path('
            + repr(str(ROOT / CLI))
            + ',run_name="__main__")'
        )
        for stage in ["preflight", "qualified"]:
            progress(stage + "_before")
            base.publish(
                candidate, build(work, data, checks, coverage, health, raw, args.date, clock)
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
                checks[:] = [r for r in checks if r["name"] != name] + [receipt]
                progress(name + "_after passed=" + str(receipt["passed"]))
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
            and value["experiment_id"] == 9957
            and value["task_id"] == TASK
            and value["milestone"] == MILESTONE,
            "publication_identity_drift",
        )
        base.publish(args.output, value)
        progress(
            f"FINAL {value['honest_verdict']} items={value['item_count']} raw_pairs={value['raw_pair_recompute_count']} labels={value['label_access_count']} coverage={coverage['percent_covered']}"
        )
        return int(not value["mmlupro_admission_ready_score"])
    finally:
        stop.set()
        thread.join()
