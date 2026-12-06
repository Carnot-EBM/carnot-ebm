"""Admit sealed summarization features without reading evaluator annotations.

The independent V834 cold reducer checks archived logits. Admission certifies
custody and numerical consistency; it does not measure predictive performance.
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

from carnot.reporting import gsmplus_admission_9880 as reference
from carnot.reporting import halueval_admission_9788 as base
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
)
from carnot.reporting.fever_admission_9836 import health_run
from carnot.reporting.halueval_admission_9797 import authenticate
from carnot.reporting.pad512_runtime_9774 import ENV
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.summ_cohort_authority_9888 import document_hash, ROLE_FIELDS, TERTILES
from carnot.reporting.v829_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = base.ROOT
NAME = "experiment_9893_v835_summ_admission"
TASK = "exp9893-summ-admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v835_summ_admission_9893.py"
SPEC = "openspec/capabilities/v835-summ-admission-9893/spec.md"
OWNED = ["python/carnot/reporting/summ_admission_9893.py", CLI]
POLICY = "current_milestone_only_v1"
SUBSTRATE = "no_model_load_v835_summ_admission"
MILESTONE = "2026.12.835"
MODEL_ID, MODEL_HASH = reference.MODEL_ID, reference.MODEL_HASH
PINS = {
    9888: (
        "results/experiment_9888_v835_summ_cohort_authority.json",
        "sha256:87da91eddd429425bfd949a275eb4184c6fa6f5694e75ca3b5d5d76ba1f35635",
    ),
    9890: (
        "results/experiment_9890_v835_summ_logits_a.json",
        "sha256:3a1317f76be0cc53cb17e9fda3c311c2980e89489def7cc30b4ee3d7e0da0f5d",
    ),
    9891: (
        "results/experiment_9891_v835_summ_logits_b.json",
        "sha256:1b4daf54dd4b007a666d719c686e38402a2244f1cb9818c9fbd62f8ab2a30fe7",
    ),
    9892: (
        "results/experiment_9892_v835_summ_logits_c.json",
        "sha256:b57d54e316e9182377f1435a330100e28a4d41eca6b47a2ff97d4ea9c7f61cc5",
    ),
}
CONCOR = dict(
    name="Contrastive Grounding Margin",
    diagnostic_only=True,
    formula="mean logp(candidate|document)-mean logp(candidate); same answer tokens; no label-based document choice",
)
TEMPLATES = dict(
    conditional="Document:\n{document}\n\nSummary:\n{candidate}",
    unconditional="Summary:\n{candidate}",
    L_pad=512,
    add_bos=False,
    special=False,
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
difference = reference.difference


def progress(message: str) -> None:
    """Flush each phase so supervised work stays observable."""
    print("[exp9893] " + message, flush=True)


def clock_state() -> Json:
    """Start durable UTC and monotonic task clocks without using file timestamps."""
    return dict(
        began=time.monotonic(),
        started_ns=time.monotonic_ns(),
        started_at=datetime.now(UTC).isoformat(),
        boundary=0.0,
        phases={},
    )


def mark(clock: Json, name: str) -> None:
    """Close one measured span before starting the next phase."""
    end = time.monotonic() - clock["began"]
    clock["phases"][name] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    clock["boundary"] = end
    progress(name + "_after")


def heartbeat(stop: Any, clock: Json) -> None:
    """Keep progress visible during hashing, reductions and subprocess calls."""
    while not stop.wait(45):
        progress(f"heartbeat elapsed_s={time.monotonic() - clock['began']:.1f}")


def source(root: Path) -> Json:
    """Follow authenticated public references, leaving evaluator references opaque."""
    refs = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: base.read(r) for n, r in refs.items()}
    for number, artifact in artifacts.items():
        task = (
            "exp9888-summ-cohort-authority"
            if number == 9888
            else f"exp{number}-summ-logits-{'abc'[number - 9890]}"
        )
        base.require(
            type(artifact["experiment_id"]) is int
            and artifact["experiment_id"] == number
            and artifact["task_id"] == task
            and artifact["milestone"] == MILESTONE,
            "artifact_identity_drift",
        )
    authority = artifacts[9888]
    fields = [
        "public_roster_reference",
        "protocol_reference",
        "role_roster_reference",
        "role_seal_reference",
        "inventory_reference",
        *[f"shard_{s}_reference" for s in "ABC"],
    ]
    references = [*refs.values(), authority["seal_reference"], *[authority[k] for k in fields]]
    seal = base.read(authority["seal_reference"])
    base.require(all(seal[k] == authority[k] for k in fields), "public_seal_drift")
    public = base.read(authority["public_roster_reference"])
    protocol = authority["preregistered_protocol"]
    base.require(base.read(authority["protocol_reference"]) == protocol, "protocol_drift")
    roles = base.read(authority["role_roster_reference"])["rows"]
    role_seal = base.read(authority["role_seal_reference"])
    inventory = base.read(authority["inventory_reference"])
    base.require(
        roles == [{k: r[k] for k in ROLE_FIELDS} for r in public["rows"]]
        and role_seal["role_roster_reference"] == authority["role_roster_reference"]
        and role_seal["protocol_reference"] == authority["protocol_reference"]
        and role_seal["sealed_monotonic_ns"]
        == seal["roles_sealed_monotonic_ns"]
        < seal["label_assignment_monotonic_ns"]
        and not set(inventory["overlap_document_ids"]).intersection(
            r["document_sha256"] for r in public["rows"]
        )
        and authority["prose_shingle_overlap_count"] == 0,
        "role_or_exposure_drift",
    )
    target = authority["target_model"]
    base.require(
        target["hf_id"] == MODEL_ID
        and target["sha256"] == MODEL_HASH
        and target["inference_invoked"] is False,
        "model_provenance_drift",
    )
    base.require(
        all(protocol["features"][k] == v for k, v in base.NAMES.items() if k != "raw_energy")
        and protocol["templates"] == TEMPLATES
        and protocol["concor"] == CONCOR
        and authority["tertile_counts"] == dict.fromkeys(TERTILES, 300),
        "schema_or_category_drift",
    )
    shards = []
    config = artifacts[9890]["qualified_runtime_config_pad512"]
    for i, letter in enumerate("ABC"):
        progress(f"authenticate_shard_{letter}_before")
        artifact = artifacts[9890 + i]
        mapping = dict(
            work="work_reference",
            features="shard_feature_table_reference",
            raw="raw_npy_manifest_reference",
            runtime="runtime_reference",
        )
        shard = {k: base.read(artifact[f]) for k, f in mapping.items()}
        references.extend(artifact[f] for f in mapping.values())
        roster = base.read(authority[f"shard_{letter}_reference"])["rows"]
        work = shard["work"]
        base.require(
            work["binding"] == canonical_hash({k: v for k, v in work.items() if k != "binding"}),
            "work_binding_drift",
        )
        base.require(
            work["roster"] == roster == public["rows"][300 * i : 300 * (i + 1)]
            and work["protocol"] == protocol
            and work["config"] == config
            and shard["features"]["feature_names"] == base.NAMES
            and shard["features"]["rows"] == shard["runtime"]["rows"]
            and shard["raw"]["rows"] == shard["runtime"]["raw_pairs"]
            and shard["runtime"]["error"] is None
            and shard["runtime"]["label_access_count"] == 0,
            "sidecar_binding_drift",
        )
        base.require(
            artifact["label_access_count"] == artifact["generated_tokens"] == 0
            and artifact["spot_check_max_abs_logit_error"] == 0.0
            and artifact["item_count"] == 300
            and artifact["forward_count"] == 600
            and artifact["measurement_error"] is None
            and artifact["raw_npy_pair_count"] == 30
            and artifact["evaluator_vault_opened"] is False
            and artifact["target_model"]["hf_id"] == MODEL_ID
            and artifact["target_model"]["sha256"] == MODEL_HASH
            and artifact["qualified_runtime_config_pad512"] == config,
            "shard_measurement_drift",
        )
        shards.append(shard)
        progress(f"authenticate_shard_{letter}_after")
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
    return dict(
        root=str(root),
        target_model=dict(
            target,
            role="pinned_upstream_gguf_provenance",
            inference_invoked=False,
            inference_weights_loaded=False,
        ),
        public=public,
        protocol=protocol,
        shards=shards,
        config=config,
        source_references=references,
    )


def diagnostics(potentials: Json) -> Json:
    """Reproduce the sealed tail definition and positive context likelihood gain."""
    count = len(potentials["conditional"]["nll_t"])
    start = count - (count + 3) // 4
    gains = -np.asarray(potentials["ctx"]["nll_t"], dtype=np.float64)
    return dict(
        tail_span=dict(
            start=start,
            end=count,
            token_count=count - start,
            definition="final ceil(T/4) response tokens; D spans remain within tail",
            **{
                mode: {key: values[start:] for key, values in stats.items()}
                for mode, stats in potentials.items()
            },
        ),
        concor=dict(
            diagnostic_only=True,
            measured=True,
            formula="logp(candidate|document)-logp(candidate); mean over same answer tokens",
            gain_t=gains.tolist(),
            grounding_margin=float(gains.mean()),
        ),
    )


def features(conditional: Any, unconditional: Any, tokens: list[int]) -> Json:
    """Use V834's independent float64 reducer, without importing the collector."""
    value = reference.features(conditional, unconditional, tokens)
    return dict(value, **diagnostics(value["token_potentials"]))


def validate_features(value: Json, count: int) -> None:
    """Check all public schemas and diagnostic identities, including finite values."""
    base.require(
        set(value)
        == set(base.NAMES) | {"token_potentials", "delta_prm", "pacr", "tail_span", "concor"},
        "feature_schema_drift",
    )
    core = {k: v for k, v in value.items() if k not in {"tail_span", "concor"}}
    reference.validate_features(core, count)
    difference(value, value)
    expected = diagnostics(value["token_potentials"])
    base.require(
        difference({k: value[k] for k in expected}, expected) <= 1e-12, "span_or_concor_drift"
    )


def admit(work: Json) -> Json:
    """Check every sealed identity, then authenticate and cold-reduce all raw pairs."""
    began = time.monotonic()
    public = work["public"]["rows"]
    base.blind(public)
    base.require(
        len(public)
        == len({r["item_id"] for r in public})
        == len({r["source_row_id"] for r in public})
        == len({r["document_sha256"] for r in public})
        == 900
        and [r["selection_order"] for r in public] == list(range(900))
        and all(r["document_sha256"] == document_hash(r["document"]) for r in public),
        "population_drift",
    )
    categories = dict(Counter(r["summary_length_tertile"] for r in public))
    base.require(categories == dict.fromkeys(TERTILES, 300), "tertile_drift")
    rows: list[Json] = []
    recomputed: list[Json] = []
    units: list[Json] = []
    for index, shard in enumerate(work["shards"]):
        progress(f"shard_{index}_before")
        expected = public[300 * index : 300 * (index + 1)]
        table, raw = shard["features"]["rows"], shard["raw"]["rows"]
        base.require(
            shard["work"]["roster"] == expected
            and len(table) == 300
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
                row["item_id"]
                == identity["item_id"]
                == "halueval/summarization:" + identity["source_row_id"]
                and row["selection_order"] == order
                and row["status"] == "completed"
                and identity["static_role"]
                == ("TRAIN450" if order < 450 else "CAL150" if order < 600 else "TEST300")
                and identity["shard"] == "ABC"[index]
                and identity["summary_length_tertile"] == TERTILES[order % 3]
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
            view = {
                k: identity[k]
                for k in [
                    "item_id",
                    "selection_order",
                    "document_sha256",
                    "static_role",
                    "summary_length_tertile",
                    "answer_token_count",
                ]
            }
            published = dict(
                row["features"],
                sentence_span_lift=dict(
                    measured=False,
                    diagnostic_only=True,
                    spans=[],
                    reason="sealed collectors provide no token-to-sentence alignment; tail_span is token-aligned",
                    formula="mean(-delta_nll_ctx_t) over sealed sentence token span",
                ),
            )
            rows.append(dict(view, features=published))
            if j % 10 == 0:
                pair = raw[j // 10]
                progress(f"raw_pair_before={len(recomputed) + 1}/90")
                base.require(pair["item_id"] == row["item_id"], "raw_identity_drift")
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
                base.require(maximum <= 1e-12, "raw_recompute_drift")
                recomputed.append(
                    dict(
                        item_id=row["item_id"],
                        selection_order=order,
                        shard="ABC"[index],
                        max_abs_recompute_diff=maximum,
                        feature_diffs=diffs,
                        conditional=pair["conditional"],
                        unconditional=pair["unconditional"],
                        status="completed",
                    )
                )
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
        progress(f"shard_{index}_after")
    splits = {
        role: [r for r in rows if r["static_role"] == role]
        for role in ["TRAIN450", "CAL150", "TEST300"]
    }
    base.require(
        [len(v) for v in splits.values()] == [450, 150, 300] and len(recomputed) == 90,
        "split_coverage_drift",
    )
    stream = sorted(
        splits["TRAIN450"], key=lambda r: (r["answer_token_count"], r["selection_order"])
    )
    ordered = [
        dict(r, online_role="STREAM450", stream_order=i, stream_block=i // 30)
        for i, r in enumerate(stream)
    ]
    return dict(
        rows=rows,
        recompute_rows=recomputed,
        shard_rows=units,
        tertile_counts=categories,
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in recomputed),
        full=dict(feature_names=base.NAMES, rows=rows),
        static=dict(feature_names=base.NAMES, splits=splits),
        online=dict(
            feature_names=base.NAMES,
            stream_role="STREAM450",
            protocol=dict(block_size=30, block_count=15, label_delay_blocks=1),
            blocks=[
                dict(
                    block_id=i,
                    fit_blocks=list(range(i)),
                    release="predict entire block before evaluator label release",
                    rows=ordered[30 * i : 30 * (i + 1)],
                )
                for i in range(15)
            ],
        ),
    )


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
    """Missing checks fail; repository health and elapsed time have no gate vote."""
    return int(
        len(data.get("rows", [])) == 900
        and len(data.get("recompute_rows", [])) == 90
        and data.get("max_abs_recompute_diff", float("inf")) <= 1e-12
        and len(checks) == len(REQUIRED)
        and {r["name"] for r in checks} == set(REQUIRED)
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
    )


def claims(work: Json, data: Json, checks: list[Json], coverage: Json) -> Json:
    """Derive the same integrity claims for publication and cold replay."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    return dict(
        experiment_id=9893,
        task_id=TASK,
        milestone=MILESTONE,
        gate_policy=POLICY,
        inference_substrate=SUBSTRATE,
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=work["target_model"],
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9893,
        task_classification="synthesis_only",
        honest_verdict="complete_" + verdict + "_v835_summ_admission",
        verdict_class=verdict,
        summ_admission_ready_score=score,
        item_count=len(data["rows"]),
        raw_npy_pairs_verified=len(data["recompute_rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        label_access_count=0,
        evaluator_vault_opened=False,
        tertile_counts=data["tertile_counts"],
        split_counts={k: len(v) for k, v in data["static"]["splits"].items()},
        unique_document_count=len({r["document_sha256"] for r in data["rows"]}),
        duplicate_document_count=0,
        nonfinite_feature_count=0,
        rows=data["recompute_rows"] + data["shard_rows"],
        per_unit_rows=data["recompute_rows"] + data["shard_rows"],
        qualified_runtime_config_pad512=work["config"],
        diagnostic_schema=dict(
            concor="Contrastive Grounding Margin: mean(-delta_nll_ctx_t)",
            tail_span="final ceil(T/4) tokens; spill edges within tail",
            sentence_span_lift=dict(measured=False, reason="no sealed token-to-sentence alignment"),
        ),
        preconditions_checked=dict(
            public_seal_authenticated=True,
            exact_900_item_coverage=True,
            unique_documents=True,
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
    """Seal feature-only views and explicit no-inference process provenance."""
    runner = dict(cli=CLI, executable=sys.executable, pid=os.getpid(), host=platform.node())
    metadata = dict(gate_policy=POLICY, runner_identity=runner)
    views = {k: data[k] for k in ["full", "static", "online"]}
    atomic_json(
        raw / "admitted_views.json",
        dict(views, view_checksums={k: canonical_hash(v) for k, v in views.items()}, **metadata),
    )
    atomic_json(
        raw / "work.json",
        dict(root=work["root"], source_references=work["source_references"], **metadata),
    )
    phases = dict(clock["phases"])
    end = time.monotonic() - clock["began"]
    phases["publication"] = dict(
        start_s=clock["boundary"], end_s=end, duration_s=end - clock["boundary"]
    )
    return dict(
        claims(work, data, checks, coverage),
        run_date=date,
        duration_s=end,
        **metadata,
        task_started_at=clock["started_at"],
        task_ended_at=datetime.now(UTC).isoformat(),
        task_started_monotonic_s=clock["began"],
        task_ended_monotonic_s=clock["began"] + end,
        phase_timings_s=phases,
        phase_timing_basis="disjoint monotonic elapsed spans since task start; seconds",
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        verifier_check=next((r for r in checks if r["name"] == "verifier_check"), {}),
        outside_checkout_cold_replay=next((r for r in checks if r["name"] == "cold_replay"), {}),
        source_references=work["source_references"],
        work_reference=base.ref(raw / "work.json"),
        admitted_views_reference=base.ref(raw / "admitted_views.json"),
        code_references=[
            base.ref(ROOT / p)
            for p in [
                *OWNED,
                TEST,
                SPEC,
                "python/carnot/reporting/gsmplus_admission_9880.py",
                "python/carnot/reporting/halueval_admission_9788.py",
                "python/carnot/reporting/summ_cohort_authority_9888.py",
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
        methodology="Authenticate pinned Exp9888 and Exp9890-Exp9892 public artifacts and all 90 raw float32 dual-pass NPY pairs. "
        "Use the independent V834 cold reducer in float64 for full-vocabulary energy, probability, context lift, confidence slope, tail spans and CONCOR. "
        "Validate 900 independent documents and seal feature-only TRAIN450/CAL150/TEST300 and STREAM450 in 15 causal blocks of 30. "
        "Sentence-span lift remains explicitly unmeasured because no token-to-sentence alignment was sealed. No model load, inference, generation, training or label access. Integrity only; no efficacy claim.",
    )


def replay(path: Path) -> Json:
    """Reauthenticate original sources and repeat reductions to reject rehashed claims."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        base.require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for ref in value["code_references"]:
            authenticate(ref)
        stored = base.read(value["work_reference"])
        work = source(Path(stored["root"]))
        metadata = {k: value[k] for k in ["gate_policy", "runner_identity"]}
        base.require(
            stored
            == dict(root=work["root"], source_references=work["source_references"], **metadata)
            and value["source_references"] == work["source_references"],
            "work_source_drift",
        )
        data = admit(work)
        views = {k: data[k] for k in ["full", "static", "online"]}
        base.require(
            base.read(value["admitted_views_reference"])
            == dict(
                views, view_checksums={k: canonical_hash(v) for k, v in views.items()}, **metadata
            ),
            "view_drift",
        )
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
            passed=True, raw_npy_pairs_verified=len(data["recompute_rows"]), label_access_count=0
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Validate private candidates, record bounded health, then publish canonical JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261206")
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
        if args.date != "20261206":
            parser.error("date must be 20261206")
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        atomic_json(
            raw / "task-timestamps.json",
            dict(
                task_started_at=clock["started_at"],
                task_started_monotonic_s=clock["began"],
                status="started",
            ),
        )
        progress("authentication_before")
        work = source(ROOT)
        mark(clock, "authentication")
        progress("cold_admission_before")
        data = admit(work)
        base.require(time.monotonic() - clock["began"] < 3300, "measurement_safety_timeout")
        mark(clock, "cold_admission")
        progress("owned_gates_before")
        checks, coverage = qualify(raw / "checks")
        mark(clock, "owned_gates")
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
                    600,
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
            mark(clock, stage + "_artifact_gates")
        progress("health_run_before")
        health = health_run(raw / "health")
        mark(clock, "health_run")
        progress("publication_before")
        value = build(work, data, checks, coverage, health, raw, args.date, clock)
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
        progress("publication_after " + value["honest_verdict"])
        return int(not value["summ_admission_ready_score"])
    finally:
        stop.set()
        thread.join()
