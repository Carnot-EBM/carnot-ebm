"""REQ-REPORT-9867: authenticate public features without releasing correctness labels.

Cold tensor reductions certify numerical custody, not predictive performance.
Reference-answer MIG remains unmeasured because those probes do not exist here.
"""

from __future__ import annotations

import argparse
from collections import Counter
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
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
)
from carnot.reporting.fever_admission_9836 import health_run
from carnot.reporting.halueval_admission_9797 import authenticate
from carnot.reporting.pad512_runtime_9774 import ENV
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.v829_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = base.ROOT
NAME = "experiment_9867_v833_prmbench_admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_prmbench_admission_9867.py"
OWNED = ["python/carnot/reporting/prmbench_admission_9867.py", CLI]
POLICY = "current_milestone_only_v1"
SUBSTRATE = "no_model_load_v833_prmbench_admission"
PINS = {
    9862: (
        "results/experiment_9862_v833_prmbench_cohort_authority.json",
        "sha256:3a4eb21184d25a8cc42551a3c652b2f65ad6cc6e8892adba1e62b59754bc6e57",
    ),
    9864: (
        "results/experiment_9864_v833_prmbench_logits_a.json",
        "sha256:f094d218bc3a349669801c5f5b8860fa54fd0b3e989149e7a0732ed49fa9082c",
    ),
    9865: (
        "results/experiment_9865_v833_prmbench_logits_b.json",
        "sha256:88bb7669e9ac1fd54f8c5ed7bf4a6f8ea6f5af7c4c49956316075b9cef1fae8d",
    ),
    9866: (
        "results/experiment_9866_v833_prmbench_logits_c.json",
        "sha256:138c333271b39346a966ed3c22408abb4fe427a68598510e93e660127f6b0bb3",
    ),
}
CATEGORY_COUNTS = dict(
    circular=104,
    confidence=65,
    counterfactual=85,
    deception=63,
    domain_inconsistency=89,
    missing_condition=50,
    redundency=78,
    step_contradiction=66,
)
MIG = dict(
    measured=False,
    value=None,
    citation="https://arxiv.org/abs/2602.01034",
    formula="MIG_k=max(0,L_k-max_{i<k}L_i); L_k=mean log p(reference_answer|question,prefix_1:k)",
    reason="Sealed public shard has no reference answer; dual step passes do not include reference-answer prefix probes.",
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
VIEW_FIELDS = dict(
    full="unified_features_reference",
    static="static_views_reference",
    online="online_views_reference",
)


def progress(message: str) -> None:
    """Flushing makes phase boundaries visible even when a child process is busy."""
    print("[exp9867] " + message, flush=True)


def source(root: Path) -> Json:
    """Follow only public references; upstream scores cannot decide this gate."""
    refs = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: base.read(r) for n, r in refs.items()}
    authority = artifacts[9862]
    fields = [
        "public_roster_reference",
        "protocol_reference",
        "shard_a_reference",
        "shard_b_reference",
        "shard_c_reference",
    ]
    references = [*refs.values(), authority["seal_reference"], *[authority[k] for k in fields]]
    seal = base.read(authority["seal_reference"])
    base.require(all(seal[k] == authority[k] for k in fields), "public_seal_drift")
    public = base.read(authority["public_roster_reference"])
    protocol = authority["preregistered_protocol"]
    sealed = base.read(authority["protocol_reference"])
    base.require(
        {
            k: v
            for k, v in sealed.items()
            if k not in {"gate_policy", "phase_timings_s", "runner_identity"}
        }
        == protocol,
        "protocol_drift",
    )
    base.require(
        all(protocol[k] == v for k, v in base.NAMES.items() if k != "raw_energy")
        and protocol["stepwise_marginal_information_gain"]["measured"] is False
        and protocol["stepwise_marginal_information_gain"]["citation"] == MIG["citation"]
        and authority["category_counts"] == CATEGORY_COUNTS,
        "schema_or_category_drift",
    )
    shards = []
    config = artifacts[9864]["qualified_runtime_config_pad512"]
    for i, letter in enumerate("abc"):
        artifact = artifacts[9864 + i]
        shard = {
            k: base.read(artifact[f])
            for k, f in dict(
                work="work_reference",
                features="shard_features_reference",
                raw="raw_pairs_manifest_reference",
                runtime="runtime_reference",
            ).items()
        }
        references.extend(
            artifact[f]
            for f in [
                "work_reference",
                "shard_features_reference",
                "raw_pairs_manifest_reference",
                "runtime_reference",
            ]
        )
        roster = base.read(authority[f"shard_{letter}_reference"])["rows"]
        work = shard["work"]
        base.require(
            work["binding"] == canonical_hash({k: v for k, v in work.items() if k != "binding"}),
            "work_binding_drift",
        )
        base.require(
            work["roster"] == roster == public["rows"][200 * i : 200 * (i + 1)]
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
            and artifact["item_count"] == 200
            and artifact["forward_count"] == 400
            and artifact["measurement_error"] is None
            and artifact["qualified_runtime_config_pad512"] == config,
            "shard_measurement_drift",
        )
        shards.append(shard)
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
        public=public,
        protocol=protocol,
        shards=shards,
        config=config,
        source_references=references,
    )


def difference(actual: Any, expected: Any) -> float:
    """Compare all nested fields, retaining categorical and unmeasured semantics."""
    if isinstance(actual, dict):
        base.require(
            isinstance(expected, dict) and actual.keys() == expected.keys(), "feature_keys_drift"
        )
        return max([0.0, *[difference(v, expected[k]) for k, v in actual.items()]])
    if isinstance(actual, list):
        base.require(
            isinstance(expected, list) and len(actual) == len(expected), "feature_shape_drift"
        )
        return max([0.0, *[difference(a, b) for a, b in zip(actual, expected, strict=True)]])
    if actual is None or isinstance(actual, str | bool):
        base.require(
            type(actual) is type(expected) and actual == expected, "feature_metadata_drift"
        )
        return 0.0
    base.require(
        type(actual) in (float, int)
        and type(expected) in (float, int)
        and np.isfinite(actual)
        and np.isfinite(expected),
        "nonfinite_or_malformed_features",
    )
    return abs(float(actual) - float(expected))


def features(conditional: Any, unconditional: Any, tokens: list[int]) -> Json:
    """Reduce the raw vocabulary in float64 without calling the collector's reducer."""
    c, u = [np.asarray(z, dtype=np.float64) for z in [conditional, unconditional]]
    base.require(
        c.ndim == 2
        and c.shape == u.shape
        and c.shape[0] == len(tokens)
        and tokens
        and min(tokens) >= 0
        and max(tokens) < c.shape[1]
        and np.isfinite(c).all()
        and np.isfinite(u).all(),
        "raw_shape_or_nonfinite",
    )
    potentials = {}
    for mode, z in [("conditional", c), ("unconditional", u)]:
        centered = z - z.max(axis=1, keepdims=True)
        logp = centered - np.log(np.exp(centered).sum(axis=1, keepdims=True))
        lse = z.max(axis=1) + np.log(np.exp(centered).sum(axis=1))
        energy = -z[np.arange(len(tokens)), tokens]
        potentials[mode] = dict(
            M_t=(-lse).tolist(),
            D_t=(energy[:-1] + lse[1:]).tolist(),
            E_tok_t=energy.tolist(),
            nll_t=(lse + energy).tolist(),
            entropy_t=(-np.sum(np.exp(logp) * logp, axis=1)).tolist(),
        )
    a, b = potentials["conditional"], potentials["unconditional"]
    ctx = {k: (np.asarray(a[k]) - np.asarray(b[k])).tolist() for k in a}
    potentials["ctx"] = ctx
    m, n, h, e = [np.asarray(a[k]) for k in ["M_t", "nll_t", "entropy_t", "E_tok_t"]]
    dm, dn, dh, de = [np.asarray(ctx[k]) for k in ["M_t", "nll_t", "entropy_t", "E_tok_t"]]
    spill = np.asarray(a["D_t"] or [0.0])

    def q(values: Any, quantile: float) -> float:
        return float(np.quantile(values, quantile, method="linear"))

    length = float(np.log1p(len(tokens)))
    vectors = dict(
        localized_contrastive_energy=[
            length,
            m.mean(),
            q(m, 0.9),
            q(m, 0.95),
            m.max(),
            m.std(),
            q(m, 0.95) - q(m, 0.5),
            abs(spill).mean(),
            q(abs(spill), 0.95),
            max(0.0, spill.max()),
            spill.mean(),
            e.mean(),
            q(e, 0.95),
            dm.mean(),
            q(dm, 0.95),
            de.mean(),
        ],
        probability_length_rich=[
            length,
            n.mean(),
            q(n, 0.9),
            q(n, 0.95),
            n.max(),
            n.std(),
            h.mean(),
            q(h, 0.9),
            q(h, 0.95),
            h.max(),
            h.std(),
            dn.mean(),
            q(dn, 0.95),
            dh.mean(),
        ],
        raw_energy=[length, m.mean(), abs(spill).mean(), float(len(tokens) == 1)],
    )
    return dict(
        {k: [float(v) for v in values] for k, values in vectors.items()},
        token_potentials=potentials,
        delta_prm=dict(gain_t=(-dn).tolist(), step_gain=float((-dn).mean()), measured=True),
        stepwise_mig=dict(MIG),
    )


def validate_features(value: Json, count: int) -> None:
    """Check every public feature schema, including the gain sign and absent MIG."""
    base.require(
        set(value) == set(base.NAMES) | {"token_potentials", "delta_prm", "stepwise_mig"},
        "feature_schema_drift",
    )
    for key, names in base.NAMES.items():
        base.require(
            isinstance(value[key], list) and len(value[key]) == len(names), "feature_shape_drift"
        )
    potentials = value["token_potentials"]
    base.require(
        set(potentials) == {"conditional", "unconditional", "ctx"}, "potential_schema_drift"
    )
    for mode in potentials.values():
        base.require(
            set(mode) == {"M_t", "D_t", "E_tok_t", "nll_t", "entropy_t"}, "potential_schema_drift"
        )
        for key, vector in mode.items():
            base.require(
                isinstance(vector, list) and len(vector) == count - (key == "D_t"),
                "potential_shape_drift",
            )
    difference(value, value)
    expected = {
        k: (
            np.asarray(potentials["conditional"][k]) - np.asarray(potentials["unconditional"][k])
        ).tolist()
        for k in potentials["ctx"]
    }
    gains = -np.asarray(expected["nll_t"])
    base.require(
        difference(expected, potentials["ctx"]) <= 1e-12
        and difference(
            value["delta_prm"],
            dict(gain_t=gains.tolist(), step_gain=float(gains.mean()), measured=True),
        )
        <= 1e-12
        and abs(value["delta_prm"]["step_gain"] + value["probability_length_rich"][11]) <= 1e-12
        and value["stepwise_mig"] == MIG,
        "diagnostic_semantics_drift",
    )


def admit(work: Json) -> Json:
    """Match all sealed identities before recomputing every designated tensor pair."""
    began = time.monotonic()
    public = work["public"]["rows"]
    base.blind(public)
    base.require(
        len(public)
        == len({r["item_id"] for r in public})
        == len({r["question_sha256"] for r in public})
        == 600
        and [r["selection_order"] for r in public] == list(range(600)),
        "population_drift",
    )
    categories = dict(Counter(r["category"] for r in public))
    base.require(categories == CATEGORY_COUNTS, "category_drift")
    rows: list[Json] = []
    recomputed: list[Json] = []
    units = []
    for index, shard in enumerate(work["shards"]):
        progress(f"shard_{index}_before")
        expected = public[200 * index : 200 * (index + 1)]
        table, raw = shard["features"]["rows"], shard["raw"]["rows"]
        base.require(
            shard["work"]["roster"] == expected
            and len(table) == 200
            and len(raw) == 20
            and [r["selection_order"] for r in raw] == list(range(0, 200, 10)),
            "shard_coverage_drift",
        )
        for j, (row, identity) in enumerate(zip(table, expected, strict=True)):
            base.require(time.monotonic() - began < 3300, "measurement_safety_timeout")
            base.blind(row)
            order = identity["selection_order"]
            a, b, x, y = [
                identity[k]
                for k in ["answer_start", "answer_end", "answer_start_uncond", "answer_end_uncond"]
            ]
            tokens = row["token_ids"]
            normalized = " ".join(
                unicodedata.normalize("NFKC", identity["question"]).casefold().split()
            )
            base.require(
                identity["question_sha256"] == hashlib.sha256(normalized.encode()).hexdigest()
                and row["item_id"]
                == identity["item_id"]
                == "prmbench/preview:" + identity["source_row_id"]
                and row["selection_order"] == j
                and row.get("source_selection_order", order) == order
                and row.get("static_role", identity["static_role"]) == identity["static_role"]
                and identity["static_role"]
                == ("TRAIN300" if order < 300 else "CAL100" if order < 400 else "TEST200")
                and row["status"] == "completed"
                and identity["shard"] == "abc"[index]
                and 0 < a < b < len(identity["tokens_cond"]) == identity["total_tokens_cond"] <= 512
                and 0
                < x
                < y
                < len(identity["tokens_uncond"])
                == identity["total_tokens_uncond"]
                <= 512
                and identity["tokens_cond"][a:b] == identity["tokens_uncond"][x:y] == tokens
                and len(tokens) == identity["answer_token_count"] >= 2,
                "identity_or_token_drift",
            )
            validate_features(row["features"], len(tokens))
            view = {
                k: identity[k]
                for k in [
                    "item_id",
                    "selection_order",
                    "static_role",
                    "category",
                    "answer_token_count",
                ]
            }
            rows.append(dict(view, features=row["features"]))
            if j % 10 == 0:
                pair = raw[j // 10]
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
                        shard="abc"[index],
                        max_abs_recompute_diff=maximum,
                        feature_diffs=diffs,
                        conditional=pair["conditional"],
                        unconditional=pair["unconditional"],
                        status="completed",
                    )
                )
                if len(recomputed) % 10 == 0:
                    progress(f"raw_pairs_complete={len(recomputed)}/60")
        units.append(
            dict(
                shard="abc"[index],
                item_count=200,
                recomputed_raw_pair_count=20,
                label_access_count=0,
                unit_type="shard",
                status="completed",
            )
        )
        progress(f"shard_{index}_after")
    splits = {
        role: [r for r in rows if r["static_role"] == role]
        for role in ["TRAIN300", "CAL100", "TEST200"]
    }
    stream = sorted(
        splits["TRAIN300"], key=lambda r: (r["answer_token_count"], r["selection_order"])
    )
    ordered = [
        dict(r, online_role="STREAM300", stream_order=i, stream_block=i // 20)
        for i, r in enumerate(stream)
    ]
    return dict(
        rows=rows,
        recompute_rows=recomputed,
        shard_rows=units,
        category_counts=categories,
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in recomputed),
        full=dict(feature_names=base.NAMES, rows=rows),
        static=dict(feature_names=base.NAMES, splits=splits),
        online=dict(
            feature_names=base.NAMES,
            stream_role="STREAM300",
            operator_override=dict(
                block_size=20,
                block_count=15,
                sealed_block_size=30,
                basis="Exp9867 explicit operator task; historical protocol retained",
            ),
            blocks=[
                dict(
                    block_id=i,
                    fit_blocks=list(range(i)),
                    release="predict entire block before evaluator label release",
                    rows=ordered[20 * i : 20 * (i + 1)],
                )
                for i in range(15)
            ],
            protocol=work["protocol"]["online"],
        ),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Gate only owned code and its actual test importers, with no coverage exclusions."""
    raw.mkdir(parents=True, exist_ok=True)
    consumers = code_importers(ROOT, OWNED, TEST)
    tests = sorted({TEST, *(p for p in consumers if p.startswith("tests/"))})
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
    checks = [command(name, argv, raw / "logs", 300) for name, argv in commands]
    checks.append(dict(name="ast_importers", passed=True, observed=consumers, tests=tests))
    cov = Coverage(data_file=str(raw / "coverage"), config_file=False)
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
    return checks, coverage


def ready(data: Json, checks: list[Json], coverage: Json) -> int:
    """Missing checks fail; historical health and measured durations have no vote."""
    return int(
        len(data.get("rows", [])) == 600
        and len(data.get("recompute_rows", [])) == 60
        and data.get("max_abs_recompute_diff", float("inf")) <= 1e-12
        and {r["name"] for r in checks} == set(REQUIRED)
        and len(checks) == len(REQUIRED)
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
    )


def claims(work: Json, data: Json, checks: list[Json], coverage: Json) -> Json:
    """Share derived claims with replay so no second interpretation can drift."""
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "disqualified"
    return dict(
        experiment_id=9867,
        task_id="exp9867-prmbench-admission",
        milestone="2026.12.833",
        gate_policy=POLICY,
        inference_substrate=SUBSTRATE,
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=833867,
        task_classification="synthesis_only",
        honest_verdict="complete_" + verdict + "_v833_prmbench_admission",
        verdict_class=verdict,
        prmbench_admission_ready_score=score,
        admitted_item_count=len(data["rows"]),
        recomputed_raw_pair_count=len(data["recompute_rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        label_access_count=0,
        category_counts=data["category_counts"],
        rows=data["recompute_rows"] + data["shard_rows"],
        per_unit_rows=data["recompute_rows"] + data["shard_rows"],
        qualified_runtime_config_pad512=work["config"],
        stepwise_marginal_information_gain=dict(MIG),
        delta_prm_diagnostics=dict(
            measured=True,
            scope="conditional-versus-unconditional step likelihood-gain diagnostic only; not the paper's reference-answer prefix reward",
            citation="https://openreview.net/forum?id=1uKiakJHan",
            formula="gain_t=-delta_nll_ctx_t; step_gain=mean(gain_t)",
        ),
        preconditions_checked=dict(
            public_seal_authenticated=True,
            exact_600_item_coverage=True,
            unique_questions=True,
            all_eight_categories=True,
            evaluator_labels_unopened=True,
            archived_raw_pairs_authenticated=True,
            training_started=False,
        ),
        sample_size_budget=dict(
            planned_items=600,
            planned_raw_pairs=60,
            model_loads=0,
            training_steps=0,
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
    duration: float,
    phases: Json,
    started: int,
) -> Json:
    """Seal feature-only sidecars and attribute only this process's CPU work."""
    runner = dict(cli=CLI, executable=sys.executable, pid=os.getpid(), host=platform.node())
    metadata = dict(gate_policy=POLICY, phase_timings_s=dict(phases), runner_identity=runner)
    refs = {}
    for key, field in VIEW_FIELDS.items():
        path = raw / (key + "_views.json")
        atomic_json(path, dict(data[key], **metadata))
        refs[field] = base.ref(path)
    path = raw / "work.json"
    atomic_json(
        path, dict(root=work["root"], source_references=work["source_references"], **metadata)
    )
    return dict(
        claims(work, data, checks, coverage),
        **refs,
        run_date=date,
        duration_s=duration,
        **metadata,
        phase_timing_basis="cumulative monotonic elapsed seconds since invocation start",
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        health_run=health,
        source_references=work["source_references"],
        work_reference=base.ref(path),
        code_references=[
            base.ref(ROOT / p)
            for p in [*OWNED, TEST, "openspec/capabilities/prmbench-admission-9867/spec.md"]
        ],
        current_work_receipts=[
            build_current_work_receipt(
                run_id=raw.name,
                owner_pid=os.getpid(),
                events=[],
                inference_substrate=SUBSTRATE,
                inference_substrate_details=dict(
                    operation="authenticated_archived_tensor_reduction", generated_tokens=0
                ),
                inference_substrate_class="no_model_load",
                execution_venue="host",
                started_monotonic_ns=started,
                ended_monotonic_ns=time.monotonic_ns(),
            )
        ],
        methodology="Authenticate sealed public PRMBench evidence, independently cold-reduce 60 float32 dual-pass NPY pairs in float64, "
        "and publish feature-only static and causal online views for 600 unique questions. "
        "Stepwise MIG remains unmeasured: reference-answer prefix probes are absent. "
        "DeltaPRM-inspired step likelihood gain is diagnostic only. Explicit operator override: 15 blocks of 20, replacing the sealed 30-item block schedule. "
        "No model load, generation, training, label access or efficacy claim. OpenReview paper access encountered browser verification; no paper reproduction claimed.",
    )


def replay(path: Path) -> Json:
    """Reauthenticate original evidence and repeat reductions to reject rehashed claims."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        base.require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for reference in value["code_references"]:
            authenticate(reference)
        stored = base.read(value["work_reference"])
        work = source(Path(stored["root"]))
        metadata = {k: value[k] for k in ["gate_policy", "phase_timings_s", "runner_identity"]}
        base.require(
            stored
            == dict(root=work["root"], source_references=work["source_references"], **metadata)
            and value["source_references"] == work["source_references"],
            "work_source_drift",
        )
        data = admit(work)
        for key, field in VIEW_FIELDS.items():
            base.require(base.read(value[field]) == dict(data[key], **metadata), "view_drift")
        expected = claims(
            work, data, value["gate_check_summary"], value["owned_statement_coverage"]
        )
        base.require(all(value.get(k) == v for k, v in expected.items()), "aggregate_drift")
        return dict(passed=True, recomputed_raw_pair_count=len(data["recompute_rows"]))
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Check private candidates first, then record health and publish the sealed result."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261206")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", "--replay", type=Path)
    args = parser.parse_args(argv)
    began, started = time.monotonic(), time.monotonic_ns()
    stop = threading.Event()
    thread = threading.Thread(target=base.heartbeat, args=(stop, began), daemon=True)
    thread.start()
    try:
        if args.verify:
            outcome = replay(args.verify)
            print(json.dumps(outcome), flush=True)
            return int(not outcome["passed"])
        if args.date != "20261206":
            parser.error("date must be 20261206")
        raw = (args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())).resolve()
        progress("authentication_before")
        work = source(ROOT)
        phases = dict(authentication_complete=time.monotonic() - began)
        progress("authentication_after cold_admission_before")
        data = admit(work)
        phases["admission_complete"] = time.monotonic() - began
        progress("cold_admission_after owned_gates_before")
        checks, coverage = qualify(raw / "checks")
        phases["owned_gates_complete"] = time.monotonic() - began
        candidate = raw / "candidate.json"
        py = str(ROOT / ".venv/bin/python")
        health: Json = dict(
            ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
        )
        for stage in ["preflight", "qualified"]:
            progress(stage + "_candidate_before")
            value = build(
                work,
                data,
                checks,
                coverage,
                health,
                raw,
                args.date,
                time.monotonic() - began,
                phases,
                started,
            )
            base.publish(candidate, value)
            for name, arguments in [
                ("cold_replay", [str(ROOT / CLI), "--verify", str(candidate)]),
                ("verifier_check", ["scripts/adversarial_verify.py", str(candidate), "--json"]),
                (
                    "row_lint",
                    ["scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
                ),
            ]:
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
                checks[:] = [r for r in checks if r["name"] != name] + [receipt]
            progress(stage + "_candidate_after")
        phases["artifact_gates_complete"] = time.monotonic() - began
        progress("owned_gates_after health_run_before")
        health = health_run(raw / "health")
        phases["health_complete"] = time.monotonic() - began
        progress("health_run_after publication_before")
        value = build(
            work,
            data,
            checks,
            coverage,
            health,
            raw,
            args.date,
            time.monotonic() - began,
            phases,
            started,
        )
        base.publish(args.output, value)
        progress("publication_after " + value["honest_verdict"])
        return int(not value["prmbench_admission_ready_score"])
    finally:
        stop.set()
        thread.join()
