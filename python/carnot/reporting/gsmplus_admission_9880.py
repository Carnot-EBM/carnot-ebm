"""REQ-REPORT-9880: authenticate public features without releasing correctness labels.

Cold tensor reductions certify numerical custody, not predictive performance.
Reference-answer MIG remains unmeasured because those probes do not exist here.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
import unicodedata
from typing import Any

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
NAME = "experiment_9880_v834_gsmplus_admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_gsmplus_admission_9880.py"
OWNED = ["python/carnot/reporting/gsmplus_admission_9880.py", CLI]
POLICY = "current_milestone_only_v1"
SUBSTRATE = "no_model_load_v834_gsmplus_admission"
MILESTONE = "2026.12.834"
MODEL_ID = "unsloth/Qwen3.8-27B-GGUF"
MODEL_HASH = "sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169"
PINS = {
    9875: (
        "results/experiment_9875_v834_gsmplus_cohort_authority.json",
        "sha256:ef379aa44f675767ee4b59d9499b6686b0da16ffcb960d843546f7a93ef7b7c6",
    ),
    9877: (
        "results/experiment_9877_v834_gsmplus_logits_a.json",
        "sha256:a304e89e66d769ffc51871dfa9acbaea2568893b2e65c17085d1b87caf80bbe7",
    ),
    9878: (
        "results/experiment_9878_v834_gsmplus_logits_b.json",
        "sha256:945b417cc300e58d5ef37c959967f8650f1370e45a49ae9974da94c317134e56",
    ),
    9879: (
        "results/experiment_9879_v834_gsmplus_logits_c.json",
        "sha256:bc6f425e0ad3b729a7b0e152985012381f1728a4d01d78e8912a7b645b646128",
    ),
}
TYPE_COUNTS = {
    name: 180
    for name in (
        "numerical substitution",
        "digit expansion",
        "integer-decimal-fraction conversion",
        "adding operation",
        "reversing operation",
    )
}
ROLE_FIELDS = {
    "item_id",
    "source_row_id",
    "seed_question_sha256",
    "question",
    "perturbation_type",
    "selection_order",
    "static_role",
    "shard",
}
DIAGNOSTICS = dict(
    CoLD="length-debiasing: train-only residualization against log1p(answer length); compare raw and residual scores",
    PACR="step-confidence-slope: frozen within-solution token/step confidence slope; diagnostic only",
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
    static="static_view_reference",
    online="online_stream_view_reference",
)


def progress(message: str) -> None:
    """Flushing makes phase boundaries visible even when a child process is busy."""
    print("[exp9880] " + message, flush=True)


def source(root: Path) -> Json:
    """Follow only public references; upstream scores cannot decide this gate."""
    refs = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: base.read(r) for n, r in refs.items()}
    for number, artifact in artifacts.items():
        task = (
            "exp9875-gsmplus-cohort-authority"
            if number == 9875
            else f"exp{number}-gsmplus-logits-{'abc'[number - 9877]}"
        )
        base.require(
            type(artifact["experiment_id"]) is int
            and artifact["experiment_id"] == number
            and artifact["task_id"] == task
            and artifact["milestone"] == MILESTONE,
            "artifact_identity_drift",
        )
    authority = artifacts[9875]
    fields = [
        "public_roster_reference",
        "protocol_reference",
        "role_roster_reference",
        "role_seal_reference",
        "inventory_reference",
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
        and inventory["overlap_seed_ids"] == []
        and authority["exposure_overlap_count"] == 0,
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
        and protocol["templates"]["L_pad"] == 512
        and protocol["diagnostics"] == DIAGNOSTICS
        and authority["perturbation_type_counts"] == TYPE_COUNTS,
        "schema_or_category_drift",
    )
    shards = []
    config = artifacts[9877]["qualified_runtime_config_pad512"]
    for i, letter in enumerate("abc"):
        artifact = artifacts[9877 + i]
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
            and artifact["raw_pair_count"] == 30
            and artifact["evaluator_vault_opened"] is False
            and artifact["target_model"]["hf_id"] == MODEL_ID
            and artifact["target_model"]["sha256"] == MODEL_HASH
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
        target_model=dict(
            target, role="pinned_upstream_gguf_tokenizer_provenance", inference_invoked=False
        ),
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


def pacr(potentials: Json) -> Json:
    """Positive slope means confidence rises along normalized answer positions."""
    slopes = {}
    for mode in ("conditional", "unconditional"):
        y = np.exp(-np.asarray(potentials[mode]["nll_t"], dtype=np.float64))
        x = np.linspace(0.0, 1.0, len(y), dtype=np.float64)
        centered = x - x.mean()
        slopes[mode + "_slope"] = (
            0.0
            if len(y) == 1
            else float(np.dot(centered, y - y.mean()) / np.dot(centered, centered))
        )
    return dict(
        measured=True,
        diagnostic_only=True,
        step_definition="teacher-forced token position; normalized x=t/(T-1)",
        formula="OLS slope of exp(-nll_t) against normalized token position",
        **slopes,
        ctx_slope=slopes["conditional_slope"] - slopes["unconditional_slope"],
    )


def cold(identity: Json) -> Json:
    """Expose length-ratio inputs without fitting a CoLD residualizer or labels."""
    n = identity["answer_token_count"]
    return dict(
        diagnostic_only=True,
        residualization_measured=False,
        fit_role="TRAIN450 only; fitting deferred to Phase 3",
        answer_token_count=n,
        log1p_answer_length=float(np.log1p(n)),
        conditional_length=identity["total_tokens_cond"],
        unconditional_length=identity["total_tokens_uncond"],
        answer_to_conditional_length_ratio=n / identity["total_tokens_cond"],
        answer_to_unconditional_length_ratio=n / identity["total_tokens_uncond"],
    )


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
        pacr=pacr(potentials),
    )


def validate_features(value: Json, count: int) -> None:
    """Check every public feature schema, including the gain sign and absent MIG."""
    base.require(
        set(value) == set(base.NAMES) | {"token_potentials", "delta_prm", "pacr"},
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
        and difference(value["pacr"], pacr(potentials)) <= 1e-12,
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
        == len({r["seed_question_sha256"] for r in public})
        == len(
            {
                " ".join(unicodedata.normalize("NFKC", r["question"]).casefold().split())
                for r in public
            }
        )
        == 900
        and [r["selection_order"] for r in public] == list(range(900)),
        "population_drift",
    )
    categories = dict(Counter(r["perturbation_type"] for r in public))
    base.require(categories == TYPE_COUNTS, "category_drift")
    rows: list[Json] = []
    recomputed: list[Json] = []
    units = []
    for index, shard in enumerate(work["shards"]):
        progress(f"shard_{index}_before")
        expected = public[300 * index : 300 * (index + 1)]
        table, raw = shard["features"]["rows"], shard["raw"]["rows"]
        base.require(
            shard["work"]["roster"] == expected
            and len(table) == 300
            and len(raw) == 30
            and [r["selection_order"] for r in raw]
            == list(range(index * 300, (index + 1) * 300, 10)),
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

            base.require(
                bool(identity["seed_question_sha256"])
                and row["item_id"]
                == identity["item_id"]
                == "gsmplus/test:" + identity["source_row_id"]
                and row["selection_order"] == order
                and row.get("source_selection_order", order) == order
                and row.get("static_role", identity["static_role"]) == identity["static_role"]
                and identity["static_role"]
                == ("TRAIN450" if order < 450 else "CAL150" if order < 600 else "TEST300")
                and row["status"] == "completed"
                and identity["shard"] == "abc"[index]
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
                    "seed_question_sha256",
                    "static_role",
                    "perturbation_type",
                    "answer_token_count",
                ]
            }
            published = dict(row["features"], cold=cold(identity))
            difference(published["cold"], cold(identity))
            rows.append(dict(view, features=published))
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
                actual = dict(
                    features(c, u, tokens), cold=cold(dict(identity, answer_token_count=c.shape[0]))
                )
                diffs = {k: difference(actual[k], published[k]) for k in actual}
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
                if len(recomputed) % 15 == 0:
                    progress(f"raw_pairs_complete={len(recomputed)}/90")
        units.append(
            dict(
                shard="abc"[index],
                item_count=300,
                recomputed_raw_pair_count=30,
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
        perturbation_type_counts=categories,
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in recomputed),
        full=dict(feature_names=base.NAMES, rows=rows),
        static=dict(feature_names=base.NAMES, splits=splits),
        online=dict(
            feature_names=base.NAMES,
            stream_role="STREAM450",
            schedule=dict(
                block_size=30,
                block_count=15,
                sealed_block_size=30,
                basis="Exp9880 operator schedule: 15 causal delayed blocks of 30",
            ),
            blocks=[
                dict(
                    block_id=i,
                    fit_blocks=list(range(i)),
                    release="predict entire block before evaluator label release",
                    rows=ordered[30 * i : 30 * (i + 1)],
                )
                for i in range(15)
            ],
            protocol=dict(block_size=30, block_count=15, label_delay_blocks=1),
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
        len(data.get("rows", [])) == 900
        and len(data.get("recompute_rows", [])) == 90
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
        experiment_id=9880,
        task_id="exp9880-gsmplus-admission",
        milestone="2026.12.834",
        gate_policy=POLICY,
        inference_substrate=SUBSTRATE,
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model=work["target_model"],
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=9880,
        task_classification="synthesis_only",
        honest_verdict="complete_" + verdict + "_v834_gsmplus_admission",
        verdict_class=verdict,
        gsmplus_admission_ready_score=score,
        item_count=len(data["rows"]),
        raw_pair_count=len(data["recompute_rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        label_access_count=0,
        perturbation_type_counts=data["perturbation_type_counts"],
        rows=data["recompute_rows"] + data["shard_rows"],
        per_unit_rows=data["recompute_rows"] + data["shard_rows"],
        qualified_runtime_config_pad512=work["config"],
        evaluator_vault_opened=False,
        pacr_cold_schema_verified=True,
        diagnostic_schema=dict(
            PACR="ascending normalized-position confidence OLS slope",
            CoLD="answer/conditional and answer/unconditional length ratios; residualization deferred",
        ),
        delta_prm_diagnostics=dict(
            measured=True,
            scope="conditional-versus-unconditional step likelihood-gain diagnostic only; not the paper's reference-answer prefix reward",
            citation="https://openreview.net/forum?id=1uKiakJHan",
            formula="gain_t=-delta_nll_ctx_t; step_gain=mean(gain_t)",
        ),
        preconditions_checked=dict(
            public_seal_authenticated=True,
            exact_900_item_coverage=True,
            unique_questions=True,
            all_five_perturbation_types=True,
            evaluator_labels_unopened=True,
            archived_raw_pairs_authenticated=True,
            training_started=False,
            unique_seed_questions=True,
        ),
        sample_size_budget=dict(
            planned_items=900,
            planned_raw_pairs=90,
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
        path = (
            raw
            / dict(
                full="unified_features.json",
                static="static_view.json",
                online="online_stream_view.json",
            )[key]
        )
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
            for p in [*OWNED, TEST, "openspec/capabilities/gsmplus-admission-9880/spec.md"]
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
        methodology="Authenticate pinned Exp9875 and all three exact V834 shard identities; independently cold-reduce all 90 float32 dual-pass NPY pairs in float64 for 900 unique seed-question items. Publish feature-only TRAIN450/CAL150/TEST300 and STREAM450 in 15 causal delayed blocks of 30. PACR is ascending-position confidence slope; CoLD length ratios are diagnostic inputs, with train-only residual fitting deferred. No model load, generation, training, label access or efficacy claim.",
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
        return dict(passed=True, raw_pair_count=len(data["recompute_rows"]))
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
        return int(not value["gsmplus_admission_ready_score"])
    finally:
        stop.set()
        thread.join()
