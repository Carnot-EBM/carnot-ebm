"""REQ-REPORT-9810: authenticate dialogue features before any label release.

Archived tensors establish numerical custody, not predictive performance. Only
public references are followed, so even hashing cannot open evaluator labels.
"""

from __future__ import annotations

import argparse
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
from carnot.reporting.current_work_receipt import (
    atomic_json,
    build_current_work_receipt,
    canonical_hash,
)
from carnot.reporting.halueval_admission_9797 import authenticate, health_run
from carnot.reporting.pad512_runtime_9774 import ENV
from carnot.reporting.pad512_runtime_runner_9774 import command
from carnot.reporting.v828_contract import verifier_check
from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = base.ROOT
NAME = "experiment_9810_v829_dialogue_admission"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_dialogue_admission_9810.py"
OWNED = ["python/carnot/reporting/dialogue_admission_9810.py", CLI]
POLICY = "current_milestone_only_v1"
PINS = {
    9809: (
        "results/experiment_9809_v829_contract.json",
        "sha256:3adc7e710d23a0e63475c6e58e0098b30b829adc25ddbf06176ad4fdd85915d3",
    ),
    9774: (
        "results/experiment_9774_v826_pad512_runtime_determinism.json",
        "sha256:d25229b4ebebdb83998ef2aedbed2b5f46595c02ef49b69e629310792e8912d7",
    ),
    9804: (
        "results/experiment_9804_v828_halueval_dialogue_cohort_authority.json",
        "sha256:0197fbdeccca2614899da9be4fdc6c0684eaf26f44c29619ac48aa31544bf341",
    ),
    9805: (
        "results/experiment_9805_v828_dialogue_logits_a.json",
        "sha256:4fa46e55e7a1af4fd903b068e62f35870436b37e7e53ab1276e8c8b4b4ca4198",
    ),
    9806: (
        "results/experiment_9806_v828_dialogue_logits_b.json",
        "sha256:9e3b77ebe527facbc975cae763b4255e6316642c0565a97c71e70ae96fb854a7",
    ),
    9807: (
        "results/experiment_9807_v828_dialogue_logits_c.json",
        "sha256:ece0e7b64ea56013b75d5ebd95f813f095df7b24567342843db1a8fbf3d3c60f",
    ),
}
QA_NAMES = ["cold_replay", "verifier_check", "row_lint"]
REQUIRED = [
    "owned_pytest",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec",
    "owned_statement_coverage",
    *QA_NAMES,
]
VIEW_FIELDS = dict(static="static_feature_view_reference", online="online_stream_view_reference")


def progress(phase: str) -> None:
    """Flush phase boundaries so CPU reductions and child processes remain observable."""
    print("[exp9810] " + phase, flush=True)


def source(root: Path) -> Json:
    """Bind retained public references before reading features; label references stay opaque."""
    refs = {n: dict(path=str(root / p), sha256=h) for n, (p, h) in PINS.items()}
    artifacts = {n: base.read(r) for n, r in refs.items()}
    contract, authority, runtime = [artifacts[n] for n in [9809, 9804, 9774]]
    base.require(
        contract["contract_ready_score"]
        == contract["v828_all_dialogue_shards_retained_score"]
        == contract["v828_dialogue_cohort_retained_score"]
        == 1,
        "retention_not_ready",
    )
    base.require(
        all(contract[f"retained_exp{n}_reference"] == r for n, r in refs.items() if n != 9809),
        "retention_reference_drift",
    )
    config = runtime["qualified_runtime_config_pad512"]
    base.require(
        runtime["pad512_runtime_ready_score"]
        == runtime["dual_pass_isolation_ready_score"]
        == authority["dialogue_cohort_authority_ready_score"]
        == 1
        and config["rung_id"] == base.RUNG
        and config["pad_length"] == 512
        and config["cuda_device_index"] == 1
        and config["env_vars"] == ENV
        and config["execution_mode"] == "single_pass"
        and config["reset_method"] == "memory_clear"
        and config["generated_tokens"] == 0
        and config["llama_kwargs"]["flash_attn"] is True
        and config["llama_kwargs"]["n_batch"] == config["llama_kwargs"]["n_ubatch"] == 512,
        "unqualified_runtime_or_authority",
    )
    public_fields = [
        "public_roster_reference",
        "shard_a_reference",
        "shard_b_reference",
        "shard_c_reference",
    ]
    references = [
        *refs.values(),
        authority["seal_reference"],
        *[authority[k] for k in public_fields],
    ]
    for n in [9805, 9806, 9807]:
        references.extend(
            artifacts[n][k]
            for k in [
                "work_reference",
                "runtime_reference",
                "shard_feature_table_reference",
                "raw_pair_manifest_reference",
            ]
        )
    for reference in references:
        authenticate(reference)
    seal = base.read(authority["seal_reference"])
    base.require(all(seal[k] == authority[k] for k in public_fields), "public_seal_drift")
    protocol = authority["preregistered_protocol"]
    base.require(
        base.read(seal["protocol_reference"]) == protocol
        and all(protocol[k] == v for k, v in base.NAMES.items() if k != "raw_energy"),
        "protocol_drift",
    )
    references.append(seal["protocol_reference"])
    public = base.read(authority["public_roster_reference"])
    shards = []
    for index, letter in enumerate("abc"):
        artifact = artifacts[9805 + index]
        base.require(
            artifact[f"dialogue_logits_{letter}_ready_score"] == 1
            and artifact["qualified_runtime_config_pad512"] == config
            and artifact["selected_rung_id"] == base.RUNG
            and artifact["label_access_count"] == artifact["generated_tokens"] == 0
            and artifact["execution_mode"] == "single_pass",
            "shard_runtime_drift",
        )
        shard = {
            k: base.read(artifact[f])
            for k, f in dict(
                work="work_reference",
                runtime="runtime_reference",
                features="shard_feature_table_reference",
                raw="raw_pair_manifest_reference",
            ).items()
        }
        work = shard["work"]
        base.require(
            work["binding"]
            == canonical_hash({k: v for k, v in work.items() if k != "binding"})
            == shard["features"]["binding"],
            "work_binding_drift",
        )
        base.require(
            work["config"] == config
            and work["protocol"] == protocol
            and work["roster"] == base.read(authority[f"shard_{letter}_reference"])["rows"]
            and shard["features"]["feature_names"] == base.NAMES
            and shard["features"]["rows"] == shard["runtime"]["rows"]
            and shard["raw"]["rows"] == shard["runtime"]["raw_pairs"]
            and shard["runtime"]["error"] is None,
            "sidecar_binding_drift",
        )
        shards.append(shard)
    return dict(
        root=str(root),
        public=public,
        protocol=protocol,
        shards=shards,
        config=config,
        source_references=references,
    )


def admit(work: Json) -> Json:
    """Cold-reduce raw logits only after every sealed response and role has matched."""
    public = work["public"]["rows"]
    base.blind(public)
    base.require(
        len(public) == 900
        and len({r["item_id"] for r in public}) == 900
        and [r["selection_order"] for r in public] == list(range(900)),
        "population_drift",
    )
    base.require(
        all(
            r["static_role"] == ("TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300")
            for i, r in enumerate(public)
        ),
        "role_drift",
    )
    rows: list[Json] = []
    recomputed: list[Json] = []
    for index, shard in enumerate(work["shards"]):
        progress(f"shard_{index}_before")
        expected = public[index * 300 : (index + 1) * 300]
        table, raw = shard["features"]["rows"], shard["raw"]["rows"]
        base.require(
            shard["work"]["roster"] == expected
            and len(table) == 300
            and len(raw) == 30
            and [r["selection_order"] for r in raw] == list(range(0, 300, 10)),
            "shard_coverage_drift",
        )
        for j, (row, identity) in enumerate(zip(table, expected, strict=True)):
            base.blind(row)
            a, b, x, y = [
                identity[k]
                for k in ["answer_start", "answer_end", "answer_start_uncond", "answer_end_uncond"]
            ]
            tokens = row["token_ids"]
            base.require(
                row["item_id"]
                == identity["item_id"]
                == "halueval/dialogue:" + identity["source_row_id"]
                and row["selection_order"] == j
                and row["source_selection_order"] == identity["selection_order"]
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
                and len(tokens) == identity["answer_token_count"],
                "identity_or_token_drift",
            )
            base.require(
                set(row["features"]) == set(base.NAMES)
                and all(
                    np.asarray(row["features"][k], dtype=np.float64).shape == (len(v),)
                    and np.isfinite(np.asarray(row["features"][k], dtype=np.float64)).all()
                    for k, v in base.NAMES.items()
                ),
                "nonfinite_or_malformed_features",
            )
            view = {
                k: identity[k]
                for k in ["item_id", "selection_order", "static_role", "answer_token_count"]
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
                actual = base.features(c, u, tokens)
                diffs = {
                    k: float(np.max(np.abs(np.asarray(actual[k]) - row["features"][k])))
                    for k in base.NAMES
                }
                maximum = max(diffs.values())
                base.require(maximum <= 1e-12, "raw_recompute_drift")
                recomputed.append(
                    dict(
                        item_id=row["item_id"],
                        selection_order=identity["selection_order"],
                        shard="abc"[index],
                        max_abs_recompute_diff=maximum,
                        feature_diffs=diffs,
                        conditional=pair["conditional"],
                        unconditional=pair["unconditional"],
                        status="completed",
                    )
                )
                if len(recomputed) % 10 == 0:
                    progress(f"raw_pairs_complete={len(recomputed)}/90")
        progress(f"shard_{index}_after")
    splits = {
        role: [r for r in rows if r["static_role"] == role]
        for role in ["TRAIN450", "CAL150", "TEST300"]
    }
    ordered = sorted(
        splits["TRAIN450"], key=lambda r: (r["answer_token_count"], r["selection_order"])
    )
    return dict(
        rows=rows,
        recompute_rows=recomputed,
        max_abs_recompute_diff=max(r["max_abs_recompute_diff"] for r in recomputed),
        static=dict(feature_names=base.NAMES, splits=splits),
        online=dict(
            feature_names=base.NAMES,
            blocks=[ordered[i : i + 30] for i in range(0, 450, 30)],
            calibration=splits["CAL150"],
            test=splits["TEST300"],
            protocol=work["protocol"]["online"],
        ),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run current-code checks and AST consumers with no coverage exclusions."""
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
    checks.append(dict(name="zero_preexisting_importers", passed=not consumers, observed=consumers))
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
    """Only executed current-code checks and complete authenticated data establish readiness."""
    return int(
        len(data.get("rows", [])) == 900
        and len(data.get("recompute_rows", [])) == 90
        and data.get("max_abs_recompute_diff", float("inf")) <= 1e-12
        and set(REQUIRED) <= {r["name"] for r in checks}
        and all(r["passed"] for r in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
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
    """Publish feature-only sidecars and attribute only the current CPU admission work."""
    references = {}
    for key in VIEW_FIELDS:
        path = raw / (key + ".json")
        atomic_json(path, data[key])
        references[key] = base.ref(path)
    atomic_json(raw / "work.json", work)
    score = ready(data, checks, coverage)
    verdict = "positive" if score else "null"
    return dict(
        experiment_id=9810,
        milestone="2026.12.829",
        task_id="exp9810-dialogue-admission",
        run_date=date,
        duration_s=duration,
        phase_timings_s=phases,
        phase_timing_basis="cumulative monotonic elapsed seconds from invocation start",
        runner_identity=dict(
            cli=CLI, executable=sys.executable, pid=os.getpid(), host=platform.node()
        ),
        task_classification="synthesis_only",
        random_seed=829810,
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_dialogue_admission_v829",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=health,
        honest_verdict="complete_" + verdict + "_v829_dialogue_admission",
        verdict_class=verdict,
        dialogue_admission_ready_score=score,
        admitted_question_count=len(data["rows"]),
        admitted_response_count=len(data["rows"]),
        designated_raw_pair_count=len(data["recompute_rows"]),
        max_abs_recompute_diff=data["max_abs_recompute_diff"],
        label_access_count=0,
        static_feature_view_reference=references["static"],
        online_stream_view_reference=references["online"],
        qualified_runtime_config_pad512=work["config"],
        rows=data["recompute_rows"],
        per_unit_rows=data["recompute_rows"],
        owned_statement_coverage=coverage,
        gate_check_summary=checks,
        source_references=work["source_references"],
        work_reference=base.ref(raw / "work.json"),
        code_references=[base.ref(ROOT / p) for p in [*OWNED, TEST]],
        preconditions_checked=dict(
            exp9809_retention_authenticated=True,
            public_seal_authenticated=True,
            uniform_exp9774_runtime=True,
            exact_900_item_coverage=True,
            evaluator_labels_unopened=True,
            training_started=False,
            source_references=work["source_references"],
        ),
        sample_size_budget=dict(
            planned_items=900,
            planned_raw_pairs=90,
            model_loads=0,
            training_steps=0,
            health_safety_timeout_s=120,
        ),
        current_work_receipts=[
            build_current_work_receipt(
                run_id=raw.name,
                owner_pid=os.getpid(),
                events=[],
                inference_substrate="cpu_dialogue_admission_v829",
                inference_substrate_details=dict(
                    operation="authenticated_archived_tensor_reduction", generated_tokens=0
                ),
                inference_substrate_class="no_model_load",
                execution_venue="host",
                started_monotonic_ns=started,
                ended_monotonic_ns=time.monotonic_ns(),
            )
        ],
        methodology="Deterministic synthesis of authenticated retained HaluEval/dialogue public evidence. "
        "All 90 archived float32 conditional/unconditional NPY pairs cold-reduced in float64 using "
        "the Exp9804 formulas. Static and length-ordered online feature views only. No model load, "
        "training, generation, evaluator annotation access or predictive efficacy claim.",
    )


def replay(path: Path) -> Json:
    """Reauthenticate and cold-reduce evidence so rehashed claims cannot replace measurements."""
    try:
        value = json.loads(path.read_bytes())
        checksum = value.pop("reproducibility_checksum")
        base.require(checksum == canonical_hash(value), "artifact_checksum_drift")
        for reference in [*value["source_references"], *value["code_references"]]:
            authenticate(reference)
        work = base.read(value["work_reference"])
        base.require(work == source(Path(work["root"])), "work_source_drift")
        data = admit(work)
        for key, field in VIEW_FIELDS.items():
            base.require(base.read(value[field]) == data[key], "view_drift")
        score = ready(data, value["gate_check_summary"], value["owned_statement_coverage"])
        verdict = "positive" if score else "null"
        expected = dict(
            experiment_id=9810,
            milestone="2026.12.829",
            task_id="exp9810-dialogue-admission",
            random_seed=829810,
            target_model="not_applicable_no_model_load",
            MODEL_SPECS=[],
            inference_substrate="cpu_dialogue_admission_v829",
            inference_substrate_class="no_model_load",
            task_classification="synthesis_only",
            generated_tokens=0,
            verifier_is_oracle=False,
            gate_policy=POLICY,
            label_access_count=0,
            dialogue_admission_ready_score=score,
            verdict_class=verdict,
            honest_verdict="complete_" + verdict + "_v829_dialogue_admission",
            admitted_question_count=900,
            admitted_response_count=900,
            designated_raw_pair_count=90,
            max_abs_recompute_diff=data["max_abs_recompute_diff"],
            qualified_runtime_config_pad512=work["config"],
            rows=data["recompute_rows"],
            per_unit_rows=data["recompute_rows"],
        )
        base.require(all(value.get(k) == v for k, v in expected.items()), "aggregate_drift")
        return dict(passed=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Qualify current code, check candidate bytes, then retain historical health separately."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261205")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--verify", type=Path)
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
        if args.date != "20261205":
            parser.error("date must be 20261205")
        raw = args.raw or args.output.parent / "raw" / NAME / str(time.time_ns())
        progress("authentication_before")
        work = source(ROOT)
        phases = {"01_authentication_complete": time.monotonic() - began}
        progress("authentication_after cold_admission_before")
        data = admit(work)
        phases["02_admission_complete"] = time.monotonic() - began
        progress("cold_admission_after owned_gates_before")
        checks, coverage = qualify(raw / "checks")
        phases["03_owned_gates_complete"] = time.monotonic() - began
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
                receipt = command(name, [py, *arguments], raw / "qa" / stage, 600)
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
        phases["04_artifact_gates_complete"] = time.monotonic() - began
        progress("owned_gates_after health_run_before")
        health = health_run(raw / "health")
        phases["05_health_complete"] = time.monotonic() - began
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
        return int(not value["dialogue_admission_ready_score"])
    finally:
        stop.set()
        thread.join()
