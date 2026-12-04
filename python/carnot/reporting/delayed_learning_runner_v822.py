"""REQ-REPORT-9731-V822: qualify current code and publish replayable local evidence.

Older tests run only after owned checks and have no effect on readiness. Current
work is cached CPU head fitting, never a model load or a language-model forward.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

from coverage import Coverage
import numpy as np

from carnot.memory import human_online_9099 as learner
from carnot.reporting import delayed_learning_shadows_v822 as shadows
from carnot.reporting import delayed_learning_v822 as d
from carnot.reporting import delayed_learning_worker_v822 as worker
from carnot.reporting.current_work_receipt import (
    build_current_work_receipt,
    validate_current_work_receipt,
)
from carnot.reporting.primary_publication import publish_primary
from carnot.reporting.v709_execution import child

REQUIRED = {"owned_tests", "ruff_check", "ruff_format", "mypy", "spec_coverage", "owned_coverage"}


def qualify(raw: Path) -> tuple[list[d.Json], d.Json]:
    """Trace owned unit and actual exit children, with no coverage exclusions."""
    raw.mkdir(parents=True, exist_ok=True)
    tests = sorted(
        {
            d.TEST,
            *(
                str(p.relative_to(d.ROOT))
                for p in (d.ROOT / "tests/python").rglob("test_*.py")
                if "delayed_learning_v822" in p.read_text()
                or "delayed_learning_runner_v822" in p.read_text()
                or "delayed_learning_worker_v822" in p.read_text()
                or "delayed_learning_shadows_v822" in p.read_text()
            ),
        }
    )
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\nparallel = true\npatch = subprocess, _exit\ninclude =\n"
        + "".join("    " + str(d.ROOT / p) + "\n" for p in d.OWNED)
        + "[report]\nexclude_lines =\n"
    )
    py = str(d.ROOT / ".venv/bin/python")
    specs = [
        (
            "owned_tests",
            [
                "env",
                "--unset=PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
                py,
                "-m",
                "coverage",
                "run",
                "--rcfile=" + str(config),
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
        ("ruff_check", [py, "-m", "ruff", "check", *d.OWNED, *tests]),
        ("ruff_format", [py, "-m", "ruff", "format", "--check", *d.OWNED, *tests]),
        ("mypy", [py, "-m", "mypy", "--strict", "--follow-imports=silent", *d.OWNED]),
        ("spec_coverage", [py, "scripts/check_spec_coverage.py", *tests]),
    ]
    receipts = [child(name, argv, raw / "logs", deadline=300, heartbeat=30) for name, argv in specs]
    cov = Coverage(data_file=str(raw / ".coverage"), config_file=str(config))
    cov.combine(data_paths=[str(raw)], strict=False, keep=True)
    cov.save()
    files = []
    for path in d.OWNED:
        _, statements, excluded, missing, _ = cov.analysis2(str(d.ROOT / path))
        files.append(
            dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
        )
    complete = all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
    report = raw / "coverage.json"
    cov.json_report(outfile=str(report))
    coverage = dict(
        complete=complete,
        percent=100
        * (1 - sum(len(r["missing"]) for r in files) / max(1, sum(r["statements"] for r in files))),
        files=files,
        data_reference=d.ref(raw / ".coverage"),
        report_reference=d.ref(report),
    )
    receipts.append(
        dict(
            name="owned_coverage",
            passed=complete,
            exit_code=0 if complete else 1,
            coverage_reference=d.ref(report),
        )
    )
    return receipts, coverage


def validated(receipts: list[d.Json], coverage: d.Json) -> bool:
    """Bind real command logs and statement data; an empty check list always fails."""
    if (
        {r["name"] for r in receipts} != REQUIRED
        or not all(r["passed"] for r in receipts)
        or coverage.get("complete") is not True
    ):
        return False
    try:
        for receipt in receipts:
            if receipt["name"] != "owned_coverage":
                for stream in ["stdout", "stderr"]:
                    if (
                        d.ref(Path(receipt[stream + "_path"]))["sha256"]
                        != receipt[stream + "_sha256"]
                    ):
                        return False
        if d.ref(Path(coverage["data_reference"]["path"])) != coverage["data_reference"]:
            return False
        cov = Coverage(data_file=coverage["data_reference"]["path"], config_file=False)
        cov.set_option("report:exclude_lines", [])
        cov.load()
        measured = []
        for path in d.OWNED:
            _, statements, excluded, missing, _ = cov.analysis2(str(d.ROOT / path))
            measured.append(
                dict(path=path, statements=len(statements), excluded=excluded, missing=missing)
            )
        return measured == coverage["files"] and all(
            z["statements"] and not z["excluded"] and not z["missing"] for z in measured
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def execute(items: list[d.Json], work: d.Json, raw: Path, *, recovery: bool = True) -> d.Json:
    """Seal every stream and all shadow copies before evaluator TEST access."""
    states, recovery_rows, manifest, shadow_rows, diagnostic_rows = [], [], [], [], []
    began = time.monotonic()
    for item in items:
        if time.monotonic() - began >= 3300:
            raise ValueError("measurement_safety_timeout")
        request, labels = item["request"], item["labels"]
        sid = request["stream_id"]
        directory = raw / sid
        d.progress("stream_before_" + sid)
        d.atomic_json(directory / "request.json", request)
        d.atomic_json(directory / "labels.json", dict(labels=labels))
        state = worker.drive(request, directory / "store", directory / "labels.json")
        if (
            len(state["rows"]) != 90
            or state["acknowledgments"] != list(range(5))
            or state["pending"]
            or len(state["rollback_checks"]) != 25
            or any(
                z["sealed_groups"] < z["group"] + 2
                for z in state["events"]
                if z["kind"] == "feedback" and z["group"] < 4
            )
        ):
            raise ValueError("causal_execution")
        states.append(state)
        manifest.append(
            dict(
                stream_id=sid,
                request=d.ref(directory / "request.json"),
                labels=d.ref(directory / "labels.json"),
                state=d.ref(directory / "store/state.json"),
            )
        )
        if recovery and sid == items[0]["request"]["stream_id"]:
            for point in work["protocol"]["recovery"]["hard_exits"]:
                target = directory / point
                argv = [
                    "env",
                    "--unset=PYTHONPATH",
                    "--chdir=/tmp",
                    str(d.ROOT / ".venv/bin/python"),
                    "-u",
                    str(d.ROOT / d.CLI),
                    "--worker",
                    str(directory / "request.json"),
                    str(target),
                    str(directory / "labels.json"),
                ]
                hard = child(
                    point,
                    argv + ["--crash", point],
                    raw / "recovery_logs",
                    expected=73,
                    deadline=90,
                )
                interrupted = json.loads((target / "state.json").read_bytes())
                d.atomic_json(target / "interrupted.json", interrupted)
                resumed = child(point + "_resume", argv, raw / "recovery_logs", deadline=90)
                final = json.loads((target / "state.json").read_bytes())
                recovery_rows.append(
                    dict(
                        check=point,
                        hard_exit=hard,
                        resume=resumed,
                        interrupted_state=d.ref(target / "interrupted.json"),
                        final_state=d.ref(target / "state.json"),
                        uninterrupted_hash=d.canonical_hash(state),
                        resumed_hash=final["sha256"],
                        prediction_equal=final["state"]["rows"] == state["rows"],
                        passed=hard["passed"]
                        and resumed["passed"]
                        and final["state"] == state
                        and bool(interrupted["state"]["pending"]),
                    )
                )
        audit = work["shadows"].get("9225", {}).get("authority", {}).get("audit_seeds")
        tracking = work["shadows"].get("9244", {}).get("authority", {}).get("proxy_delay_seeds")
        audit_map = (
            {(z["qid"], d.SIBLINGS.index(z["sibling"])): z["audit_u"] for z in audit}
            if audit is not None
            else None
        )
        track_map = (
            {(z["qid"], d.SIBLINGS.index(z["sibling"])): z["tracking_u"] for z in tracking}
            if tracking is not None
            else None
        )
        shadow_rows.extend(shadows.replay(request, labels, audit_map, track_map))
        diagnostic_rows.extend(shadows.diagnostics(request, state, labels))
        d.progress("stream_after_" + sid)
    data = dict(
        streams=manifest,
        recovery_rows=recovery_rows,
        shadow_rows=shadow_rows,
        diagnostic_rows=diagnostic_rows,
    )
    for name, value in [
        (
            "online",
            [
                dict(
                    row,
                    stream_id=item["request"]["stream_id"],
                    raw_logit=state["snapshots"][0 if row["group"] < 2 else 2 * (row["group"] - 1)][
                        "logits"
                    ][row["arm"]]["online"][row["group"]][row["sibling"]],
                    prediction_logical_timestamp=next(
                        z["logical_timestamp"]
                        for z in state["events"]
                        if z["kind"] == "prediction" and z["group"] == row["group"]
                    ),
                )
                for item, state in zip(items, states, strict=True)
                for row in state["rows"]
            ],
        ),
        (
            "raw_logits",
            [
                dict(
                    stream_id=item["request"]["stream_id"],
                    online_qids=item["request"]["online_qids"],
                    retention_qids=item["request"]["retention_qids"],
                    snapshots=state["snapshots"],
                )
                for item, state in zip(items, states, strict=True)
            ],
        ),
        ("shadows", shadow_rows),
        ("deferral", [z for z in shadow_rows if z["regime"] != "ca_ocrc"]),
        ("ca_ocrc", [z for z in shadow_rows if z["regime"] == "ca_ocrc"]),
        ("diagnostics", diagnostic_rows),
    ]:
        path = raw / (name + ".json")
        d.atomic_json(path, dict(rows=value))
        data[name + "_reference"] = d.ref(path)
    return data


def scored_rows(items: list[d.Json], data: d.Json) -> list[d.Json]:
    """Reduce released online errors from sealed predictions, with no TEST selection."""
    lookup = {item["request"]["stream_id"]: item["labels"] for item in items}
    return [
        dict(
            z,
            qid=z["original_qid"],
            p_error=z["value"],
            label=lookup[z["stream_id"]][z["group"]][z["sibling"]],
            metric="Brier",
            value=(z["value"] - lookup[z["stream_id"]][z["group"]][z["sibling"]]) ** 2,
            absolute_metric=(z["value"] - lookup[z["stream_id"]][z["group"]][z["sibling"]]) ** 2,
            numerator=(z["value"] - lookup[z["stream_id"]][z["group"]][z["sibling"]]) ** 2,
        )
        for z in d.read(data["online_reference"])["rows"]
    ]


def build(
    work: d.Json,
    data: d.Json,
    validation: list[d.Json],
    coverage: d.Json,
    health: d.Json,
    raw: Path,
    started: int,
    timings: d.Json,
) -> d.Json:
    """Publish readiness for causal measurement even when no learning gain is claimed."""
    rows = scored_rows(d.requests(work), data) if data else []
    conditions = dict(
        authenticated=bool(work["checks"]) and all(z["passed"] for z in work["checks"]),
        complete_causal_predictions=len(rows) == 900 and len(data.get("streams", [])) == 10,
        hard_exit_recovery=len(data.get("recovery_rows", [])) == 3
        and all(z["passed"] for z in data.get("recovery_rows", [])),
        current_code_checks=validated(validation, coverage),
    )
    ready = int(all(conditions.values()))
    verdict = "null" if ready else "blocked"
    d.atomic_json(raw / "work.json", work)
    d.atomic_json(raw / "data.json", data)
    end = time.monotonic_ns()
    receipt = build_current_work_receipt(
        run_id=raw.name,
        owner_pid=os.getpid(),
        events=[],
        execution_venue="host",
        inference_substrate="cached_cpu_delayed_binary_energy_head_updates"
        if rows
        else "precondition_authentication_only",
        inference_substrate_details=dict(
            operation="scipy_initial_fit_and_numpy_adagrad_replay" if rows else "no_fit",
            model_loads=0,
            generated_tokens=0,
        ),
        inference_substrate_class="no_model_load" if rows else "blocked_no_run",
        started_monotonic_ns=started,
        ended_monotonic_ns=end,
    )
    primary = data.get("online_reference")
    raw_logits = data.get("raw_logits_reference")
    result = dict(
        experiment_id=9731,
        task_id=d.TASK,
        milestone="2026.12.822",
        run_date="20261202",
        schema="v822-delayed-learning-v1",
        gate_policy=d.POLICY,
        honest_verdict="complete_" + verdict + "_delayed_learning",
        verdict_class=verdict,
        flagged_adversarial=False,
        online_predictions_ready_score=ready,
        required_checks_passed=conditions["current_code_checks"],
        acceptance_gates=[
            dict(
                name=k,
                passed=v,
                principle="Frozen causal execution and owned checks qualify measurement; gain and health cannot change readiness.",
            )
            for k, v in conditions.items()
        ],
        gate_check_summary=work["checks"],
        shadow_gate_check_summary=work["shadow_checks"],
        preconditions_checked=[
            dict(
                resource=z["path"] + ":" + z["artifact_field"],
                available=z["observed"] not in ["missing_file", "missing_field"],
                receipt=z,
            )
            for z in work["checks"] + work["shadow_checks"]
        ],
        rows=rows,
        sample_size_budget=dict(
            intended=900,
            attempted=len(rows),
            completed=len(rows),
            failed=0,
            censored=900 - len(rows),
            effective_independent_groups=len({z["qid"] for z in rows}),
        ),
        independent_units=dict(
            online_qids=50 if rows else 0,
            streams=10 if rows else 0,
            retention_qids=100 if rows else 0,
            repeated_retention_does_not_multiply_n=True,
        ),
        verifier_is_oracle=False,
        independent_generalization_score=0,
        claim_scope=dict(
            exposure_scope="previously exposed human development panel",
            independent_generalization_score=0,
            allowed_claims=[
                "Causal cached-feature continuous learning and exact recovery only; no independent-verifier or scientific-benefit claim."
            ],
        ),
        MODEL_SPECS=[],
        model_invocation_status="not_requested",
        requested_inference_substrate_class="no_model_load",
        inference_substrate_class=receipt["inference_substrate_class"],
        inference_substrate=receipt["inference_substrate"],
        current_llm_invocations=0,
        generated_tokens=0,
        model_invocation_counts=dict(
            receipt["invocation_counts"],
            current_llm_invocations=0,
            generated_tokens=0,
            forward_calls_attempted=0,
            forward_calls_completed=0,
            forward_calls_failed=0,
        ),
        current_work_receipts=[receipt],
        duration_s=(end - started) / 1e9,
        phase_timings_s=timings,
        random_seed=d.SEED,
        reproducibility_checksum=d.canonical_hash(
            dict(
                sources=work["sources"],
                code=work["code_config_hashes"],
                seed=d.SEED,
                protocol=work.get("protocol"),
            )
        ),
        source_references=work["sources"],
        code_config_hashes=work["code_config_hashes"],
        work_reference=d.ref(raw / "work.json"),
        data_reference=d.ref(raw / "data.json"),
        validation_receipts=validation,
        owned_statement_coverage=coverage,
        health_run=health,
        online_prediction_reference=primary,
        retention_prediction_reference=raw_logits,
        raw_logit_reference=raw_logits,
        durable_state_reference=data.get("streams", []),
        recovery_rows=data.get("recovery_rows", []),
        shadow_deferral_prediction_reference=data.get("deferral_reference"),
        shadow_ca_ocrc_prediction_reference=data.get("ca_ocrc_reference"),
        partial_verification_label_cost=dict(
            queried=sum(z["query_numerator"] for z in data.get("shadow_rows", [])),
            total=len(data.get("shadow_rows", [])),
            scope="separate counterfactual query policies; repeated policies do not multiply independent groups",
        ),
        shadow_diagnostic_reference=data.get("diagnostics_reference"),
        v822_evalue_shadow_summary=dict(
            non_interfering=True,
            reference=data.get("diagnostics_reference"),
            tracks=[z[0] for z in shadows.TRACKS[:5]],
            scope="descriptive_proxy_not_paper_replication",
            summaries={
                name: dict(
                    count=len(values),
                    mean=float(np.mean(values)),
                    minimum=min(values),
                    maximum=max(values),
                )
                for name in [z[0] for z in shadows.TRACKS[:5]]
                if (
                    values := [
                        z["value"] for z in data.get("diagnostic_rows", []) if z["track"] == name
                    ]
                )
            },
        ),
        seven_bound_specification=work.get("protocol", {}).get("benefit_bounds"),
        scientific_bounds_status="unchanged; benefit estimation reserved for Exp9732",
        raw_logit_schema=dict(
            order="stream, snapshot, arm, role, qid roster position, sibling position",
            sibling_order=d.SIBLINGS,
            timestamp="durable logical event index; wall clocks in child receipts",
            scale="original matrix product before sigmoid; includes temperature scaling",
        ),
        methodology_note="All TEST predictions are label-free retention telemetry. Paper-inspired tracks are descriptive proxies with explicit formulas, not certified paper reproductions. No joule or independent generalization claim.",
    )
    result["field_principles"] = {
        k: "Evidence is operation-specific, byte-bound, and cannot promote or modify frozen primary updates."
        for k in result
    }
    return result


def replay(path: Path) -> d.Json:
    """Cold-reconstruct complete primary states and reject rehashed summary tampering."""
    value = json.loads(path.read_bytes())
    work, data = [d.read(value[k]) for k in ["work_reference", "data_reference"]]
    for reference in value["code_config_hashes"]:
        if d.ref(Path(reference["path"])) != reference:
            raise ValueError("code_drift")
    fresh = d.inspect(Path(work["root"]))
    if fresh != {k: v for k, v in work.items() if k != "code_config_hashes"}:
        raise ValueError("authentication_drift")
    if data:
        items = d.requests(work)
        with tempfile.TemporaryDirectory(prefix="carnot-9731-replay-") as scratch:
            rebuilt = execute(items, work, Path(scratch), recovery=False)
            for old, new in zip(data["streams"], rebuilt["streams"], strict=True):
                if d.read(old["state"]) != d.read(new["state"]):
                    raise ValueError("trajectory_drift")
            for key in [
                "online_reference",
                "raw_logits_reference",
                "shadows_reference",
                "deferral_reference",
                "ca_ocrc_reference",
                "diagnostics_reference",
            ]:
                if d.read(data[key]) != d.read(rebuilt[key]):
                    raise ValueError("sidecar_drift")
        if value["rows"] != scored_rows(items, data):
            raise ValueError("row_reduction_drift")
        for row in data["recovery_rows"]:
            final = d.read(row["final_state"])
            if (
                final["sha256"] != row["uninterrupted_hash"]
                or final["sha256"] != d.canonical_hash(final["state"])
                or not row["prediction_equal"]
                or not row["hard_exit"]["passed"]
                or row["hard_exit"]["exit_code"] != 73
                or not row["resume"]["passed"]
            ):
                raise ValueError("recovery_drift")
            for receipt in [row["hard_exit"], row["resume"]]:
                if any(
                    d.ref(Path(receipt[stream + "_path"]))["sha256"] != receipt[stream + "_sha256"]
                    for stream in ["stdout", "stderr"]
                ):
                    raise ValueError("recovery_log_drift")
    ready = int(
        bool(work["checks"])
        and all(z["passed"] for z in work["checks"])
        and len(value["rows"]) == 900
        and len(data.get("streams", [])) == 10
        and len(data.get("recovery_rows", [])) == 3
        and all(z["passed"] for z in data.get("recovery_rows", []))
        and validated(value["validation_receipts"], value["owned_statement_coverage"])
    )
    if (
        value["experiment_id"] != 9731
        or value["gate_policy"] != d.POLICY
        or type(value["online_predictions_ready_score"]) is not int
        or value["online_predictions_ready_score"] != ready
        or value["verdict_class"] != ("null" if ready else "blocked")
        or value["honest_verdict"] != "complete_" + value["verdict_class"] + "_delayed_learning"
        or value["MODEL_SPECS"] != []
        or any(value["model_invocation_counts"].values())
        or value["health_run"]["affects_gate"] is not False
    ):
        raise ValueError("readiness_drift")
    if value["sample_size_budget"] != dict(
        intended=900,
        attempted=len(value["rows"]),
        completed=len(value["rows"]),
        failed=0,
        censored=900 - len(value["rows"]),
        effective_independent_groups=len({z["qid"] for z in value["rows"]}),
    ):
        raise ValueError("budget_drift")
    bindings = dict(
        online_prediction_reference="online_reference",
        raw_logit_reference="raw_logits_reference",
        retention_prediction_reference="raw_logits_reference",
        shadow_deferral_prediction_reference="deferral_reference",
        shadow_ca_ocrc_prediction_reference="ca_ocrc_reference",
        shadow_diagnostic_reference="diagnostics_reference",
    )
    expected_gates = dict(
        authenticated=bool(work["checks"]) and all(z["passed"] for z in work["checks"]),
        complete_causal_predictions=len(value["rows"]) == 900
        and len(data.get("streams", [])) == 10,
        hard_exit_recovery=len(data.get("recovery_rows", [])) == 3
        and all(z["passed"] for z in data.get("recovery_rows", [])),
        current_code_checks=validated(
            value["validation_receipts"], value["owned_statement_coverage"]
        ),
    )
    if (
        any(value[k] != data.get(v) for k, v in bindings.items())
        or value["source_references"] != work["sources"]
        or value["code_config_hashes"] != work["code_config_hashes"]
        or value["required_checks_passed"] != expected_gates["current_code_checks"]
        or {z["name"]: z["passed"] for z in value["acceptance_gates"]} != expected_gates
        or value["gate_check_summary"] != work["checks"]
        or value["seven_bound_specification"] != work.get("protocol", {}).get("benefit_bounds")
        or value["current_llm_invocations"] != 0
        or value["generated_tokens"] != 0
        or validate_current_work_receipt(value["current_work_receipts"][0])
    ):
        raise ValueError("artifact_binding_drift")
    return dict(passed=True, reconstructed_streams=len(data.get("streams", [])))


def terminal(path: Path, raw: Path) -> d.Json:
    """Use unchanged scanners and a private outside-checkout cold CLI before replacement."""
    py = str(d.ROOT / ".venv/bin/python")
    commands = [
        ("adversarial_verify", [py, "scripts/adversarial_verify.py", str(path), "--json"]),
        ("strict_rows", [py, "scripts/verdict_row_consistency_lint.py", "--strict", str(path)]),
        (
            "cold_replay",
            [
                "env",
                "--unset=PYTHONPATH",
                "--chdir=/tmp",
                py,
                str(d.ROOT / d.CLI),
                "--replay",
                str(path),
            ],
        ),
    ]
    receipts = [child(name, argv, raw / "terminal", deadline=300) for name, argv in commands]
    return dict(passed=all(z["passed"] for z in receipts), receipts=receipts)


def health_run(raw: Path) -> d.Json:
    """Record bounded older tests honestly after gates; they cannot change a verdict."""
    py = str(d.ROOT / ".venv/bin/python")
    specs = [
        (
            "historical_E2E018_020_021",
            [
                py,
                "-m",
                "pytest",
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_hard_exit_learning_qualification_8206.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
        ),
        ("repository_health", [str(d.ROOT / ".venv/bin/pytest"), "tests/python", "-q"]),
    ]
    receipts = [
        child(name, argv, raw / "health", deadline=120, scope="repository_health")
        for name, argv in specs
    ]
    return dict(
        ran=receipts,
        passed=[z["name"] for z in receipts if z["passed"]],
        failed=[z for z in receipts if not z["passed"]],
        timeouts=[z for z in receipts if z["timed_out"]],
        wall_time_s=sum(z["duration_s"] for z in receipts),
        affects_gate=False,
    )


def main(argv: list[str] | None = None) -> int:
    """Measure once, qualify owned code, record health, then publish checked bytes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261202")
    parser.add_argument("--worker", nargs=3, type=Path)
    parser.add_argument("--crash", default="")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.date != "20261202":
        parser.error("this frozen experiment requires --date 20261202")
    if args.worker:
        request, store, labels = args.worker
        worker.drive(json.loads(request.read_bytes()), store, labels, crash=args.crash)
        return 0
    if args.replay:
        try:
            print(json.dumps(replay(args.replay)), flush=True)
            return 0
        except (OSError, ValueError, KeyError, TypeError) as error:
            d.progress("replay_refused_" + str(error))
            return 1
    started = time.monotonic_ns()
    raw = d.ROOT / "results/raw" / d.NAME / "invocations" / str(started)
    raw.mkdir(parents=True)
    timings: d.Json = {}
    d.progress("authentication_before_no_model_load")
    work = d.inspect(d.ROOT)
    work["code_config_hashes"] = [d.ref(d.ROOT / p) for p in [*d.OWNED, d.TEST]]
    timings["01_authentication_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("authentication_after_measurement_before")
    data: d.Json = {}
    if work["checks"] and all(z["passed"] for z in work["checks"]):
        try:
            data = execute(d.requests(work), work, raw)
        except (OSError, ValueError, KeyError, TypeError) as error:
            work["checks"].append(d.check(raw, "execution", True, str(error)))
    timings["02_measurement_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("measurement_after_owned_checks_before")
    validation, coverage = qualify(raw / "validation")
    timings["03_gating_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("owned_checks_after_health_before")
    health = health_run(raw)
    timings["04_health_elapsed_s"] = (time.monotonic_ns() - started) / 1e9
    d.progress("health_after_publication_before")
    value = build(work, data, validation, coverage, health, raw, started, timings)
    publish_primary(
        d.ROOT / "results" / (d.NAME + ".json"), value, lambda path: terminal(path, raw)
    )
    d.progress("publication_after_" + value["honest_verdict"])
    return 0
