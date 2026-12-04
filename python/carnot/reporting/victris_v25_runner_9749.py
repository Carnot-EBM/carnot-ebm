"""REQ-VICTRIS-9749-QUALIFY: qualify only owned code, then publish honest offline evidence."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any

from carnot.victris import counterfactual_nonmono_bandit_conformal as operators
from carnot.victris.semibandit_corrupted_csa_conformal import (
    digest,
    file_hash,
    reference,
    references_valid,
    run,
    simulator,
    write_json,
)

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9749_v824_victris_counterfactual_nonmono_bandits"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_counterfactual_nonmono_bandits_9749.py"
OWNED = [
    "python/carnot/victris/counterfactual_nonmono_bandit_conformal.py",
    "python/carnot/reporting/victris_v25_runner_9749.py",
    CLI,
]
PRIOR_PATH = "results/experiment_9737_v823_victris_semibandit_corrupted_csa.json"
PRIOR_SHA = "9330f80f4bb086cea8878f5e25c2c8928ea040bee9b86cd2e657d09087d649e9"
TABLES = ("counterfactual_ipw_rows", "nonmonotonic_crc_rows", "conformal_bandit_rows")
CHECK_NAMES = ("owned_pytest", "ruff", "ruff_format", "strict_mypy", "spec_coverage", "cold_work")
POLICY = "current_milestone_only_v1"


def progress(phase: str) -> None:
    """Flush phase boundaries so the conductor can distinguish progress from a hang."""
    print(f"[exp9749] phase={phase}", flush=True)


def authenticate(root: Path) -> Json:
    """Trust archived bytes, rather than inheriting an older readiness score."""
    path = root / PRIOR_PATH
    if not path.is_file() or file_hash(path) != PRIOR_SHA:
        raise ValueError("unauthenticated_v823")
    prior: Json = json.loads(path.read_bytes())
    rows = prior.get("conformal_elo_rows", [])
    versions = [row["version_id"] for row in rows]
    if (
        len(rows) != 24
        or versions[0] != "v1_exp9258"
        or versions[-1] != "v24_exp9737"
        or versions != prior.get("archive_versions")
        or len(prior.get("fixture_utility_rows", [])) != 24
    ):
        raise ValueError("invalid_v823_lineage")
    return prior


def conformal_elo(prior: Json, utilities: list[float]) -> list[Json]:
    """Append a fixture-only Elo fit while preserving every archived row verbatim."""
    from carnot.victris.opponent_mixture import fit_six_generation_conformal_elo

    versions = [r["version_id"] for r in prior["conformal_elo_rows"]] + ["v25_exp9749"]
    values = [*prior["fixture_utility_rows"], utilities]
    matchups = []
    for i in range(25):
        for j in range(i + 1, 25):
            differences = [a - b for a, b in zip(values[i], values[j], strict=True)]
            matchups.append(
                dict(
                    player_a=versions[i],
                    player_b=versions[j],
                    wins_a=sum(d > 1e-10 for d in differences),
                    wins_b=sum(d < -1e-10 for d in differences),
                    draws=sum(abs(d) <= 1e-10 for d in differences),
                )
            )
    fitted = fit_six_generation_conformal_elo(versions, matchups, seed=operators.SEED)
    return [
        *prior["conformal_elo_rows"],
        dict(
            **fitted[versions[-1]],
            evidence_scope="synthetic_tactical_fixture_not_arena_sim",
            interval_assumption="exchangeable fixture residuals; unverified for arena play",
        ),
    ]


def direct_importers() -> list[str]:
    """Include every pre-existing test mentioning any changed implementation module."""
    names = [Path(p).stem for p in OWNED]
    return sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").rglob("test_*.py")
        if str(p.relative_to(ROOT)) != TEST and any(n in p.read_text() for n in names)
    )


def measure() -> Json:
    """Bind current CPU work, frozen older sources and actual timings to this process."""
    progress("measurement_before")
    started = time.monotonic()
    prior, bench = authenticate(ROOT), operators.benchmark()
    data = dict(
        **operators.controls(),
        conformal_elo_rows=conformal_elo(prior, bench["utilities"]),
        fixture_utility_rows=[*prior["fixture_utility_rows"], bench["utilities"]],
        inherited_archive_entries=prior["conformal_elo_rows"],
        online_replay_rows=bench["trace"],
        lineage_sha256=PRIOR_SHA,
    )
    frozen = sorted(
        {
            p
            for directory in ("victris", "reporting")
            for p in (ROOT / "python/carnot" / directory).glob("*.py")
        }
    )
    sources = [reference(p) for p in frozen] + [
        reference(ROOT / CLI),
        reference(ROOT / TEST),
        reference(ROOT / PRIOR_PATH),
    ]
    result = dict(
        deterministic_work=data,
        reproducibility_checksum=digest(data),
        source_hashes=sources,
        direct_importers=direct_importers(),
        simulator_receipt=simulator(ROOT),
        within_1000ms_budget=all(t <= 1000 for t in bench["ticks_ms"]),
        tick_latency_measurements=dict(
            samples_ms=bench["ticks_ms"],
            mean_tick_ms=sum(bench["ticks_ms"]) / len(bench["ticks_ms"]),
            max_tick_ms=max(bench["ticks_ms"]),
        ),
        current_work_receipts=[
            dict(
                owner_pid=os.getpid(),
                started_monotonic_s=started,
                ended_monotonic_s=time.monotonic(),
                model_loads=0,
                forward_calls=0,
                generated_tokens=0,
                operation="deterministic_v25_cpu_replay",
                work_sha256=digest(data),
            )
        ],
    )
    progress("measurement_after")
    return result


def coverage_summary(raw: Path) -> Json:
    """Refuse absent files, excluded statements and partial owned-code execution."""
    path = raw / "coverage.json"
    if not path.is_file():
        return dict(complete=False, percent=0.0, files=[])
    files = json.loads(path.read_text())["files"]
    rows = [
        dict(
            path=p,
            executed=files.get(p, {}).get("executed_lines", []),
            missing=files.get(p, {}).get("missing_lines", []),
            excluded=files.get(p, {}).get("excluded_lines", []),
        )
        for p in OWNED
    ]
    executed = sum(len(row["executed"]) for row in rows)
    total = executed + sum(len(row["missing"]) for row in rows)
    return dict(
        complete=all(
            row["executed"] and not row["missing"] and not row["excluded"] for row in rows
        ),
        percent=100 * executed / total if total else 0.0,
        files=rows,
        report_reference=reference(path),
    )


def qualify(raw: Path) -> Json:
    """Run every current-code gate before scheduling the historical health run."""
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ndata_file = "
        + str(raw / ".coverage")
        + "\ninclude =\n    "
        + "\n    ".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    python = str(ROOT / ".venv/bin/python")
    commands = [
        [
            str(ROOT / ".venv/bin/pytest"),
            "-o",
            "addopts=",
            "-n",
            "0",
            TEST,
            *direct_importers(),
            "-q",
            "--cov",
            "--cov-config=" + str(config),
            "--cov-report=json:" + str(raw / "coverage.json"),
            "--cov-report=term-missing",
            "--cov-fail-under=100",
        ],
        [str(ROOT / ".venv/bin/ruff"), "check", *OWNED, TEST],
        [str(ROOT / ".venv/bin/ruff"), "format", "--check", *OWNED, TEST],
        [str(ROOT / ".venv/bin/mypy"), "--strict", "--follow-imports=skip", *OWNED],
        [python, "scripts/check_spec_coverage.py", TEST],
        [python, str(ROOT / CLI), "--replay", str(raw / "work.json")],
    ]
    return dict(
        checks=[
            run(command, name, raw, cwd=Path("/tmp") if name == "cold_work" else ROOT)
            for name, command in zip(CHECK_NAMES, commands, strict=True)
        ],
        coverage=coverage_summary(raw),
    )


def health_run(raw: Path) -> Json:
    """A single 180-second repository health attempt never changes owned readiness."""
    started = time.monotonic()
    receipt = run(
        [
            str(ROOT / ".venv/bin/pytest"),
            "tests/python",
            "-q",
            "--no-cov",
            "--cov-fail-under=0",
            "--tb=short",
            "-vv",
        ],
        "repository_python_health",
        raw,
        timeout=180,
    )
    failed = receipt["exit_code"] != 0
    return dict(
        ran=[receipt],
        passed=[] if failed else [receipt["name"]],
        failed=[
            dict(
                name=receipt["name"],
                exit_code=receipt["exit_code"],
                failed_nodes=receipt["failed_nodes"],
            )
        ]
        if failed
        else [],
        timeouts=[receipt["name"]] if receipt["timed_out"] else [],
        wall_time_s=time.monotonic() - started,
        affects_gate=False,
    )


def build(work: Json, validation: Json) -> Json:
    """Reduce owned evidence only; older scores, health and internal timings are inert."""
    data = work["deterministic_work"]
    passed = {
        r["name"]
        for r in validation.get("checks", [])
        if r["exit_code"] == 0
        and not r["timed_out"]
        and references_valid([r["log"]] if r.get("log") else [])
    }
    coverage, sim = validation["coverage"], work["simulator_receipt"]
    gates = [
        dict(check="owned_checks_executed", passed=set(CHECK_NAMES) <= passed),
        dict(
            check="owned_statement_coverage",
            passed=bool(coverage["complete"])
            and coverage.get("percent") == 100.0
            and references_valid(
                [coverage["report_reference"]] if coverage.get("report_reference") else []
            ),
        ),
        dict(check="immutable_sources", passed=references_valid(work["source_hashes"])),
        dict(
            check="deterministic_reduction", passed=digest(data) == work["reproducibility_checksum"]
        ),
        dict(check="zero_preexisting_importers", passed=not work["direct_importers"]),
        dict(
            check="authenticated_25_generation_archive",
            passed=data["lineage_sha256"] == PRIOR_SHA
            and len(data["conformal_elo_rows"]) == 25
            and data["conformal_elo_rows"][:24] == data["inherited_archive_entries"],
        ),
        dict(check="external_1000ms_reply_budget", passed=work["within_1000ms_budget"]),
        dict(
            check="optional_wheel_authentication",
            passed=sim["wheel_sha256_matched"]
            or not sim["arena_sim_installed"]
            and sim["wheel_observed_sha256"] is None,
        ),
        *[
            dict(check=key, passed=bool(data[key]) and all(row["passed"] for row in data[key]))
            for key in TABLES
        ],
    ]
    ready = int(all(row["passed"] for row in gates))
    rows = [
        dict(unit_id=f"{key}_{i}", family=key, **{k: v for k, v in row.items() if k != "trace"})
        for key in TABLES
        for i, row in enumerate(data[key])
    ]
    return dict(
        experiment_id=9749,
        milestone="2026.12.824",
        task_id="exp9749-victris-counterfactual-nonmono-bandits",
        run_date="20261203",
        duration_s=0.0,
        phase_timings_s={},
        task_classification="synthesis_only",
        random_seed=operators.SEED,
        reproducibility_checksum=work["reproducibility_checksum"],
        MODEL_SPECS=[],
        inference_substrate="cpu_victris_v25_offline",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        honest_verdict="complete_null_victris_v25_counterfactual_nonmono_bandits"
        if ready
        else "disqualified_victris_v25_counterfactual_nonmono_bandits",
        verdict_class="null" if ready else "disqualified",
        victris_v25_ready_score=ready,
        within_1000ms_budget=work["within_1000ms_budget"],
        heldout_matches_played=0,
        arena_sim_installed=sim["arena_sim_installed"],
        simulator_receipt=sim,
        tick_latency_measurements=work["tick_latency_measurements"],
        current_work_receipts=work["current_work_receipts"],
        source_hashes=work["source_hashes"],
        direct_importers=work["direct_importers"],
        deterministic_work=data,
        **data,
        archive_versions=[r["version_id"] for r in data["conformal_elo_rows"]],
        rows=rows,
        per_unit_rows=rows,
        gate_check_summary=gates,
        owned_statement_coverage=coverage,
        validation=validation,
        health_run=work.get(
            "health_run",
            dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False),
        ),
        preconditions_checked=True,
        claim_scope="offline mathematical qualification; zero arena-strength claims",
        timing_policy="only external 1000 ms reply budget gates; tick latencies are measurements",
    )


def replay(path: Path) -> bool:
    """Cold recomputation rejects changed operands and forged ready-score reductions."""
    saved = json.loads(path.read_bytes())
    fresh = measure()
    if (
        not references_valid(saved["source_hashes"])
        or digest(saved["deterministic_work"]) != fresh["reproducibility_checksum"]
        or saved["reproducibility_checksum"] != fresh["reproducibility_checksum"]
    ):
        raise ValueError("cold_work_mismatch")
    if "validation" in saved:
        expected = build(fresh, saved["validation"])
        if any(
            digest(saved[k]) != digest(expected[k])
            for k in [
                "victris_v25_ready_score",
                "honest_verdict",
                "verdict_class",
                *TABLES,
                "conformal_elo_rows",
            ]
        ):
            raise ValueError("cold_artifact_mismatch")
    return True


def terminal(candidate: Path, raw: Path) -> bool:
    """Run repository fabrication, strict row and cold replay checks on publishable bytes."""
    python = str(ROOT / ".venv/bin/python")
    commands = [
        (
            "adversarial_verify",
            [python, str(ROOT / "scripts/adversarial_verify.py"), str(candidate), "--json"],
        ),
        (
            "verdict_row_consistency",
            [
                python,
                str(ROOT / "scripts/verdict_row_consistency_lint.py"),
                "--strict",
                str(candidate),
            ],
        ),
        ("cold_artifact", [python, str(ROOT / CLI), "--replay", str(candidate)]),
    ]
    receipts = [run(command, name, raw, cwd=Path("/tmp")) for name, command in commands]
    write_json(raw / "terminal_receipts.json", receipts)
    return all(r["exit_code"] == 0 and not r["timed_out"] for r in receipts)


def main(argv: list[str] | None = None) -> int:
    """Publish atomically only after current checks and the bounded historical health run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    started = time.monotonic()
    progress("start_no_model_load")
    try:
        if args.date != "20261203":
            raise ValueError("run_date")
        if args.replay:
            replay(args.replay)
            return 0
        raw = args.output.absolute().parent / "raw" / NAME / str(time.time_ns())
        work = measure()
        write_json(raw / "work.json", work)
        phases = dict(phase_01_measurement_s=time.monotonic() - started)
        validation = qualify(raw)
        phases["phase_02_gates_s"] = time.monotonic() - started
        candidate = build(work, validation)
        if not candidate["victris_v25_ready_score"]:
            write_json(raw / "disqualified.json", candidate)
            progress("gates_failed_" + str(raw))
            return 1
        progress("health_before")
        work["health_run"] = health_run(raw)
        progress("health_after")
        phases["phase_03_health_s"] = time.monotonic() - started
        candidate = build(work, validation)
        candidate.update(duration_s=time.monotonic() - started, phase_timings_s=phases)
        if len(
            (json.dumps(candidate, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        ) >= 10_000_000 or list(phases.values()) != sorted(phases.values()):
            raise ValueError("publication_constraints")
        draft = raw / (NAME + ".json")
        write_json(draft, candidate)
        if not terminal(draft, raw):
            progress("terminal_failed_" + str(raw))
            return 1
        write_json(args.output, candidate)
        progress("published_" + str(args.output))
        return 0
    except (ValueError, OSError, KeyError) as error:
        progress("failed_" + str(error))
        return 1
