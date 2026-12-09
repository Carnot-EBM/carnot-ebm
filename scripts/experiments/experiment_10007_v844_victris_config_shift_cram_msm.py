"""REQ-VICTRIS-10007-7/9: qualify current controllers; isolate historical health."""

from __future__ import annotations

import argparse
from datetime import datetime, UTC
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any, cast

ENTRY = time.monotonic()
ENTRY_UTC = datetime.now(UTC).isoformat()
print("[exp10007] phase=runner_entry", flush=True)
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts/experiments")]
from experiment_9811_v829_victris_scrc_ocpq_tecp import (  # noqa: E402
    atomic_json,
    digest,
    reference,
    run_command,
    sha,
)
from carnot.testing.code_importers import code_importers  # noqa: E402
from carnot.victris.energy_bot import synthetic_tactical_observations  # noqa: E402
from carnot.reporting.victris_config_shift_cram_msm_10007 import (  # noqa: E402
    Policy,
    SEED,
    conformal_elo,
)

Json = dict[str, Any]
NAME = "experiment_10007_v844_victris_config_shift_cram_msm"
OWNED = [
    "python/carnot/reporting/victris_config_shift_cram_msm_10007.py",
    f"scripts/experiments/{NAME}.py",
]
TEST = "tests/python/test_v844_victris_config_shift_cram_msm_10007.py"
SPEC = "openspec/capabilities/v844-victris-config-shift-cram-msm-10007/spec.md"
PRIOR_PATH = "results/experiment_9995_v843_victris_pace_caci_cpv_smooth.json"
PRIOR_SHA = "cd2246c1253c8e9b02f1dfe396ff44d60ddadd06fe95b4bc95db04f578539b72"
CHECKS = (
    "owned_pytest",
    "ruff",
    "ruff_format",
    "strict_mypy",
    "spec_coverage",
    "cold_replay",
    "adversarial",
    "row_lint",
)
IDENTITY = dict(
    experiment_id=10007,
    task_id="exp10007-victris-config-shift-cram-msm",
    milestone="2026.12.844",
    gate_policy="current_milestone_only_v1",
    target_model="not_applicable_no_model_load",
    random_seed=10007,
)


def progress(phase: str) -> None:
    """A flushed boundary lets operators distinguish work from a stalled process."""
    print(f"[exp10007] phase={phase}", flush=True)


def verifier_check(receipt: Json) -> Json:
    """Counts, flags and exit status must agree before accepting a verifier report."""
    try:
        payload = json.loads(Path(receipt["log"]["path"]).read_bytes())
        reports = payload["reports"]
        passed = (
            not receipt["timed_out"]
            and receipt["exit_code"] in (0, 1)
            and bool(reports)
            and receipt["exit_code"] == int(any(r["flags"] for r in reports))
            and payload.get("warning_count", 0) == 0
            and payload.get("critical_count", 0) == 0
            and all(
                r["loaded"] is True
                and r["max_severity"] == (0 if r["flags"] else -1)
                and r.get("warning_count", 0) == 0
                and r.get("critical_count", 0) == 0
                and all(f["severity"] == "info" for f in r["flags"])
                for r in reports
            )
        )
        return dict(**receipt, passed=bool(passed))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return dict(**receipt, passed=False)


def load_prior(root: Path = ROOT) -> Json:
    """Historical utility observations are input data, never inherited acceptance."""
    path = root / PRIOR_PATH
    if not path.is_file() or sha(path) != PRIOR_SHA:
        raise ValueError("unauthenticated_v44")
    prior = cast(Json, json.loads(path.read_bytes()))
    versions = prior.get("archive_versions", [])
    if (
        len(versions) != 44
        or len(set(versions)) != 44
        or versions[-1] != "v44_exp9995"
        or len(prior.get("fixture_utility_rows", [])) != 44
    ):
        raise ValueError("invalid_archive")
    return prior


def importers(root: Path = ROOT) -> list[str]:
    """AST inspection includes every existing importing test, regardless of its name."""
    return [str(p) for p in code_importers(root, OWNED, TEST)]


def measure(prior: Json | None = None) -> Json:
    """Run actual controller decisions and seeded synthetic ratings without an arena."""
    progress("measurement_before")
    prior = load_prior() if prior is None else prior
    policy, rng = Policy(), random.Random(SEED + 100)
    utilities, ticks, turns = [], [], []
    progress("tactical_simulations_before")
    for i, fixture in enumerate(synthetic_tactical_observations()):
        hello = dict(
            runtime="cpu" if i % 2 else "compact",
            horizon=1 + i % 8,
            temperature=1.0 if i % 3 else 2.0,
            peer_bias=0.4 if i % 2 else 0.0,
        )
        started = time.perf_counter()
        turns.append(policy.decide(fixture["obs"], hello))
        ticks.append((time.perf_counter() - started) * 1000)
        policy.trace[-1].pop("tick_ms")
        utilities.append(policy.last_utility)
        policy.observe(None if i % 7 == 0 else float(rng.random() < 0.4))
    progress("tactical_simulations_after")
    versions = [*prior["archive_versions"], "v45_exp10007"]
    values = [*prior["fixture_utility_rows"], utilities]
    progress("all_45_generation_simulations_before")
    elo, traces = conformal_elo(versions, values), policy.trace
    progress("all_45_generation_simulations_after")
    data = dict(
        archive_versions=versions,
        fixture_utility_rows=values,
        policy_turns=turns,
        policy_controller_trace=traces,
        rows=elo["rows"],
        conformal_elo_summary=elo,
        config_shift_recalibration_summary=dict(
            trace=[r["config_shift"] for r in traces],
            scope="empirical CDF diagnostics; inverse-fragility quantile ensemble; no validity guarantee",
        ),
        multi_agent_score_shift_summary=dict(
            trace=[r["peer_shift"] for r in traces],
            scope="paired same-task solo/peer tactical scores; conservative risk ceiling",
        ),
        cram_energy_bound_summary=dict(
            trace=[r["cram"] for r in traces],
            scope="finite discrete energy descent; feasibility masks; at most eight steps; no learned weights",
        ),
        tract_invariance_summary=dict(
            trace=[r["tract"] for r in traces],
            released_updates=sum(r["learning_applied"] for r in traces),
            scope="finite surface FORCE/REMOVE checks; no causal or reasoning-faithfulness proof",
        ),
    )

    paths = [
        *OWNED,
        TEST,
        SPEC,
        PRIOR_PATH,
        "python/carnot/testing/code_importers.py",
        "python/carnot/victris/energy_bot.py",
        "scripts/experiments/experiment_9811_v829_victris_scrc_ocpq_tecp.py",
    ]
    sources = [reference(ROOT / p) for p in paths]
    progress("measurement_after")
    return dict(
        **IDENTITY,
        deterministic_work=data,
        reproducibility_checksum="sha256:" + digest(data),
        source_hashes=sources,
        direct_importers=importers(),
        tick_samples_ms=ticks,
        max_tick_ms=max(ticks),
        external_1000ms_budget_passed=all(t < 1000 for t in ticks),
        arena_sim_installed=importlib.util.find_spec("arena_sim") is not None,
    )


def coverage_summary(path: Path) -> Json:
    """Owned coverage requires both production files, real statements and no exclusions."""
    if not path.is_file():
        return dict(percent=0.0, missing=[], excluded=[], files_present=False)
    files = json.loads(path.read_bytes())["files"]
    owned = {p: r for p, r in files.items() if any(p.endswith(o) for o in OWNED)}
    count = sum(r["summary"]["num_statements"] for r in owned.values())
    covered = sum(r["summary"]["covered_lines"] for r in owned.values())
    return dict(
        percent=100.0 * covered / count if count else 0.0,
        missing=[f"{p}:{n}" for p, r in owned.items() for n in r["missing_lines"]],
        excluded=[f"{p}:{n}" for p, r in owned.items() for n in r["excluded_lines"]],
        files_present=all(any(p.endswith(o) for p in owned) for o in OWNED),
    )


def build(work: Json, checks: list[Json], coverage: Json, health: Json) -> Json:
    """Only completed checks of current code contribute to readiness; health is descriptive."""
    data = work["deterministic_work"]
    gates = [
        dict(
            check=n,
            passed=any(
                c["name"] == n
                and not c["timed_out"]
                and (c.get("passed", False) if n == "adversarial" else c["exit_code"] == 0)
                for c in checks
            ),
        )
        for n in CHECKS
    ]
    tested = set(next((c.get("command", []) for c in checks if c["name"] == "owned_pytest"), []))
    gates += [
        dict(
            check="owned_statement_coverage",
            passed=coverage["percent"] == 100.0
            and not coverage["missing"]
            and not coverage["excluded"]
            and coverage["files_present"],
        ),
        dict(
            check="ast_importers",
            passed=TEST in tested
            and set(work["direct_importers"]) <= tested
            and all(p.startswith("tests/") for p in work["direct_importers"]),
        ),
        dict(
            check="frozen_sources",
            passed=bool(work["source_hashes"])
            and all(
                Path(r["path"]).is_file() and sha(Path(r["path"])) == r["sha256"]
                for r in work["source_hashes"]
            ),
        ),
        dict(
            check="external_reply_budget",
            passed=work["external_1000ms_budget_passed"]
            and bool(work["tick_samples_ms"])
            and math.isfinite(work["max_tick_ms"])
            and 0 <= work["max_tick_ms"] < 1000
            and all(math.isfinite(t) and 0 <= t < 1000 for t in work["tick_samples_ms"]),
        ),
        dict(
            check="generations",
            passed=len(data["rows"]) == 45
            and all(r["passed"] for r in data["rows"])
            and data["conformal_elo_summary"]["passed"],
        ),
    ]
    ready = int(all(g["passed"] for g in gates))
    outcome = "null" if ready else "disqualified"
    return dict(
        **IDENTITY,
        run_date="20261209",
        verdict_class=outcome,
        honest_verdict=f"complete_{outcome}_victris_v45_config_shift_cram_msm",
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        inference_substrate="no_model_load_victris_v45",
        generated_tokens=0,
        verifier_is_oracle=False,
        task_classification="synthesis_only",
        runner_identity={},
        phase_timing_basis="runner-entry disjoint append-only monotonic elapsed seconds",
        phase_timings_s={},
        task_timestamps={},
        task_clock_reference={},
        duration_s=0.0,
        health_run=health,
        victris_v45_ready_score=ready,
        external_1000ms_budget_passed=work["external_1000ms_budget_passed"],
        external_reply_budget_ms=1000.0,
        max_tick_ms=work["max_tick_ms"],
        tick_samples_ms=work["tick_samples_ms"],
        arena_strength_established=False,
        arena_sim_installed=work["arena_sim_installed"],
        heldout_matches_played=0,
        heldout_rows=[],
        rows=data["rows"],
        per_unit_rows=data["rows"],
        generation_count=45,
        archive_versions=data["archive_versions"],
        fixture_utility_rows=data["fixture_utility_rows"],
        owned_statement_coverage=coverage,
        gate_check_summary=gates,
        validation=checks,
        source_hashes=work["source_hashes"],
        current_work_receipts=work["source_hashes"],
        deterministic_work=data,
        reproducibility_checksum=work["reproducibility_checksum"],
        direct_importers=work["direct_importers"],
        preconditions_checked=True,
        claim_scope="offline finite-controller qualification; no external arena-strength evidence",
        methodology=dict(
            scope="bounded model-free tactical adaptations; authenticated historical fixture utilities",
            limitations="no neural recurrent weights or arena matches; plug-in bounds and finite invariance do not establish validity",
            references=[
                "https://arxiv.org/abs/2608.01460",
                "https://arxiv.org/abs/2609.04445",
                "research-references.md: V844 Hugging Face Papers CRAM",
                "research-references.md: V844 OpenReview FORCE/REMOVE/TRACT",
            ],
        ),
        **{k: v for k, v in data.items() if k.endswith("_summary")},
    )


def replay(path: Path) -> bool:
    """Recompute work and published reductions so a new checksum cannot excuse tampering."""
    saved = json.loads(path.read_bytes())
    if any(
        not Path(r["path"]).is_file() or sha(Path(r["path"])) != r["sha256"]
        for r in saved["source_hashes"]
    ):
        raise ValueError("cold_source_mismatch")
    fresh = measure()
    if (
        "sha256:" + digest(saved["deterministic_work"]) != fresh["reproducibility_checksum"]
        or saved["reproducibility_checksum"] != fresh["reproducibility_checksum"]
    ):
        raise ValueError("cold_work_mismatch")
    if "validation" in saved:
        expected = build(
            fresh, saved["validation"], saved["owned_statement_coverage"], saved["health_run"]
        )
        measured = {
            "max_tick_ms",
            "tick_samples_ms",
            "external_1000ms_budget_passed",
            "runner_identity",
            "phase_timings_s",
            "task_timestamps",
            "task_clock_reference",
            "duration_s",
            "run_date",
        }
        if any(digest(saved[k]) != digest(v) for k, v in expected.items() if k not in measured):
            raise ValueError("cold_artifact_mismatch")
    return True


def main(argv: list[str] | None = None) -> int:
    """Complete every gate before bounded health, then atomically publish one artifact."""
    started, cursor = ENTRY, ENTRY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261209")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    datetime.strptime(args.date, "%Y%m%d")
    identity = dict(
        pid=os.getpid(),
        executable=sys.executable,
        python=platform.python_version(),
        hostname=platform.node(),
        argv=sys.argv,
        monotonic_start_s=started,
    )
    raw = ROOT / "results/raw" / NAME / str(time.time_ns())
    raw.mkdir(parents=True)
    phases: Json = {}
    spans: list[Json] = []

    def phase_done(name: str) -> None:
        """Completed disjoint spans are appended once and never reconstructed from mtimes."""
        nonlocal cursor
        end = time.monotonic()
        phases[name] = end - cursor
        spans.append(dict(phase=name, start_s=cursor, end_s=end))
        cursor = end
        progress(name + "_after")

    phase_done("launch")
    progress("input_load_before")
    prior = load_prior()
    phase_done("input_load")
    work = measure(prior)
    assert time.monotonic() - started < 3300, "measurement_safety_deadline"
    phase_done("compute")
    work_path = raw / "work.json"
    atomic_json(work_path, work)
    (raw / "coverage.ini").write_text(
        "[run]\ninclude =\n"
        + "".join(f" */{Path(p).name}\n" for p in OWNED)
        + f"data_file = {raw / '.coverage'}\n"
        + "[report]\nexclude_lines =\n"
    )
    python, pytest, ruff, mypy = [
        str(ROOT / f".venv/bin/{n}") for n in ("python", "pytest", "ruff", "mypy")
    ]
    commands = [
        (
            "owned_pytest",
            [
                pytest,
                "-n0",
                "-o",
                "addopts=",
                TEST,
                *work["direct_importers"],
                "-q",
                "--cov",
                f"--cov-config={raw / 'coverage.ini'}",
                f"--cov-report=json:{raw / 'coverage.json'}",
                "--cov-report=term-missing",
                "--cov-fail-under=100",
            ],
        ),
        ("ruff", [ruff, "check", *OWNED, TEST]),
        ("ruff_format", [ruff, "format", "--check", *OWNED, TEST]),
        (
            "strict_mypy",
            [
                mypy,
                "--config-file=/dev/null",
                "--strict",
                "--follow-imports=silent",
                "--ignore-missing-imports",
                *OWNED,
            ],
        ),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", TEST]),
    ]
    checks = []
    for name, command in commands:
        progress(name + "_before")
        checks.append(run_command(command, name, raw, cwd=ROOT))
        progress(name + "_after")
    coverage = coverage_summary(raw / "coverage.json")
    phase_done("owned_gates")
    health: Json = dict(ran=[], passed=[], failed=[], timeouts=[], affects_gate=False)
    candidate = raw / "candidate.json"

    def save(destination: Path, pending_phase: str = "publication") -> Json:
        """Snapshot a pending span without changing previously completed phase receipts."""
        end = time.monotonic()
        elapsed, snapshot = end - started, dict(phases)
        snapshot[pending_phase] = end - cursor
        a = build(work, checks, coverage, health)
        a.update(
            run_date=args.date,
            runner_identity=identity,
            duration_s=elapsed,
            task_timestamps=dict(
                started_at_utc=ENTRY_UTC,
                ended_at_utc=datetime.now(UTC).isoformat(),
                wall_time_s=elapsed,
            ),
            task_clock_reference=dict(
                elapsed_clock="time.monotonic",
                utc_clock="datetime.now(UTC)",
                origin="runner_entry",
                end="final serialization-entry snapshot; final replace follows",
            ),
            phase_timings_s=snapshot,
            phase_monotonic_spans=[*spans, dict(phase=pending_phase, start_s=cursor, end_s=end)],
        )
        atomic_json(destination, a)
        return a

    save(candidate, "cold_replay")
    progress("cold_replay_before")
    checks.append(
        run_command(
            [python, "-u", str(ROOT / OWNED[1]), "--replay", str(candidate)],
            "cold_replay",
            raw,
            cwd=Path("/tmp"),
        )
    )
    phase_done("cold_replay")
    save(candidate, "artifact_gates")
    for name, command in [
        ("adversarial", [python, "scripts/adversarial_verify.py", str(candidate), "--json"]),
        (
            "row_lint",
            [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ]:
        progress(name + "_before")
        receipt = run_command(command, name, raw, cwd=ROOT)
        checks.append(verifier_check(receipt) if name == "adversarial" else receipt)
        progress(name + "_after")
    phase_done("artifact_gates")
    progress("health_run_before")
    health_started = time.monotonic()
    health_results = []
    for name, command, limit in [
        (
            "health_e2e",
            [
                pytest,
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                "tests/python/test_v843_victris_pace_caci_cpv_smooth_9995.py",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            60.0,
        ),
        ("health_python", [pytest, "tests/python", "-q"], 240.0),
    ]:
        progress(name + "_before")
        remaining = max(0.001, 300.0 - (time.monotonic() - health_started))
        health_results.append(
            run_command(command, name, raw, timeout=min(limit, remaining), cwd=ROOT)
        )
        progress(name + "_after")
    failures = []
    for result in health_results:
        log = Path(result["log"]["path"]).read_text(errors="replace")
        entries = [
            line for line in log.splitlines() if line.startswith(("FAILED ", "ERROR ", "E   "))
        ]
        failures.extend(
            entries or ([result["name"] + "_nonzero_exit"] if result["exit_code"] else [])
        )
    health = dict(
        ran=health_results,
        passed=[r["name"] for r in health_results if r["exit_code"] == 0],
        failed=failures,
        timeouts=[r["name"] for r in health_results if r["timed_out"]],
        wall_time_s=time.monotonic() - health_started,
        hard_limit_s=300,
        affects_gate=False,
    )
    phase_done("health_run")
    progress("publication_before")
    save(candidate)
    if not build(work, checks, coverage, health)["victris_v45_ready_score"]:
        progress("publication_refused failed_owned_gates")
        return 1
    assert time.monotonic() - started < 4800, "publication_safety_deadline"
    artifact = save(ROOT / "results" / f"{NAME}.json")
    progress(
        f"publication_after ready={artifact['victris_v45_ready_score']} verdict={artifact['verdict_class']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
