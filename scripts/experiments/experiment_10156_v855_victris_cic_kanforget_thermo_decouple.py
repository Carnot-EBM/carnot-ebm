"""REQ-V855-VICTRIS-5: qualify owned controls and publish replayable offline evidence."""

from __future__ import annotations

import argparse
import contextlib
import signal
import subprocess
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
PHASE_TIMINGS_S: dict[str, float] = {}
print(f"[exp10156] phase=runner_entry time={ENTRY_UTC}", flush=True)
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts/experiments")]
from experiment_9811_v829_victris_scrc_ocpq_tecp import (  # noqa: E402
    atomic_json,
    digest,
    reference,
    sha,
)
from carnot.testing.code_importers import code_importers  # noqa: E402
from carnot.victris.energy_bot import synthetic_tactical_observations  # noqa: E402
from carnot.reporting.victris_v56_10156 import (  # noqa: E402
    Policy,
    SEED,
    conformal_elo,
)

Json = dict[str, Any]
NAME = "experiment_10156_v855_victris_cic_kanforget_thermo_decouple"
OWNED = [
    "python/carnot/reporting/victris_v56_10156.py",
    f"scripts/experiments/{NAME}.py",
]
TEST = "tests/python/test_victris_v56_10156.py"
SPEC = "openspec/capabilities/v855-victris-10156/spec.md"
PRIOR_PATH = "results/experiment_10144_v854_victris_shiftjev_cop_ocira_metaebm.json"
PRIOR_SHA = "49d72f2ce2b517f68d44d8de8e5ad826b508c553f3c53cf272a92336a473a8c4"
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
    experiment_id=10156,
    task_id="exp10156-victris-cic-kanforget-thermo-decouple",
    milestone="2026.12.854",
    gate_policy="current_milestone_only_v1",
    target_model="not_applicable_no_model_load",
    random_seed=10156,
)


def progress(phase: str) -> None:
    """A flushed boundary lets operators distinguish work from a stalled process."""
    print(f"[exp10156] phase={phase} time={datetime.now(UTC).isoformat()}", flush=True)


def run_command(
    command: list[str], name: str, raw: Path, timeout: float = 300, cwd: Path | None = None
) -> Json:
    """Capture real child output, heartbeat, and kill its process group on safety timeout."""
    progress(f"{name}_before")
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=cwd or ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env={
            k: v
            for k, v in os.environ.items()
            if not k.startswith("COVERAGE_") and k != "PYTHONPATH"
        },
    )
    timed_out = False
    while True:
        remaining = timeout - (time.monotonic() - started)
        try:
            output, _ = process.communicate(timeout=max(0.001, min(56.0, remaining)))
            break
        except subprocess.TimeoutExpired:
            progress(f"{name}_heartbeat")
            if time.monotonic() - started >= timeout:
                timed_out = True
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                output, _ = process.communicate()
                break
    path = raw / f"{name}.log"
    path.write_bytes(output)
    progress(f"{name}_after exit={process.returncode} timeout={timed_out}")
    return dict(
        name=name,
        command=command,
        exit_code=process.returncode,
        timed_out=timed_out,
        wall_time_s=time.monotonic() - started,
        log=reference(path),
    )


def verifier_check(receipt: Json) -> Json:
    """Counts, flags and exit status must agree before accepting a verifier report."""
    try:
        payload = json.loads(Path(receipt["log"]["path"]).read_bytes())
        reports = payload["reports"]
        passed = (
            not receipt["timed_out"]
            and receipt["exit_code"] in (0, 1)
            and isinstance(reports, list)
            and bool(reports)
            and receipt["exit_code"] == int(any(r["flags"] for r in reports))
            and payload.get("warning_count", 0) == 0
            and payload.get("critical_count", 0) == 0
            and all(
                r["loaded"] is True
                and isinstance(r["flags"], list)
                and r.get("flag_count", len(r["flags"])) == len(r["flags"])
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
        raise ValueError("unauthenticated_v55")
    prior = cast(Json, json.loads(path.read_bytes()))
    versions = prior.get("archive_versions", [])
    if (
        len(versions) != 55
        or len(set(versions)) != 55
        or versions[-1] != "v55_exp10144"
        or len(prior.get("fixture_utility_rows", [])) != 55
    ):
        raise ValueError("invalid_archive")
    return prior


def importers(root: Path = ROOT) -> list[str]:
    """AST inspection includes every existing importing test, regardless of its name."""
    return [str(p) for p in code_importers(root, OWNED, TEST) if str(p).startswith("tests/")]


def evaluate_arena() -> Json:
    """Optional heldout play never trains on evaluation labels or contacts the ladder."""
    installed = importlib.util.find_spec("arena_sim") is not None
    rows: list[Json] = []
    ticks: list[float] = []
    if not installed:
        return dict(
            arena_sim_installed=False,
            heldout_rows=rows,
            tick_samples_ms=ticks,
            arena_probe_note="arena_sim import unavailable",
            arena_strength_established=False,
        )
    from arena_sim import ArenaEnv

    for opponent, seed in (("ts-starter", 10156), ("random", 10022)):
        progress(f"heldout_before opponent={opponent} seed={seed}")
        env, policy = ArenaEnv(opponent), Policy()
        try:
            obs, _ = env.reset(seed=seed)
            for step in range(2048):
                if step % 25 == 0:
                    progress(f"heldout_tick={step} opponent={opponent}")
                started = time.perf_counter()
                turn = {**policy.decide(obs, env._hello), "tick": obs["tick"]}
                tick = (time.perf_counter() - started) * 1000
                ticks.append(tick)
                if tick >= 1000:
                    raise TimeoutError("external_1000ms_reply_budget")
                policy.observe(None)
                obs, _, terminated, truncated, info = env.step(turn)
                if terminated or truncated:
                    end = info.get("end", {})
                    rows.append(
                        dict(
                            opponent=opponent,
                            seed=seed,
                            end=end,
                            completed=True,
                            ticks=step + 1,
                            split="heldout",
                        )
                    )
                    break
            else:
                rows.append(
                    dict(
                        opponent=opponent,
                        seed=seed,
                        completed=False,
                        reason="process_safety_tick_cap",
                        split="heldout",
                    )
                )
        finally:
            env.close()
        progress(f"heldout_after opponent={opponent}")
    return dict(
        arena_sim_installed=True,
        heldout_rows=rows,
        tick_samples_ms=ticks,
        arena_probe_note="two local heldout games; no independently checked strength claim",
        arena_strength_established=False,
    )


def measure(prior: Json | None = None) -> Json:
    """Measure actual tactical decisions and independently seeded synthetic matches."""
    progress("measurement_before")
    progress("read_only_v854_authentication_before")
    prior = load_prior() if prior is None else prior
    progress("read_only_v854_authentication_after")
    policy, rng = Policy(), random.Random(SEED + 200)
    utilities, ticks, turns = [], [], []
    progress("deterministic_self_play_before")
    for i, fixture in enumerate(synthetic_tactical_observations()):
        progress(f"self_play_fixture={i}")
        started = time.perf_counter()
        turns.append(policy.decide(fixture["obs"], {}))
        ticks.append((time.perf_counter() - started) * 1000)
        utilities.append(policy.last_utility)
        if i % 7 == 0:
            policy.observe(None)
        else:
            policy.observe(float(rng.random() < 0.2), float(rng.random() < 0.1))
    progress("deterministic_self_play_after")
    versions = [*prior["archive_versions"], "v56_exp10156"]
    values = [*prior["fixture_utility_rows"], utilities]
    progress("all_56_generation_conformal_elo_before")
    elo, traces = conformal_elo(versions, values), policy.trace
    progress("all_56_generation_conformal_elo_after")
    data = dict(
        archive_versions=versions,
        fixture_utility_rows=values,
        policy_turns=turns,
        policy_controller_trace=traces,
        rows=elo["rows"],
        conformal_elo_summary=elo,
        cic_guard_summary=dict(trace=[r["cic"] for r in traces]),
        kan_forgetting_guard_summary=dict(trace=[r["kan_forgetting"] for r in traces]),
        thermo_decoupling_guard_summary=dict(trace=[r["thermo_decoupling"] for r in traces]),
        equilibrium_budget_guard_summary=dict(trace=[r["equilibrium_budget"] for r in traces]),
    )
    paths = [
        "python/carnot/games/victris_critical_token_scope_score_ising_10091.py",
        "scripts/experiments/experiment_10091_v850_victris_critical_token_scope_score_ising.py",
        "tests/python/test_victris_critical_token_scope_score_ising_10091.py",
        "python/carnot/games/victris_compcrc_rankgap_ragcov_kanhw_10105.py",
        "scripts/experiments/experiment_10105_v851_victris_compcrc_rankgap_ragcov_kanhw.py",
        "tests/python/test_victris_compcrc_rankgap_ragcov_kanhw_10105.py",
        "python/carnot/reporting/victris_v53_10119.py",
        "python/carnot/reporting/victris_v54_10132.py",
        "python/carnot/reporting/victris_v55_10144.py",
        *OWNED,
        TEST,
        SPEC,
        PRIOR_PATH,
        "python/carnot/games/victris_detent_severity_cfc_caelum_10077.py",
        "scripts/experiments/experiment_10077_v849_victris_detent_severity_cfc_caelum.py",
        "tests/python/test_victris_detent_severity_cfc_caelum_10077.py",
        "python/carnot/games/victris_v49_10063.py",
        "python/carnot/games/victris_v47_10035.py",
        "python/carnot/testing/code_importers.py",
        "python/carnot/victris/energy_bot.py",
        "python/carnot/reporting/victris_ecrc_slice_model_shift_10021.py",
        "python/carnot/reporting/victris_config_shift_cram_msm_10007.py",
        "scripts/experiments/experiment_9811_v829_victris_scrc_ocpq_tecp.py",
    ]
    progress("ast_importers_before")
    consumers = importers()
    progress(f"ast_importers_after count={len(consumers)}")
    progress("optional_heldout_before")
    arena = evaluate_arena()
    ticks.extend(arena["tick_samples_ms"])
    progress("optional_heldout_after")
    progress("external_1000ms_reply_budget_before")
    budget_passed = bool(ticks) and all(math.isfinite(t) and 0 <= t < 1000 for t in ticks)
    progress(f"external_1000ms_reply_budget_after passed={budget_passed}")
    progress("measurement_after")
    return dict(
        **IDENTITY,
        deterministic_work=data,
        reproducibility_checksum="sha256:" + digest(data),
        source_hashes=[reference(ROOT / p) for p in paths],
        direct_importers=consumers,
        tick_samples_ms=ticks,
        max_tick_ms=max(ticks),
        external_1000ms_budget_passed=budget_passed,
        arena_sim_installed=arena["arena_sim_installed"],
        heldout_rows=arena["heldout_rows"],
        arena_strength_established=False,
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
            passed=len(data["rows"]) == 56
            and all(r["passed"] for r in data["rows"])
            and data["conformal_elo_summary"]["passed"],
        ),
    ]
    ready = int(all(g["passed"] for g in gates))
    outcome = "null" if ready else "disqualified"
    return dict(
        **IDENTITY,
        run_date="20261212",
        verdict_class=outcome,
        honest_verdict=f"complete_{outcome}_victris_v56_cic_kanforget_thermo_decouple",
        MODEL_SPECS=[],
        inference_substrate_class="no_model_load",
        inference_substrate="no_model_load_victris_v56",
        generated_tokens=0,
        verifier_is_oracle=False,
        task_classification="synthesis_only",
        runner_identity={},
        phase_timing_basis="runner-entry disjoint append-only monotonic elapsed seconds",
        phase_timings_s={},
        task_timestamps={},
        task_clock_reference={},
        duration_s=float(time.monotonic() - ENTRY),
        health_run=health,
        victris_v56_ready_score=ready,
        external_1000ms_budget_passed=work["external_1000ms_budget_passed"],
        external_reply_budget_ms=1000,
        max_tick_ms=work["max_tick_ms"],
        tick_samples_ms=work["tick_samples_ms"],
        arena_strength_established=False,
        arena_sim_installed=work["arena_sim_installed"],
        heldout_matches_played=sum(bool(r["completed"]) for r in work["heldout_rows"]),
        heldout_rows=work["heldout_rows"],
        rows=data["rows"],
        per_unit_rows=data["rows"],
        generation=56,
        generation_count=56,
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
            scope="local CPU guards; authenticated historical fixture utilities",
            limitations="No model loads. Guards use local proxies. Adaptive risk has no formal guarantee. Elo is synthetic. Local hardware speedup claims are zero.",
            references=[
                "https://arxiv.org/abs/2607.04430",
                "https://arxiv.org/abs/2511.12828",
                "https://arxiv.org/abs/2605.18909",
                "https://arxiv.org/abs/2607.16183",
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
            {
                **fresh,
                **{
                    k: saved[k]
                    for k in ("max_tick_ms", "tick_samples_ms", "external_1000ms_budget_passed")
                },
            },
            saved["validation"],
            saved["owned_statement_coverage"],
            saved["health_run"],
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
    parser.add_argument("--date", default="20261212")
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
    phases: Json = dict(PHASE_TIMINGS_S)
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
    progress("owned_gates_before")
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
        if len(json.dumps(a, sort_keys=True, indent=2, allow_nan=False).encode()) + 1 >= 10_000_000:
            raise ValueError("primary_json_too_large")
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
    progress("artifact_gates_before")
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
                "tests/python/test_victris_compcrc_rankgap_ragcov_kanhw_10105.py",
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            30.0,
        ),
        ("health_python", [pytest, "tests/python", "-q"], 85.0),
    ]:
        progress(name + "_before")
        # Reserve five seconds for process cleanup and log receipts.
        remaining = max(0.001, 115.0 - (time.monotonic() - health_started))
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
        hard_limit_s=120,
        affects_gate=False,
    )
    phase_done("health_run")
    progress("publication_before")
    save(candidate)
    if not build(work, checks, coverage, health)["victris_v56_ready_score"]:
        progress("publication_refused failed_owned_gates")
        return 1
    assert time.monotonic() - started < 4800, "publication_safety_deadline"
    artifact = save(ROOT / "results" / f"{NAME}.json")
    progress(
        f"publication_after ready={artifact['victris_v56_ready_score']} verdict={artifact['verdict_class']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
