"""REQ-VICTRIS-9762-PUBLICATION: bounded, no-model-load Victris v26 qualification."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
from typing import Any
import zipfile

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]
from carnot.testing.code_importers import code_importers  # noqa: E402
from carnot.victris import dasc_efficiency_phase_9762 as op  # noqa: E402
from carnot.victris import energy_bot as eb  # noqa: E402
from carnot.victris.opponent_mixture import fit_six_generation_conformal_elo  # noqa: E402

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
NAME = "experiment_9762_v825_victris_dasc_efficiency_phase"
OWNED = ["python/carnot/victris/dasc_efficiency_phase_9762.py", f"scripts/experiments/{NAME}.py"]
TEST = "tests/python/test_victris_dasc_efficiency_phase_9762.py"
PRIOR_PATH = "results/experiment_9749_v824_victris_counterfactual_nonmono_bandits.json"
PRIOR_SHA = "57564c67ed8037ffab7c2316db4fd06a7625bc43041c05db8387ea3b694fe724"
WHEEL_SHA = "5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c"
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
MODEL_SPECS: list[Json] = []


def progress(phase: str) -> None:
    """Flush boundaries and heartbeats so silence never hides an active subprocess."""
    print(f"[exp9762] phase={phase}", flush=True)


def digest(value: Any) -> str:
    """Canonical finite JSON binds replay to actual operands, independent of timing."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path: Path) -> str:
    """Hash the exact bytes rather than trusting a historical readiness score."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(path: Path) -> Json:
    """Evidence stays inspectable after the runner exits."""
    return dict(path=str(path.resolve()), sha256=sha(path))


def atomic_json(path: Path, payload: Json) -> None:
    """Stage finite JSON beside its destination so readers never see partial results."""
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    if len(data) >= 10_000_000:
        raise ValueError("primary_too_large")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def load_prior(root: Path = ROOT) -> Json:
    """Preserve all 25 generation records only after authenticating their authority."""
    path = root / PRIOR_PATH
    if not path.is_file() or sha(path) != PRIOR_SHA:
        raise ValueError("unauthenticated_v25")
    prior: Json = json.loads(path.read_bytes())
    versions = prior.get("archive_versions", [])
    if (
        len(versions) != 25
        or versions[0] != "v1_exp9258"
        or versions[-1] != "v25_exp9749"
        or len(prior.get("fixture_utility_rows", [])) != 25
    ):
        raise ValueError("invalid_archive")
    return prior


def importers(root: Path = ROOT) -> list[str]:
    """AST imports, including literal dynamic imports, determine current consumers."""
    return [str(path) for path in code_importers(root, OWNED, TEST)]


def inspect_sim(root: Path) -> Json:
    """Authenticate installed package bytes against the pinned operator wheel.

    A package name alone proves nothing. Every packaged arena_sim file must
    match, and extra executable files in the installed package fail admission.
    The authenticated wheel is optional; unauthenticated packages never execute.
    """
    wheel = Path(os.environ.get("CARNOT_ARENA_SIM_WHEEL", str(root / "arena_sim-0.83.0.whl")))
    found = importlib.util.find_spec("arena_sim")
    observed = sha(wheel) if wheel.is_file() else None
    authenticated = False
    if found is not None and found.origin and observed == WHEEL_SHA:
        package = Path(found.origin).parent
        with zipfile.ZipFile(wheel) as archive:
            names = [
                n for n in archive.namelist() if n.startswith("arena_sim/") and not n.endswith("/")
            ]
            expected = {n.removeprefix("arena_sim/") for n in names}
            actual = {
                str(p.relative_to(package))
                for p in package.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            }
            authenticated = (
                bool(names)
                and expected == actual
                and all(
                    (package / n.removeprefix("arena_sim/")).read_bytes() == archive.read(n)
                    for n in names
                )
            )
    return dict(
        arena_sim_installed=found is not None,
        authenticated=authenticated,
        wheel_path=str(wheel),
        wheel_observed_sha256=observed,
        wheel_expected_sha256=WHEEL_SHA,
    )


def arena_matches(sim: Json) -> Json:
    """Only authenticated local simulator games count as held-out arena evidence."""
    matches: list[Json] = []
    maximum = 0.0
    budget = True
    if sim["authenticated"]:
        from arena_sim import ArenaEnv

        for opponent in ("ts-starter", "random"):
            for seed in range(10_000, 10_010):
                progress(f"arena_before opponent={opponent} seed={seed}")
                env, policy = ArenaEnv(opponent), op.Policy()
                try:
                    obs, _ = env.reset(seed=seed)
                    for _ in range(10_000):
                        start = time.perf_counter_ns()
                        turn = policy.decide(obs, env._hello)
                        elapsed = (time.perf_counter_ns() - start) / 1e6
                        maximum = max(maximum, elapsed)
                        if elapsed > 1000:
                            budget = False
                            break
                        obs, _, term, trunc, info = env.step({**turn, "tick": obs["tick"]})
                        if term or trunc:
                            matches.append(
                                dict(
                                    seed=seed,
                                    opponent=opponent,
                                    result=info.get("end", {}).get("result"),
                                )
                            )
                            break
                finally:
                    env.close()
                progress(f"arena_after opponent={opponent} seed={seed}")
                if not budget:
                    break
            if not budget:
                break
    wins = sum(row["result"] == "win" for row in matches)
    n = len(matches)
    # Hoeffding's lower bound avoids declaring strength from a handful of wins.
    lower = max(0.0, wins / n - math_sqrt_log_bound(n)) if n else 0.0
    return dict(
        heldout_matches_played=n,
        matches=matches,
        max_tick_ms=maximum,
        within_1000ms_budget=budget,
        arena_strength_established=n == 20 and lower > 0.5,
        win_rate_lower95=lower,
    )


def math_sqrt_log_bound(n: int) -> float:
    """A one-sided 95 percent binomial lower bound requires independent held-out games."""
    import math

    return math.sqrt(math.log(20) / (2 * n))


def run_command(command: list[str], name: str, raw: Path, timeout: float = 300) -> Json:
    """Capture real exits and terminate the whole child group on a safety deadline."""
    progress(f"{name}_before")
    started = time.monotonic()
    process = subprocess.Popen(
        command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
    )
    timed_out = False
    while True:
        remaining = timeout - (time.monotonic() - started)
        try:
            output, _ = process.communicate(timeout=max(0.001, min(55.0, remaining)))
            break
        except subprocess.TimeoutExpired:
            progress(f"{name}_heartbeat")
            if time.monotonic() - started >= timeout:
                timed_out = True
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                output, _ = process.communicate()
                break
    log = raw / f"{name}.log"
    log.write_bytes(output)
    progress(f"{name}_after exit={process.returncode} timeout={timed_out}")
    return dict(
        name=name,
        command=command,
        exit_code=process.returncode,
        timed_out=timed_out,
        wall_time_s=time.monotonic() - started,
        log=reference(log),
    )


def measure() -> Json:
    """Bind current controller traces and actual policy ticks to authenticated history."""
    progress("measurement_before")
    prior, data = load_prior(), op.controls()
    policy, utilities, ticks, turns = op.Policy(), [], [], []
    progress("tick_benchmark_before")
    for item in eb.synthetic_tactical_observations():
        start = time.perf_counter_ns()
        turn = policy.decide(item["obs"], {})
        ticks.append((time.perf_counter_ns() - start) / 1e6)
        utilities.append(policy.last_utility)
        turns.append(turn)
    progress("tick_benchmark_after")
    versions = [*prior["archive_versions"], "v26_exp9762"]
    values = [*prior["fixture_utility_rows"], utilities]
    matchups = []
    for i in range(26):
        for j in range(i + 1, 26):
            diff = [a - b for a, b in zip(values[i], values[j], strict=True)]
            matchups.append(
                dict(
                    player_a=versions[i],
                    player_b=versions[j],
                    wins_a=sum(d > 1e-10 for d in diff),
                    wins_b=sum(d < -1e-10 for d in diff),
                    draws=sum(abs(d) <= 1e-10 for d in diff),
                )
            )
    progress("conformal_elo_before")
    fitted = fit_six_generation_conformal_elo(versions, matchups, seed=op.SEED)
    progress("conformal_elo_after")
    data.update(
        archive_versions=versions,
        fixture_utility_rows=values,
        conformal_elo_rows=[
            *prior["conformal_elo_rows"],
            dict(
                **fitted[versions[-1]],
                evidence_scope="synthetic_tactical_fixture_not_arena_sim",
                interval_assumption="exchangeable fixture residuals; unverified for arena play",
            ),
        ],
        policy_turns=turns,
    )
    sim = inspect_sim(ROOT)
    arena = arena_matches(sim)
    paths = sorted((ROOT / "python/carnot/victris").glob("*.py"))
    paths += [ROOT / OWNED[1], ROOT / TEST, ROOT / PRIOR_PATH]
    sources = [reference(p) for p in paths]
    progress("measurement_after")
    return dict(
        deterministic_work=data,
        reproducibility_checksum=digest(data),
        source_hashes=sources,
        current_work_receipts=sources,
        direct_importers=importers(),
        simulator_receipt=sim,
        arena=arena,
        tick_samples_ms=ticks,
        within_1000ms_budget=max(ticks + [arena["max_tick_ms"]]) <= 1000
        and arena["within_1000ms_budget"],
        max_tick_ms=max(ticks + [arena["max_tick_ms"]]),
    )


def coverage_summary(path: Path) -> Json:
    """No exclusions or unreported owned files may hide unexecuted statements."""
    if not path.is_file():
        return dict(
            percent=0.0, missing=["coverage_report_missing"], excluded=[], files_present=False
        )
    report = json.loads(path.read_bytes())
    files = report["files"]
    return dict(
        percent=report["totals"]["percent_covered"],
        missing=[
            dict(path=p, lines=f["missing_lines"]) for p, f in files.items() if f["missing_lines"]
        ],
        excluded=[
            dict(path=p, lines=f["excluded_lines"]) for p, f in files.items() if f["excluded_lines"]
        ],
        files_present=all(any(p.endswith(owned) for p in files) for owned in OWNED),
        report=reference(path),
    )


def build(work: Json, checks: list[Json], coverage: Json, health: Json) -> Json:
    """Only current-code checks determine readiness; historical health is informational."""
    data = work["deterministic_work"]
    sim = work["simulator_receipt"]
    gates = [
        dict(
            check=name,
            passed=any(
                c["name"] == name and c["exit_code"] == 0 and not c["timed_out"] for c in checks
            ),
        )
        for name in CHECKS
    ]
    gates += [
        dict(
            check="owned_statement_coverage",
            passed=coverage["percent"] == 100.0
            and not coverage["missing"]
            and not coverage["excluded"]
            and coverage.get("files_present", True),
        ),
        dict(check="zero_preexisting_importers", passed=not work["direct_importers"]),
        dict(
            check="frozen_sources",
            passed=all(
                Path(r["path"]).is_file() and sha(Path(r["path"])) == r["sha256"]
                for r in work["source_hashes"]
            ),
        ),
        dict(check="external_reply_budget", passed=work["within_1000ms_budget"]),
        dict(
            check="optional_wheel_authentication",
            passed=sim["authenticated"]
            or not sim["arena_sim_installed"]
            and sim["wheel_observed_sha256"] is None,
        ),
    ]
    tables = ("dasc_rows", "efficiency_rows", "phase_transition_rows")
    gates += [
        dict(check=key, passed=bool(data[key]) and all(row["passed"] for row in data[key]))
        for key in tables
    ]
    ready = int(all(g["passed"] for g in gates))
    verdict = (
        "disqualified"
        if not ready
        else "positive"
        if work["arena"]["arena_strength_established"]
        else "null"
    )
    rows = [
        dict(
            unit_id=f"{key}_{i}",
            family=key,
            **{k: v for k, v in row.items() if k not in ("trace", "thresholds")},
        )
        for key in tables
        for i, row in enumerate(data[key])
    ]
    return dict(
        experiment_id=9762,
        milestone="2026.12.825",
        task_id="exp9762-victris-dasc-efficiency-phase",
        run_date="20261203",
        duration_s=0.0,
        phase_timings_s={},
        runner_identity={},
        task_classification="synthesis_only",
        random_seed=op.SEED,
        reproducibility_checksum=work["reproducibility_checksum"],
        MODEL_SPECS=MODEL_SPECS,
        inference_substrate="cpu_victris_v26_offline",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy="current_milestone_only_v1",
        honest_verdict=f"complete_{verdict}_victris_v26_dasc_efficiency_phase",
        verdict_class=verdict,
        victris_v26_ready_score=ready,
        **data,
        rows=rows,
        per_unit_rows=rows,
        **{
            k: v
            for k, v in work["arena"].items()
            if k not in ("max_tick_ms", "within_1000ms_budget")
        },
        arena_sim_installed=sim["arena_sim_installed"],
        simulator_receipt=sim,
        gate_check_summary=gates,
        validation=checks,
        owned_statement_coverage=coverage,
        health_run=health,
        preconditions_checked=True,
        sample_size_budget=dict(
            dasc_streams=9,
            efficiency_streams=9,
            phase_streams=12,
            residuals_per_stream=512,
            phase_residuals_per_stream=2048,
            synthetic_generations=26,
            arena_matches_planned=20 if sim["authenticated"] else 0,
        ),
        current_work_receipts=work["current_work_receipts"],
        source_hashes=work["source_hashes"],
        direct_importers=work["direct_importers"],
        deterministic_work=data,
        max_tick_ms=work["max_tick_ms"],
        within_1000ms_budget=work["within_1000ms_budget"],
        tick_samples_ms=work.get("tick_samples_ms", []),
        claim_scope="offline mathematical qualification; synthetic Elo is not arena strength",
        methodology=dict(
            dasc="2606.15953v3 Section 3.3, free level update; drift gates history",
            efficiency="2607.26577 Section 3.1; conditional CDFs belong only to evaluator",
            phase="2611.21542 equations 22-23; beta is coverage exponent, eta=c*t**(beta-1)",
            limitations="No unconditional coverage or superiority theorem; projected DASC theorem was retracted",
            policy="candidate risk proxies are not match outcomes; shortlist may retain the same energy-minimizing turn",
            e2e="full policy tick benchmark and fresh-process evidence replay; no model or Rust changes",
        ),
        timing_policy="Only the external 1000 ms reply budget gates; all other durations are measurements",
    )


def replay(path: Path) -> bool:
    """Recompute operands in a fresh process and reject tampered score reductions."""
    saved = json.loads(path.read_bytes())
    fresh = measure()
    if (
        any(
            not Path(r["path"]).is_file() or sha(Path(r["path"])) != r["sha256"]
            for r in saved["source_hashes"]
        )
        or digest(saved["deterministic_work"]) != fresh["reproducibility_checksum"]
        or saved["reproducibility_checksum"] != fresh["reproducibility_checksum"]
    ):
        raise ValueError("cold_work_mismatch")
    if "validation" in saved:
        expected = build(
            fresh, saved["validation"], saved["owned_statement_coverage"], saved["health_run"]
        )
        for key in (
            "victris_v26_ready_score",
            "honest_verdict",
            "verdict_class",
            "rows",
            "archive_versions",
            "conformal_elo_rows",
        ):
            if digest(saved[key]) != digest(expected[key]):
                raise ValueError("cold_artifact_mismatch")
    return True


def main(argv: list[str] | None = None) -> int:
    """Run current gates, bounded repository health, and atomic evidence publication."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    started = time.monotonic()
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
    boundaries = []

    def phase(name: str, start: float) -> None:
        end = time.monotonic()
        phases[name] = end - start
        boundaries.append(dict(phase=name, start_monotonic_s=start, end_monotonic_s=end))
        progress(f"{name}_after")

    work = measure()
    phase("measurement_s", started)
    atomic_json(raw / "work.json", work)
    (raw / "coverage.ini").write_text(
        "[run]\ninclude =\n */dasc_efficiency_phase_9762.py\n */experiment_9762_v825_victris_dasc_efficiency_phase.py\ndata_file = "
        + str(raw / ".coverage")
        + "\n[report]\nexclude_lines =\n"
    )
    (raw / "mypy.ini").write_text(
        "[mypy]\npython_version = 3.12\nstrict = True\nignore_missing_imports = True\nfollow_imports = skip\n"
    )
    python = str(ROOT / ".venv/bin/python")
    pytest = str(ROOT / ".venv/bin/pytest")
    ruff = str(ROOT / ".venv/bin/ruff")
    commands = [
        (
            "owned_pytest",
            [
                pytest,
                "-o",
                "addopts=",
                "-n0",
                TEST,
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
                str(ROOT / ".venv/bin/mypy"),
                "--config-file",
                str(raw / "mypy.ini"),
                "--strict",
                *OWNED,
            ],
        ),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", TEST]),
        ("cold_replay", [python, "-u", OWNED[1], "--replay", str(raw / "work.json")]),
    ]
    current = time.monotonic()
    checks = [run_command(command, name, raw) for name, command in commands]
    coverage = coverage_summary(raw / "coverage.json")
    phase("gating_checks_s", current)
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"
    provisional = build(work, checks, coverage, health)
    provisional.update(
        duration_s=time.monotonic() - started,
        phase_timings_s=phases,
        runner_identity=identity,
    )
    atomic_json(candidate, provisional)
    current = time.monotonic()
    for name, command in [
        ("adversarial", [python, "scripts/adversarial_verify.py", str(candidate), "--json"]),
        (
            "row_lint",
            [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ]:
        checks.append(run_command(command, name, raw))
    phase("artifact_checks_s", current)
    current = time.monotonic()
    result = run_command([pytest, "tests/python", "-q"], "health", raw, timeout=180)
    log = Path(result["log"]["path"]).read_text(errors="replace")
    failures = [line for line in log.splitlines() if line.startswith(("FAILED ", "ERROR "))]
    health = dict(
        ran=[result],
        passed=["repository_python_suite"] if result["exit_code"] == 0 else [],
        failed=failures
        or (["repository_python_suite_nonzero_exit"] if result["exit_code"] != 0 else []),
        timeouts=["repository_python_suite"] if result["timed_out"] else [],
        wall_time_s=result["wall_time_s"],
        affects_gate=False,
    )
    phase("health_run_s", current)
    current = time.monotonic()
    artifact = build(work, checks, coverage, health)
    artifact.update(run_date=args.date, runner_identity=identity)
    phase("publication_preparation_s", current)
    artifact.update(
        duration_s=time.monotonic() - started, phase_timings_s=phases, phase_boundaries_s=boundaries
    )
    atomic_json(ROOT / "results" / f"{NAME}.json", artifact)
    progress(
        f"published ready={artifact['victris_v26_ready_score']} verdict={artifact['verdict_class']}"
    )
    return 0 if artifact["victris_v26_ready_score"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
