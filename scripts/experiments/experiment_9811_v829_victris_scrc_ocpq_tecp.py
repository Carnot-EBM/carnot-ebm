"""REQ-VICTRIS-9811-QUALIFY: current-code gates and atomic offline v30 evidence."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]
from carnot.testing.code_importers import code_importers  # noqa: E402
from carnot.victris import scrc_ocpq_tecp_9811 as op  # noqa: E402
from carnot.victris import energy_bot as eb  # noqa: E402

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
NAME = "experiment_9811_v829_victris_scrc_ocpq_tecp"
OWNED = ["python/carnot/victris/scrc_ocpq_tecp_9811.py", f"scripts/experiments/{NAME}.py"]
TEST = "tests/python/test_victris_scrc_ocpq_tecp_9811.py"
PRIOR_PATH = "results/experiment_9798_v828_victris_exau_geom_conformal_kan.json"
PRIOR_SHA = "1e2409268e9ca8935e891b2048c464cf45839a0aa7f532eef5205e7a12498f08"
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
    """Flush boundaries and subprocess heartbeats so a live task remains observable."""
    print(f"[exp9811] phase={phase}", flush=True)


def digest(value: Any) -> str:
    """Timing-free canonical evidence permits exact fresh-process reproduction."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path: Path) -> str:
    """Authenticate actual bytes instead of inheriting a historical score."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(path: Path) -> Json:
    """Receipts keep source and command evidence inspectable after publication."""
    return dict(path=str(path.resolve()), sha256=sha(path))


def atomic_json(path: Path, payload: Json) -> None:
    """Serialize finite JSON before touching the destination, then replace atomically."""
    data = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def load_prior(root: Path = ROOT) -> Json:
    """Preserve the authenticated archive verbatim, including its original utility rows."""
    path = root / PRIOR_PATH
    if not path.is_file() or sha(path) != PRIOR_SHA:
        raise ValueError("unauthenticated_v29")
    prior: Json = json.loads(path.read_bytes())
    versions = prior.get("archive_versions", [])
    if (
        len(versions) != 29
        or len(set(versions)) != 29
        or versions[0] != "v1_exp9258"
        or versions[-1] != "v29_exp9798"
        or len(prior.get("fixture_utility_rows", [])) != 29
    ):
        raise ValueError("invalid_archive")
    return prior


def importers(root: Path = ROOT) -> list[str]:
    """Existing static and literal dynamic import consumers determine gate scope."""
    return [str(path) for path in code_importers(root, OWNED, TEST)]


def measure() -> Json:
    """Run actual mathematical controls and full policy ticks against frozen sources."""
    progress("measurement_before")
    prior = load_prior()
    data = op.controls()
    policy, utilities, ticks, turns = op.Policy(), [], [], []
    progress("tick_benchmark_before")
    for fixture in eb.synthetic_tactical_observations():
        started = time.perf_counter_ns()
        turns.append(policy.decide(fixture["obs"], {}))
        ticks.append((time.perf_counter_ns() - started) / 1e6)
        utilities.append(policy.last_utility)
    progress("tick_benchmark_after")
    versions = [*prior["archive_versions"], "v30_exp9811"]
    values = [*prior["fixture_utility_rows"], utilities]
    data.update(
        archive_versions=versions,
        fixture_utility_rows=values,
        archived_conformal_elo_rows=prior["conformal_elo_summary"],
        conformal_elo_summary=op.conformal_elo(versions, values),
        policy_turns=turns,
    )
    paths = sorted((ROOT / "python/carnot/victris").glob("*.py"))

    paths += [
        ROOT / OWNED[1],
        ROOT / TEST,
        ROOT / PRIOR_PATH,
        ROOT / "python/carnot/testing/code_importers.py",
    ]
    sources = [reference(p) for p in paths]
    consumers = importers()
    sim_installed = (
        importlib.util.find_spec("arena_sim") is not None or shutil.which("arena-sim") is not None
    )
    progress("measurement_after")
    return dict(
        deterministic_work=data,
        reproducibility_checksum=digest(data),
        source_hashes=sources,
        current_work_receipts=sources,
        direct_importers=consumers,
        arena_sim_installed=sim_installed,
        arena_strength_established=False,
        heldout_matches_played=0,
        tick_samples_ms=ticks,
        max_tick_ms=max(ticks),
        within_1000ms_budget=max(ticks) <= 1000.0,
    )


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
        env={k: v for k, v in os.environ.items() if not k.startswith("COVERAGE_")},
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
    """Inspect semantic severity because the verifier CLI also exits one for info."""
    try:
        payload = json.loads(Path(receipt["log"]["path"]).read_bytes())
        report = (
            payload["reports"][0] if isinstance(payload, dict) and "reports" in payload else payload
        )
        valid = isinstance(report, dict) and report.get("max_severity") in (-1, 0)
        flags = report.get("flags", []) if isinstance(report, dict) else []
        valid = (
            valid
            and isinstance(flags, list)
            and all(isinstance(f, dict) and f.get("severity") == "info" for f in flags)
        )
        return dict(
            **receipt,
            max_severity=max(0, report["max_severity"]) if valid else None,
            raw_max_severity=report.get("max_severity") if isinstance(report, dict) else None,
            warnings=sum(
                isinstance(f, dict) and f.get("severity") in ("warn", "warning") for f in flags
            ),
            criticals=sum(isinstance(f, dict) and f.get("severity") == "critical" for f in flags),
            passed=bool(valid and receipt["exit_code"] in (0, 1) and not receipt["timed_out"]),
        )
    except (ValueError, KeyError, IndexError, TypeError):
        return dict(**receipt, max_severity=None, warnings=0, criticals=0, passed=False)


def coverage_summary(path: Path) -> Json:
    """Both new implementation files must have zero missing or excluded statements."""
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
    """Missing current checks fail closed; historical suite outcomes never affect gates."""
    data = work["deterministic_work"]
    gates = [
        dict(
            check=name,
            passed=any(
                c["name"] == name
                and not c["timed_out"]
                and (c["exit_code"] == 0 if name != "adversarial" else c.get("passed", False))
                for c in checks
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
            and coverage["files_present"],
        ),
        dict(check="zero_preexisting_importers", passed=not work["direct_importers"]),
        dict(
            check="frozen_sources",
            passed=all(
                Path(r["path"]).is_file() and sha(Path(r["path"])) == r["sha256"]
                for r in work["source_hashes"]
            ),
        ),
        dict(
            check="external_reply_budget",
            passed=work["within_1000ms_budget"] and work["max_tick_ms"] <= 1000.0,
        ),
    ]
    tables = ("scrc_rows", "ocpq_rows", "tecp_rows")
    gates += [
        dict(check=key, passed=bool(data[key]) and all(row["passed"] for row in data[key]))
        for key in tables
    ]
    gates += [dict(check="conformal_elo", passed=data["conformal_elo_summary"]["passed"])]
    ready = int(all(g["passed"] for g in gates))
    verdict = "null" if ready else "disqualified"
    rows = [
        dict(unit_id=f"{key}_{i}", family=key, **row)
        for key in tables
        for i, row in enumerate(data[key])
    ]
    return dict(
        experiment_id=9811,
        milestone="2026.12.829",
        task_id="exp9811-victris-exau-geom-conformal-kan",
        run_date="20261205",
        duration_s=0.0,
        phase_timings_s={},
        runner_identity={},
        task_classification="synthesis_only",
        random_seed=op.SEED,
        reproducibility_checksum=work["reproducibility_checksum"],
        MODEL_SPECS=MODEL_SPECS,
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_victris_v30_offline",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy="current_milestone_only_v1",
        honest_verdict=f"complete_{verdict}_victris_v30_scrc_ocpq_tecp",
        verdict_class=verdict,
        victris_v30_ready_score=ready,
        **data,
        rows=rows,
        per_unit_rows=rows,
        arena_sim_installed=work["arena_sim_installed"],
        arena_strength_established=False,
        heldout_matches_played=0,
        max_tick_ms=work["max_tick_ms"],
        within_1000ms_budget=work["within_1000ms_budget"],
        tick_samples_ms=work["tick_samples_ms"],
        scrc_2512_12844=data["scrc_rows"],
        ocpq_2608_07139=data["ocpq_rows"],
        tecp_2509_00461=data["tecp_rows"],
        owned_statement_coverage=coverage,
        gate_check_summary=gates,
        validation=checks,
        health_run=health,
        preconditions_checked=True,
        sample_size_budget=dict(
            scrc_calibration_n=4096,
            scrc_evaluation_n=4096,
            online_streams=9,
            online_horizon=2048,
            online_query_budget=192,
            tecp_calibration_n=1023,
            tecp_evaluation_n=2048,
            elo_calibration_blocks_per_generation=255,
            elo_evaluation_blocks_per_generation=512,
            elo_block_size=64,
            synthetic_generations=30,
            synthetic_pairs=435,
            arena_matches_planned=0,
        ),
        current_work_receipts=work["current_work_receipts"],
        source_hashes=work["source_hashes"],
        direct_importers=work["direct_importers"],
        deterministic_work=data,
        claim_scope="offline mathematical qualification; offline synthetic Elo is not arena strength",
        verifier_check=next((c for c in checks if c["name"] == "adversarial"), {}),
        methodology=dict(
            scrc="2512.12844 SCRC-I equations 17-23: fixed finite grid, DKW selection LCB and uniform Hoeffding selected numerator; IID frozen scores; selected prediction-set risk only",
            ocpq="2608.07139 Algorithm 1 threshold rewards and inverse-query-probability exponential updates; seeded draws; hard budget stops queries, no uncapped regret guarantee; auditor alone sees deployed labels",
            tecp="2509.00461 equations 4-7: summed action entropy replaces token entropy; one correct candidate score per independent calibration case, finite-sample split rank; complete candidate space and exchangeability required",
            elo="435 synthetic utility-driven BT matchups, independent seeds for calibration/evaluation; future smoothed 64-match performance prediction intervals, not latent-strength confidence intervals or arena strength",
            policy="three guards plus legal energy fallback; seeded energy-risk proxy feedback is synthetic, no arena outcomes or LLM calls; intersection has no joint risk guarantee",
            e2e="full legal policy ticks plus foreign-CWD fresh-process replay",
            references=[
                "https://arxiv.org/html/2512.12844",
                "https://arxiv.org/html/2608.07139",
                "https://arxiv.org/html/2509.00461",
            ],
        ),
        timing_policy="Only external 1000 ms reply budget gates; other timings are measurements; process safety deadlines remain",
    )


def replay(path: Path) -> bool:
    """Recompute deterministic work and reductions, rejecting altered source receipts."""
    saved = json.loads(path.read_bytes())
    if any(
        not Path(r["path"]).is_file() or sha(Path(r["path"])) != r["sha256"]
        for r in saved["source_hashes"]
    ):
        raise ValueError("cold_source_mismatch")
    fresh = measure()
    if (
        digest(saved["deterministic_work"]) != fresh["reproducibility_checksum"]
        or saved["reproducibility_checksum"] != fresh["reproducibility_checksum"]
    ):
        raise ValueError("cold_work_mismatch")
    if "validation" in saved:
        expected = build(
            fresh, saved["validation"], saved["owned_statement_coverage"], saved["health_run"]
        )
        for key in (
            "victris_v30_ready_score",
            "honest_verdict",
            "verdict_class",
            "rows",
            "archive_versions",
            "conformal_elo_summary",
        ):
            if digest(saved[key]) != digest(expected[key]):
                raise ValueError("cold_artifact_mismatch")
    return True


def main(argv: list[str] | None = None) -> int:
    """Run owned checks first, bounded historical health once, then publish atomically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261205")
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
    work = measure()
    phases["01_measurement_s"] = time.monotonic() - started
    atomic_json(raw / "work.json", dict(**work, phase_timings_s=phases, runner_identity=identity))
    (raw / "coverage.ini").write_text(
        "[run]\ninclude =\n */scrc_ocpq_tecp_9811.py\n */experiment_9811_v829_victris_scrc_ocpq_tecp.py\ndata_file = "
        + str(raw / ".coverage")
        + "\n[report]\nexclude_lines =\n"
    )
    (raw / "mypy.ini").write_text(
        "[mypy]\npython_version = 3.12\nstrict = True\nignore_missing_imports = True\nfollow_imports = skip\n"
    )
    python, pytest, ruff = (
        str(ROOT / f".venv/bin/{name}") for name in ("python", "pytest", "ruff")
    )
    commands = [
        (
            "owned_pytest",
            [
                pytest,
                "-o",
                "addopts=",
                "-n0",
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
                str(ROOT / ".venv/bin/mypy"),
                "--config-file",
                str(raw / "mypy.ini"),
                "--strict",
                *OWNED,
            ],
        ),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", TEST]),
        ("cold_replay", [python, "-u", str(ROOT / OWNED[1]), "--replay", str(raw / "work.json")]),
    ]
    checks = [
        run_command(command, name, raw, cwd=Path("/tmp") if name == "cold_replay" else ROOT)
        for name, command in commands
    ]
    coverage = coverage_summary(raw / "coverage.json")
    phases["02_gating_checks_s"] = time.monotonic() - started
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"
    provisional = build(work, checks, coverage, health)
    provisional.update(
        run_date=args.date,
        duration_s=time.monotonic() - started,
        phase_timings_s=phases,
        runner_identity=identity,
    )
    atomic_json(candidate, provisional)
    for name, command in [
        ("adversarial", [python, "scripts/adversarial_verify.py", str(candidate), "--json"]),
        (
            "row_lint",
            [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ]:
        receipt = run_command(command, name, raw)
        checks.append(verifier_check(receipt) if name == "adversarial" else receipt)
    phases["03_artifact_checks_s"] = time.monotonic() - started
    progress("health_phase_before")
    health_started = time.monotonic()
    older = sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").glob("test_victris*.py")
        if str(p.relative_to(ROOT)) != TEST
    )
    results = [
        run_command(
            [pytest, "-n0", "-o", "addopts=", "--no-cov", "-q", *older],
            "health_victris",
            raw,
            timeout=120,
        )
    ]
    results.append(
        run_command(
            [pytest, "tests/python", "-q"],
            "health",
            raw,
            timeout=max(0.001, 600 - (time.monotonic() - health_started)),
        )
    )
    failures: list[str] = []
    for result in results:
        log = Path(result["log"]["path"]).read_text(errors="replace")
        entries = [line for line in log.splitlines() if line.startswith(("FAILED ", "ERROR "))]
        failures.extend(
            entries or ([result["name"] + "_nonzero_exit"] if result["exit_code"] else [])
        )
    health = dict(
        ran=results,
        passed=[r["name"] for r in results if r["exit_code"] == 0],
        failed=failures,
        timeouts=[r["name"] for r in results if r["timed_out"]],
        wall_time_s=time.monotonic() - health_started,
        affects_gate=False,
    )
    phases["04_health_run_s"] = time.monotonic() - started
    progress("health_phase_after")
    artifact = build(work, checks, coverage, health)
    artifact.update(
        run_date=args.date,
        duration_s=time.monotonic() - started,
        phase_timings_s=phases,
        runner_identity=identity,
    )
    atomic_json(candidate, artifact)
    for name, command in [
        ("adversarial", [python, "scripts/adversarial_verify.py", str(candidate), "--json"]),
        (
            "row_lint",
            [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ]:
        receipt = run_command(command, name, raw)
        receipt = verifier_check(receipt) if name == "adversarial" else receipt
        checks = [c for c in checks if c["name"] != name] + [receipt]
    artifact = build(work, checks, coverage, health)
    artifact.update(
        run_date=args.date,
        duration_s=time.monotonic() - started,
        phase_timings_s=phases,
        runner_identity=identity,
    )
    progress("publication_before")
    atomic_json(ROOT / "results" / f"{NAME}.json", artifact)
    progress(
        f"publication_after ready={artifact['victris_v30_ready_score']} verdict={artifact['verdict_class']}"
    )
    return 0 if artifact["victris_v30_ready_score"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
