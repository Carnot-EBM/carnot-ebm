"""REQ-VICTRIS-9824-QUALIFY: scoped v31 gates and reproducible offline evidence."""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import time
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts/experiments")]
import experiment_9811_v829_victris_scrc_ocpq_tecp as base  # noqa: E402
from carnot.testing.code_importers import code_importers  # noqa: E402
from carnot.victris import energy_bot as eb  # noqa: E402
from carnot.victris import victris_safer_continual_cal_9824 as op  # noqa: E402

Json = dict[str, Any]
NAME = "experiment_9824_v830_victris_safer_continual_cal"
OWNED = [
    "python/carnot/victris/victris_safer_continual_cal_9824.py",
    f"scripts/experiments/{NAME}.py",
]
TEST = "tests/python/test_victris_safer_continual_cal_9824.py"
PRIOR_PATH = "results/experiment_9811_v829_victris_scrc_ocpq_tecp.json"
PRIOR_SHA = "a42d4f2ce9d7c135bc275f1a36b826694d843124dabecbb60c19523c1af017c7"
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
sha, digest, reference = base.sha, base.digest, base.reference
atomic_json, run_command, verifier_check = base.atomic_json, base.run_command, base.verifier_check


def progress(phase: str) -> None:
    """Flush phase boundaries so long checks remain observable."""
    print(f"[exp9824] phase={phase}", flush=True)


def load_prior(root: Path = ROOT) -> Json:
    """Authenticate archived evidence rather than trusting an inherited score."""
    path = root / PRIOR_PATH
    if not path.is_file() or sha(path) != PRIOR_SHA:
        raise ValueError("unauthenticated_v30")
    prior = cast(Json, json.loads(path.read_bytes()))
    versions = prior.get("archive_versions", [])
    if (
        len(versions) != 30
        or len(set(versions)) != 30
        or versions[0] != "v1_exp9258"
        or versions[-1] != "v30_exp9811"
        or len(prior.get("fixture_utility_rows", [])) != 30
    ):
        raise ValueError("invalid_archive")
    return prior


def importers(root: Path = ROOT) -> list[str]:
    """AST consumers determine gate scope; filename resemblance does not."""
    return [str(p) for p in code_importers(root, OWNED, TEST)]


def measure() -> Json:
    """Exercise math and full legal policy ticks against authenticated history."""
    progress("measurement_before")
    prior, data = load_prior(), op.controls()
    policy, utilities, ticks, turns = op.Policy(), [], [], []
    progress("tick_benchmark_before")
    for fixture in eb.synthetic_tactical_observations():
        started = time.perf_counter_ns()
        turns.append(policy.decide(fixture["obs"], {}))
        ticks.append((time.perf_counter_ns() - started) / 1e6)
        utilities.append(policy.last_utility)
    progress("tick_benchmark_after")
    versions = [*prior["archive_versions"], "v31_exp9824"]
    values = [*prior["fixture_utility_rows"], utilities]
    data.update(
        archive_versions=versions,
        fixture_utility_rows=values,
        conformal_elo_summary=op.conformal_elo(versions, values),
        policy_turns=turns,
    )
    paths = sorted((ROOT / "python/carnot/victris").glob("*.py"))
    paths += [
        ROOT / OWNED[1],
        ROOT / TEST,
        ROOT / PRIOR_PATH,
        ROOT / "python/carnot/testing/code_importers.py",
        Path(base.__file__),
    ]
    sources = [reference(p) for p in paths]
    result = dict(
        deterministic_work=data,
        reproducibility_checksum=digest(data),
        source_hashes=sources,
        current_work_receipts=sources,
        direct_importers=importers(),
        arena_sim_installed=importlib.util.find_spec("arena_sim") is not None
        or shutil.which("arena-sim") is not None,
        heldout_matches_played=0,
        tick_samples_ms=ticks,
        max_tick_ms=max(ticks),
        external_1000ms_budget_passed=max(ticks) <= 1000.0,
    )
    progress("measurement_after")
    return result


def coverage_summary(path: Path) -> Json:
    """Require both new implementation files with zero exclusions or gaps."""
    result = cast(Json, base.coverage_summary(path))
    if path.is_file():
        files = json.loads(path.read_bytes())["files"]
        result["files_present"] = all(any(p.endswith(owned) for p in files) for owned in OWNED)
    return result


def build(work: Json, checks: list[Json], coverage: Json, health: Json) -> Json:
    """Reduce current evidence only; historical health cannot alter readiness."""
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
        dict(check="external_reply_budget", passed=work["external_1000ms_budget_passed"]),
        dict(check="conformal_elo", passed=data["conformal_elo_summary"]["passed"]),
    ]
    tables = ("safer_rows", "replay_rows", "shift_rows")
    gates += [
        dict(check=k, passed=bool(data[k]) and all(r["passed"] for r in data[k])) for k in tables
    ]
    ready = int(all(g["passed"] for g in gates))
    verdict = "null" if ready else "disqualified"
    rows = [
        dict(unit_id=f"{key}_{i}", family=key, **row)
        for key in tables
        for i, row in enumerate(data[key])
    ]
    elo = {
        k: v
        for k, v in data["conformal_elo_summary"].items()
        if k not in ("matchups", "calibration_traces", "evaluation_traces")
    }
    return dict(
        experiment_id=9824,
        milestone="2026.12.830",
        task_id="exp9824-victris-safer-continual-cal",
        run_date="20261205",
        duration_s=0.0,
        phase_timings_s={},
        runner_identity={},
        task_classification="synthesis_only",
        random_seed=op.SEED,
        reproducibility_checksum=work["reproducibility_checksum"],
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="cpu_victris_v31_offline",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy="current_milestone_only_v1",
        honest_verdict=f"complete_{verdict}_victris_v31_safer_continual_cal",
        verdict_class=verdict,
        victris_v31_ready_score=ready,
        generations_evaluated=31,
        heldout_matches_played=0,
        arena_strength_established=False,
        arena_sim_installed=work["arena_sim_installed"],
        max_tick_ms=work["max_tick_ms"],
        external_1000ms_budget_passed=work["external_1000ms_budget_passed"],
        tick_samples_ms=work["tick_samples_ms"],
        safer_clopper_pearson_summary=data["safer_rows"],
        continual_calibration_replay_summary=data["replay_rows"],
        conformity_shift_guard_summary=data["shift_rows"],
        archive_versions=data["archive_versions"],
        fixture_utility_rows=data["fixture_utility_rows"],
        conformal_elo_summary=elo,
        rows=rows,
        per_unit_rows=rows,
        owned_statement_coverage=coverage,
        gate_check_summary=gates,
        validation=checks,
        health_run=health,
        preconditions_checked=True,
        sample_size_budget=dict(
            sampling_n=255,
            filtering_n=255,
            evaluation_n=512,
            replay_capacity_per_regime=127,
            max_regimes=8,
            generations=31,
            synthetic_pairs=465,
            elo_calibration_blocks=127,
            elo_evaluation_blocks=256,
            block_size=64,
            arena_matches_planned=0,
        ),
        current_work_receipts=work["current_work_receipts"],
        source_hashes=work["source_hashes"],
        direct_importers=work["direct_importers"],
        deterministic_work=data,
        verifier_check=next((c for c in checks if c["name"] == "adversarial"), {}),
        claim_scope="offline mathematical qualification; synthetic self-play is not arena strength",
        methodology=dict(
            safer="2510.10193 equations 4/6/13; simultaneous CP budget search and disjoint CRC fold; IID frozen scores",
            replay="2604.23987 theorem 6; labeled held-out per-regime examples rescored after adaptation; conditional exchangeability required",
            shift="2609.04445 motivates local condition/paired/CDF diagnostic with latched fallback; no adversarial detection theorem",
            elo="465 synthetic utility-driven BT pairings; independent 64-match-block calibration/evaluation; future-block prediction intervals",
            policy="read-only v30 composition; synthetic calibration proxies; legal fallback; no singleton risk guarantee",
            references=[
                "https://arxiv.org/html/2510.10193v2",
                "https://arxiv.org/html/2604.23987v1",
                "https://arxiv.org/html/2609.04445v1",
            ],
        ),
        timing_policy="Only external 1000 ms reply budget gates latency; process safety deadlines remain",
    )


def replay(path: Path) -> bool:
    """Fresh-process recomputation rejects altered sources, work and reductions."""
    saved = json.loads(path.read_bytes())
    if "work_sidecar" in saved:
        receipt = saved["work_sidecar"]
        sidecar = Path(receipt["path"])
        if not sidecar.is_file() or sha(sidecar) != receipt["sha256"]:
            raise ValueError("cold_sidecar_mismatch")
        saved["deterministic_work"] = json.loads(sidecar.read_bytes())["deterministic_work"]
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
            "victris_v31_ready_score",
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
    """Check owned code first, bound historical health, then publish evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261205")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    try:
        datetime.strptime(args.date, "%Y%m%d")
    except ValueError as exc:
        raise ValueError("invalid_date") from exc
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
    work_path = raw / "work.json"
    atomic_json(work_path, dict(**work, phase_timings_s=dict(phases), runner_identity=identity))
    (raw / "coverage.ini").write_text(
        "[run]\ninclude =\n */victris_safer_continual_cal_9824.py\n */experiment_9824_v830_victris_safer_continual_cal.py\ndata_file = "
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
        ("cold_replay", [python, "-u", str(ROOT / OWNED[1]), "--replay", str(work_path)]),
    ]
    progress("gating_before")
    checks = [
        run_command(command, name, raw, cwd=Path("/tmp") if name == "cold_replay" else ROOT)
        for name, command in commands
    ]
    coverage = coverage_summary(raw / "coverage.json")
    phases["02_owned_gates_s"] = time.monotonic() - started
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"

    def save(destination: Path) -> Json:
        """Keep bulky deterministic traces in an authenticated immutable sidecar."""
        artifact = build(work, checks, coverage, health)
        artifact.pop("deterministic_work")
        artifact.update(
            run_date=args.date,
            duration_s=time.monotonic() - started,
            phase_timings_s=dict(phases),
            runner_identity=identity,
            work_sidecar=reference(work_path),
        )
        atomic_json(destination, artifact)
        return artifact

    def artifact_checks() -> None:
        """Verify the actual candidate bytes before reducing publication gates."""
        for name, command in [
            ("adversarial", [python, "scripts/adversarial_verify.py", str(candidate), "--json"]),
            (
                "row_lint",
                [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
            ),
        ]:
            receipt = run_command(command, name, raw)
            receipt = verifier_check(receipt) if name == "adversarial" else receipt
            checks[:] = [c for c in checks if c["name"] != name] + [receipt]

    save(candidate)
    artifact_checks()
    phases["03_artifact_gates_s"] = time.monotonic() - started
    progress("health_before")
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
            "health_python",
            raw,
            timeout=max(0.001, 600 - (time.monotonic() - health_started)),
        )
    )
    failures = []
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
    phases["04_health_s"] = time.monotonic() - started
    progress("health_after")
    save(candidate)
    artifact_checks()
    phases["05_publication_s"] = time.monotonic() - started
    progress("publication_before")
    artifact = save(ROOT / "results" / f"{NAME}.json")
    progress(
        f"publication_after ready={artifact['victris_v31_ready_score']} verdict={artifact['verdict_class']}"
    )
    return 0 if artifact["victris_v31_ready_score"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
