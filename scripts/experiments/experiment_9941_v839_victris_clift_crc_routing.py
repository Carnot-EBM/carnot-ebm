"""REQ-VICTRIS-9941-7/9: current-code gates and source-bound offline evidence."""

from __future__ import annotations

import argparse
from datetime import datetime, UTC
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts/experiments")]
import experiment_9889_v835_victris_cfc_citeguard_duet as base  # noqa: E402
from carnot.testing.code_importers import code_importers  # noqa: E402
from carnot.victris import energy_bot as eb  # noqa: E402
from carnot.victris import victris_clift_crc_routing_9941 as op  # noqa: E402

Json = dict[str, Any]
NAME = "experiment_9941_v839_victris_clift_crc_routing"
OWNED = [
    "python/carnot/victris/victris_clift_crc_routing_9941.py",
    f"scripts/experiments/{NAME}.py",
]
TEST = "tests/python/test_victris_clift_crc_routing_9941.py"
PRIOR_PATH = "results/experiment_9928_v838_victris_hgcrc_csa_cfgshift.json"
PRIOR_SHA = "86f2a2b6c2f804f4e977b31fbcec9a784520966c99e05bf4c4f723f05955027d"
CHECKS = base.CHECKS
sha, digest, reference = base.sha, base.digest, base.reference
atomic_json, run_command = base.atomic_json, base.run_command


def progress(phase: str) -> None:
    """Keep phase and subprocess boundaries visible to the operator."""
    print(f"[exp9941] phase={phase}", flush=True)


def verifier_check(receipt: Json) -> Json:
    """Require every report clean, including the verifier's legitimate -1 sentinel."""
    try:
        payload = json.loads(Path(receipt["log"]["path"]).read_bytes())
        reports = payload["reports"]
        passed = (
            receipt["exit_code"] == 0
            and not receipt["timed_out"]
            and payload["flagged_count"] == 0
            and bool(reports)
            and all(r["max_severity"] <= 0 and r["flags"] == [] for r in reports)
        )
        return dict(
            **receipt,
            passed=bool(passed),
            flagged_count=payload["flagged_count"],
            max_severity=max((r["max_severity"] for r in reports), default=None),
        )
    except (ValueError, KeyError, TypeError):
        return dict(**receipt, passed=False, flagged_count=None, max_severity=None)


def load_prior(root: Path = ROOT) -> Json:
    """Authenticate the frozen archive before using any historical utility."""
    progress("read_exp9928_before")
    path = root / PRIOR_PATH
    if not path.is_file() or sha(path) != PRIOR_SHA:
        raise ValueError("unauthenticated_v39")
    prior = cast(Json, json.loads(path.read_bytes()))
    versions = prior.get("archive_versions", [])
    if (
        len(versions) != 39
        or len(set(versions)) != 39
        or versions[-1] != "v39_exp9928"
        or len(prior.get("fixture_utility_rows", [])) != 39
    ):
        raise ValueError("invalid_archive")
    progress("read_exp9928_after")
    return prior


def importers(root: Path = ROOT) -> list[str]:
    """AST imports define consumers; filename mentions alone do not."""
    progress("ast_importers_before")
    found = [str(p) for p in code_importers(root, OWNED, TEST)]
    progress("ast_importers_after")
    return found


def measure() -> Json:
    """Measure actual legal ticks and replayable synthetic controller/self-play work."""
    progress("measurement_before")
    prior = load_prior()
    policy, utilities, ticks, turns = op.Policy(), [], [], []
    progress("tick_benchmark_before")
    for fixture in eb.synthetic_tactical_observations():
        started = time.perf_counter_ns()
        turns.append(policy.decide(fixture["obs"], {}))
        ticks.append((time.perf_counter_ns() - started) / 1e6)
        utilities.append(policy.last_utility)
        policy.observe(1 / (1 + math.exp(policy.last_utility)))
    progress("tick_benchmark_after")
    versions = [*prior["archive_versions"], "v40_exp9941"]
    values = [*prior["fixture_utility_rows"], utilities]
    elo = op.conformal_elo(versions, values)
    rows = [
        dict(
            unit_id=rating["version"],
            generation=i + 1,
            fixture_utility_mean=math.fsum(values[i]) / len(values[i]),
            passed=math.isfinite(rating["elo"]),
            **rating,
        )
        for i, rating in enumerate(elo["ratings"])
    ]
    data = dict(
        archive_versions=versions,
        fixture_utility_rows=values,
        policy_turns=turns,
        policy_controller_trace=policy.trace,
        clift_certificates=policy.clift.certificates,
        crc_bounds=policy.router.bounds,
        filtration_threshold=policy.filtration.threshold,
        polynomial_state=dict(coefficients=policy.kan.coefficients, moments=policy.kan.moments()),
        controller_rows=op.controller_checks(),
        conformal_elo_summary=elo,
        rows=rows,
    )
    paths = [
        ROOT / p
        for p in [
            *OWNED,
            TEST,
            PRIOR_PATH,
            "openspec/capabilities/v839-victris-clift-crc-routing-9941/spec.md",
            "python/carnot/testing/code_importers.py",
        ]
    ]
    paths += list((ROOT / "python/carnot/victris").glob("*.py"))
    paths += list((ROOT / "scripts/experiments").glob("experiment_*victris*.py"))
    paths += [ROOT / "python/carnot/reporting/victris_span_foretoken_sopo_9902.py"]
    sources = [reference(p) for p in sorted(set(paths))]
    result = dict(
        deterministic_work=data,
        reproducibility_checksum=digest(data),
        source_hashes=sources,
        current_work_receipts=sources,
        direct_importers=importers(),
        arena_sim_installed=importlib.util.find_spec("arena_sim") is not None,
        heldout_matches_played=0,
        heldout_rows=[],
        max_tick_ms=max(ticks),
        tick_samples_ms=ticks,
        external_1000ms_budget_passed=max(ticks) <= 1000.0,
    )
    progress("measurement_after")
    return result


def coverage_summary(path: Path) -> Json:
    """Require both owned files and reject any missing or excluded statement."""
    if not path.is_file():
        return dict(percent=0.0, missing=[], excluded=[], files_present=False)
    report = json.loads(path.read_bytes())
    files = report["files"]
    return dict(
        percent=report["totals"]["percent_covered"],
        missing=[f"{p}:{n}" for p, r in files.items() for n in r["missing_lines"]],
        excluded=[f"{p}:{n}" for p, r in files.items() for n in r["excluded_lines"]],
        files_present=all(any(p.endswith(owned) for p in files) for owned in OWNED),
    )


def build(work: Json, checks: list[Json], coverage: Json, health: Json) -> Json:
    """Only completed current-code checks and the external budget set readiness."""
    data = work["deterministic_work"]
    gates = [
        dict(
            check=n,
            passed=any(
                c["name"] == n
                and not c["timed_out"]
                and (c["exit_code"] == 0 if n != "adversarial" else c.get("passed", False))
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
            check="ast_importer_check",
            passed=set(work["direct_importers"]) <= tested
            and TEST in tested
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
            and math.isfinite(work["max_tick_ms"])
            and work["max_tick_ms"] <= 1000.0,
        ),
        dict(check="conformal_elo", passed=data["conformal_elo_summary"]["passed"]),
        dict(
            check="controllers",
            passed=bool(data["controller_rows"])
            and all(r["passed"] for r in data["controller_rows"]),
        ),
        dict(
            check="generations",
            passed=len(data["rows"]) == 40 and all(r["passed"] for r in data["rows"]),
        ),
    ]
    ready = int(all(g["passed"] for g in gates))
    outcome = "null" if ready else "disqualified"
    summaries = dict(
        clift_verification_summary=dict(
            certificates=data["clift_certificates"],
            rows=data["controller_rows"][:1],
            limitation="fixed-domain split-conformal polarity-aware surrogate bank; no ACI or model verification",
        ),
        crc_routing_summary=dict(
            bounds=data["crc_bounds"],
            rows=data["controller_rows"][1:2],
            limitation="exchangeable marginal cheap-acceptance loss; no conditional or deep-tier guarantee",
        ),
        filtration_attribution_summary=dict(
            threshold=data["filtration_threshold"],
            rows=data["controller_rows"][2:3],
            limitation="exchangeable labelled trajectories and fixed scoring; policy traces are diagnostics, not causal ground truth",
        ),
        touckan_calibration_summary=dict(
            state=data["polynomial_state"],
            rows=data["controller_rows"][3:4],
            limitation="degree-two polynomial KAN adaptation; exact raw moments under independent uniform inputs only",
        ),
    )
    return dict(
        experiment_id=9941,
        task_id="exp9941-victris-clift-crc-routing",
        milestone="2026.12.839",
        run_date="20261207",
        duration_s=0.0,
        gate_policy="current_milestone_only_v1",
        inference_substrate="no_model_load_victris_v40",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=op.SEED,
        reproducibility_checksum=work["reproducibility_checksum"],
        runner_identity={},
        phase_timings_s={},
        phase_timing_basis="disjoint measured monotonic elapsed seconds",
        health_run=health,
        task_classification="synthesis_only",
        honest_verdict=f"complete_{outcome}_victris_v40_clift_crc_routing",
        verdict_class=outcome,
        victris_v40_ready_score=ready,
        generation_count=40,
        max_tick_ms=work["max_tick_ms"],
        tick_samples_ms=work["tick_samples_ms"],
        external_reply_budget_ms=1000.0,
        external_1000ms_budget_passed=work["external_1000ms_budget_passed"],
        arena_sim_installed=work["arena_sim_installed"],
        arena_strength_established=False,
        heldout_matches_played=0,
        heldout_rows=[],
        archive_versions=data["archive_versions"],
        fixture_utility_rows=data["fixture_utility_rows"],
        rows=data["rows"],
        per_unit_rows=data["rows"],
        per_game_results=data["conformal_elo_summary"]["per_game_results"],
        conformal_elo_summary=data["conformal_elo_summary"],
        owned_statement_coverage=coverage,
        gate_check_summary=gates,
        validation=checks,
        preconditions_checked=True,
        source_hashes=work["source_hashes"],
        current_work_receipts=work["current_work_receipts"],
        direct_importers=work["direct_importers"],
        deterministic_work=data,
        verifier_check=next((c for c in checks if c["name"] == "adversarial"), {}),
        claim_scope="offline finite-controller qualification; synthetic self-play is not external arena strength",
        methodology=dict(
            scope="bounded operator-requested adaptations; frozen 39-generation fixture utilities plus v40 legal ticks",
            elo="780 synthetic Bradley-Terry pairs; independent calibration and evaluation blocks",
            references=[
                "https://arxiv.org/abs/2610.06829",
                "https://openreview.net/forum?id=lLR61sHcS5",
                "https://arxiv.org/abs/2605.06788",
                "https://arxiv.org/abs/2610.29909",
            ],
            limitations="no model loads, natural-language span labels, external matches or demonstrated arena-strength gain",
        ),
        **summaries,
    )


def replay(path: Path) -> bool:
    """Recompute frozen work and all deterministic reductions from a fresh process."""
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
            "victris_v40_ready_score",
            "honest_verdict",
            "verdict_class",
            "rows",
            "per_unit_rows",
            "per_game_results",
            "archive_versions",
            "fixture_utility_rows",
            "conformal_elo_summary",
            "heldout_rows",
            "heldout_matches_played",
            "clift_verification_summary",
            "crc_routing_summary",
            "filtration_attribution_summary",
            "touckan_calibration_summary",
            "experiment_id",
            "task_id",
            "milestone",
            "gate_policy",
            "generation_count",
        ):
            if digest(saved[key]) != digest(expected[key]):
                raise ValueError("cold_artifact_mismatch")
    return True


def main(argv: list[str] | None = None) -> int:
    """Check owned code first, bound historical health, then publish evidence."""
    started = time.monotonic()
    started_utc = datetime.now(UTC).isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261207")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    try:
        datetime.strptime(args.date, "%Y%m%d")
    except ValueError as exc:
        raise ValueError("invalid_date") from exc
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
    atomic_json(
        raw / "task_timing.json", dict(started_at_utc=started_utc, monotonic_start_s=started)
    )
    phases: Json = {}
    spans: list[Json] = []
    cursor = started

    def phase_done(name: str) -> None:
        """Append actual monotonic boundaries without reconstructing times from disk."""
        nonlocal cursor
        end = time.monotonic()
        spans.append(dict(phase=name, start_s=cursor, end_s=end))
        phases[name] = end - cursor
        cursor = end

    work = measure()
    assert time.monotonic() - started < 3300, "measurement_safety_deadline"
    phase_done("01_measurement_s")
    work_path = raw / "work.json"
    atomic_json(work_path, dict(**work, phase_timings_s=dict(phases), runner_identity=identity))
    (raw / "coverage.ini").write_text(
        "[run]\ninclude =\n */victris_clift_crc_routing_9941.py\n */experiment_9941_v839_victris_clift_crc_routing.py\ndata_file = "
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
    phase_done("02_owned_gates_s")
    progress("gating_after")
    health: Json = dict(
        ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False
    )
    candidate = raw / "candidate.json"

    def save(destination: Path) -> Json:
        """Keep bulky deterministic traces in an authenticated immutable sidecar."""
        elapsed = time.monotonic() - started
        snapshot = dict(phases)
        snapshot["06_finalize_s"] = elapsed - math.fsum(snapshot.values())
        final_span = dict(phase="06_finalize_s", start_s=cursor, end_s=started + elapsed)
        artifact = build(work, checks, coverage, health)
        artifact.pop("deterministic_work")
        artifact.update(
            started_at_utc=started_utc,
            ended_at_utc=datetime.now(UTC).isoformat(),
            run_date=args.date,
            duration_s=elapsed,
            phase_timings_s=snapshot,
            phase_monotonic_spans=[*spans, final_span],
            runner_identity=identity,
            work_sidecar=reference(work_path),
        )
        atomic_json(destination, artifact)
        return artifact

    def artifact_checks() -> None:
        """Verify the actual candidate bytes before reducing publication gates."""
        for name, command in [
            ("cold_replay", [python, "-u", str(ROOT / OWNED[1]), "--replay", str(candidate)]),
            ("adversarial", [python, "scripts/adversarial_verify.py", str(candidate), "--json"]),
            (
                "row_lint",
                [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
            ),
        ]:
            receipt = run_command(
                command, name, raw, cwd=Path("/tmp") if name == "cold_replay" else ROOT
            )
            receipt = verifier_check(receipt) if name == "adversarial" else receipt
            checks[:] = [c for c in checks if c["name"] != name] + [receipt]

    save(candidate)
    artifact_checks()
    phase_done("03_artifact_gates_s")
    progress("health_before")
    health_started = time.monotonic()
    older = sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").glob("test_victris*.py")
        if str(p.relative_to(ROOT)) != TEST
    )
    results = [
        run_command(
            [
                pytest,
                "-n0",
                "-o",
                "addopts=",
                "--no-cov",
                "-q",
                *older,
                "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
                "tests/python/test_restricted_decision_audit_8210.py",
            ],
            "health_victris",
            raw,
            timeout=30,
        )
    ]
    results.append(
        run_command(
            [pytest, "tests/python", "-q"],
            "health_python",
            raw,
            timeout=max(0.001, 90 - (time.monotonic() - health_started)),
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
    phase_done("04_health_s")
    progress("health_after")
    save(candidate)
    artifact_checks()
    phase_done("05_publication_s")
    if not build(work, checks, coverage, health)["victris_v40_ready_score"]:
        progress("publication_refused failed_owned_gates; diagnostic candidate retained")
        return 1
    assert time.monotonic() - started < 4800, "publication_safety_deadline"
    progress("publication_before")
    artifact = save(ROOT / "results" / f"{NAME}.json")
    progress(
        f"FINAL publication_after ready={artifact['victris_v40_ready_score']} verdict={artifact['verdict_class']}"
    )
    atomic_json(
        raw / "task_timing.json",
        dict(
            started_at_utc=started_utc,
            ended_at_utc=artifact["ended_at_utc"],
            monotonic_start_s=started,
            monotonic_end_s=started + artifact["duration_s"],
            phase_timings_s=artifact["phase_timings_s"],
        ),
    )
    return 0 if artifact["victris_v40_ready_score"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
