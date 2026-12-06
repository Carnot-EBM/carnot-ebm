"""REQ-VICTRIS-9850-QUALIFY: current-code gates and reproducible v33 evidence."""

from __future__ import annotations

import argparse
from datetime import datetime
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
import experiment_9837_v831_victris_laci_cop_retro as base  # noqa: E402
from carnot.testing.code_importers import code_importers  # noqa: E402
from carnot.victris import energy_bot as eb  # noqa: E402
from carnot.victris import eclosure_caea_crt_9850 as op  # noqa: E402

Json = dict[str, Any]
NAME = "experiment_9850_v832_victris_eclosure_caea_crt"
OWNED = ["python/carnot/victris/eclosure_caea_crt_9850.py", f"scripts/experiments/{NAME}.py"]
TEST = "tests/python/test_victris_eclosure_caea_crt_9850.py"
PRIOR_PATH = "results/experiment_9837_v831_victris_laci_cop_retro.json"
PRIOR_SHA = "38f144a48aee39daf00dbeb110fcb80dc26409f487358b2c1fbab1fac80697d4"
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
    """Keep subprocess and phase boundaries visible to the operator."""
    print(f"[exp9850] phase={phase}", flush=True)


def load_prior(root: Path = ROOT) -> Json:
    """Authenticate frozen history instead of inheriting an unverified readiness score."""
    progress("read_exp9837_before")
    path = root / PRIOR_PATH
    if not path.is_file() or sha(path) != PRIOR_SHA:
        raise ValueError("unauthenticated_v32")
    prior = cast(Json, json.loads(path.read_bytes()))
    versions = prior.get("archive_versions", [])
    if (
        len(versions) != 32
        or len(set(versions)) != 32
        or versions[-1] != "v32_exp9837"
        or len(prior.get("fixture_utility_rows", [])) != 32
    ):
        raise ValueError("invalid_archive")
    progress("read_exp9837_after")
    return prior


def importers(root: Path = ROOT) -> list[str]:
    """AST imports, including unrelated filenames, define consumers to test."""
    return [str(p) for p in code_importers(root, OWNED, TEST) if str(p).startswith("tests/")]


def measure() -> Json:
    """Run exact finite-law controls and actual legal ticks against frozen history."""
    progress("measurement_before")
    prior = load_prior()
    data: Json = dict(
        eclosure_rows=op.eclosure_checks(),
        caea_rows=op.caea_checks(),
        care_crt_rows=op.care_crt_checks(),
        laci_verified_citation="2611.37953",
    )
    policy, utilities, ticks, turns = op.Policy(), [], [], []
    progress("tick_benchmark_before")
    for fixture in eb.synthetic_tactical_observations():
        started = time.perf_counter_ns()
        turns.append(policy.decide(fixture["obs"], {}))
        ticks.append((time.perf_counter_ns() - started) / 1e6)
        utilities.append(policy.last_utility)
        policy.observe(1.0 / (1.0 + math.exp(policy.last_utility)))
    progress("tick_benchmark_after")
    versions = [*prior["archive_versions"], "v33_exp9850"]
    values = [*prior["fixture_utility_rows"], utilities]
    data.update(
        archive_versions=versions,
        fixture_utility_rows=values,
        policy_turns=turns,
        conformal_elo_summary=op.conformal_elo(versions, values),
    )
    paths = sorted((ROOT / "python/carnot/victris").glob("*.py"))
    paths += [
        ROOT / OWNED[1],
        ROOT / TEST,
        ROOT / PRIOR_PATH,
        Path(base.__file__),
        Path(base.base.__file__),
        Path(base.base.base.__file__),
        ROOT / "python/carnot/testing/code_importers.py",
        ROOT / "openspec/capabilities/victris-eclosure-caea-crt-9850/spec.md",
    ]
    sources = [reference(p) for p in paths]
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
    """Require both owned files, with no missing or excluded executable statements."""
    result = cast(Json, base.coverage_summary(path))
    if path.is_file():
        files = json.loads(path.read_bytes())["files"]
        result["files_present"] = all(any(p.endswith(owned) for p in files) for owned in OWNED)
    return result


def build(work: Json, checks: list[Json], coverage: Json, health: Json) -> Json:
    """Only completed current-code checks can qualify this offline milestone."""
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
            passed=set(work["direct_importers"]) <= tested and TEST in tested,
        ),
        dict(
            check="frozen_sources",
            passed=bool(work["source_hashes"])
            and all(
                Path(r["path"]).is_file() and sha(Path(r["path"])) == r["sha256"]
                for r in work["source_hashes"]
            ),
        ),
        dict(check="external_reply_budget", passed=work["external_1000ms_budget_passed"]),
        dict(check="conformal_elo", passed=data["conformal_elo_summary"]["passed"]),
    ]
    families = ("eclosure_rows", "caea_rows", "care_crt_rows")
    gates += [
        dict(check=k, passed=bool(data[k]) and all(r["passed"] for r in data[k])) for k in families
    ]
    ready = int(all(g["passed"] for g in gates))
    verdict = "null" if ready else "disqualified"
    rows = [
        dict(unit_id=f"{key}:{i}", **row) for key in families for i, row in enumerate(data[key])
    ]
    elo = {
        k: v
        for k, v in data["conformal_elo_summary"].items()
        if k not in ("matchups", "calibration_traces", "evaluation_traces")
    }
    return dict(
        experiment_id=9850,
        task_id="exp9850-victris-eclosure-caea-crt",
        milestone="2026.12.832",
        run_date="20261205",
        duration_s=0.0,
        gate_policy="current_milestone_only_v1",
        inference_substrate="no_model_load_victris_v33",
        inference_substrate_class="no_model_load",
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        random_seed=op.SEED,
        reproducibility_checksum=work["reproducibility_checksum"],
        runner_identity={},
        phase_timings_s={},
        phase_timing_basis="disjoint monotonic elapsed seconds; measured not fabricated",
        health_run=health,
        task_classification="synthesis_only",
        honest_verdict=f"complete_{verdict}_victris_v33_eclosure_caea_crt",
        verdict_class=verdict,
        victris_v33_ready_score=ready,
        max_tick_ms=work["max_tick_ms"],
        external_1000ms_budget_passed=work["external_1000ms_budget_passed"],
        generations_evaluated=33,
        arena_sim_installed=work["arena_sim_installed"],
        arena_strength_established=False,
        heldout_matches_played=0,
        heldout_rows=[],
        eclosure_summary_2610_35821=dict(
            rows=data["eclosure_rows"],
            scope="exact two-type CRC; exact finite e-value law; every null subset",
        ),
        caea_summary_2605_06788=dict(
            rows=data["caea_rows"],
            scorer="observed synthetic transition-consistency mass",
            algorithm="two_way_filtration",
        ),
        care_crt_summary=dict(
            rows=data["care_crt_rows"],
            scope="CARE-inspired Bernoulli LTT-FST and analytic scalar CRT; no neural or clinical replication",
        ),
        laci_verified_citation="2611.37953",
        laci_citation_provenance=dict(
            historical_requested="2611.36016",
            verified="2611.37953",
            title="Local Matters: Calibration Requirements in Online Conformal Forecasting",
            source="https://arxiv.org/abs/2611.37953",
            historical_mismatch_preserved=True,
        ),
        conformal_elo_summary=elo,
        fixture_utility_rows=data["fixture_utility_rows"],
        archive_versions=data["archive_versions"],
        rows=rows,
        per_unit_rows=rows,
        owned_statement_coverage=coverage,
        gate_check_summary=gates,
        validation=checks,
        preconditions_checked=True,
        sample_size_budget=dict(
            generations=33,
            synthetic_pairs=528,
            elo_calibration_blocks=31,
            elo_evaluation_blocks=64,
            block_size=64,
            crc_augmented_multisets=4,
            ebh_null_subsets=8,
            ebh_law_states=27,
            caea_trajectories=20,
            care_calibration_n=12,
            care_histograms=455,
            arena_matches_planned=0,
        ),
        current_work_receipts=work["current_work_receipts"],
        source_hashes=work["source_hashes"],
        direct_importers=work["direct_importers"],
        deterministic_work=data,
        verifier_check=next((c for c in checks if c["name"] == "adversarial"), {}),
        claim_scope="offline finite-law calibration qualification; no arena strength established",
        methodology=dict(
            eclosure="2610.35821 CRC state-slack equal sharing and randomized e-BH rank budgets; rational exhaustive enumeration",
            caea="2605.06788 two-way sequential filtration, corrected ranks, prefix-preserving synthetic rollback",
            care="2606.08969 inspired exact binary fixed-sequence testing; independent OOF policy ordering; review-all fallback",
            crt="2510.08748 analytic scalar envelope-CRC gradient; independently refrozen calibration",
            elo="528 utility-driven synthetic BT pairs, independent future-block calibration/evaluation",
            limitations="Finite-support theorems and toy-model controls only; no arbitrary-state, clinical, neural-training or arena-strength claim",
            citation_corrections=dict(crt_venue="NeurIPS 2025", care_venue="ML4H 2026"),
            references=[
                "https://arxiv.org/html/2610.35821v1",
                "https://arxiv.org/html/2605.06788v1",
                "https://arxiv.org/html/2606.08969v2",
                "https://arxiv.org/html/2510.08748v1",
                "https://arxiv.org/abs/2611.37953",
            ],
        ),
    )


def replay(path: Path) -> bool:
    """Recompute source-bound work and reductions from a fresh process."""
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
            "victris_v33_ready_score",
            "honest_verdict",
            "verdict_class",
            "rows",
            "archive_versions",
            "conformal_elo_summary",
            "heldout_rows",
            "eclosure_summary_2610_35821",
            "caea_summary_2605_06788",
            "care_crt_summary",
            "laci_verified_citation",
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
        "[run]\ninclude =\n */eclosure_caea_crt_9850.py\n */experiment_9850_v832_victris_eclosure_caea_crt.py\ndata_file = "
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
    phases["02_owned_gates_s"] = time.monotonic() - started - sum(phases.values())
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
    phases["03_artifact_gates_s"] = time.monotonic() - started - sum(phases.values())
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
    phases["04_health_s"] = time.monotonic() - started - sum(phases.values())
    progress("health_after")
    save(candidate)
    artifact_checks()
    phases["05_publication_s"] = time.monotonic() - started - sum(phases.values())
    progress("publication_before")
    artifact = save(ROOT / "results" / f"{NAME}.json")
    progress(
        f"publication_after ready={artifact['victris_v33_ready_score']} verdict={artifact['verdict_class']}"
    )
    return 0 if artifact["victris_v33_ready_score"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
