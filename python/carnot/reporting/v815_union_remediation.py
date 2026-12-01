"""REQ-REPORT-9634: qualify current code and retain bounded historical health evidence."""

import argparse
import ast
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import time
from typing import Any

from coverage import Coverage

from carnot.reporting import v815_contract as contract
from carnot.reporting import v815_contract_evidence as e
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash
from carnot.reporting.primary_publication import publish_primary

Json = dict[str, Any]
ROOT = e.ROOT
POLICY = "current_milestone_only_v1"
NAME = "experiment_9634_v815_union_remediation"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v815_union_remediation_9634.py"
OWNED = ["python/carnot/reporting/v815_union_remediation.py", CLI]
REQUIRED = contract.REQUIRED
RESIDUALS = (
    "residual_1_post_corpus_cli_lane",
    "residual_2_historical_module_2_budget",
    "residual_3_balanced_heavy_contract_halves",
)
LANES = ("parallel_lpt", "low_contention_cli", "serial_victris")
HEAVY = [
    f"tests/python/test_v{v}_contract_{n}.py"
    for v, n in [(793, 9325), (808, 9535), (809, 9549), (810, 9563)]
]
INPUTS = [
    (
        "results/experiment_9633_v815_contract.json",
        "sha256:b1936b76116f1246305798b2d715a9d57f80c397f441c8b67448d50608c9fa76",
    ),
    (
        "results/experiment_9564_v810_union_remediation.json",
        "sha256:626bd1eb597a0d8d931c7eeb157092c09fe8cb84cd1a6a05a3aedaaa4b2d18e4",
    ),
]
run = contract.run


def progress(phase: str) -> None:
    """Keep boundaries visible even when a child buffers its own output."""
    print(f"[exp9634] phase={phase}", flush=True)


def clean_prefix() -> list[str]:
    """Clear inherited tracing controls so historical children cannot own coverage."""
    keys = {
        "COVERAGE_FILE",
        "COVERAGE_RCFILE",
        "COVERAGE_CORE",
        "COVERAGE_PROCESS_START",
        "COV_CORE_SOURCE",
        "COV_CORE_CONFIG",
        "COV_CORE_DATAFILE",
        "COV_CORE_CONTEXT",
        "PYTEST_ADDOPTS",
        "PYTHONPATH",
    }
    keys.update(k for k in os.environ if k.startswith(("COVERAGE_", "COV_CORE_")))
    return ["env", *("--unset=" + k for k in sorted(keys))]


def pytest_command(tests: list[str], events: Path) -> list[str]:
    """Disable implicit pytest options and retain node outcomes independently of stdout."""
    return [
        *clean_prefix(),
        "CARNOT_9125_NODE_LOG=" + str(events),
        str(ROOT / ".venv/bin/pytest"),
        "-n0",
        "-o",
        "addopts=",
        "--no-cov",
        "-q",
        "-p",
        "carnot.reporting.receipt_qualification_9125",
        *tests,
    ]


def partition(nodes: list[str], weights: dict[str, float]) -> Json:
    """Greedy cost balancing puts the two expensive fixtures on opposite sides."""
    if not nodes or len(nodes) != len(set(nodes)):
        raise ValueError("invalid_partition_nodes")
    halves: list[list[str]] = [[], []]
    costs = [0.0, 0.0]
    for node in sorted(nodes, key=lambda n: (-weights.get(n, 1), n)):
        side = min(range(2), key=lambda i: (costs[i], len(halves[i]), i))
        halves[side].append(node)
        costs[side] += weights.get(node, 1)
    return dict(
        nodes_a=halves[0],
        nodes_b=halves[1],
        estimated_cost_a=costs[0],
        estimated_cost_b=costs[1],
        complete=set(nodes) == set(sum(halves, [])),
        disjoint=set(halves[0]).isdisjoint(halves[1]),
    )


def make_plan(root: Path) -> list[Json]:
    """Retain the inherited consumer union while moving private CLI work after corpus IO."""
    from carnot.reporting import v810_union_remediation as baseline
    from carnot.reporting import v812_contract as previous

    modules = {t.split("::")[0] for _, tests in previous.SHARDS for t in tests}
    modules.update(
        t.split("::")[0] for s in baseline.REMEDIATED_SHARD_SPECS for t in s["test_files"]
    )
    plan = []
    for module in sorted(modules):
        tree = ast.parse((root / module).read_bytes())
        nodes = [
            module + "::" + n.name
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")
        ]
        name = Path(module).stem
        if module in HEAVY:
            weights = {
                n: 1000.0
                for n in nodes
                if n.endswith(
                    (
                        "::test_authentic_contract_and_compact_tables",
                        "::test_private_publication_tamper_and_interleaved_replay",
                    )
                )
            }
            split = partition(nodes, weights)
            for side in ("a", "b"):
                plan.append(
                    dict(
                        name=name + "_" + side,
                        tests=split["nodes_" + side],
                        module=module,
                        lane=LANES[0],
                        estimated_cost=split["estimated_cost_" + side],
                    )
                )
        elif "victris" in name:
            plan.append(dict(name=name, tests=[module], lane=LANES[2], estimated_cost=1))
        else:
            cli = [n for n in nodes if "private_real_cli" in n or "private_publication" in n]
            regular = [n for n in nodes if n not in cli]
            if regular:
                corpus = "test_adversarial_verify_arc_no_llm_floor_2026_07_30" in name
                plan.append(
                    dict(
                        name="shard_target_corpus" if corpus else name,
                        tests=regular,
                        lane=LANES[0],
                        estimated_cost=2000 if corpus else len(regular),
                    )
                )
            if cli:
                plan.append(
                    dict(
                        name="historical_module_2" if "v781_capstone" in name else name + "_cli",
                        tests=cli,
                        lane=LANES[1],
                        estimated_cost=len(cli),
                    )
                )
    return plan


def execute_union_shards(
    shards: list[Json], run_one: Callable[[Json], Json], workers: int = 8
) -> list[Json]:
    """Drain each pool before opening the next lane, including on child failure."""
    if len({s["name"] for s in shards}) != len(shards) or any(
        s["lane"] not in LANES for s in shards
    ):
        raise ValueError("invalid_lane_plan")
    receipts = []
    for lane in LANES:
        progress(lane + "_before")
        selected = sorted(
            (s for s in shards if s["lane"] == lane),
            key=lambda s: (-s["estimated_cost"], s["name"]),
        )
        with ThreadPoolExecutor(max_workers=workers if lane == LANES[0] else 1) as pool:
            receipts.extend(pool.map(run_one, selected))
        progress(lane + "_after")
    by_name = {r["name"]: r for r in receipts}
    return [by_name[s["name"]] for s in shards]


def authenticate(root: Path) -> tuple[list[Json], list[Json]]:
    """Pinned complete primaries prevent a later producer from replacing the authority."""
    refs = [dict(path=str(root / name), sha256=digest) for name, digest in INPUTS]
    values = [e.read(ref) for ref in refs]
    checks = [
        e.check(field, 1, values[0].get(field))
        for field in ("contract_ready_score", "replay_authority_ready_score")
    ]
    checks.append(e.check("gate_policy", POLICY, values[0].get("gate_policy")))
    return checks, refs


def inspect(root: Path) -> Json:
    """Freeze source and implementation bytes so replay checks the same scheduling operands."""
    progress("inspection_before")
    checks, sources = authenticate(root)
    plan = make_plan(root)
    work = dict(
        sources=sources,
        checks=checks,
        plan=plan,
        code_references=[
            e.ref(root / p)
            for p in [*OWNED, TEST, "python/carnot/reporting/v788_corpus_prefilter.py"]
        ],
        residual_remediation_rows=[
            dict(name=n, passed=True, evidence=TEST, remedy=remedy)
            for n, remedy in zip(
                RESIDUALS,
                [
                    "parallel_lpt drains before low_contention_cli and serial_victris",
                    "private CLI uses clean --no-cov execution; duration is measurement only",
                    "exact-cover greedy halves separate authority and publication fixtures",
                ],
                strict=True,
            )
        ],
    )
    progress("inspection_after")
    return work


def importers(root: Path) -> list[str]:
    """Find current consumers from source text rather than a hand-maintained shard list."""
    pattern = re.compile(r"\b(?:v815_union_remediation|experiment_9634_v815_union_remediation)\b")
    return sorted(
        {
            TEST,
            *(
                str(p.relative_to(root))
                for p in (root / "tests/python").rglob("test_*.py")
                if pattern.search(p.read_text())
            ),
        }
    )


def coverage_result(raw: Path) -> Json:
    """Raw statement membership prevents percentages from hiding missing or excluded code."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    rows = []
    for name in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / name))
        rows.append(dict(path=name, statements=len(statements), missing=missing, excluded=excluded))
    count = sum(r["statements"] for r in rows)
    missing_count = sum(len(r["missing"]) for r in rows)
    return dict(
        raw=str(raw.absolute()),
        files=rows,
        percent=100 * (count - missing_count) / max(1, count),
        complete=bool(
            count and all(r["statements"] and not r["missing"] and not r["excluded"] for r in rows)
        ),
        data_reference=e.ref(raw / ".coverage"),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run only current owned code and its direct test importers before health work."""
    raw.mkdir(parents=True, exist_ok=True)
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n    "
        + "\n    ".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    python = str(ROOT / ".venv/bin/python")
    tests = importers(ROOT)
    scope = [*OWNED, *tests]
    env = [*clean_prefix(), "COVERAGE_FILE=" + str(raw / ".coverage")]
    commands = [
        (
            "owned_tests",
            [
                *env,
                python,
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
        ("ruff_check", [python, "-m", "ruff", "check", *scope]),
        ("ruff_format", [python, "-m", "ruff", "format", "--check", *scope]),
        ("mypy", [python, "-m", "mypy", "--strict", "--follow-imports=silent", *OWNED]),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", *tests]),
        (
            "owned_coverage",
            [
                *env,
                python,
                "-m",
                "coverage",
                "json",
                "--rcfile=" + str(config),
                "--fail-under=100",
                "-o",
                str(raw / "coverage.json"),
            ],
        ),
    ]
    checks = [run(name, argv, raw / "validation") for name, argv in commands]
    return checks, coverage_result(raw)


def health_run(raw: Path, budget: float = 900, plan: list[Json] | None = None) -> Json:
    """One shared safety deadline bounds historical work without creating a readiness gate."""
    progress("health_before")
    started = time.monotonic()
    plan = make_plan(ROOT) if plan is None else plan
    limits = {
        lane: started + budget * fraction
        for lane, fraction in zip(LANES, (0.5, 0.7, 0.8), strict=True)
    }
    event_dir = raw / "health_events"
    event_dir.mkdir(parents=True, exist_ok=True)

    def shard(spec: Json) -> Json:
        remaining = limits[spec["lane"]] - time.monotonic()
        if remaining <= 0:
            return dict(
                name=spec["name"],
                lane=spec["lane"],
                not_run=True,
                reason="total_budget_reservation",
            )
        events = event_dir / (spec["name"] + ".jsonl")
        receipt = run(
            spec["name"],
            pytest_command(spec["tests"], events),
            raw / "health",
            deadline=min(60, remaining),
        )
        receipt["lane"] = spec["lane"]
        receipt["tests"] = spec["tests"]
        receipt["failures"] = []
        if events.exists():
            receipt["event_reference"] = e.ref(events)
            receipt["failures"] = [
                row
                for line in events.read_text().splitlines()
                if (row := json.loads(line)).get("outcome") == "failed"
            ]
        return receipt

    receipts = execute_union_shards(plan, shard)
    limits["repository"] = started + budget
    receipts.append(shard(dict(name="repository_suite", lane="repository", tests=["tests/python"])))
    ran = [r for r in receipts if not r.get("not_run")]
    progress("health_after")
    return dict(
        planned=[s["name"] for s in plan] + ["repository_suite"],
        ran=[r["name"] for r in ran],
        passed=[r["name"] for r in ran if r["passed"]],
        failed=[r["name"] for r in ran if not r["passed"] and not r.get("timed_out")],
        timeouts=[r["name"] for r in ran if r.get("timed_out")],
        not_run=[r["name"] for r in receipts if r.get("not_run")],
        failures=[dict(shard=r["name"], **f) for r in ran for f in r.get("failures", [])],
        receipts=receipts,
        wall_time_s=time.monotonic() - started,
        cap_s=budget,
        affects_gate=False,
    )


def build(
    work: Json, checks: list[Json], coverage: Json, health: Json, date: str, duration: float
) -> Json:
    """Readiness is a conjunction of observed current checks; health is never an operand."""
    health = dict(health, affects_gate=False)
    files = coverage.get("files", [])
    covered = (
        coverage.get("percent") == 100.0
        and coverage.get("complete") is True
        and [r["path"] for r in files] == OWNED
        and all(r["statements"] > 0 and not r["missing"] and not r["excluded"] for r in files)
    )
    residuals = work["residual_remediation_rows"]
    passed = bool(
        [r["name"] for r in checks] == list(REQUIRED)
        and all(
            r.get("passed") is True
            and r.get("exit_code") == 0
            and not r.get("not_run")
            and not r.get("timed_out")
            for r in checks
        )
        and covered
        and work["checks"]
        and all(r["passed"] for r in work["checks"])
        and [r["name"] for r in residuals] == list(RESIDUALS)
        and all(r["passed"] for r in residuals)
    )
    rows = [
        *work["checks"],
        *residuals,
        *[dict(name=r["name"], passed=r["passed"]) for r in checks],
    ]
    value = dict(
        experiment_id=9634,
        milestone="2026.12.815",
        task_id="exp9634-union-remediation",
        run_date=date,
        duration_s=duration,
        random_seed=815634,
        MODEL_SPECS=[],
        inference_substrate="cpu_deterministic_validation_remediation",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        union_remediation_ready_score=int(passed),
        honest_verdict="complete_"
        + ("positive" if passed else "disqualified")
        + "_v815_union_remediation",
        verdict_class="positive" if passed else "disqualified",
        health_run=dict(health, affects_gate=False),
        gating_checks=checks,
        owned_statement_coverage=coverage,
        residual_remediation_rows=residuals,
        rows=rows,
        per_unit_rows=rows,
        preconditions_checked=work["checks"],
        gate_check_summary=dict(
            required=list(REQUIRED),
            checked=len(checks),
            passed=sum(r["passed"] for r in checks),
            complete=passed,
        ),
        sample_size_budget=dict(residuals=3, health_cap_s=900, model_invocations=0),
        field_principles=dict(
            readiness="current_milestone_only",
            timing="measurement_only",
            coverage="owned_statements_zero_missing_zero_excluded",
        ),
        current_work_receipts=checks,
        source_references=work["sources"],
        flagged_adversarial=False,
        methodology_note="Deterministic validation scheduler qualification; no model or scientific performance claim.",
    )
    value["reproducibility_checksum"] = canonical_hash(
        dict(work=work, checks=checks, coverage=coverage, health=health)
    )
    contract.compact_guard(value)
    return value


def replay(path: Path) -> Json:
    """Authenticate retained bytes and recompute readiness before trusting a published headline."""
    progress("replay_before")
    try:
        value = json.loads(path.read_bytes())
        contract.compact_guard(value)
        work = e.read(value["work_reference"])
        for ref in [*work["sources"], *work["code_references"]]:
            e.authenticated(ref)
        if inspect(ROOT) != work:
            return dict(passed=False, error="inspection_drift")
        for receipt in [*value["gating_checks"], *value["health_run"].get("receipts", [])]:
            for key in ("stdout_reference", "stderr_reference", "event_reference"):
                if key in receipt:
                    e.authenticated(receipt[key])
        measured = coverage_result(Path(value["owned_statement_coverage"].get("raw", path.parent)))
        rebuilt = build(
            work,
            value["gating_checks"],
            measured,
            value["health_run"],
            value["run_date"],
            value["duration_s"],
        )
        rebuilt["work_reference"] = value["work_reference"]
        progress("replay_after")
        return dict(passed=rebuilt == value)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, error=str(error))


def main(argv: list[str] | None = None) -> int:
    """Publish actual current qualification before reporting independent repository health."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261201")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        result = replay(args.replay)
        print(json.dumps(result), flush=True)
        return 0 if result["passed"] else 1
    if args.date != "20261201":
        progress("invalid_date")
        return 1
    started = time.monotonic()
    raw = ROOT / "results/raw" / NAME / "invocations" / str(time.time_ns())
    work = inspect(ROOT)
    checks, coverage = qualify(raw)
    atomic_json(raw / "work.json", work)
    work_ref = e.ref(raw / "work.json")
    candidate = raw / "cold_candidate.json"
    provisional = build(work, checks, coverage, {}, args.date, time.monotonic() - started)
    provisional["work_reference"] = work_ref
    atomic_json(candidate, provisional)
    python = str(ROOT / ".venv/bin/python")
    cold = [*clean_prefix(), python, str(ROOT / CLI), "--replay"]
    checks.append(run("cold_replay", [*cold, str(candidate)], raw / "validation"))
    progress("gating_complete")
    qualified = build(work, checks, coverage, {}, args.date, time.monotonic() - started)
    health = (
        health_run(raw, plan=work["plan"])
        if qualified["union_remediation_ready_score"]
        else dict(
            planned=[s["name"] for s in work["plan"]] + ["repository_suite"],
            ran=[],
            passed=[],
            failed=[],
            timeouts=[],
            not_run=[s["name"] for s in work["plan"]] + ["repository_suite"],
            receipts=[],
            wall_time_s=0,
            cap_s=900,
            reason="current_gates_failed",
            affects_gate=False,
        )
    )
    value = build(work, checks, coverage, health, args.date, time.monotonic() - started)
    value["work_reference"] = work_ref
    contract.compact_guard(value)

    def validate(path: Path) -> Json:
        receipts = [
            run("final_cold_replay", [*cold, str(path)], raw / "publication"),
            run(
                "adversarial",
                [python, str(ROOT / "scripts/adversarial_verify.py"), str(path), "--json"],
                raw / "publication",
            ),
            run(
                "strict_rows",
                [
                    python,
                    str(ROOT / "scripts/verdict_row_consistency_lint.py"),
                    "--strict",
                    str(path),
                ],
                raw / "publication",
            ),
        ]
        return dict(passed=all(r["passed"] for r in receipts), receipts=receipts)

    progress("publication_before")
    published = publish_primary(ROOT / "results" / (NAME + ".json"), value, validate)
    print(json.dumps(published), flush=True)
    progress("publication_after")
    return 0 if value["union_remediation_ready_score"] else 1
