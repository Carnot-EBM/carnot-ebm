"""Reconcile V835 from bytes on disk so administrative success cannot imply science."""

import argparse
from datetime import UTC, datetime
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
from typing import Any

from coverage import Coverage

from carnot.testing.code_importers import code_importers

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9899_v835_capstone"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v835_capstone_9899.py"
CONFIG = "openspec/change-proposals/v835-capstone-inputs.json"
OWNED = ["python/carnot/reporting/v835_capstone.py", CLI]
POLICY, MAX_BYTES = "current_milestone_only_v1", 10_000_000
REQUIRED = (
    "owned_tests",
    "ast_importer_check",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_coverage",
    "cold_replay",
    "adversarial",
    "strict_rows",
)
BRANCHES = {
    "summ_science_outcome": 9896,
    "shifted_learning": 9895,
    "summ_cost": 9897,
    "summ_rust_parity": 9898,
    "summ_cohort_and_shards": 9888,
    "victris_v36": 9889,
    "next_independent_corpus": 9896,
}
PINNED = {
    "prior": "sha256:39ab6f62029b3954652d3fc5c9519579bb050e9f8cc893ace0a7f44faf1b9e8c",
    "prior_manifest": "sha256:df8871d098bd3aa7e36862c287369c41e039850a9ef4e5ceff81373e1b003f3d",
    "retro": "sha256:a1a18701751bdeaa7c57c66b81eb92ce435448f3e6f8a7952679978692a7e72a",
    "contracts.design": "sha256:48498316bdf6afbcdc069ae5861adbe278e32dddecc4ac3bc5a47b567efbfc46",
    "contracts.queue": "sha256:6dd1420b3afd11667ceaedb710c4b1108968d9eb3ed6578fc4c34b9743816ace",
}
TASK_IDS = [
    "exp9887-contract",
    "exp9888-summ-cohort-authority",
    "exp9889-victris-cfc-citeguard-duet",
    "exp9890-summ-logits-a",
    "exp9891-summ-logits-b",
    "exp9892-summ-logits-c",
    "exp9893-summ-admission",
    "exp9894-summ-prospective-energy",
    "exp9895-summ-shifted-self-learning",
    "exp9896-summ-decision-audit",
    "exp9897-summ-complete-cost",
    "exp9898-summ-rust-parity",
    "exp9899-capstone",
]

SUMM_COHORT_ASSETS = (
    "public_roster_reference",
    "seal_reference",
    "shard_A_reference",
    "shard_B_reference",
    "shard_C_reference",
)
SUMM_SHARD_ASSETS = ("shard_feature_table_reference", "raw_npy_manifest_reference")
SUMMARY_FIELDS = {
    "summ_science_summary": 9896,
    "shifted_learning_summary": 9895,
    "summ_cost_summary": 9897,
    "summ_rust_parity_summary": 9898,
    "summ_cohort_and_shards_summary": 9888,
    "victris_summary": 9889,
}


def progress(phase: str) -> None:
    """Flush progress so supervised work is visible even while child logs are redirected."""
    print(f"[exp9899] phase={phase}", flush=True)


def digest(path: Path) -> str:
    """Hash in bounded buffers so historical tables need not fit in memory."""
    with path.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def ref(path: Path) -> Json:
    """Keep an exact byte receipt rather than relying on mutable filenames."""
    return dict(path=str(path.absolute()), sha256=digest(path))


def resolve(reference: Json) -> Path:
    """A future preserved path is acceptable only when its bytes match the original."""
    discovered = []
    if reference["path"] in (
        str(ROOT / "research-roadmap.yaml"),
        str(ROOT / "openspec/change-proposals/research-roadmap-vNEXT.md"),
    ):
        pattern = (
            "research-roadmap-v*-queue-preserved-*.yaml"
            if reference["path"].endswith(".yaml")
            else "research-roadmap-v*-preserved-*.md"
        )
        discovered = sorted((ROOT / "openspec/change-proposals").glob(pattern))
    for name in [
        reference["path"],
        *reference.get("relocations", []),
        *discovered,
    ]:
        path = Path(name)
        if path.is_file() and digest(path) == reference["sha256"]:
            return path
    raise ValueError("input_drift: " + str(reference["path"]))


class ManifestCache:
    """Reuse authenticated JSON decoding without letting stale bytes or callers poison it."""

    def __init__(self) -> None:
        self.values: dict[str, Any] = {}
        self.entries: dict[str, Json] = {}
        self.stats: Json = dict(
            requests=0,
            hits=0,
            misses=0,
            hash_validations=0,
            hash_validation_s=0.0,
            cold_parse_s=0.0,
            warm_lookup_s=0.0,
        )

    def read(self, reference: Json) -> Any:
        """Revalidate current bytes on every lookup, including warm cache hits."""
        self.stats["requests"] += 1
        start = time.monotonic()
        content = resolve(reference).read_bytes()
        actual = "sha256:" + hashlib.sha256(content).hexdigest()
        if actual != reference["sha256"]:
            raise ValueError("input_drift: " + reference["path"])
        self.stats["hash_validations"] += 1
        self.stats["hash_validation_s"] += time.monotonic() - start
        start = time.monotonic()
        entry = self.entries.setdefault(
            actual,
            dict(
                reference=reference,
                bytes=len(content),
                cold_parse_s=0.0,
                warm_lookup_s=0.0,
                hits=0,
                misses=0,
            ),
        )
        if actual in self.values:
            self.stats["hits"] += 1
            value = deepcopy(self.values[actual])
            elapsed = time.monotonic() - start
            self.stats["warm_lookup_s"] += elapsed
            entry["warm_lookup_s"] += elapsed
            entry["hits"] += 1
        else:
            self.stats["misses"] += 1
            self.values[actual] = json.loads(content)
            value = deepcopy(self.values[actual])
            elapsed = time.monotonic() - start
            self.stats["cold_parse_s"] += elapsed
            entry["cold_parse_s"] += elapsed
            entry["misses"] += 1
        return value

    def profile(self) -> Json:
        """Report measured cost without claiming a speedup from unlike workloads."""
        return dict(
            self.stats,
            content_profiles=deepcopy(self.entries),
            timing_is_gate=False,
            cache_key="sha256 of revalidated content",
            savings_claim=None,
            clock="time.monotonic",
            scope="Invocation-local parsing; copies isolate cached values from callers",
        )


def read(reference: Json) -> Any:
    """Authenticate before decoding so changed historical inputs cannot silently enter claims."""
    return ManifestCache().read(reference)


def atomic_json(path: Path, value: Any) -> None:
    """Replace only complete JSON; interrupted writes leave the previous artifact intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temporary.open("w") as stream:
        for chunk in json.JSONEncoder(indent=2, sort_keys=True, allow_nan=False).iterencode(value):
            stream.write(chunk)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def checksum(value: Json) -> str:
    """Exclude the checksum itself to make claim comparison deterministic."""
    payload = {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
    )


def table(raw: Path, name: str, value: Any) -> Json:
    """Move bulky evidence out of the primary while preserving its exact digest."""
    path = raw / (name + ".json")
    atomic_json(path, value)
    return ref(path)


def compact(raw: Path, name: str, value: Json) -> Json:
    """Keep small summaries readable and move larger measurements to hashed sidecars."""
    return table(raw, name, value) if len(json.dumps(value)) > 8192 else value


def inspect(config_path: Path, raw: Path, *, cache: ManifestCache | None = None) -> Json:
    """Keep absent or rejected producer evidence visible without importing its Python."""
    progress("authority_before")
    cache = cache or ManifestCache()
    config_reference = ref(config_path)
    config = cache.read(config_reference)
    cache.read(config_reference)
    tasks, history = config["tasks"], config["history"]
    if (
        config["gate_policy"] != POLICY
        or config["milestone"] != "2026.12.835"
        or config["seed"] != 9899
        or [t["experiment_id"] for t in tasks] != list(range(9887, 9900))
        or [t["task_id"] for t in tasks] != TASK_IDS
        or [h["generation"] for h in history if h["generation"] >= 789] != list(range(789, 835))
    ):
        raise ValueError("contract_drift")
    for key, expected in PINNED.items():
        reference = config
        for part in key.split("."):
            reference = reference[part]
        if reference["sha256"] != expected:
            raise ValueError("anchor_drift: " + key)
        resolve(reference)
    prior = cache.read(config["prior"])
    sources = [
        config_reference,
        config["prior"],
        config.get("contract", config["tasks"][0]["reference"]),
        config["prior_manifest"],
        config["retro"],
        config["historical_module"],
        *config.get("retained_manifests", []),
        *config["contracts"].values(),
        *prior["compact_table_references"].values(),
    ]
    sources.extend(r for h in history for r in h["sources"].values())
    for index, reference in enumerate(sources):
        resolve(reference)
        if index % 20 == 0:
            progress(f"lineage_{index}_of_{len(sources)}")
    rows, values, sidecars = [], {}, {}
    for task in tasks[:-1]:
        number, reference = task["experiment_id"], task["reference"]
        progress(f"outcome_{number}_before")
        value, disposition, identity_issues = {}, "missing", []
        if reference["sha256"] is None:
            if Path(reference["path"]).exists():
                raise ValueError("missing_input_appeared")
        else:
            value = cache.read(reference)
            if value is None:
                value = dict(verdict_class="null")
            identity_issues = [
                field
                for field, observed, expected in (
                    ("experiment_id", value.get("experiment_id"), number),
                    ("task_id", value.get("task_id"), task["task_id"]),
                    ("milestone", value.get("milestone"), "2026.12.835"),
                )
                if type(observed) is not type(expected) or observed != expected
            ]
            reported, honest = value.get("verdict_class"), str(value.get("honest_verdict", ""))
            gates = value.get("gate_check_summary", [])
            blocked = (
                value.get("status") == "blocked"
                or honest.startswith("blocked_")
                or value.get("flagged_adversarial") is True
                or (isinstance(gates, list) and any(c.get("passed") is False for c in gates))
            )
            disposition = (
                "disqualified"
                if identity_issues
                or reported == "disqualified"
                or honest.startswith("complete_disqualified_")
                else "blocked"
                if blocked
                else "null"
                if honest.startswith("complete_null_")
                else {"positive": "passed", "null": "null", "blocked": "blocked"}.get(
                    str(reported), "disqualified"
                )
            )
            sources.append(reference)
            sidecars[f"upstream_{number}"] = table(raw, f"upstream_{number}", value)
        values[number] = value
        rows.append(
            dict(
                experiment_id=number,
                task_id=task["task_id"],
                milestone="2026.12.835",
                reference=reference,
                reported_experiment_id=value.get("experiment_id"),
                verdict_class=value.get("verdict_class"),
                honest_verdict=value.get("honest_verdict"),
                reported_task_id=value.get("task_id"),
                reported_milestone=value.get("milestone"),
                identity_issues=identity_issues,
                disposition=disposition,
                readiness={k: v for k, v in value.items() if k.endswith("_score")},
                blocked_diagnostic={
                    k: value[k]
                    for k in (
                        "blocked_reason",
                        "failed_upstream",
                        "failed_field",
                        "failed_observed",
                        "blocked_at_layer",
                    )
                    if k in value
                },
                gate_policy=POLICY,
                scientific_success_inferred=False,
            )
        )
        progress(f"outcome_{number}_after")
    assets, retained = [], True
    for number in (9888, 9890, 9891, 9892):
        source = values[number]
        keys = SUMM_COHORT_ASSETS if number == 9888 else SUMM_SHARD_ASSETS
        score = (
            "summ_cohort_authority_ready_score"
            if number == 9888
            else f"summ_logits_{'abc'[number - 9890]}_ready_score"
        )
        retained = retained and (
            rows[number - 9887]["disposition"] == "passed"
            and type(source.get(score)) is int
            and source[score] == 1
            and all(isinstance(source.get(key), dict) and source[key].get("sha256") for key in keys)
        )
        for key in keys:
            if isinstance(source.get(key), dict):
                resolve(source[key])
                assets.append(source[key])
    sources.extend(assets)
    summaries = {}
    for name, number in SUMMARY_FIELDS.items():
        summaries[name] = dict(
            source_experiment=number,
            disposition=rows[number - 9887]["disposition"],
            measurements=compact(raw, name, values[number]),
            gate_policy=POLICY,
            current_measurement=False,
            reported_science_operands={
                k: v for k, v in values[number].items() if k.endswith("_score")
            },
        )
    cohort = summaries["summ_cohort_and_shards_summary"]
    cohort.update(
        direct_retention_ready=retained,
        zero_gpu_audit_ready=retained,
        authenticated_assets=assets,
        source_experiments=[9888, 9890, 9891, 9892],
        shards=[
            dict(
                source_experiment=n,
                disposition=rows[n - 9887]["disposition"],
                readiness=rows[n - 9887]["readiness"],
                current_measurement=False,
                scientific_success_inferred=False,
            )
            for n in (9890, 9891, 9892)
        ],
    )
    sources.extend(ref(ROOT / name) for name in [*OWNED, TEST])
    sidecars.update(
        lineage=table(raw, "lineage", history),
        preserved_v834_outcomes=table(raw, "preserved_v834_outcomes", prior["outcome_rows"]),
        sources=table(raw, "sources", sources),
    )
    sidecars.update({p.stem: ref(p) for p in raw.glob("*.json") if p.stem in summaries})
    work = dict(
        config_reference=config_reference,
        raw=str(raw.absolute()),
        seed=config["seed"],
        outcomes=rows,
        summaries=summaries,
        sidecars=sidecars,
        preserved_v834_reference=config["prior"],
        historical_lineage_count=sum(len(h["sources"]) for h in history),
        continuation_conditions=config["continuation_conditions"],
        science_operands={
            key: values[n].get(key) if rows[n - 9887]["disposition"] in ("passed", "null") else None
            for n, key in [
                (9896, "independent_generalization_score"),
                (9897, "service_cost_ready_score"),
            ]
        },
    )
    work["work_reference"] = table(raw, "work", work)
    progress("authority_after")
    return work


def run(name: str, argv: list[str], logs: Path, *, deadline: float = 600) -> Json:
    """Keep child logs and terminate the whole process group on a safety timeout."""
    progress(name + "_before")
    logs.mkdir(parents=True, exist_ok=True)
    start, timed_out = time.monotonic(), False
    out, err = logs / (name + ".stdout"), logs / (name + ".stderr")
    with out.open("w") as stdout, err.open("w") as stderr:
        child = subprocess.Popen(
            argv, cwd=ROOT, stdout=stdout, stderr=stderr, start_new_session=True
        )
        while child.poll() is None:
            remaining = deadline - (time.monotonic() - start)
            if remaining <= 0:
                timed_out = True
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                break
            try:
                child.wait(timeout=min(60, remaining))
            except subprocess.TimeoutExpired:
                progress(name + "_heartbeat")
    result = dict(
        name=name,
        argv=argv,
        exit_code=child.returncode,
        passed=child.returncode == 0 and not timed_out,
        timed_out=timed_out,
        wall_time_s=time.monotonic() - start,
        stdout_reference=ref(out),
        stderr_reference=ref(err),
    )
    progress(name + "_after")
    return result


def consumers(root: Path) -> list[str]:
    """Use syntax-aware discovery so artifact path strings do not invent consumers."""
    return code_importers(root, OWNED, TEST)


def coverage_result(raw: Path) -> Json:
    """Count executed statements in only the new module and CLI, with no exclusions."""
    tracer = Coverage(data_file=str(raw / ".coverage"), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    files: list[Json] = []
    for name in OWNED:
        _, statements, excluded, missing, _ = tracer.analysis2(str(ROOT / name))
        files.append(
            dict(path=name, statements=len(statements), missing=missing, excluded=excluded)
        )
    count = sum(row["statements"] for row in files)
    return dict(
        percent=100 * (count - sum(len(r["missing"]) for r in files)) / max(1, count),
        complete=bool(
            count and all(r["statements"] and not r["missing"] and not r["excluded"] for r in files)
        ),
        files=files,
        data_reference=ref(raw / ".coverage"),
    )


def qualify(raw: Path) -> tuple[list[Json], Json]:
    """Run every current consumer before treating the older suite as repository health."""
    raw.mkdir(parents=True, exist_ok=True)
    progress("ast_importer_check_before")
    found = consumers(ROOT)
    progress("ast_importer_check_after")
    tests = [TEST, *[p for p in found if p.startswith("tests/")]]
    python = str(ROOT / ".venv/bin/python")
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ninclude =\n    "
        + "\n    ".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    commands = [
        (
            "owned_tests",
            [
                "env",
                "-u",
                "COVERAGE_PROCESS_START",
                "-u",
                "COVERAGE_CORE",
                "-u",
                "PYTEST_ADDOPTS",
                "COVERAGE_FILE=" + str(raw / ".coverage"),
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
        ("ruff", [python, "-m", "ruff", "check", *OWNED, *tests]),
        ("format", [python, "-m", "ruff", "format", "--check", *OWNED, *tests]),
        (
            "mypy",
            [
                python,
                "-m",
                "mypy",
                "--config-file=/dev/null",
                "--strict",
                "--ignore-missing-imports",
                "--follow-imports=silent",
                *OWNED,
            ],
        ),
        ("spec_coverage", [python, "scripts/check_spec_coverage.py", *tests]),
    ]
    checks = [run(name, argv, raw) for name, argv in commands]
    checks.insert(
        1,
        dict(
            name="ast_importer_check",
            passed=True,
            exit_code=0,
            timed_out=False,
            importers=found,
            preexisting_importer_count=len(found),
        ),
    )
    progress("owned_coverage_before")
    coverage = coverage_result(raw)
    progress("owned_coverage_after")
    checks.append(
        dict(
            name="owned_coverage",
            passed=coverage["complete"] and coverage["percent"] == 100.0,
            exit_code=int(not coverage["complete"]),
            timed_out=False,
        )
    )
    return checks, coverage


def phase_timings(boundaries: list[float]) -> Json:
    """Record adjacent, disjoint monotonic spans without a performance assertion."""
    if (
        len(boundaries) != 6
        or not all(math.isfinite(v) for v in boundaries)
        or any(b < a for a, b in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("phase_boundaries")
    return dict(
        zip(
            ("launch", "input_load", "validation", "compute", "publication"),
            (b - a for a, b in zip(boundaries, boundaries[1:])),
            strict=True,
        )
    )


def guard(value: Json) -> None:
    """Reject an oversized primary before replacing a published result."""
    if len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode()) >= MAX_BYTES:
        raise ValueError("primary_size")


def build(
    work: Json,
    checks: list[Json],
    coverage: Json,
    health: Json,
    publication: Json,
    date: str,
    duration: float,
    timings: Json,
    identity: Json,
) -> Json:
    """Administrative readiness depends on current checks, never on upstream wins or health."""
    covered = (
        coverage.get("complete") is True
        and coverage.get("percent") == 100.0
        and [r["path"] for r in coverage.get("files", [])] == OWNED
        and all(
            r["statements"] > 0 and not r["missing"] and not r["excluded"]
            for r in coverage["files"]
        )
    )
    passed = bool(
        covered
        and [r["name"] for r in checks] == list(REQUIRED)
        and all(
            r.get("passed") is True
            and (
                r.get("exit_code") == 0
                or (r["name"] == "adversarial" and r.get("verifier_validated") is True)
            )
            and not r.get("timed_out")
            and not r.get("not_run")
            for r in checks
        )
    )
    missing_inputs = any(r["disposition"] == "missing" for r in work["outcomes"])
    ready = passed and not missing_inputs
    verdict_class = (
        "blocked" if passed and missing_inputs else "positive" if passed else "disqualified"
    )
    verdict = (
        "complete_positive_v835_reconciliation"
        if passed
        else "complete_disqualified_v835_reconciliation"
    )
    rows = [
        *work["outcomes"],
        dict(
            experiment_id=9899,
            task_id="exp9899-capstone",
            milestone="2026.12.835",
            reported_experiment_id=9899,
            reported_task_id="exp9899-capstone",
            reported_milestone="2026.12.835",
            identity_issues=[],
            reference=None,
            verdict_class=verdict_class,
            honest_verdict=verdict,
            disposition="passed" if ready else verdict_class,
            gate_policy=POLICY,
            readiness=dict(reconciliation_ready_score=int(ready)),
            scientific_success_inferred=False,
        ),
    ]
    operands = work["science_operands"]
    science = (
        ready
        and all(
            publication.get("gates", {}).get(f"G{i}", {}).get("pass") is True for i in range(1, 5)
        )
        and all(type(v) is int and v == 1 for v in operands.values())
        and len(operands) == 2
    )
    value = dict(
        experiment_id=9899,
        milestone="2026.12.835",
        task_id="exp9899-capstone",
        run_date=date,
        duration_s=duration,
        phase_timings_s=timings,
        phase_timing_basis="Disjoint adjacent time.monotonic spans: launch, input_load, validation (including bounded health), compute, publication through verified staging. Final atomic replacement is outside the sampled interval; timing never gates readiness.",
        cached_manifest_profile=identity.get("cached_manifest_profile", {}),
        methodology="Authenticate twelve on-disk V835 outcome slots and reconcile thirteen administrative slots including this capstone. Preserve V789-V834 receipts without importing historical producers. Recompute live G1-G4, retain every scientific null and block, and freeze V836 boundaries. No inference weights, model loads, forwards or generations. Content-hash-validated manifest caching is profiled; disjoint monotonic spans are recorded. Producer identity defects remain diagnostic.",
        runner_identity=identity,
        task_timestamps=identity.get("task_timestamps", {}),
        task_clock_reference=identity.get("task_clock_reference"),
        task_classification="synthesis_only",
        random_seed=work["seed"],
        MODEL_SPECS=[],
        target_model="not_applicable_no_model_load",
        inference_substrate="no_model_load_v835_capstone",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        honest_verdict=verdict,
        verdict_class=verdict_class,
        reconciliation_ready_score=int(ready),
        health_run=dict(health, affects_gate=False),
        publication_gate_snapshot=publication,
        current_science_paper_ready=science,
        unmet_gates=publication.get("unmet_gates", []),
        science_operands=operands,
        outcome_rows=rows,
        rows=rows,
        per_unit_rows=rows,
        gate_check_summary=checks,
        owned_statement_coverage=coverage,
        preserved_v834_reference=work["preserved_v834_reference"],
        preserved_v834_design_reference=read(work["config_reference"])["contracts"]["design"],
        preserved_v834_queue_reference=read(work["config_reference"])["contracts"]["queue"],
        historical_lineage_count=work["historical_lineage_count"],
        compact_table_references=work["sidecars"],
        work_reference=work["work_reference"],
        flagged_adversarial=False,
        continuation_decisions={
            branch: dict(
                disposition=rows[number - 9887]["disposition"],
                source_experiment=number,
                reopen_conditions=work["continuation_conditions"][branch],
                target_milestone="2026.12.836",
                retry_honest_null_as_win=False,
                **(
                    {
                        key: work["summaries"]["summ_cohort_and_shards_summary"][key]
                        for key in ("direct_retention_ready", "zero_gpu_audit_ready")
                    }
                    if number == 9888
                    else {}
                ),
            )
            for branch, number in BRANCHES.items()
        },
        preconditions_checked=dict(
            authenticated_inputs=True,
            historical_python_imported=False,
            missing_upstream_slots=[
                r["experiment_id"] for r in rows if r["disposition"] == "missing"
            ],
            inference_required=False,
            gate_scope="current_owned_code_only",
        ),
        sample_size_budget=dict(
            intended=13,
            attempted=13,
            completed=13,
            failed=0,
            censored=0,
            effective_independent_groups=0,
            unit="administrative outcome slots",
        ),
        current_work_receipts=[
            dict(
                operation="authenticate_and_reconcile_twelve_upstream_slots",
                work_reference=work["work_reference"],
                model_loads=0,
                forward_calls=0,
                generated_tokens=0,
            )
        ],
        claim_scope="Administrative reconciliation only; upstream nulls, blocks and missing measurements remain unchanged.",
        **work["summaries"],
    )
    assert value["milestone"] == "2026.12.835", "milestone_drift"
    assert value["task_id"] == "exp9899-capstone", "task_id_drift"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9899, (
        "experiment_id_drift"
    )
    value["reproducibility_checksum"] = checksum(value)
    guard(value)
    return value


def verifier_check(result: Json) -> Json:
    """Information-only findings do not invalidate a contract; unreadable reports fail closed."""
    try:
        report = json.loads(Path(result["stdout_reference"]["path"]).read_bytes())
        reports = report["reports"]
        for row in reports:
            if not row["flags"] and row["max_severity"] == -1:
                # The verifier uses -1 for an empty finding list; retain that raw sentinel.
                row["raw_max_severity"] = -1
                row["max_severity"] = 0
        result["passed"] = (
            bool(reports)
            and not result["timed_out"]
            and all(
                row["loaded"]
                and row["max_severity"] == 0
                and all(flag["severity"] == "info" for flag in row["flags"])
                for row in reports
            )
        )
        result["verifier_report"] = report
    except (OSError, ValueError, KeyError, TypeError):
        result["passed"] = False
    result["verifier_validated"] = result["passed"]
    return result


def replay(path: Path) -> Json:
    """Rebuild claims and authenticate logs so a new checksum cannot bless edited outcomes."""
    value = json.loads(path.read_bytes())
    assert value["milestone"] == "2026.12.835", "milestone_drift"
    assert value["task_id"] == "exp9899-capstone", "task_id_drift"
    assert type(value["experiment_id"]) is int and value["experiment_id"] == 9899, (
        "experiment_id_drift"
    )
    if value.get("task_clock_reference"):
        if read(value["task_clock_reference"]) != value["task_timestamps"]:
            raise ValueError("task_clock_drift")
    saved = read(value["work_reference"])
    resolve(saved["config_reference"])
    for reference in read(saved["sidecars"]["sources"]):
        resolve(reference)
    for reference in saved["sidecars"].values():
        resolve(reference)
    work = inspect(Path(saved["config_reference"]["path"]), Path(saved["raw"]))
    expected = build(
        work,
        value["gate_check_summary"],
        value["owned_statement_coverage"],
        value["health_run"],
        value["publication_gate_snapshot"],
        value["run_date"],
        value["duration_s"],
        value["phase_timings_s"],
        value["runner_identity"],
    )
    if saved != {k: v for k, v in work.items() if k != "work_reference"} or value != expected:
        raise ValueError("reduction_drift")
    receipts = [*value["gate_check_summary"], *value["health_run"].get("ran", [])]
    publication_receipt = value["publication_gate_snapshot"].get("measurement_receipt")
    if publication_receipt:
        receipts.append(publication_receipt)
        measured = read(publication_receipt["stdout_reference"])
        if measured != {
            k: v
            for k, v in value["publication_gate_snapshot"].items()
            if k != "measurement_receipt"
        }:
            raise ValueError("publication_drift")
    for receipt in receipts:
        for key in ("stdout_reference", "stderr_reference"):
            if key in receipt:
                resolve(receipt[key])
    coverage = value["owned_statement_coverage"]
    if "data_reference" in coverage:
        coverage_path = resolve(coverage["data_reference"])
        if coverage_result(coverage_path.parent) != coverage:
            raise ValueError("coverage_drift")
    progress("replay_passed")
    return dict(replay_passed=True, reproducibility_checksum=value["reproducibility_checksum"])


def main(argv: list[str] | None = None) -> int:
    """Publish after current gates and a single bounded repository health run on CPU."""
    start = time.monotonic()
    task_clock = dict(started_at=datetime.now(UTC).isoformat(), started_monotonic=start)
    progress("launch_before")
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261206")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args(argv)
    if args.replay:
        replay(args.replay)
        return 0
    if args.date != "20261206":
        raise ValueError("run_date")
    args.output = args.output.absolute()
    boundaries = [start, time.monotonic()]
    progress("launch_after")
    progress("input_load_before")
    raw = args.output.parent / "raw" / NAME / "invocations" / str(time.time_ns())
    atomic_json(raw / "task_clock.json", task_clock)
    cache = ManifestCache()
    work = inspect(ROOT / CONFIG, raw, cache=cache)
    boundaries.append(time.monotonic())
    progress("input_load_after")
    progress("validation_before")
    checks, coverage = qualify(raw / "validation")
    python = str(ROOT / ".venv/bin/python")
    identity = dict(
        cached_manifest_profile=cache.profile(),
        hostname=platform.node(),
        pid=os.getpid(),
        executable=sys.executable,
        python_version=platform.python_version(),
        platform=platform.platform(),
    )
    receipt = run(
        "historical_publication_gates", [python, "scripts/publication_gate.py", "--json"], raw
    )
    if not receipt["passed"]:
        raise ValueError("publication_gate_unrun")
    publication = read(receipt["stdout_reference"])
    publication["measurement_receipt"] = receipt
    candidate = raw / (NAME + ".candidate.json")
    atomic_json(
        candidate,
        build(
            work,
            checks,
            coverage,
            {},
            publication,
            args.date,
            time.monotonic() - boundaries[0],
            phase_timings([*boundaries, *[boundaries[-1]] * 3]),
            identity,
        ),
    )
    replay_argv = [
        "env",
        "-u",
        "PYTHONPATH",
        "-C",
        "/tmp",
        python,
        "-u",
        str(ROOT / CLI),
        "--replay",
        str(candidate),
    ]
    verification = [
        ("cold_replay", replay_argv),
        ("adversarial", [python, "scripts/adversarial_verify.py", str(candidate), "--json"]),
        (
            "strict_rows",
            [python, "scripts/verdict_row_consistency_lint.py", "--strict", str(candidate)],
        ),
    ]
    for name, argv in verification:
        result = run(name, argv, raw)
        checks.append(verifier_check(result) if name == "adversarial" else result)
    health_start = time.monotonic()
    e2e = run(
        "historical_e2e",
        [
            python,
            "-m",
            "pytest",
            "-n0",
            "-o",
            "addopts=",
            "--no-cov",
            "-q",
            "tests/python/test_v834_capstone_9886.py",
            "tests/python/test_hard_exit_learning_qualification_8206.py",
            "tests/python/test_experiment_7891_v685_authority_lifecycle.py",
            "tests/python/test_restricted_decision_audit_8210.py",
        ],
        raw / "health",
        deadline=120,
    )
    repository = run(
        "repository_health",
        [str(ROOT / ".venv/bin/pytest"), "tests/python", "-q"],
        raw / "health",
        deadline=max(0, 180 - e2e["wall_time_s"]),
    )
    ran = [e2e, repository]
    health = dict(
        ran=ran,
        passed=[r["name"] for r in ran if r["passed"]],
        failed=[r for r in ran if not r["passed"]],
        timeouts=[r for r in ran if r["timed_out"]],
        wall_time_s=time.monotonic() - health_start,
        affects_gate=False,
    )
    boundaries.append(time.monotonic())
    progress("validation_after")
    progress("compute_before")
    value = build(
        work,
        checks,
        coverage,
        health,
        publication,
        args.date,
        time.monotonic() - start,
        phase_timings([*boundaries, boundaries[-1], boundaries[-1]]),
        identity,
    )
    boundaries.append(time.monotonic())
    progress("compute_after")
    progress("publication_before")
    atomic_json(candidate, value)
    final = []
    for name, argv in verification:
        result = run("publication_" + name, argv, raw)
        final.append(verifier_check(result) if name == "adversarial" else result)
    table(
        raw,
        "publication_receipts",
        dict(gate_policy=POLICY, receipts=final, candidate_reference=ref(candidate)),
    )
    for original, verified in zip(checks[-3:], final, strict=True):
        if not verified["passed"]:
            original.update(verified, name=original["name"])
    boundaries.append(time.monotonic())
    value = build(
        work,
        checks,
        coverage,
        health,
        publication,
        args.date,
        boundaries[-1] - start,
        phase_timings(boundaries),
        identity,
    )
    task_clock.update(ended_at=datetime.now(UTC).isoformat(), ended_monotonic=boundaries[-1])
    atomic_json(raw / "task_clock.json", task_clock)
    identity.update(task_timestamps=task_clock, task_clock_reference=ref(raw / "task_clock.json"))
    value["runner_identity"] = identity
    value["task_timestamps"] = task_clock
    value["task_clock_reference"] = identity["task_clock_reference"]
    value["reproducibility_checksum"] = checksum(value)
    guard(value)
    atomic_json(args.output, value)
    progress("publication_after")
    return int(value["reconciliation_ready_score"] != 1)
