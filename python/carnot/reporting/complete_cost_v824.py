"""REQ-REPORT-9758: retain complete costs without rewriting V822 evidence.

Exact repeatability across fresh processes is separate from agreement with the
original calibrated heads. Shared CPU kernels never imply hardware acceleration.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from carnot.reporting import complete_cost_v822 as v822

__all__ = ["v822"]
from carnot.reporting.current_work_receipt import (
    atomic_json as atomic_json,
    canonical_hash as canonical_hash,
    sha256_file as sha256_file,
)
from carnot.reporting.ragtruth_admission_v824 import read as read, ref as ref

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME, TASK, SEED = "experiment_9758_v824_complete_cost", "exp9758-complete-cost", 8249758
POLICY = "current_milestone_only_v1"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_complete_cost_v824_9758.py"
SPEC = "openspec/capabilities/research-reporting-v824-9758/spec.md"
OWNED = [
    f"python/carnot/reporting/complete_cost{s}_v824.py" for s in ["", "_worker", "_runner"]
] + [CLI]
PINS = {
    "results/experiment_9748_v824_runtime_determinism.json": "sha256:3bff26ee4d84b3745d63b86417569cac3e0fe19b407e4828fe438d02413ab172",
    "results/experiment_9733_v822_complete_cost.json": "sha256:d937fb81677e7a613195605d1edaf3ef169def9f4ad10271f5c5a61bffdf089d",
}
REQUIRED = {
    "owned_tests",
    "zero_preexisting_importers",
    "ruff",
    "format",
    "mypy",
    "spec_coverage",
    "owned_statement_coverage",
    "cold_replay",
    "adversarial",
    "row_lint",
}
LEADS = [
    (
        "Parallel inertia PIM",
        "https://arxiv.org/abs/2604.17109",
        "Parallel Ising updates; external FPGA paper, no operation-matched local kernel.",
    ),
    (
        "Multi-FPGA sparse NQS Boltzmann",
        "https://arxiv.org/abs/2512.24558",
        "External probabilistic sampling for neural quantum states; cannot replace frozen Qwen logits.",
    ),
    (
        "AndresCdo/kan-rust",
        "https://github.com/AndresCdo/kan-rust",
        "Fixed-grid cubic B-spline Rust implementation; candidate CPU head kernel, not timed here.",
    ),
    (
        "srigas/jaxKAN",
        "https://github.com/srigas/jaxKAN",
        "JAX KAN library; no matched local speed comparison.",
    ),
    (
        "NRGPT",
        "https://research.ibm.com/publications/nrgpt-an-energy-based-alternative-for-gpt",
        "ICLR 2026 energy-based architecture; requires changing and retraining the model.",
    ),
    (
        "Concept-Level EBM",
        "https://openreview.net/pdf?id=Uh0F0079Lh",
        "ICLR 2026 submission identity; concept-level reasoning architecture, not a Qwen service kernel.",
    ),
    (
        "Extropic Torx Thermalizers Z1",
        "https://extropic.ai/writing/from-one-to-one-billion",
        "Summer 2026 vendor announcement: probabilistic programming, compiler and TSU systems; no local access.",
    ),
    (
        "Extropic July 2026 CHIPS LOI",
        "https://extropic.ai/writing/thermodynamic-computing-chips-in-america",
        "July 29 letter of intent for up to $75M; intent, not local installed capacity.",
    ),
    (
        "Extropic THRML",
        "https://github.com/extropic-ai/thrml",
        "JAX thermodynamic graphical-model software; no TSU timing measured.",
    ),
    (
        "Logical Intelligence Kona",
        "https://logicalintelligence.com/kona",
        "Vendor energy-based reasoning architecture; no local model or matched benchmark.",
    ),
]


def progress(phase: str) -> None:
    """Flush boundaries so native work and subprocesses stay observable."""
    print("[exp9758] " + phase, flush=True)


def inspect(root: Path) -> Json:
    """Authenticate old operands and bind the qualified runtime without substitutions."""
    work = v822.inspect(root)
    if not work["checks"] or not all(c["passed"] for c in work["checks"]):
        raise ValueError("V822_operand_authentication")
    references = [dict(path=str(root / p), sha256=h) for p, h in PINS.items()]
    runtime, _forensic = [read(item) for item in references]
    if (
        type(runtime["runtime_determinism_ready_score"]) is not int
        or runtime["runtime_determinism_ready_score"] != 1
    ):
        raise ValueError("runtime_not_qualified")
    work.update(
        config=runtime["qualified_runtime_config_pad256"], execution_mode=runtime["execution_mode"]
    )
    native = [
        *work["native_libraries"],
        dict(path=work["model"]["model_path"], sha256=work["model"]["sha256"]),
    ]
    progress("model_native_hashes_before")
    for reference in native:
        if sha256_file(Path(reference["path"])) != reference["sha256"]:
            raise ValueError("native_bytes_drift")
    progress("model_native_hashes_after")
    work["sources"].extend([*references, *native])
    return dict(work)


def reduce_rows(work: Json, rows: list[Json]) -> Json:
    """Compare all row identities and outputs, including typed decisions and duplicates."""
    planned = v822.slots(work)
    groups: dict[str, list[Json]] = {}
    maximum, compared, exact = 0.0, 0, True
    for row in rows:
        if row["boundary"] == "cold_load" or "output" not in row:
            continue
        key = "/".join(str(row[k]) for k in ["original_unit_id", "condition", "arm", "boundary"])
        groups.setdefault(key, []).append(row)
    for group in groups.values():
        probabilities = [r["output"]["probability"] for r in group]
        valid = bool(np.isfinite(probabilities).all())
        difference = max(probabilities) - min(probabilities) if valid else float("inf")
        maximum = max(maximum, difference)
        compared += len(group)
        exact = (
            exact
            and valid
            and difference == 0.0
            and {r["process"] for r in group} == {0, 1, 2}
            and len({r["output"]["decision"] for r in group}) == 1
        )
    complete = (
        bool(rows)
        and len(rows) == len(planned)
        and {r["unit_id"] for r in rows} == {r["unit_id"] for r in planned}
        and all(r["status"] == "completed" for r in rows)
    )
    scientific = all(
        v822.matches(
            row["output"],
            work["expected"][row["condition"]][row["original_unit_id"] + "/" + row["arm"]],
        )
        for row in rows
        if row["boundary"] != "cold_load" and "output" in row
    )
    return dict(
        service_complete=complete and exact and scientific and compared == len(planned) - 3,
        max_cross_process_prob_diff=maximum if np.isfinite(maximum) else None,
        compared_probability_rows=compared,
        budget=v822.budget(rows),
    )


def amdahl(rows: list[Json]) -> list[Json]:
    """Compute infinite-kernel ceilings only from nonoverlapping measured intervals."""
    active = [
        r for r in rows if r["boundary"] == "warm_uncached" and r["complete_clock_s"] is not None
    ]
    for row in active:
        clocks = row["component_clocks_s"]
        if any(v < 0 or not np.isfinite(v) for v in clocks.values()) or sum(clocks.values()) > row[
            "complete_clock_s"
        ] * (1 + 1e-9):
            raise ValueError("component_overlap_or_invalid_clock")
    total = sum(r["complete_clock_s"] for r in active)
    result = []
    for name, components in [
        ("frozen_LLM", ["cuda_forward_and_transfer"]),
        ("small_head_statistics_KAN", ["float64_statistics", "score"]),
    ]:
        cost = sum(sum(r["component_clocks_s"].get(k, 0.0) for k in components) for r in active)
        fraction = cost / total if total else None
        result.append(
            dict(
                hardware=name,
                measured_fraction=fraction,
                amdahl_ceiling=1 / (1 - fraction)
                if fraction is not None and fraction < 1
                else None,
                formula="1/(1-f)",
                local_speedup_claim=False,
                scope="infinite-speed component upper bound; includes host transfer in frozen-LLM interval",
            )
        )
    result.extend(
        dict(
            hardware=name,
            measured_fraction=None,
            amdahl_ceiling=None,
            local_speedup_claim=False,
            unavailable_reason="No operation-matched local measurement",
        )
        for name in ["Ising", "FPGA", "ASIC", "TSU", "conformal_in_raw_service"]
    )
    return result


def gate_scores(
    work: Json, rows: list[Json], adaptations: list[Json], checks: list[Json], coverage: Json
) -> Json:
    """Unrun checks fail; elapsed time and historical health never enter readiness."""
    validated = (
        REQUIRED <= {c["name"] for c in checks}
        and all(c["passed"] for c in checks)
        and coverage.get("percent_covered") == 100.0
        and coverage.get("excluded") == 0
        and bool(coverage.get("per_file"))
        and all(
            f["statements"] and not f["missing"] and not f["excluded"] for f in coverage["per_file"]
        )
    )
    service = validated and reduce_rows(work, rows)["service_complete"]
    adaptation = (
        validated
        and len(adaptations) == 3
        and {a["parameter_count"] for a in adaptations} == {2, 5, 57}
        and all(a["readback_exact"] and a["updates"] for a in adaptations)
    )
    return dict(
        service_cost_ready_score=int(service),
        adaptation_cost_ready_score=int(adaptation),
        cost_inventory_ready_score=int(validated and bool(rows)),
    )


def seal(value: Json) -> Json:
    """A checksum binds all summary fields and catches aggregate-only tampering."""
    value["reproducibility_checksum"] = canonical_hash(
        {k: v for k, v in value.items() if k != "reproducibility_checksum"}
    )
    if len(json.dumps(value, allow_nan=False).encode()) >= 10_000_000:
        raise ValueError("primary_over_10MB")
    return value
