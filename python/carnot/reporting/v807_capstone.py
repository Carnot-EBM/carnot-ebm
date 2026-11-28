"""REQ-REPORT-9534-V807 (REQ-REPORT-9520-V807): unconditional V807 accounting and V789-V806 history preservation with zero current model work."""

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from unittest.mock import patch

from carnot.reporting import scoped_provenance_9014 as runner
from carnot.reporting import v775_capstone as legacy
from carnot.reporting import v781_capstone as lifecycle
from carnot.reporting import v806_capstone as previous
from carnot.reporting import v807_capstone_evidence as evidence
from carnot.reporting.encoder_head_diagnosis_8972 import (
    checksum as checksum,
    reference as reference,
)
from carnot.reporting.v709_execution import child
from carnot.reporting.v763_capstone_reduction import require

Json = dict[str, Any]
ROOT = evidence.ROOT
NAME, TASK = "experiment_9534_v807_capstone", "exp9534-capstone"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_v807_capstone_9534.py"
OWNED = [
    "python/carnot/reporting/v807_capstone.py",
    "python/carnot/reporting/v807_capstone_evidence.py",
    "python/carnot/reporting/v807_capstone_reduction.py",
    CLI,
]
REUSED = [*previous.REUSED, *previous.OWNED, evidence.CONFIG]
DIRECT = previous.DIRECT
MODEL_SPECS: list[Json] = []
MAX_PRIMARY_BYTES = 10_485_760
_collect, _build, _main = lifecycle.collect, legacy.build, lifecycle.main
_reduce = evidence.reduce


def progress(phase: str, completed: int = 0, pending: int = 0) -> None:
    """Flush boundaries so the existing supervisor can expose long subprocess waits."""
    print(f"[exp9534] phase={phase} completed={completed} pending={pending}", flush=True)


def compact_guard(value: Json) -> None:
    """Reject oversized primary bytes before checkers or consumers allocate them."""
    if len((json.dumps(value, indent=2, sort_keys=True) + "\n").encode()) >= MAX_PRIMARY_BYTES:
        raise ValueError("primary_size")


@contextmanager
def binding() -> Iterator[None]:
    """Bind this producer's exact scope without changing historical producers or checkers."""
    fields: Json = dict(
        NAME=NAME,
        TASK=TASK,
        CLI=CLI,
        TEST=TEST,
        OWNED=OWNED,
        DIRECT=DIRECT,
        REUSED=REUSED,
        evidence=evidence,
        progress=progress,
        collect=collect,
        build=build,
        replay=replay,
    )
    with (
        patch.multiple(legacy, **fields),
        patch.multiple(lifecycle, **fields, binding=binding, reduce=evidence.reduce),
    ):
        yield


def collect(raw: Path, run_date: str = "20261128", root: Path = ROOT) -> Json:
    """Freeze source, resource and command receipts before any outcome reduction."""
    mapped = "20261128" if run_date in {"20261117", "20261128"} else run_date
    with binding():
        return dict(_collect(raw, mapped, root))


def build(work: Json) -> Json:
    """Administrative completeness stays separate from exposed, unavailable scientific results."""
    normalized = dict(work, tasks=[dict(t, gated_on=t.get("gated_on", [])) for t in work["tasks"]])
    with binding(), patch.object(evidence, "reduce", lambda _: _reduce(work)):
        value = _build(normalized)
    sidecars = deepcopy(work.get("compact_table_references", {}))
    if sidecars:
        value["cost_summary"]["rows_sidecar_reference"] = sidecars["cost_rows_sidecar"]
        value["cost_summary"]["rows"] = []
        value["validation_obligations"]["original_assertion_bindings_sidecar_reference"] = sidecars[
            "validation_obligations_sidecar"
        ]
        value["validation_obligations"]["original_assertion_bindings"] = []
        value["validation_unit_rows_sidecar_reference"] = sidecars["validation_unit_rows_sidecar"]
        value["validation_unit_rows"] = []
        value["retired_schedule_sidecar_reference"] = sidecars["retired_schedule_sidecar"]
        value["retired_schedule"] = dict(
            completed=value["retired_schedule"]["completed"],
            censored=value["retired_schedule"]["censored"],
            original_nodes=value["retired_schedule"]["original_nodes"],
            v779_additions=value["retired_schedule"]["v779_additions"],
            sidecar_reference=sidecars["retired_schedule_sidecar"],
        )
        value["human_label_rows_sidecar_reference"] = sidecars["human_label_rows_sidecar"]
        value["human_label_rows"] = []
    value.update(
        experiment_id=9534,
        milestone="2026.11.807",
        random_seed=evidence.PROTOCOL["seed"],
        requested_inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        full_task_objects=work["tasks"],
        full_task_digest=evidence.canonical_hash(work["tasks"]),
        preconditions_checked=work["preconditions_checked"],
        model_invocation_status="not_invoked_empty_requested_list",
        compact_table_references=sidecars,
        claim_scope=dict(
            exposure_scope="Original exposed LPHB900/300 development panel",
            independent_generalization_score=0,
            allowed_claims=[
                "fourteen terminal V807 administrative outcomes: Exp9521 serial no-trace Victris shard scheduling, isolated V780-V806 roots, V794-V804 zero-execution and V805-V806 3-executed lineage preservation, compact sidecars, 22/23 passing shards (clearing all 4 Victris latency shards and V806 contract/capstone shards) and 1-shard direct_consumers_v790 disqualification, Exp9522 pre-gate skip, Exp9523 upstream-retired skip, Exp9524 Victris v8 depth-limited matrix-valued leaf counter-strategies (arXiv:2501.10464), Gate-Localized Conformal Prediction regime guard (arXiv:2607.23165) with corrupted-feedback OCP (arXiv:2605.20515), StratFormer CPC/Safe-Subgame blending (arXiv:2604.25796, arXiv:2603.02196, arXiv:2611.25981), and vectorized matrix-form CFR+ (arXiv:2605.14277) pass with missing-wheel block, Exp9525-Exp9533 upstream-retired skips, and Exp9534 reconciliation",
                "authenticated V789-V806 record: V789 Exp9270 775,834-file lossless corpus prefilter pass and Exp9271 1,226-node validation union exposing five shard defects; V790 Exp9296 reconciliation pass; V791 Exp9297 planner/timeout block and Exp9300 Victris conformal belief pass; V792 Exp9311 14/14 consumer shard replay pass (4-vs-14 planner truncation block) and Exp9314 Victris TD(lambda) horizon critic pass; V793 Exp9325 16/16 shard contract pass, Exp9326 12/13 shard pass (five_defect_controls=True, 4 residuals), and Exp9327 pre-gate block; V794-V804 preserved queues, designs, and zero-execution operational retrospectives; V805 Exp9493 9/17 shard disqualification, Exp9494 pre-gate block, Exp9496 Victris v6 CFR+ search pass, and Exp9506 capstone pass; V806 Exp9507 18/20 shard disqualification (_YAML_CACHE fixed), Exp9508 pre-gate block, Exp9510 Victris v7 consistent exploitation pass, and Exp9520 capstone pass",
                "authenticated historical V782-V788 closures and independently qualified Exp9211 target/ambiguity, Exp9225 selective-deferral/spline-support, Exp9244 conformal/CA-OCRC/Mycelium, Exp9270 lossless corpus prefilter, and Exp9258/Exp9272/Exp9286/Exp9300/Exp9314/Exp9496/Exp9510/Exp9524 Victris eight-generation stack methods",
                "unmeasured human science, secondary CES, descriptive ambiguity/deferral/spline-support/conformal/CRC-feasibility/SCoRE/CA-OCRC/partial-verification/stability-plasticity/rare-error branches, and blocked Victris simulator matches",
            ],
        ),
        sample_size_budget=dict(
            intended=14,
            attempted=14,
            completed=14,
            failed=0,
            censored=0,
            effective_independent_groups=0,
        ),
        staged_authority_status="Fourteen complete V807 objects compared with visible table and embedded YAML; V780-V806 contracts retained",
        open_gaps={"GAP-ORACLE-DISTINCT": "open", "GAP-DETECTOR-AUROC-4208": "open"},
        acceptance_gates={
            k: dict(
                condition=v,
                principle="Frozen conditions establish accounting only; secondary evidence never rescues primary science",
            )
            for k, v in dict(
                contract="fourteen exact ordered objects, embedded-YAML parity, twenty-three consumer shards, isolated V780-V806 roots, V794-V806 lineage preservation, compact sidecars and coverage-list parity",
                remediation="all four Exp9326 residuals and all 18 validation shards pass without weakening any assertion",
                corpus="scoped lossless full input parity (Exp9270 baseline); unchanged checker semantics",
                forwards="all original 674 plus affected V780-V807 obligations across disjoint shards",
                victris="Victris v8 depth-limited matrix-valued leaf counter-strategies, Gate-Localized Conformal Prediction regime guard, corrupted-feedback OCP, StratFormer CPC/Safe-Subgame blending, vectorized matrix-form CFR+, 8-generation Conformal Elo audit, sub-5ms tick latency, Gymnasium shout isolation, DEV/HELDOUT disjointness, and honest absent-wheel blocking",
                conformal="qualified Exp9244 qid-cluster conformal risk bounds, CRC feasibility, SCoRE e-value bounds, CA-OCRC tracking and Mycelium provenance ledger",
                static="both original Brier bounds and defined accepted risk",
                learning="seven original bounds, exact E2E-020 recovery, and non-interfering Exp9225/Exp9244/SCoRE/CPC/E2-LoRA/corrupted-feedback/partial-verification/stability-plasticity shadows",
                CES="completeness separate from three ranking bounds",
                ambiguity="independent target/ambiguity method and two separate conditional envelopes",
                selective_deferral="independent Exp9225 masks and Horvitz-Thompson IPW risk controls",
                spline_support="label-free 57-column cubic B-spline support-density slices",
                compactness="primary JSON strictly below 10 MB with bulky historical tables in hashed sidecars",
                validation="all affected checks; 100 percent owned statements; zero exclusions",
                independence="exposed panel; independent score zero",
            ).items()
        },
        timing_budget=dict(
            measurement_limit_s=3300,
            validation_reserve_s=1200,
            publication_reserve_s=300,
            hard_cap_s=4800,
            deadline_monotonic_s=work["started_ns"] / 1e9 + 4800,
            elapsed_is_watchdog_ceiling=False,
        ),
    )
    if any(not r["passed"] for r in work["checks"]):
        value["inference_substrate_class"] = "blocked_no_run"
    value["model_invocation_counts"].update(
        current_llm_invocations=0,
        loads_attempted=0,
        loads_completed=0,
        loads_failed=0,
        forward_calls=0,
        generated_tokens=0,
    )
    value["task_outcome_rows"][-1].update(
        experiment_id=9534,
        primary_path=f"results/{NAME}.json",
        primary_status="self_slot",
        scheduler_alternative=None,
        gate_operands=[],
        gate_check_summary=[],
        readiness=dict(reconciliation_ready_score=value["reconciliation_ready_score"]),
    )
    value["outcome_rows"] = value["task_outcome_rows"]
    value["publication_gates"] = dict(
        **{k: value[k] for k in ["G1", "G2", "G3", "G4", "paper_ready", "unmet_gates"]},
        publication_scope="historical_FoVer",
        current_science_paper_ready=False,
    )
    value["scientific_scope_ledger"] = [
        dict(branch=b, scope=s, independent_generalization_score=0)
        for b, s in [
            (
                "replay_authority",
                "Exp9521 scheduled all 4 latency-sensitive Victris shards serially without coverage tracing, isolated V780-V806 historical roots, preserved V794-V804 zero-execution lineage and V805-V806 3-executed lineage, authenticated all 14 V807 tasks, wrote compact hashed sidecars, passed 22 of 23 consumer shards (clearing all 4 Victris shards and V806 contract/capstone shards) and 100 percent owned coverage, and disqualified contract_ready_score=0 and replay_authority_ready_score=0 on direct_consumers_v790; V793 Exp9325 16/16 shard pass, V792 Exp9311 14/14 shard pass, and V789 Exp9269 8/8 shard pass preserved",
            ),
            (
                "validation_remediation",
                "Exp9522 pre-gate skipped on exp9521-contract.contract_ready_score==0 and replay_authority_ready_score==0; V793 Exp9326 passed five_defect_controls=True and 12/13 Exp9271 shards while four mechanical residuals remain pending",
            ),
            (
                "corpus",
                "Exp9270 traversed all 775,834 recursive JSON files with zero parity discrepancies (6/6 mutation controls), passed all nine scoped checks, and qualified corpus_scan_ready_score=1",
            ),
            (
                "forward_qualification",
                "Exp9523 skipped on retired upstream Exp9522; V806 Exp9509, V805 Exp9495, and V793 Exp9327 skipped; V789 Exp9271 executed the complete 1,226-node validation union across 21 disjoint shards (forward_validation_ready_score=0)",
            ),
            (
                "victris_arena_rsi",
                "Exp9258, Exp9272, Exp9286, Exp9300, Exp9314, Exp9496, Exp9510, and Exp9524 qualified all eight Victris stack layers (victris_v8_ready_score=1) across eight sub-5ms archive generations (v1_exp9258..v8_exp9524), depth-limited matrix-valued leaf counter-strategies (arXiv:2501.10464), Gate-Localized Conformal Prediction regime guard (arXiv:2607.23165) with corrupted-feedback OCP (arXiv:2605.20515), StratFormer CPC/Safe-Subgame exploitation blending, and vectorized matrix-form CFR+ while reporting arena_sim_installed=false and heldout_matches_played=0",
            ),
            (
                "conformal_risk_crc_score_ca_ocrc_and_provenance",
                "Independent Exp9244 qid-cluster conformal risk bounds, CA-OCRC tracking and Mycelium provenance ledger qualified; CRC feasibility, SCoRE e-value, CPC, E2-LoRA, and corrupted-feedback/SCRC/Verify-When-Uncertain empirical branches unmeasured without model predictions",
            ),
            ("static", "Both original bounds unmeasured"),
            (
                "learning",
                "Seven bounds, recovery and Exp9225/Exp9244/SCoRE/CPC/E2-LoRA/corrupted-feedback/partial-verification/stability-plasticity shadow streams unmeasured",
            ),
            ("CES", "Secondary completeness and three ranking bounds unmeasured"),
            (
                "label_ambiguity",
                "Independent Exp9211 target and endpoint method qualified; both conditional sensitivity branches unmeasured without model predictions",
            ),
            (
                "selective_deferral_and_spline_support",
                "Independent Exp9225 selective-deferral masks, IPW estimators and cubic B-spline support-density method qualified; empirical branches unmeasured without model predictions",
            ),
            ("cost", "Complete scientific service clocks unmeasured"),
            ("ARC", "Historical Exp9192 disqualified compatibility only; no experiment scheduled"),
        ]
    ]
    for row in value["rows"]:
        row.update(qid=None, sibling=None, seed=evidence.PROTOCOL["seed"])
    value["archive_lag"].update(
        current_milestone="2026.11.807",
        archive_lagged=value["archive_lag"]["observed_archive_end"] != "2026.11.807",
    )
    value["source_references"] = [
        dict(
            r,
            producer_path=r.get("original_path", r["path"]),
            imported_fields=["original_terminal_outcomes_and_independent_unit_evidence"],
        )
        for r in value["source_references"]
    ]
    value["gate_failure_rows"] = [r for r in value["gate_check_summary"] if not r["passed"]]
    value["methodology_note"] = (
        "Authenticate complete V807 contracts and original producer bytes; recompute V782-V806 independent human groups, obligation union, cost denominators, Exp9211 target/ambiguity evidence, Exp9225 selective-deferral/spline-support evidence, Exp9244 conformal-risk/CA-OCRC/Mycelium evidence, Exp9270 lossless corpus prefilter evidence, and Exp9258/Exp9272/Exp9286/Exp9300/Exp9314/Exp9496/Exp9510/Exp9524 Victris eight-generation stack evidence. Preserve V806 (Exp9507 18/20 shard disqualification with _YAML_CACHE fixed, Exp9508 pre-gate block, Exp9510 Victris v7 consistent exploitation pass, Exp9520 capstone pass, operational_retro_2026_11_806 experiments_completed=3), V805 (Exp9493 9/17 shard disqualification, Exp9494 pre-gate block, Exp9496 Victris v6 CFR+ search pass, Exp9506 capstone pass, operational_retro_2026_11_805 experiments_completed=3), V793 (Exp9325 16/16 shards pass, Exp9326 12/13 shards pass with 4 residuals, Exp9327 pre-gate block, Exp9328/9338 pre-test skips), V792 (Exp9311 14/14 shards pass with 4-vs-14 planner block, Exp9314 TD calibration pass), V791 (Exp9297 block, Exp9300 conformal belief pass), V790 (Exp9286 self-play pass, Exp9296 capstone pass), V789-V782 closures, and V794-V804 zero-execution lineage (11 operational retros with experiments_completed=0 and preserved queue/design hashes). Separately account for serial no-trace Victris shard scheduling, isolated V780-V806 roots, and 22/23 consumer shard V807 contract disqualification (Exp9521), pre-gate validation-closure skip (Exp9522), upstream-retired forward skip (Exp9523), Victris v8 depth-limited matrix-valued leaf counter-strategies, Gate-Localized Conformal Prediction regime guard, corrupted-feedback OCP, StratFormer CPC/Safe-Subgame blending, and vectorized matrix-form CFR+ qualification with absent-wheel status (Exp9524), upstream-retired skips (Exp9525-Exp9533), and unmeasured conditional branches. Keep primary JSON compact below 10 MB via hashed sidecars. No LLM, generation, gameplay, hardware, queue activation or external publication."
    )
    value["field_principles"].update(
        {
            k: "Exact retained operands and executed receipts support accounting; absent science stays blocked"
            for k in value
            if k not in value["field_principles"]
        }
    )
    value["reproducibility_checksum"] = checksum(value)
    compact_guard(value)
    return value


def replay(path: Path) -> Json:
    """Rebuild retained inputs so fresh checksums cannot authorize invented science."""
    try:
        require(path.stat().st_size < MAX_PRIMARY_BYTES, "primary_size")
        value = json.loads(path.read_bytes())
        require(checksum(value) == value["reproducibility_checksum"], "checksum_drift")
        ref = value["work_reference"]
        require(reference(Path(ref["path"])) == ref, "work_drift")
        work = json.loads(Path(ref["path"]).read_bytes())
        for name, saved in work["snapshots"].items():
            require(saved["sha256"] == evidence.PINS[name], "original_pin")
        refs = [
            *work["snapshots"].values(),
            *work["operands"].values(),
            *work["code"],
            work["current_work_reference"],
            *work["repository_health_references"],
            *work["publication_sources"],
            *work.get("compact_table_references", {}).values(),
        ]
        for saved in refs:
            require(reference(Path(saved["path"]))["sha256"] == saved["sha256"], "operand_drift")
        for entry in work["values"].values():
            require(
                entry["reference"] == work["snapshots"][entry["selected_name"]]
                and entry["value"] == evidence.load_projected(Path(entry["reference"]["path"])),
                "producer_drift",
            )
        for receipt in work["publication_receipts"]:
            require(
                reference(Path(receipt["log_path"]))["sha256"] == receipt["log_sha256"]
                and work.get("publication_gate")
                == json.loads(Path(receipt["log_path"]).read_bytes()),
                "publication_gate_drift",
            )
        require(build(work) == value, "reduction_drift")
        return dict(passed=True, replay_passed=True, slots=14)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return dict(passed=False, replay_passed=False, reason=str(error))


def main(argv: list[str] | None = None) -> int:
    """Share one monotonic deadline across descendants and checked atomic publication."""
    started = time.monotonic()
    deadline = min(
        float(os.environ.get("CARNOT_V807_CAPSTONE_DEADLINE", started + 4800)), started + 4800
    )

    def bounded(name: str, *args: Any, **kwargs: Any) -> Json:
        """A child cannot spend the publication reserve on another measurement attempt."""
        remaining = (
            deadline
            - (0 if name in {"cold_replay", "adversarial", "strict_rows"} else 300)
            - time.monotonic()
        )
        if remaining <= 0:
            raise ValueError("shared_deadline")
        kwargs["deadline"] = min(kwargs.get("deadline", 600), remaining)
        kwargs["heartbeat"] = min(kwargs.get("heartbeat", 60), 60)
        return dict(child(name, *args, **kwargs))

    mapped = [
        "20261117" if a == "20261128" else "invalid" if a == "20261117" else a
        for a in (sys.argv[1:] if argv is None else argv)
    ]
    with (
        binding(),
        patch.object(runner, "child", bounded),
        patch.dict(os.environ, CARNOT_V807_CAPSTONE_DEADLINE=str(deadline)),
    ):
        return int(_main(mapped))
