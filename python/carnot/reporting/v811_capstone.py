"""REQ-REPORT-9590-V811 (REQ-REPORT-9520-V811): unconditional V811 accounting, compact hashed sidecars (<10 MB), and V789-V810 history preservation with zero current model work."""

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
from carnot.reporting import v810_capstone as previous
from carnot.reporting import v811_capstone_evidence as evidence
from carnot.reporting.encoder_head_diagnosis_8972 import (
    checksum as checksum,
    reference as reference,
)
from carnot.reporting.v709_execution import child
from carnot.reporting.v763_capstone_reduction import require

Json = dict[str, Any]
ROOT = evidence.ROOT
NAME, TASK = "experiment_9590_v811_capstone", "exp9590-capstone"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_v811_capstone_9590.py"
OWNED = [
    "python/carnot/reporting/v811_capstone.py",
    "python/carnot/reporting/v811_capstone_evidence.py",
    "python/carnot/reporting/v811_capstone_reduction.py",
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
    print(f"[exp9590] phase={phase} completed={completed} pending={pending}", flush=True)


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


def collect(raw: Path, run_date: str = "20261130", root: Path = ROOT) -> Json:
    """Freeze source, resource and command receipts before any outcome reduction."""
    mapped = "20261130" if run_date in {"20261117", "20261130"} else run_date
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
        for ret_key, sc_key in [
            ("preserved_v805_retirement", "preserved_v805_retirement_sidecar"),
            ("preserved_v806_retirement", "preserved_v806_retirement_sidecar"),
            ("preserved_v807_retirement", "preserved_v807_retirement_sidecar"),
            ("preserved_v808_retirement", "preserved_v808_retirement_sidecar"),
            ("preserved_v809_retirement", "preserved_v809_retirement_sidecar"),
            ("preserved_v810_retirement", "preserved_v810_retirement_sidecar"),
            ("preserved_v782_retirement", "preserved_historical_retirement_sidecar"),
            ("preserved_v783_retirement", "preserved_historical_retirement_sidecar"),
            ("preserved_v784_retirement", "preserved_historical_retirement_sidecar"),
            ("preserved_v786_retirement", "preserved_historical_retirement_sidecar"),
            ("preserved_v788_retirement", "preserved_historical_retirement_sidecar"),
            ("preserved_v789_retirement", "preserved_historical_retirement_sidecar"),
            ("preserved_v790_retirement", "preserved_historical_retirement_sidecar"),
        ]:
            ret_rows = value.get(ret_key, [])
            value[ret_key] = dict(
                count=len(ret_rows),
                condition_met_count=sum(1 for r in ret_rows if r.get("condition_met")),
                retired_task_ids=[r["task_id"] for r in ret_rows if r.get("condition_met")],
                sidecar_reference=sidecars[sc_key],
            )
        value["retirement_recommendations_sidecar_reference"] = sidecars[
            "retirement_recommendations_sidecar"
        ]
        value["retirement_recommendations"] = [
            {k: v for k, v in r.items() if k not in {"prior_failure", "next_reopen_condition"}}
            for r in value["retirement_recommendations"]
        ]
        value["preserved_historical_outcomes_sidecar_reference"] = sidecars[
            "preserved_historical_outcomes_sidecar"
        ]
        for out_key in [
            "historical_outcomes",
            "preserved_v785_outcomes",
            "preserved_v786_outcomes",
            "preserved_v787_outcomes",
            "preserved_v788_outcomes",
            "preserved_v789_outcomes",
            "preserved_v790_outcomes",
            "preserved_v791_outcomes",
            "preserved_v792_outcomes",
            "preserved_v793_outcomes",
            "preserved_v805_outcomes",
            "preserved_v806_outcomes",
            "preserved_v807_outcomes",
            "preserved_v808_outcomes",
            "preserved_v809_outcomes",
            "preserved_v810_outcomes",
        ]:
            value[out_key] = [
                {
                    k: v
                    for k, v in r.items()
                    if k not in {"gate_check_summary", "gate_operands", "scheduler_events"}
                }
                for r in value.get(out_key, [])
            ]
    value.update(
        experiment_id=9590,
        milestone="2026.11.811",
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
                "fourteen terminal V811 administrative outcomes: Exp9577 LPT-scheduled 41-shard contract execution (30 of 30 parallel coverage reporting shards + 8 of 11 serial no-trace Victris shards passed before 3300s deadline disqualification on last 3 serial Victris shards and post-shard verification, isolated V780-V810 roots, V794-V804 zero-execution, V805-V808 3-executed, V809 5-executed, and V810 4-executed lineage preservation, compact sidecars, contract_ready_score=0, replay_authority_ready_score=0), Exp9578 pre-gate skip on contract_ready_score==0 and replay_authority_ready_score==0, Exp9579 upstream-retired skip, Exp9580 Victris v12 Optimal Alternating Regret OLO/OCO (arXiv:2608.24731), Pooled Cost Projection (PCP), Audit-Certified Conformal Routing (ACR), and 12-generation sub-5ms Conformal Elo execution (all 6 offline method gates and 100% owned coverage passed, disqualified on direct_consumers exit=1 with missing-wheel block, victris_v12_ready_score=0), Exp9581-Exp9589 upstream-retired skips, and Exp9590 reconciliation",
                "authenticated V789-V810 record: V789 Exp9270 775,834-file lossless corpus prefilter pass and Exp9271 1,226-node validation union exposing five shard defects; V790 Exp9296 reconciliation pass; V791 Exp9297 planner/timeout block and Exp9300 Victris conformal belief pass; V792 Exp9311 14/14 consumer shard replay pass (4-vs-14 planner truncation block) and Exp9314 Victris TD(lambda) horizon critic pass; V793 Exp9325 16/16 shard contract pass, Exp9326 12/13 shard pass (five_defect_controls=True, 4 residuals), and Exp9327 pre-gate block; V794-V804 preserved queues, designs, and zero-execution operational retrospectives; V805 Exp9493 9/17 shard disqualification, Exp9494 pre-gate block, Exp9496 Victris v6 CFR+ search pass, and Exp9506 capstone pass; V806 Exp9507 18/20 shard disqualification (_YAML_CACHE fixed), Exp9508 pre-gate block, Exp9510 Victris v7 consistent exploitation pass, and Exp9520 capstone pass; V807 Exp9521 22/23 shard disqualification, Exp9522 pre-gate block, Exp9524 Victris v8 depth-limited counter pass, and Exp9534 capstone pass; V808 Exp9535 29/29 shard CLI-coverage disqualification, Exp9536 pre-gate block, Exp9538 Victris v9 imperfect-recall RM pass, and Exp9548 capstone pass; V809 Exp9549 33/33 shard contract pass, Exp9550 18/18 shard validation closure pass, Exp9551 1,705-node validation union execution (forward_validation_ready_score=0), Exp9552 Victris v10 alternating PRM pass, Exp9553 pre-gate block, and Exp9562 capstone pass; V810 Exp9563 37/37 shard contract pass, Exp9564 4/7 union shard remediation disqualification (four_union_defect_controls=True, union_remediation_ready_score=0), Exp9565 pre-gate block, Exp9566 Victris v11 Constrained RM+ pass, and Exp9576 capstone pass",
                "authenticated historical V782-V788 closures and independently qualified Exp9211 target/ambiguity, Exp9225 selective-deferral/spline-support, Exp9244 conformal/CA-OCRC/Mycelium, Exp9270 lossless corpus prefilter, Exp9549 33-shard contract, Exp9550 four-item residual validation closure, Exp9563 37-shard contract, and Exp9258/Exp9272/Exp9286/Exp9300/Exp9314/Exp9496/Exp9510/Exp9524/Exp9538/Exp9552/Exp9566 Victris eleven-generation stack methods",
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
        staged_authority_status="Fourteen complete V811 objects compared with visible table and embedded YAML; V780-V810 contracts retained",
        open_gaps={"GAP-ORACLE-DISTINCT": "open", "GAP-DETECTOR-AUROC-4208": "open"},
        acceptance_gates={
            k: dict(
                condition=v,
                principle="Frozen conditions establish accounting only; secondary evidence never rescues primary science",
            )
            for k, v in dict(
                contract="fourteen exact ordered objects, embedded-YAML parity, forty-one consumer shards, isolated V780-V810 roots, V794-V810 lineage preservation, compact sidecars and coverage-list parity",
                remediation="all three remaining Exp9564 union scheduling/budget defect controls and all 7 targeted union shards pass without weakening any assertion",
                corpus="scoped lossless full input parity (Exp9270 baseline); unchanged checker semantics",
                forwards="all original 674 plus affected V780-V811 obligations across disjoint shards",
                victris="Victris v12 Optimal Alternating Regret OLO/OCO, Pooled Cost Projection (PCP), Audit-Certified Conformal Routing (ACR), Constrained RM+ KKT, Scale-Invariant IREG-PRM+, Nested-Projection OGD, OCPQ Partial-Monitoring Conformal Control, Scale-Invariant Predictive Regret Matching+, Alternating Regret Matching, Online Conformal Episodic Agent, Imperfect-Recall Regret Matching, Compositional Conformal Risk Control, Randomized and Bootstrapped Conformal Risk Control, depth-limited matrix-valued leaf counter-strategies, Gate-Localized Conformal Prediction regime guard, corrupted-feedback OCP, StratFormer CPC/Safe-Subgame blending, vectorized matrix-form CFR+, 12-generation Conformal Elo audit, sub-5ms tick latency, Gymnasium shout isolation, DEV/HELDOUT disjointness, and honest absent-wheel blocking",
                conformal="qualified Exp9244 qid-cluster conformal risk bounds, CRC feasibility, SCoRE e-value bounds, CA-OCRC tracking and Mycelium provenance ledger",
                static="both original Brier bounds and defined accepted risk",
                learning="seven original bounds, exact E2E-020 recovery, and non-interfering Exp9225/Exp9244/SCoRE/CPC/E2-LoRA/corrupted-feedback/partial-verification/stability-plasticity shadows",
                CES="completeness separate from three ranking bounds",
                ambiguity="independent target/ambiguity method and two separate conditional envelopes",
                selective_deferral="independent Exp9225 masks and Horvitz-Thompson IPW risk controls",
                spline_support="label-free 57-column cubic B-spline support-density slices",
                compactness="primary JSON strictly below 10 MB (< 7 MB target) with bulky historical retirement and outcome tables in hashed sidecars",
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
        experiment_id=9590,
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
                "Exp9577 split test_v810_contract_9563.py into two balanced 17+17=34-node reporting shards, added direct_consumers_v810_capstone and serial no-trace direct_consumers_v810_victris, isolated V780-V810 historical roots, preserved V794-V804 zero-execution lineage, V805-V808 3-executed lineage, V809 5-executed lineage, and V810 4-executed lineage, authenticated all 14 V811 tasks, wrote six compact hashed sidecars, and passed 38 of 41 consumer shards (all 30 LPT-scheduled parallel coverage reporting shards + 8 of 11 serial no-trace Victris shards) before disqualifying at the 3300s measurement deadline on the last 3 serial Victris shards and post-shard verification (contract_ready_score=0, replay_authority_ready_score=0); V810 Exp9563 37/37 shard pass, V809 Exp9549 33/33 shard pass, V793 Exp9325 16/16 shard pass, V792 Exp9311 14/14 shard pass, and V789 Exp9269 8/8 shard pass preserved",
            ),
            (
                "validation_remediation",
                "Exp9578 refused at conductor pre-gate on exp9577-contract.contract_ready_score==0 and exp9577-contract.replay_authority_ready_score==0; V810 Exp9564 four_union_defect_controls=True and 4/7 targeted union shard pass (union_remediation_ready_score=0), V809 Exp9550 shard_remediation_ready_score=1 across all 18 verification shards, and V793 Exp9326 five_defect_controls=True and 12/13 Exp9271 shard baseline preserved",
            ),
            (
                "corpus",
                "Exp9270 traversed all 775,834 recursive JSON files with zero parity discrepancies (6/6 mutation controls), passed all nine scoped checks, and qualified corpus_scan_ready_score=1",
            ),
            (
                "forward_qualification",
                "Exp9579 skipped on retired upstream after Exp9578 pre-gate refusal; V810 Exp9565 pre-gate block, V809 Exp9551 1,705-node validation union execution across 36 disjoint whole-module shards (forward_validation_ready_score=0), V808 Exp9537, V807 Exp9523, V806 Exp9509, V805 Exp9495, and V793 Exp9327 skips, and V789 Exp9271 1,226-node baseline preserved",
            ),
            (
                "victris_arena_rsi",
                "Exp9258, Exp9272, Exp9286, Exp9300, Exp9314, Exp9496, Exp9510, Exp9524, Exp9538, Exp9552, and Exp9566 qualified all eleven Victris stack layers (victris_v11_ready_score=1) across eleven sub-5ms archive generations (v1_exp9258..v11_exp9566); Exp9580 passed all six offline v12 Optimal Alternating Regret OLO/OCO (arXiv:2608.24731), Pooled Cost Projection (PCP), Audit-Certified Conformal Routing (ACR), and 12-generation sub-5ms Conformal Elo method gates and 100% owned statement coverage while disqualifying on direct_consumers exit=1 (victris_v12_ready_score=0) and reporting arena_sim_installed=false and heldout_matches_played=0",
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
        current_milestone="2026.11.811",
        archive_lagged=value["archive_lag"]["observed_archive_end"] != "2026.11.811",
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
        "Authenticate complete V811 contracts and original producer bytes; recompute V782-V810 independent human groups, obligation union, cost denominators, Exp9211 target/ambiguity evidence, Exp9225 selective-deferral/spline-support evidence, Exp9244 conformal-risk/CA-OCRC/Mycelium evidence, Exp9270 lossless corpus prefilter evidence, Exp9549 33-shard contract evidence, Exp9550 four-item residual validation closure evidence, Exp9551 1,705-node validation union evidence, Exp9563 37-shard contract evidence, Exp9564 four-defect union remediation evidence, Exp9577 41-shard contract evidence, and Exp9258/Exp9272/Exp9286/Exp9300/Exp9314/Exp9496/Exp9510/Exp9524/Exp9538/Exp9552/Exp9566/Exp9580 Victris twelve-generation stack evidence. Preserve V810 (Exp9563 37/37 shard contract pass, Exp9564 4/7 union shard remediation disqualification, Exp9565 pre-gate block, Exp9566 Victris v11 Constrained RM+ pass, Exp9576 capstone pass, operational_retro_2026_11_810 experiments_completed=4), V809 (Exp9549 33/33 shard contract pass, Exp9550 18/18 shard validation closure pass, Exp9551 1,705-node validation union null, Exp9552 Victris v10 alternating PRM pass, Exp9553 pre-gate block, Exp9562 capstone pass, operational_retro_2026_11_809 experiments_completed=5), V808-V805 3-executed lineage, V793-V782 closures, and V794-V804 zero-execution lineage (11 operational retros with experiments_completed=0 and preserved queue/design hashes). Separately account for LPT-scheduled 41-shard contract disqualification at the 3300s deadline after 38/41 shards passed (Exp9577), pre-gate union remediation skip (Exp9578), upstream-retired forward-qualification skip (Exp9579), Victris v12 Optimal Alternating Regret OLO/OCO, Pooled Cost Projection (PCP), Audit-Certified Conformal Routing (ACR), and 12-generation sub-5ms Conformal Elo execution with direct_consumers disqualification and absent-wheel status (Exp9580), upstream-retired skips (Exp9581-Exp9589), and unmeasured conditional branches. Offload bulky historical retirement and outcome tables to hashed sidecars so primary JSON stays strictly below 10 MB (< 7 MB). No LLM, generation, gameplay, hardware, queue activation or external publication."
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
        float(os.environ.get("CARNOT_V811_CAPSTONE_DEADLINE", started + 4800)), started + 4800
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
        "20261117" if a == "20261130" else "invalid" if a == "20261117" else a
        for a in (sys.argv[1:] if argv is None else argv)
    ]
    with (
        binding(),
        patch.object(runner, "child", bounded),
        patch.dict(os.environ, CARNOT_V811_CAPSTONE_DEADLINE=str(deadline)),
    ):
        return int(_main(mapped))
