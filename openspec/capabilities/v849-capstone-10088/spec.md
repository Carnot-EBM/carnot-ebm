# V849 capstone reconciliation

The capstone runs without an upstream gate. It loads no model.

## REQ-V849-CAPSTONE-1
Reconcile all fourteen slots from Exp10075 through Exp10088. Preserve source nulls.
If an upstream outcome is missing, blocked, or disqualified, emit blocked, never partial.
Record each exact upstream blocker in gate_check_summary. Do not use upstream results as local code gates.

## REQ-V849-CAPSTONE-2
Authenticate producer bytes and exact experiment, task, milestone, policy, and integer seed identities.
Preserve V789 through V848 as sixty read-only lineage entries. Do not edit shared modules.
Reject manifest drift. Keep identity_issues explicit. Require a sha256 reproducibility checksum.

## REQ-V849-CAPSTONE-3
Keep primary JSON strictly below 10,000,000 bytes. Store large tables in hashed sidecars.
Cold replay must work outside the checkout. Reject changed bytes and rehashed invented claims.

## REQ-V849-CAPSTONE-4
Use current_milestone_only_v1. Gate owned code and AST-discovered direct importers only.
Require tests, lint, strict mypy, spec references, 100.0 percent owned statements without exclusions,
cold replay, adversarial verification, and strict row consistency. No check means failure.
Accept clean and info-only verifier reports. Reject warning and critical reports.
Invoke publication_gate.py --json. Derive g1 through g4 and paper_ready from its stable booleans.
Do not emit publication_blocker_count. Keep health results and timing outside readiness decisions.

## REQ-V849-CAPSTONE-5
Retain runtime, ARC-Challenge parity closure, RAGTruth Data2txt span and severity results,
seventeen-benchmark synthesis, and Victris v50. Separate qualification from scientific efficacy.
Freeze V850 work on native Zero-Shift C2 complete-service cost for RAGTruth Data2txt.
Require 27-head and 3-token-head pure-Rust parity with zero unsafe blocks.
Preserve empty acceptance, multiplicity controls, dependent cohorts, and unknown pretraining exposure.

## REQ-V849-CAPSTONE-6
Emit flushed timestamped phase progress, child heartbeats, and before/after child receipts.
Record disjoint monotonic phase timings, task timestamps, clock receipt, runner identity,
no_model_load, empty MODEL_SPECS, zero generated tokens, and verifier_is_oracle=false.
Run bounded repository health after gates, with a total limit of 300 seconds or less.
Publish results/experiment_10088_v849_capstone.json for date 20261211.

## Scenarios
- SCENARIO-V849-CAPSTONE-1: All fourteen exact identities survive reconciliation; source nulls stay null.
- SCENARIO-V849-CAPSTONE-2: Identity, producer hash, manifest, or lineage drift stays explicit and fails closed.
- SCENARIO-V849-CAPSTONE-3: Oversized primary fails; external cold replay rejects rehashed false claims.
- SCENARIO-V849-CAPSTONE-4: Owned failures fail readiness; four severity cases use one verifier predicate.
- SCENARIO-V849-CAPSTONE-5: Rejected science stays diagnostic; V850 boundaries do not infer efficacy.
- SCENARIO-V849-CAPSTONE-6: Child timeout receipts, health isolation, progress, and clock survive publication.
