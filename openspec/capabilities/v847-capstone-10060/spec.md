# V847 capstone

## REQ-V847-CAPSTONE-1
Reconcile all fourteen tasks, from Exp10047 through Exp10060.
Check exact milestone, task ID, experiment ID, integer seed, and SHA256 receipts.
Retain missing identities as unknown producer facts.

### SCENARIO-V847-CAPSTONE-1
A missing, blocked, or disqualified upstream yields a blocked capstone.
A null remains a null. Reconciliation does not infer scientific success.

## REQ-V847-CAPSTONE-2
Authenticate V789 through V846 as 58 read-only milestones.
Pin the supplied V846 capstone and manifest hashes.
Never run historical producers or change shared code.

### SCENARIO-V847-CAPSTONE-2
Changed lineage bytes produce an authentication issue.
A changed manifest fails its pinned contract check.

## REQ-V847-CAPSTONE-3
Compute G1 through G4 with scripts/publication_gate.py --json.
Derive paper_ready from all four booleans. Emit unmet_gates.
Do not emit the retired publication count.
Keep primary JSON below 10,000,000 bytes with hashed sidecars.

### SCENARIO-V847-CAPSTONE-3
Rehashed invented claims fail replay from outside the checkout.
An oversized primary fails before publication.

## REQ-V847-CAPSTONE-4
Gate only owned code and tests that import changed modules.
Use AST import inspection. Require strict mypy and direct defining-module imports.
Require 100.0 percent owned statement coverage, with zero exclusions.
Use one verifier predicate for clean, info, warning, and critical reports.

### SCENARIO-V847-CAPSTONE-4
Clean severity -1 and info severity 0 pass.
Warning severity 1 and critical severity 2 fail.
Missing checks fail. Historical health never changes gates, scores, or verdicts.

## REQ-V847-CAPSTONE-5
Retain source-bound factorial, native cost, ARC-Challenge audit, and shifted learning summaries.
Retain 26-head parity, intended 16-benchmark N=4,580 synthesis, and Victris v48 summaries.
Freeze V848 continuation conditions. Separate intended counts from measured facts.

### SCENARIO-V847-CAPSTONE-5
Rejected producers retain diagnostic sidecars without measured efficacy claims.
Missing ARC evidence cannot establish audit, learning, or Rust parity success.
Victris needs external heldout matches within its 1000 ms reply budget.

## REQ-V847-CAPSTONE-6
Emit all required schema fields and a SHA256 reproducibility checksum.
Initialize phase timings at runner entry. Flush timestamped phase progress and subprocess heartbeats.
Stop measurement by 3300 seconds. Reserve verification and publication time.
Run bounded post-gate health for at most 180 seconds.
Record each command, failure, timeout, and full output receipt.

### SCENARIO-V847-CAPSTONE-6
The real CLI publishes fourteen outcome rows and per-unit metrics without model loads.
Cold replay authenticates hashes and rebuilds claims.
Timing stays descriptive, except external Victris reply limits and process safety bounds.
