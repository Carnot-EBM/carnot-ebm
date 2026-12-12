# MMLU admission, Exp10134

## Requirements

- REQ-V853-MMLU-ADM-1: Authenticate Exp10118, Exp10122, Exp10133, and Exp10124 with fixed SHA256 pins.
  Read only public evidence. Keep label_access_count=0 and evaluator_vault_unopened=true.
  Check the role seal before admission. Reject private paths and resolved private links.
- REQ-V853-MMLU-ADM-2: Admit exactly 900 unique items in sealed order.
  Require shard ranges 0:300, 300:600, and 600:900. Check token and byte alignment.
- REQ-V853-MMLU-ADM-3: Recompute all 90 retained float32 logit pairs in float64.
  Require max_abs_recompute_diff <= 1e-12. Check retained base, temperature, entropy, and rank signals.
- REQ-V853-MMLU-ADM-4: Publish hashed full, static, online, and token views.
  Keep TRAIN360, CAL240, and TEST300 roles. Use delayed STREAM360 blocks from TRAIN360 only.
  Include HalluField temperature stability, Fes logit proxies, TECP entropy, and four adjacent top-five gaps.
  Disclose zero attention-matrix probes. Do not claim paper detector performance or conformal coverage.
- REQ-V853-MMLU-ADM-5: Gate only owned code and tests found through AST imports.
  Require strict typing, lint, spec references, 100.0% owned statements, cold replay, and strict row checks.
  Use one verifier predicate. Accept clean and info reports. Reject warning and critical reports.
  Keep bounded repository health separate. Record all failures and timeouts.
- REQ-V853-MMLU-ADM-6: Publish the exact task identity and all required receipt fields.
  Use milestone 2026.12.853, task exp10134-mmlu-admission, experiment 10134, and integer seed 10134.
  Use gate_policy=current_milestone_only_v1. Keep the primary JSON below 10 MB.
  Hash code and views. Record runner-entry clocks and phase spans. Report timing without timing assertions.
  Flush each phase boundary. Keep a heartbeat during long calls. Stop measurement before 3300 seconds.

## Scenarios

- SCENARIO-V853-MMLU-ADM-1: Valid pinned public evidence passes. Changed bytes and private paths fail.
- SCENARIO-V853-MMLU-ADM-2: Exact partitions pass. Missing items, duplicates, and token or byte changes fail.
- SCENARIO-V853-MMLU-ADM-3: Independent float64 replay passes. Changed features and wrong tensor types fail.
- SCENARIO-V853-MMLU-ADM-4: All learner views preserve sealed roles. Online blocks use past blocks only.
- SCENARIO-V853-MMLU-ADM-5: All four verifier severity branches run. Health failures never change readiness.
- SCENARIO-V853-MMLU-ADM-6: Cold replay checks data and schema. Rehashed false claims fail.

## Validation

Run the owned tests with zero coverage exclusions. Run strict mypy, Ruff, and spec coverage.
Run the admission CLI with --date 20261212. Run cold replay and strict row lint.
Run the repository suite once after gates with a 300-second health cap.
The conductor updates ops and traceability after this task exits.
