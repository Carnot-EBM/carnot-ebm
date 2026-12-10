# V847 Victris v48 Exp10049

## Scope

Extend the frozen v47 policy with bounded offline controls. Do not change shared code.
The runner uses seed 10049. It loads no model and makes no arena strength claim.
The conductor owns ops and traceability updates.

## Requirements

### REQ-V847-VICTRIS-1: Stabilize risk thresholds

Use equal calibration batches and seeded bootstrap reuse. Compute independent simplex weights for RBWA-CRC.
Apply the next-batch correction. Use the stricter threshold from both methods.
Use bounded, monotone actionable loss. Reject invalid scores and mismatched acquisition rules.
An empty record must abstain. Keep incomplete batches outside calibration.
Only released labels may update calibration. Report assumptions and batch details.

### REQ-V847-VICTRIS-2: Acquire move evidence

Freeze the acquisition band and per-candidate compute budget before calibration.
Apply the same score map during calibration and deployment.
Support answer, abstain, and acquire-evidence actions. Record each evidence call and its cost.
Use tactical features as proxies. Do not claim exchangeability for arena trajectories.
Keep legal fallback moves when certification remains unresolved.

### REQ-V847-VICTRIS-3: Guard speculative moves

Replay score reductions with fixed width and fixed order before commitment.
Detect numerical drift and changed move selection. Commit the replayed move after rollback.
Reject invalid geometry and nonfinite values. Keep calibration state unchanged until label release.
Report this as a CPU move guard. Do not claim GPU or LLM determinism.

### REQ-V847-VICTRIS-4: Track 48 generations

Authenticate Exp10035 with SHA256 00489fc42b6a9d56c0438ec83672827dab2b9052f9c0936c7207536559924aaf.
Keep all 47 archive entries and utility rows. Append v48_exp10049.
Fit synthetic Bradley-Terry strengths. Calibrate independent future blocks with separate random seeds.
Emit 48 rows, intervals, match records, and scope limits. Flush progress during the generation loop.
Use only the external 1000 ms reply budget as a timing gate.

### REQ-V847-VICTRIS-5: Qualify owned work

Use gate_policy current_milestone_only_v1. Inspect AST imports to find direct test consumers.
Require owned tests, lint, strict types, spec links, and 100.0% owned statement coverage.
Use zero coverage exclusions. Import helpers from their defining modules.
Use one verifier predicate for clean, info, warning, and critical reports.
Accept clean and info reports. Reject warning, critical, malformed, and inconsistent reports.
Cold replay must run outside the checkout. Reject rehashed work and reduction changes.
Run bounded historical health checks after gates. Record all failures and timeouts.
Health results must not affect readiness. An absent arena wheel yields null and zero heldout matches.
Initialize phase timings at runner entry. Emit required identity, clocks, checksum, and controller summaries.
Flush timestamped phase boundaries and subprocess heartbeats. Publish the result atomically.

## Scenarios

- SCENARIO-V847-VICTRIS-1: Empty calibration abstains; released low losses permit a lower threshold.
- SCENARIO-V847-VICTRIS-2: Borderline moves acquire within budget; other moves answer or abstain directly.
- SCENARIO-V847-VICTRIS-3: Changed reductions roll back before commitment; stable reductions commit unchanged.
- SCENARIO-V847-VICTRIS-4: The archive contains 48 distinct generations and independent synthetic calibration blocks.
- SCENARIO-V847-VICTRIS-5: Owned gates pass despite historical failures; cold replay rejects changed published values.

## References

- https://arxiv.org/abs/2509.23007: BB-CRC and RBWA-CRC, algorithms 4.1 and 4.2.
- https://arxiv.org/abs/2509.23002: Bootstrap uncertainty calibration context.
- https://arxiv.org/abs/2606.16667: Fixed acquisition map before calibration.
- https://arxiv.org/abs/2601.17768: Verified speculation with rollback.
- https://arxiv.org/abs/2611.06977: Fixed batch geometry.

## Implementation status

Implemented in the V847 module and runner. Tests cover all five requirements.
The result artifact records owned coverage, gate receipts, cold replay, and bounded health checks.
