# V848 Victris v49 Exp10063

## Scope

Extend the frozen v48 policy with four bounded CPU controls.
Use seed 10063. Load no model. Keep all existing sources unchanged.
The conductor owns ops and traceability updates.

## Requirements

### REQ-V848-VICTRIS-1: Select and certify with SCRC-I

Use calibration data only. Select a confidence threshold before risk certification.
Use a DKW selection lower bound and a uniform Hoeffding numerator upper bound.
Apply the finite grid correction from SCRC-I equations 17 through 22.
Control actionable loss per first-stage selected item. State this denominator explicitly.
Declined actions have zero actionable loss. Do not claim conditional risk among final acted items.
Reject invalid scores. Empty or failed calibration requires an uncertified legal fallback.
Use the same frozen score map for calibration and deployment.

### REQ-V848-VICTRIS-2: Control the upper loss tail

Compute empirical CVaR with exact L-statistic weights, including fractional boundary weights.
Use bounded worst-case move losses. Apply a conservative DKW confidence correction across the threshold grid.
Control actionable loss, with zero loss for abstention. Keep the structural abstention ceiling explicit.
Report tail level, risk level, sample count, sorted losses, weights, and confidence bounds.
State IID calibration assumptions. Do not claim arena tail guarantees.

### REQ-V848-VICTRIS-3: Guard reductions with TBIK

Use fixed-width leaves and a fixed binary tree across all chunk and batch boundaries.
Keep leaf indices stable. Never reduce chunks with a different association order.
Compare score bits and chosen moves. Roll back drift before move commitment.
Retain the v48 BlockLock check. Reject nonfinite values and invalid chunk geometry.
Report CPU scope. Do not claim GPU or LLM kernel equivalence.

### REQ-V848-VICTRIS-4: Monitor streams with CSA

Keep one Ville e-process per fixed threshold. Split delta across the threshold grid.
Choose bets before labels arrive. Update only released paired feedback.
Use the product factor 1 + 0.5 * (alpha - loss) on selected items.
This factor is a supermartingale under conditional unsafe-risk nulls.
Report log capital, current certification, and the Ville boundary.
Do not claim safety under arbitrary drift. State conditional null and frontier stability assumptions.
Read the current certificate before deployment. An uncertified fallback has no safety certificate.

### REQ-V848-VICTRIS-5: Track 49 generations

Authenticate Exp10049 with SHA256 fda79f9c46627f883dd38c6c86d581beb42077cdf8273a7d2b214dd0cea1ee76.
Keep all 48 archive versions and utility rows. Append v49_exp10063.
Fit synthetic Bradley-Terry strengths. Use separate seeds for calibration and future evaluation blocks.
Emit 49 per-generation rows and intervals. Label all Elo evidence as synthetic.
The external 1000 ms reply budget is the sole timing gate.
An absent arena wheel yields null, zero heldout matches, and no established arena strength.

### REQ-V848-VICTRIS-6: Qualify and publish owned work

Use gate_policy current_milestone_only_v1. Discover existing test consumers through AST imports.
Require owned tests, lint, strict types, spec links, cold replay, and 100.0% owned statement coverage.
Allow no coverage exclusions. Import helpers from defining modules.
Use one verifier predicate for clean -1, info 0, warn 1, and critical 2 reports.
Accept clean and info reports. Reject warnings, critical flags, and inconsistent reports.
Replay outside the checkout. Reject rehashed work and changed published reductions.
Run bounded historical health checks after gates. Record every reported failure and timeout.
Health must not affect readiness, gates, or verdicts. Keep primary JSON below 10 MB.
Emit all required identity, clock, provenance, coverage, gate, and controller fields.
Initialize phase timings at runner entry. Flush timestamped boundaries and subprocess heartbeats.
Stop measurement before 3300 seconds. Publish before the 4800-second process safety cap.

## Scenarios

- SCENARIO-V848-VICTRIS-1: Empty calibration abstains. Large low-loss calibration can certify the selected subset.
- SCENARIO-V848-VICTRIS-2: Fractional tail weights sum to one. Large losses raise the CVaR bound.
- SCENARIO-V848-VICTRIS-3: Cancellation scores keep identical bits across chunk sizes. Drift triggers rollback.
- SCENARIO-V848-VICTRIS-4: Safe evidence grows capital. Bad evidence reduces capital. Missing labels leave capital unchanged.
- SCENARIO-V848-VICTRIS-5: Preserve 48 authenticated generations. Append one generation with independent synthetic calibration.
- SCENARIO-V848-VICTRIS-6: Owned gates ignore health failures. Cold replay rejects altered evidence and identity.

## Sources

- https://arxiv.org/abs/2512.12844: SCRC-I, equations 17 through 22.
- https://arxiv.org/abs/2502.20285: CVaR L-statistics and conservative DKW confidence bounds.
- https://arxiv.org/abs/2511.17826: Fixed hierarchical binary-tree reduction order.
- https://arxiv.org/abs/2605.20270: Per-threshold Ville e-processes and selective deployment assumptions.

## Status

Tests and implementation follow this specification. The result artifact holds verification receipts.
