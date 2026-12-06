# Victris v35: transferred calibration and bounded online search

Status: implemented; qualification is recorded by Exp9876.
Scope: FR-11, finite offline adaptations; no neural training or arena strength claim.

## REQ-VICTRIS-9876-CCT
Fit an additive source-to-target predictor transport from unlabeled paired
observations only. Apply the frozen transport to independent labeled source
calibration predictions, retaining source labels, and compute the corrected-rank
split-conformal residual threshold. Reject empty, nonfinite and unbounded inputs.
Use the bounded score maximum when the corrected rank exceeds calibration size.
Transfer validity requires label preservation and correct transport; arbitrary
opponent shift has no distribution-free guarantee. Never use target outcomes to
fit the transport. This is a finite additive specialization of CCT, not Doula.

### SCENARIO-VICTRIS-9876-CCT
Hand-check additive transport, identity transfer, small-sample correction,
invalid inputs, and independent shifted evaluation with preserved labels.

## REQ-VICTRIS-9876-THINKING
Control search using an upper stop-and-accept confidence threshold and a lower
preemptive halt threshold that rises with consumed compute. Enforce a finite
step budget, preserving a legal fallback. Select threshold pairs on a separate
labeled validation set using simultaneous Hoeffding upper bounds for incorrect
acceptance and premature halt, minimizing empirical steps among feasible pairs.
Fail closed to budget-only search when no threshold pair qualifies. Finite-grid
IID validation guarantees do not extend to arbitrary adaptive arena shifts.

### SCENARIO-VICTRIS-9876-THINKING
Exercise accept, hopeless halt, continue, exhausted budget, feasible calibration,
infeasible calibration and all input guards. No internal latency assertions.

## REQ-VICTRIS-9876-ORCA
Score with prior fast weights, then update a finite logistic probe with the Brier
gradient only after feedback release. Keep a bounded rolling residual calibration
window and expose a corrected-rank lower confidence bound. Permit only one pending
decision; reject premature, duplicate and invalid feedback. Report this online
finite probe as an ORCA-inspired adaptation without a learned outer meta-loop or
unconditional coverage guarantee under drift.

## REQ-VICTRIS-9876-CSPO
Use the geometric mean sequence likelihood ratio, with finite log-ratio guards.
Compute outward-rounded empirical tail quantiles from prior released sequences,
anchor the interval at one, and expand for measured drift and prior tail risk.
Clip the whole sequence score before selecting a legal action; record unclipped
and clipped values. Update rolling statistics after feedback. Report marginal
tail diagnostics, not conditional guarantees or neural policy optimization.

## REQ-VICTRIS-9876-ARCHIVE
Authenticate Exp9863 SHA256
`baf1cbe15e9bf2304ddc438f2466f1a483e66bccebe50212cd6587e5dce02009`.
Preserve v1..v34 names and utility rows, append v35_exp9876, and fit all 595
synthetic Bradley-Terry pairs. Use disjoint seeded calibration and evaluation
blocks with corrected-rank conformal intervals. Synthetic Elo is not arena Elo.
Integrate all four controllers in a legal policy retaining the frozen v34 base.

## REQ-VICTRIS-9876-QUALIFY
Before canonical publication, run owned pytest and all AST-discovered test
consumers, require 100.0% statements in both new implementation files with zero
exclusions, ruff check/format, strict mypy, spec coverage, outside-checkout cold
CLI replay, adversarial verifier max_severity zero and strict verdict-row lint.
Missing checks fail readiness. Only the external 1000 ms reply budget gates
timing. Hash source and deterministic work; reject source, sidecar, work and
aggregate tampering. Explicitly test milestone 2026.12.834, exact task_id
exp9876-victris-cct-conformal-thinking-orca, and integer experiment_id 9876.
Check local arena_sim honestly. With no heldout matches verdict_class is the
string null, matches are zero, and successful offline readiness is one.
Use gate_policy=current_milestone_only_v1 in every scored artifact. After owned
gates, run a bounded historical health shard and `.venv/bin/pytest tests/python -q`;
record commands, failures, timeouts and elapsed time with affects_gate=false.
Publish all requested schema fields and authenticated receipts. Print flushed
phase boundaries and subprocess heartbeats. Preserve old modules and conductor;
the conductor owns ops and traceability reconciliation.

### SCENARIO-VICTRIS-9876-QUALIFY
Reject missing or failed checks, coverage gaps, excluded code, untested consumers,
malformed history and tampering. Verify health failures do not alter readiness.
Exercise real fresh-process replay with E2E-018/021 source custody principles.

## References
- https://arxiv.org/html/2609.10737v1 (finite additive transport specialization).
- https://arxiv.org/html/2602.03814v2 (finite threshold grid and risk bounds).
- https://arxiv.org/html/2604.01170v2 (Brier fast-weight inner loop).
- https://arxiv.org/abs/2610.25092 (CSPO; OpenReview 2026 descriptor supplied).
