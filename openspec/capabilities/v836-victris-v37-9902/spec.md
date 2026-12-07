# V836 Victris v37 / Exp9902

Status: specified; offline qualification only.

## Requirements

- REQ-VICTRIS-9902-1: Authenticate the read-only Exp9889 artifact by SHA256
  b430a2da164acc0d39adb3ed95c5e09d0da091dc4f028c852e15003925b0ea57;
  preserve all 36 archived versions and utility rows and append v37_exp9902.
- REQ-VICTRIS-9902-2: Calibrate maxima of sub-move risk scores with an add-one
  split-conformal quantile; reject invalid scores and expose isolated spikes.
  Marginal coverage requires exchangeable whole calibration/test turns.
- REQ-VICTRIS-9902-3: Enforce predictable alpha/[t(t+1)] streaming risk-score
  spending and a bounded-loss Hoeffding e-process with a latched Ville alarm.
  The spending envelope holds for every prefix; statistical alarm validity
  assumes conditional mean loss <= alpha. Surrogate risks are not factuality
  probabilities and no arbitrary-shift error guarantee is claimed.
- REQ-VICTRIS-9902-4: Use turn-averaged rewards and pre-normalization inverse
  turn-count advantage scaling, including sparse rewards and equal groups.
  This is an offline SOPO adaptation without a teacher or language model.
- REQ-VICTRIS-9902-5: Apply compact piecewise-linear spline-head updates,
  importance regularization and frozen coefficients supporting old anchors.
  Verify anchor retention during localized shifted-domain updates; this is
  a finite KAC-inspired guard, not a full continual-classification replication.
- REQ-VICTRIS-9902-6: Produce legal feedback-ordered decisions and 37-generation
  synthetic Bradley-Terry self-play with independently seeded conformal
  calibration and evaluation blocks. Record exactly 37 rows/per_unit_rows.
- REQ-VICTRIS-9902-7: Gate only current owned checks, all AST-discovered test
  consumers, 100.0% owned statements with zero exclusions, immutable sources,
  and the external 1000 ms reply budget. No internal latency assertions.
  Run ruff, format, strict mypy, spec coverage, outside-checkout cold replay,
  adversarial verification (normalized max_severity=0), strict row lint.
- REQ-VICTRIS-9902-8: Publish exact integer experiment_id=9902,
  task_id=exp9902-victris-span-foretoken-sopo, milestone=2026.12.836,
  gate_policy=current_milestone_only_v1 and all requested provenance fields.
  Without authenticated external matches heldout_matches_played=0 and
  verdict_class="null" even if an owned check fails; successful offline gates
  yield ready_score=1 and complete_null_victris_v37_span_foretoken_sopo.
- REQ-VICTRIS-9902-9: Persist UTC task start/end and disjoint monotonic phases.
  Run a time-limited full Python health suite after gating; retain commands,
  failures, timeouts and wall time with affects_gate=false. Recompute frozen
  work and reductions on cold replay and reject source or aggregate drift.

## Scenarios

- SCENARIO-VICTRIS-9902-1: A single high-risk span exceeds a benign turn mean;
  finite calibration overflow abstains, invalid/nonfinite input fails closed.
- SCENARIO-VICTRIS-9902-2: Accepted risks respect every prefix, rejection spends
  no risk, repeated bad losses trigger and latch the stream alarm.
- SCENARIO-VICTRIS-9902-3: Sparse/constant/long trajectories produce finite
  advantages; shifted spline updates leave old anchors unchanged.
- SCENARIO-VICTRIS-9902-4: Missing gates/coverage/importers/source receipts
  disqualify readiness; historical failures never change it. Cold replay
  rejects edited sources, work and rehashed reductions from a foreign CWD.

## References and scope

TokenHD https://arxiv.org/abs/2605.12384 and Beyond Document Grounding
https://arxiv.org/abs/2607.00895 motivate span scoring, not a conformal theorem.
CSA https://arxiv.org/abs/2605.20270 motivates streamed monitoring; the supplied
FORETOKEN identifier lacks a verified primary citation. SOPO
https://arxiv.org/abs/2610.32212 motivates turn scaling. KAC
https://arxiv.org/abs/2503.21076 motivates a localized continual head; our
piecewise-linear spline/importance guard is an operator-requested adaptation.
No model loads, token generation or external arena evaluation are performed.

## Verification

Owned unit tests include exact artifact identity before publication. CLI cold
replay follows the custody pattern in ops/e2e-test-plan.md E2E-018/021.
The runner records all owned gate receipts, zero-exclusion statement coverage,
and a separate bounded repository-health receipt. Ops and BMAD reconciliation
is delegated to the conductor per the operator instruction.
