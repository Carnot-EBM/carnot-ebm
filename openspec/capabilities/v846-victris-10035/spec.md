# V846 Victris fuzzy e-values, CARE and budgeted verification

FR-11; milestone `2026.12.846`; experiment `10035`;
task `exp10035-victris-ebh-care-bandit-shift`; version `v47_exp10035`.

- **REQ-VICTRIS-10035-1** Authenticate the read-only V845 Exp10021 artifact with
  SHA-256 `ba693d0c5d897f6759ba3f7684d6dab557520f7633dc00d4d804e731c24e0078`.
  Preserve its 46 utility histories. Never change shared or V845 Python files.
- **REQ-VICTRIS-10035-2** Normalize a fixed, positive continuous score over an
  exchangeable pool to produce conformal e-values without rank plateaus.
  Use fuzzy exclusion `min(1, alpha * e)` and predictable scoring parameters.
  Conditional validity needs fresh conditionally exchangeable null samples.
  Synthetic tactical nulls do not establish that assumption in real games.
- **REQ-VICTRIS-10035-3** Audit candidate moves using e-GAI e-LORD risk-aversion
  investing. Set the next level from past wealth and discoveries only.
  Debit `alpha_t / (R_previous + 1)` and never mint risk wealth on discovery.
  Report spending, levels and rejected unsafe-null hypotheses separately.
- **REQ-VICTRIS-10035-4** Track separate false-accept and critical-omission
  bounded losses. Use simultaneous, time-uniform Hoeffding upper bounds over
  released calibration pairs. Require both budgets for certification. Missing
  labels never train. Unknown critical attributes cause review and abstention.
  This is a conservative CARE-inspired dual-risk adaptation, not medical CARE.
- **REQ-VICTRIS-10035-5** Allocate candidate/attribute checks using observed
  rewards, exploration, uncertainty and heterogeneous cheap/deep costs.
  Reject unaffordable work before calling a verifier. Unchecked attributes stay
  unknown. Certification requires all attribute lower bounds above threshold.
  Track actual wall time separately from deterministic planning cost units.
- **REQ-VICTRIS-10035-6** Extend the read-only v46 tactical energy and feasibility
  guard with all four new controls. Rank only generated legal candidates.
  Keep a legal conservative fallback and distinguish it from certification.
  Learn only after outcomes are released. Retain deterministic decision traces.
- **REQ-VICTRIS-10035-7** Fit 47-generation Bradley-Terry Conformal Elo from the
  preserved utility archive and current deterministic tactical fixtures.
  Separate seeded training, calibration and evaluation draws. These synthetic
  self-play matches do not establish arena strength or true Elo improvement.
- **REQ-VICTRIS-10035-8** Optional arena-sim games are heldout, never train,
  and count only when complete. Without its wheel, report zero played matches,
  `arena_strength_established=false` and `verdict_class="null"` when qualified.
  Only the external 1000 ms reply budget is a latency gate. Tick timings are
  descriptive. Tests must not impose internal latency thresholds.
- **REQ-VICTRIS-10035-9** Readiness uses completed current owned checks and all
  AST-discovered test importers. Require 100.0% owned statement coverage with
  zero excluded statements, ruff, format, strict mypy, spec coverage, outside
  checkout cold replay, adversarial verification and strict row lint. The
  unified verifier predicate accepts clean and info-only exit 0/1 receipts;
  warnings, critical findings, malformed reports and timeouts fail closed.
- **REQ-VICTRIS-10035-10** Publish exact identity, seed, SHA-256 work checksum,
  provenance, required controller summaries, rows and check receipts. Use
  `gate_policy=current_milestone_only_v1`. Start the phase clock at runner
  entry. Append disjoint monotonic spans for launch, input_load, compute,
  owned_gates, cold_replay, artifact_gates, health_run and publication.
  Bound measurement at 3300 s and total execution at 4800 s. Run bounded
  repository health after all owned gates, including the full Python command.
  Record failures and timeouts with `affects_gate=false`. Publish atomically
  only after all gates pass. Cold replay must reject rehashed tampering.

## Scenarios

- **SCENARIO-VICTRIS-10035-1** Small score changes within one discrete rank bin
  change fuzzy e-values; averaging over every exchangeable index gives one.
- **SCENARIO-VICTRIS-10035-2** A discovery changes future investment levels but
  never increases remaining risk wealth; invalid inputs leave state unchanged.
- **SCENARIO-VICTRIS-10035-3** Either risk budget alone can block certification.
  Missing feedback and heldout outcomes cannot enter calibration.
- **SCENARIO-VICTRIS-10035-4** Cheap/deep checks execute within planning budget;
  skipped critical checks remain unknown and cannot certify a move.
- **SCENARIO-VICTRIS-10035-5** Clean and info-only verifier reports pass; warning
  and critical reports fail. Every identity field has an owned assertion.
- **SCENARIO-VICTRIS-10035-6** Cold replay recomputes deterministic work and
  rejects changed source, identity, summaries or rows despite a fresh checksum.
- **SCENARIO-VICTRIS-10035-7** Historical failures/timeouts do not change current
  readiness. Clock spans reconcile with total runner wall time.

## Sources and scope

- https://arxiv.org/abs/2509.13130 (fuzzy prediction sets and e-values).
- https://arxiv.org/abs/2506.01452 (e-GAI; first posted 2025, not 2026).
- https://arxiv.org/abs/2606.08969 (CARE; distinct omission and false-accept risks).
- https://arxiv.org/abs/2609.34322 (budgeted multi-attribute verification).

The implementation is model-free offline research. Tactical verifier scores
are proxies, not an oracle. No medical, arena-strength or live-model claim follows.
