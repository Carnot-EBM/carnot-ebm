# V837 Victris v38 — Exp9915

FR-11 continuous self-learning; milestone `2026.12.837`.
Status: specified; reconciliation belongs to the conductor.

## Requirements

- REQ-VICTRIS-9915-1: Authenticate the read-only Exp9902 artifact with SHA-256
  c0a673664b8db988a6d402089219a07f7f58c870b1cfa253b8c3c4c219e8b4fc.
  Preserve all 37 generation identifiers and archived fixture utilities.
- REQ-VICTRIS-9915-2: DS-CP uses bounded covariate-proximity weights and a
  weighted calibration quantile with explicit test-point mass. Reject empty,
  nonfinite, mismatched and out-of-domain inputs. No universal shift guarantee.
- REQ-VICTRIS-9915-3: BCEA makes accept/acquire-evidence/abstain decisions.
  Acquisition spends a finite integer evidence budget and recomputes a legal
  action score using extra candidate features. Accept acquired evidence only
  against a separate post-acquisition calibration; never invent confidence.
- REQ-VICTRIS-9915-4: Confidence-weighted pooling retains unit trusted weights,
  bounds auxiliary confidence to [0,1] and caps total auxiliary mass by trusted
  mass. Zero confidence reduces exactly to trusted-only calibration.
- REQ-VICTRIS-9915-5: KAN-CL uses compact triangular support, accumulated squared
  local gradients, per-knot anchors and importance-weighted regularization.
  Released feedback alone updates the head; old protected support stays fixed.
- REQ-VICTRIS-9915-6: Compose all four controllers over real legal candidate
  turns; permit one pending feedback item; reject invalid feedback atomically.
- REQ-VICTRIS-9915-7: Compute 38-generation synthetic Conformal Elo with 703
  pair fixtures, separate seeded calibration/evaluation blocks, generation rows
  and per-fixture/per-game rows. Generation numbers never improve utilities.
- REQ-VICTRIS-9915-8: Gate only current owned code, AST-discovered consumers,
  100.0% statements with zero exclusions, lint, formatting, strict types, spec
  coverage, foreign-CWD replay, adversarial max_severity=0 and strict row lint.
  Only external 1000 ms reply timing is a performance gate. All readiness
  artifacts carry gate_policy=current_milestone_only_v1.
- REQ-VICTRIS-9915-9: Before canonical publication test exact integer experiment
  9915, task_id exp9915-victris-dscp-bcea-kancl and milestone 2026.12.837.
  Missing arena-sim yields ready=1 after passed gates, verdict_class="null",
  honest_verdict=complete_null_victris_v38_dscp_bcea_kancl and zero heldout
  matches or arena wins. Installation alone never establishes arena strength.
- REQ-VICTRIS-9915-10: Persist UTC start/end and disjoint monotonic timing spans;
  retain checksummed source/work receipts and deterministic cold replay.
  Run bounded historical and full Python health after owned checks, recording
  commands, failures, timeouts and elapsed seconds with affects_gate=false.

## Scenarios

- SCENARIO-VICTRIS-9915-1: Nearby scores outweigh distant calibration scores;
  insufficient calibration mass yields the bounded worst-case threshold.
- SCENARIO-VICTRIS-9915-2: Confident actions accept, uncertain actions acquire
  once within budget, exhausted or still uncertain actions abstain legally.
- SCENARIO-VICTRIS-9915-3: Untrusted zero-weight outliers cannot alter calibration;
  shifted local updates preserve protected anchors while free knots learn.
- SCENARIO-VICTRIS-9915-4: Rehashed work, source or aggregate tampering fails cold
  replay; missing checks fail closed; historical failures cannot change gates.

## References and limitations

DS-CP https://arxiv.org/abs/2510.05566; BCEA
https://arxiv.org/abs/2606.16667; KAN-CL https://arxiv.org/abs/2605.12306;
forgetting context https://arxiv.org/abs/2511.12828. Confidence-weighted pooling
adapts the operator-supplied Ananyan et al. UncertaiNLP 2026 lead; exact
OpenReview identifier is not supplied. These are finite controller adaptations,
not paper reproductions, trained factuality estimators or arena-strength claims.

## Verification

Owned tests precede implementation. Use E2E-018/021 custody patterns for real
foreign-CWD CLI replay and tamper rejection. The runner performs all required
owned gates, then one bounded repository-health pass before publication.
Ops/changelog/status/traceability are left to the conductor as explicitly asked.
