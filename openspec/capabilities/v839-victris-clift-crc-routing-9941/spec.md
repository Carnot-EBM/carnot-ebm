# Victris v40: CLIFT, CRC routing and polynomial calibration

## Scope
FR-11 offline continuous learning qualification. Frozen v39 modules, runner,
tests and Exp9928 remain read-only. These are finite-score adaptations of the
papers, without language-model verification or claims of external arena gain.

## Requirements
- REQ-VICTRIS-9941-1: Authenticate Exp9928 bytes against SHA-256
  86f2a2b6c2f804f4e977b31fbcec9a784520966c99e05bf4c4f723f05955027d;
  validate its 39-generation archive before adding v40_exp9941.
- REQ-VICTRIS-9941-2: CLIFT certifies domain/question signals using polarity-aware
  split-conformal disagreement and signed lift. Wrong polarity, neutral signals,
  unsupported domains and uninformative questions contribute zero trust.
  Composed rewards never reduce released baseline feedback.
- REQ-VICTRIS-9941-3: A nested CRC loss family calibrates cheap-search acceptance
  with the finite-sample worst-case test-point correction. Uncertified scores
  route to deep legal-candidate search. Risk is marginal cheap-acceptance loss,
  not conditional accepted risk or guaranteed safety of the deep tier.
- REQ-VICTRIS-9941-4: Sequential two-way filtration produces nested contiguous
  error-location sets. Its threshold is calibrated on labelled trajectories,
  never on a test trajectory's hidden decisive-error label. Coverage requires
  exchangeable calibration/test trajectories and a fixed scoring rule.
- REQ-VICTRIS-9941-5: A finite-degree polynomial KAN fits bounded energy scores
  deterministically, computes exact raw moments under independent uniform
  inputs by binomial recursion, and updates only after released feedback.
  Clipped predictions do not inherit the raw polynomial moment identity.
- REQ-VICTRIS-9941-6: Integrated legal policy routes before deep scoring and
  records CLIFT, CRC, attribution and polynomial evidence. Pending predictions
  cannot be overwritten. Invalid feedback cannot mutate learning state.
- REQ-VICTRIS-9941-7: Forty-generation Conformal Elo uses authenticated historical
  utilities, 780 synthetic Bradley-Terry pairs and separate calibration/evaluation
  seeds. Generation numbers add no strength. Intervals concern future synthetic
  blocks under IID assumptions and do not certify arena ratings.
- REQ-VICTRIS-9941-8: All completed owned checks, every existing importer, exact
  100.0 percent statement coverage with zero exclusions, and only the external
  1000 ms reply budget determine readiness under current_milestone_only_v1.
  Missing checks fail. Health failures and measured internal latency never gate.
- REQ-VICTRIS-9941-9: Before canonical publication verify exact integer experiment
  9941, task exp9941-victris-clift-crc-routing, milestone 2026.12.839, strict mypy,
  lint/format/spec coverage, outside-checkout replay, adversarial exit zero with
  flagged_count zero and every max_severity <= 0, and strict verdict row lint.
- REQ-VICTRIS-9941-10: Runner-entry monotonic clock creates append-only disjoint
  measured spans; measurement stops by 3300 s and all work by 4800 s. Run bounded
  historical and full Python health after gates and retain failures/timeouts/logs
  with affects_gate=false. Publish an honest null if no external matches ran,
  ready=1 only after all owned checks, heldout_matches_played=0 and no arena claim.

## Scenarios
- SCENARIO-VICTRIS-9941-1: Positive/negative/neutral/mistagged CLIFT questions,
  unobserved domains and contradictory calibration preserve conservative trust.
- SCENARIO-VICTRIS-9941-2: Safe calibration routes cheap; unsafe or scarce
  calibration routes deep; candidate search remains legal and feedback-delayed.
- SCENARIO-VICTRIS-9941-3: Filtration contains the known decisive step on calibrated
  fixtures, nests as threshold grows, handles ties and refuses malformed traces.
- SCENARIO-VICTRIS-9941-4: Exact polynomial fit/moments and deterministic Elo replay;
  source, identity, row or checksum tampering fails cold replay.
- SCENARIO-VICTRIS-9941-5: A clean adversarial max_severity=-1 passes; nonzero exit,
  any flag, malformed JSON, missing reports or positive severity fails.

## Method provenance and limits
- https://arxiv.org/abs/2610.06829 (CLIFT): fixed domain/question split-conformal
  certifier adaptation, without web URL hierarchy, ACI or model self-questions.
- https://openreview.net/forum?id=lLR61sHcS5 (CRC routing): two search tiers,
  without supervised contrastive encoder training; OpenReview PDF was accessible
  through indexed text, while direct retrieval encountered a browser challenge.
- https://arxiv.org/abs/2605.06788: two-way sequential filtration on finite scores.
- https://arxiv.org/abs/2610.29909: degree-two polynomial outer KAN with squared
  coordinate leaves; exact moments only for the disclosed product input law.

## Verification
Owned unit tests and real runner CLI cover this capability; E2E-018/021 remain
bounded repository-health regressions. Ops/traceability reconciliation is owned
by the conductor after this task, as explicitly directed by the operator.
