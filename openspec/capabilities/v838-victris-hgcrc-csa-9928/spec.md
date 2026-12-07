# V838 Victris v39 continuous self-learning

Status: specified before tests and implementation. FR-11 controller qualification.

## Requirements

- REQ-VICTRIS-9928-1: Authenticate Exp9915 with SHA256
  `56d978a4cc0a160980ff34de694c319ee9c3f5fa9fdda427044f03b62fc7b864`.
  Preserve all pre-existing modules, tests, and reconciliation documents.
- REQ-VICTRIS-9928-2: Calibrate fixed score thresholds over root, board, and
  board/phase nodes. Use simultaneous Hoeffding bounds with a union correction
  over nodes and thresholds. Require every applicable node to certify the risk
  budget. Reject unknown groups and invalid bounded observations.
- REQ-VICTRIS-9928-3: Maintain log e-processes for each predictable selection
  threshold. Certify against the conditional unsafe-risk null. Monitor the
  conditional safe-risk null for drift with a latched Ville alarm. Return the
  largest certified threshold that has no alarm. Abstention adds no evidence.
- REQ-VICTRIS-9928-4: Diagnose configuration shift with one-sided empirical CDF
  discrepancy, a plug-in coverage lower bound, and a DKW-adjusted lower bound.
  A changed policy configuration blocks admission pending fresh calibration.
- REQ-VICTRIS-9928-5: Monitor symmetric policy/context KL and temporal bipartite
  joint-distribution KL. Reject invalid probability vectors. Flag drift spikes.
  This finite surrogate is not a semantic faithfulness or physical heat claim.
- REQ-VICTRIS-9928-6: Compose the four controllers around the read-only v38
  legal-turn policy. Apply released feedback once and in order. Return a legal
  fallback when admission is refused. Fallback is never certified acceptance.
- REQ-VICTRIS-9928-7: Evaluate 39 generations using authenticated historical
  fixture utilities and newly measured legal v39 ticks. Emit at least 912
  per-game fixture rows, 39 generation rows, and split-calibrated synthetic
  Bradley-Terry Elo intervals using separate calibration/evaluation seeds.
  Synthetic evidence establishes no external arena strength.
- REQ-VICTRIS-9928-8: Current-code checks alone determine readiness. Require
  all owned tests and AST importers, 100.0 percent statements with zero
  exclusions, ruff, formatting, strict mypy, spec coverage, outside-checkout
  replay, adversarial max_severity zero, and strict verdict-row lint.
  The external 1000 ms reply budget is the sole timing gate.
- REQ-VICTRIS-9928-9: Record runner-entry monotonic timing with append-only,
  disjoint measured phase spans. Emit progress around each phase and subprocess.
  Bound measurement to 3300 seconds and the whole run to 4800 seconds.
  Run the complete Python suite once with a process safety timeout after gates.
  Record every observed failure and timeout in health_run, affects_gate=false.
- REQ-VICTRIS-9928-10: Publish exact integer experiment_id=9928,
  task_id=exp9928-victris-hgcrc-csa-cfgshift, milestone=2026.12.838,
  gate_policy=current_milestone_only_v1 and all operator-required fields.
  No external heldout matches means verdict_class="null", heldout count zero,
  arena_strength_established=false, and readiness one only when owned gates pass.
  Installation of arena-sim alone never establishes external strength.

## Scenarios

- SCENARIO-VICTRIS-9928-1: A safe root cannot conceal an unsafe board/phase.
- SCENARIO-VICTRIS-9928-2: Safe feedback certifies; an unsafe stream latches an
  alarm; skipped feedback cannot inflate either e-process.
- SCENARIO-VICTRIS-9928-3: Configuration shift and entropy spikes refuse
  admission while retaining a legal fallback and released-feedback updates.
- SCENARIO-VICTRIS-9928-4: Mutated identity, source, work, or aggregate rows
  fail cold replay. Missing checks fail readiness. Health failures do not.

## Method and limitations

Sources: https://arxiv.org/abs/2607.24562,
https://arxiv.org/abs/2605.20270, https://arxiv.org/abs/2608.01460,
https://arxiv.org/abs/2512.05156. The source abstracts were checked on 2026-12-07.
These are conservative finite-controller adaptations, not full reproductions.
HG bounds need fixed thresholds, independent bounded calibration samples and
stable group-conditional risk. CSA needs predictable selection and the stated
conditional mean null; historical certification cannot guarantee arbitrary
future shifts. DKW bounds need independent samples within each configuration.
Synthetic calibration and feedback are not verified external game outcomes.
Elo intervals cover future IID synthetic blocks marginally, not arena strength.
