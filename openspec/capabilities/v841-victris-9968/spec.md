# V841 Victris v42 counterfactual calibration and energy arbitration

Milestone: `2026.12.841`. Experiment: `9968`.
Task: `exp9968-victris-counterfactual-cgm-ebr`.

## Requirements

- **REQ-VICTRIS-9968-1**: Authenticate the frozen V840 archive with SHA-256
  `122811ca5a072dd0f4485e4246c7a254557f4350b784c4854c0c554215591da1`.
  Preserve all 41 generation names and utilities. Append `v42_exp9968`.
- **REQ-VICTRIS-9968-2**: Maintain deterministic IPW and doubly robust online
  threshold recursions. Use logged selection probabilities, positive overlap,
  and predictions made before feedback. Never substitute missing labels with zero.
  Test unbiased finite-law expectations and the outcome-model robustness case.
- **REQ-VICTRIS-9968-3**: Compute CGM as the difference between original-minus-
  contrastive scores for two candidates. Use its sign to arbitrate grounded
  tactical evidence against a blind prior. Retain both controls and fallback.
- **REQ-VICTRIS-9968-4**: Separate an online learned quality ensemble mean and
  spread from analytical hazard penalties. Refine a scalar quadratic energy
  until its gradient norm is small, with a finite iteration cap. Record stopping
  reason and energy trajectory. These are tactical adaptations, not paper models.
- **REQ-VICTRIS-9968-5**: Return only legal Victris turns. Release feedback after
  selection. Enforce the external 1000 ms reply budget on every decision.
  All other wall-clock values are measurements; process safety limits remain.
- **REQ-VICTRIS-9968-6**: Fit 42 synthetic Bradley-Terry generations using frozen
  utilities. Calibrate future block intervals with independent calibration and
  evaluation streams. Publish one row per generation without asserting arena gains.
- **REQ-VICTRIS-9968-7**: Apply `current_milestone_only_v1` to every readiness
  score. Gate on owned tests plus AST-discovered test importers, complete owned
  statement coverage, lint, format, strict mypy with direct defining imports,
  spec coverage, cold replay, adversarial verification and strict row lint.
  Missing checks fail. A verifier passes iff it loaded, did not time out, has
  max severity <=0, zero warnings and criticals, only info flags, and exit 0 or 1.
- **REQ-VICTRIS-9968-8**: Publish exact task identity, target model provenance,
  `MODEL_SPECS=[]`, `inference_substrate_class=no_model_load`, all controller
  summaries, rows, coverage, checks, runner identity and append-only monotonic
  runner-entry phase clocks. Cold replay rejects altered work and reductions.
- **REQ-VICTRIS-9968-9**: Run bounded repository health only after all gates.
  Record every failure and timeout in `health_run`; health never changes readiness.
  Use at most 600 seconds total. Offline qualification has `verdict_class=null`,
  `arena_strength_established=false`, and `heldout_matches_played=0`, even when
  an optional arena wheel is present but no matches were played.

## Scenarios

- **SCENARIO-VICTRIS-9968-1**: Missing propensity, invalid feedback, invalid
  finite values and out-of-order release fail closed without learner updates.
- **SCENARIO-VICTRIS-9968-2**: Clean -1 and info-only 0 verifier reports pass;
  warning 1 and critical 2 reports fail, including inconsistent count fields.
- **SCENARIO-VICTRIS-9968-3**: Real CLI cold replay works outside the checkout;
  altered rows, provenance, source hashes or checksums fail.
- **SCENARIO-VICTRIS-9968-4**: Failed owned checks disqualify; failed historical
  tests leave the offline null qualification unchanged.

## Research scope

The IPW/DR recursions assume known logging probabilities and no hidden selection
confounding. Bounded thresholds are an engineering adaptation without transferred
coverage guarantees. CGM uses tactical scores, without visual or language labels.
The quality ensemble consists of three small online linear scorers. The EBR
controller uses an analytical quadratic, without neural inference or model loading.
Elo intervals describe IID synthetic future blocks, without external matches.

References: [IPW/DR-OCP](https://arxiv.org/abs/2609.30811),
[CONCOR](https://arxiv.org/abs/2611.30460),
[Distributional EBM](https://arxiv.org/abs/2605.18871),
[EBR](https://arxiv.org/abs/2611.08977).

Implementation status: implemented with owned tests; qualification receipts are
recorded in the experiment artifact. Ops and traceability reconciliation belongs
to the conductor, per the operator's task instruction.
