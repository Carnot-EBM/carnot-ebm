# V845 Victris v46: e-CRC, SLICE and configuration shift

FR-11 continuous self-learning; experiment 10021; task
`exp10021-victris-ecrc-slice-model-shift`; milestone `2026.12.845`.

## Requirements

- **REQ-VICTRIS-10021-1** Authenticate the V844 artifact with SHA-256
  `0015593e50674c5810be6131fef91a8fe34b9464d11d40d15d02284098ad7f0c`.
  Preserve its 45 archive versions and fixture utility rows verbatim. Append
  `v46_exp10021`; never modify prior implementations or shared Python modules.
- **REQ-VICTRIS-10021-2** Compare Hoeffding, empirical Bernstein and a mixture
  betting e-CRC test across fixed score thresholds and small calibration windows.
  Use only released scores, correct for threshold multiplicity, expose unresolved
  certificates and use a structural score ceiling as the safe fallback. These
  are bounded score-tail certificates under IID calibration, not arena guarantees.
- **REQ-VICTRIS-10021-3** SLICE conformalizes positive predictable scores against
  fresh simulated null scores: e=(m+1)*s_observed/sum(all m+1 scores).
  Accumulate log capital without overflow; alarm using running maximum capital.
  Freeze the score transform before observation. State conditional exchangeability
  and fresh-null assumptions; deterministic tactical diagnostics do not establish
  anytime validity against real opponents.
- **REQ-VICTRIS-10021-4** Audit identical candidate states under baseline and
  changed runtime/horizon/temperature. Report paired score displacement, empirical
  threshold coverage and degradation. Tighten the admissible risk threshold and
  suspend learning when configuration shift or the sequential alarm fires.
- **REQ-VICTRIS-10021-5** Compile feasibility into allowed transitions before
  energy descent. Never enter an infeasible state, even when it has lower energy.
  Bound transition count; reject an empty feasible set. Use no penalty surrogate
  and claim no neuromorphic hardware execution.
- **REQ-VICTRIS-10021-6** Compose all four active controllers in a deterministic
  policy. Observe outcomes only after a decision; missing outcomes never train.
  Bound calibration, penalties and traces. Measure complete reply latency and
  gate only on the external 1000 ms budget. No tighter wall-clock test assertions.
- **REQ-VICTRIS-10021-7** Fit 46-generation Bradley-Terry Conformal Elo using
  seeded synthetic pairwise outcomes and independent calibration/evaluation blocks.
  Report all 1035 pairings, intervals and actual coverage counts. Label every
  rating as offline synthetic evidence, never measured arena strength.
- **REQ-VICTRIS-10021-8** Arena simulation is optional. With no installation,
  report false installed/strength flags, zero matches, empty heldout rows and a
  qualified null verdict when owned gates pass. If installed, run a bounded local
  heldout evaluation, report actual outcomes and full decision timings, and never
  contact the live ladder. Missing/broken outcomes cannot establish strength.
- **REQ-VICTRIS-10021-9** Publish the exact identity, integer seed, SHA-256
  deterministic checksum, model-free metadata, controller summaries, rows,
  coverage and gate receipts. Readiness follows `current_milestone_only_v1`:
  nonempty completed owned checks plus all AST importing tests, 100% statement
  coverage with zero exclusions, ruff, format, strict mypy, spec check, foreign-cwd
  cold recomputation, adversarial verification and strict row lint. Missing checks
  fail. Clean (-1/exit 0) and info-only (0/exit 1) verifier reports pass; any
  warnings, criticals, malformed report or inconsistent exit status fails closed.
- **REQ-VICTRIS-10021-10** Initialize the monotonic clock at runner entry. Append
  disjoint launch/input_load/compute/owned_gates/cold_replay/artifact_gates/
  health_run/publication spans and UTC timestamps with runner identity. Emit
  flushed progress before/after phases and child-process heartbeats within 60 s.
  Stop measurement by 3300 s and publication by 4800 s. Run the full Python suite
  once after gates with a safety timeout; record every failure/timeout in a
  descriptive `health_run` with `affects_gate=false`. Publish atomically only
  after owned gates pass. Leave operational reconciliation to the conductor.

## Scenarios

- **SCENARIO-VICTRIS-10021-CERTIFICATION** Empty, tiny and adequate released
  buffers yield distinct feasibility frontiers; invalid scores fail closed.
- **SCENARIO-VICTRIS-10021-SEQUENTIAL** Equal null/observed scores conserve capital;
  repeated large scores trigger a persistent alarm; malformed inputs cannot mutate it.
- **SCENARIO-VICTRIS-10021-SHIFT** Matched-state configuration changes reduce
  empirical coverage, tighten admissibility and prevent unsafe updates.
- **SCENARIO-VICTRIS-10021-TRANSITIONS** A tempting infeasible minimum is absent
  from every compiled move and every visited state.
- **SCENARIO-VICTRIS-10021-VERIFIER** Clean and info-only reports pass; warnings,
  criticals, bad counts, malformed data, timeouts and mismatched statuses fail.
- **SCENARIO-VICTRIS-10021-REPLAY** Recompute deterministic work from authenticated
  inputs outside the checkout; reject rehashed mutations of work, identity and rows.
- **SCENARIO-VICTRIS-10021-HEALTH** Failed or timed-out historical tests never
  change readiness; a missing or failed owned gate prevents canonical publication.

## Research scope

Finite tactical adaptations of arXiv:2606.29054 (v1/v2 feasibility comparison;
v3 revised the paper), arXiv:2610.13855, arXiv:2610.28937 and arXiv:2611.25352.
No model is loaded. Simulated nulls, empirical coverage and compiled finite moves
do not establish real-game conformal validity or neuromorphic hardware results.
