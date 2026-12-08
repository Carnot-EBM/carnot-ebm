# Victris v41: monotone prediction and guarded feedback

Status: specified; qualification evidence is recorded by Exp9953.
Scope: FR-11 finite offline controller adaptation. No external strength claim.

## Requirements

- **REQ-VICTRIS-9953-1** Authenticate Exp9941 with SHA-256
  `071aef488eb1d468e24c7bd0527087cafb87a09425ea94a80f77519df885fff3`.
  Preserve its 40 generations and append only `v41_exp9953`.
- **REQ-VICTRIS-9953-2** Predict before feedback at alpha 0.10, 0.20 and 0.40.
  Apply projected online quantile updates with a positive threshold separation.
  Sets use a common score and remain nested for every possible score.
  Strict threshold order does not imply proper inclusion on every finite pool.
- **REQ-VICTRIS-9953-3** Reject untrusted or missing feedback without learning.
  Correct accepted binary feedback using a declared invertible flip channel.
  Do not clip its unbiased corrected indicator. Unknown corruption has no guarantee.
- **REQ-VICTRIS-9953-4** Diagnose score stability under legal candidate reorderings
  and untrusted text changes. Align actions by content, not list position.
  Include a deliberately unstable score control. This is not natural-language UQ.
- **REQ-VICTRIS-9953-5** Adapt a threshold through differentiable sigmoid products
  over each node and its unique ancestors in a directed acyclic claim graph.
  Hard acceptance must retain all ancestors. Learn only from released labels.
  This is a tactical surrogate, not a semantic factuality guarantee.
- **REQ-VICTRIS-9953-6** Integrate all four mechanisms into legal turn selection.
  Rejected feedback leaves every learned controller unchanged.
  Only the external 1000 ms reply budget is a timing gate.
- **REQ-VICTRIS-9953-7** Fit 41-generation Bradley-Terry synthetic Elo from frozen
  fixture utilities, with independent calibration and evaluation blocks.
  Generation number must never add utility or assert arena strength.
- **REQ-VICTRIS-9953-8** Require completed owned pytest, 100.0 percent statement
  coverage with zero exclusions, AST importer checks, ruff, format, strict mypy,
  spec coverage, outside-checkout replay, unified verifier and strict row lint.
  Gates depend only on current code checks and the external reply budget.
- **REQ-VICTRIS-9953-9** Publish exact experiment 9953, task
  `exp9953-victris-monotone-corrupted-ocp`, milestone `2026.12.840`, and
  `gate_policy=current_milestone_only_v1`. Preserve measured source receipts,
  deterministic work checksum, and no-model-load provenance.
- **REQ-VICTRIS-9953-10** Start the monotonic clock at runner entry. Record
  append-only disjoint spans without filesystem timestamps. Run bounded historical
  and full Python health checks after gates; record all failures and timeouts with
  `affects_gate=false`. Missing arena evidence yields a qualified offline null.

## Scenarios

- **SCENARIO-VICTRIS-9953-1** Crossing updates project to separated thresholds;
  exhaustive probe scores yield nested sets across all three alpha values.
- **SCENARIO-VICTRIS-9953-2** Known asymmetric flips recover the expected clean bit;
  missing/untrusted feedback cannot change policy state.
- **SCENARIO-VICTRIS-9953-3** Equivalent action orderings have aligned scores;
  a changed score triggers the stability alarm. Descendants cannot bypass parents.
- **SCENARIO-VICTRIS-9953-4** Cold replay rejects altered sources, sidecars,
  checksums, identity fields and aggregate rows.
- **SCENARIO-VICTRIS-9953-5** Unified verifier accepts clean loaded reports
  (severity -1, exit 0, no flags) and info-only reports (severity 0, exit 1).
  Warnings, critical flags, empty/unloaded reports, crashes and timeouts fail.

## Method boundaries and sources

Projected finite-grid adaptation of [Ochoa Rivera and Tewari](https://arxiv.org/abs/2605.12668).
Known-channel correction and quarantine inspired by
[Wang, Zecchin and Simeone](https://arxiv.org/abs/2605.20515).
Action symmetry diagnostic inspired by [Xin et al.](https://arxiv.org/abs/2610.04239).
Coherent sigmoid-product threshold adaptation inspired by
[Hittesdorf, Salzetta and Cheng](https://arxiv.org/abs/2604.20098).
These bounded adaptations do not reproduce the complete paper pipelines or transfer
their theorems to adaptive tactical scores.
