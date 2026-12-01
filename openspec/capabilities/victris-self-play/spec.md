# Victris Self-Play and Coupled Conformal Shield Specification

## Planned V814 Victris v15 Coupled Conformal Shield, Two-Sided CES (2611.10335), CAELUM (2611.10738), CARM (2611.06151), TRACE (2611.34954), Carried v13/v14 Conformal Self-Learning, Clean-Env Direct Consumers, and 15-Generation Conformal Elo — 2026-11-30

### REQ-VICTRIS-9622-V15 (REQ-VICTRIS-9622-V814): Clean-env direct_consumers coverage scrubbing, Online Conformal Shielding under Coupled Distribution Shifts (NeurIPS 2026 OpenReview), Two-Sided Conformal Evidence Sets (CES, 2611.10335), Matchability-Aware Conformal Prediction (CAELUM, 2611.10738), Adaptive Conformal Risk Masking (CARM, 2611.06151), Conformal Context Eviction (TRACE, 2611.34954), carried v13/v14 conformal controllers, and 15-generation Conformal Elo continuity under <5.0ms/tick

Exp9622 SHALL permanently close Exp9580's clean-environment `direct_consumers` defect by scrubbing `COVERAGE_FILE`, `COVERAGE_RCFILE`, `COVERAGE_CORE`, and `COVERAGE_PROCESS_START` on every `direct_consumers` subprocess invocation (including `tests/python/test_victris_constrained_rm_9566.py` and `tests/python/test_victris_optimal_alt_regret_9580.py`) and verifying via a permanent clean-environment regression check that inherited coverage variables cannot break sub-5.0ms GC-guarded tick timing.

Exp9622 SHALL authenticate the `v1_exp9258` through `v11_exp9566` lineage (`ready_score == 1`), record Exp9580 (`results/experiment_9580_v811_victris_optimal_alt_regret.json`, `sha256:2c0a5a958c1bca352214ffb1b2d7da1b6a2df33e32cce77884968dec86600d0e`, `victris_v12_ready_score == 0`, all six algorithmic gates passed, disqualified solely on validation receipt 1 `direct_consumers`), and record V812 (`results/operational_retro_2026_11_812.json`, `sha256:8a10e83114f0b4315a7b628a71fd5ef2a1841b17aefa733bcc8872bc06930a53`, `experiments_completed == 0`) and V813 (`results/operational_retro_2026_11_813.json`, `sha256:da8449e83434545e51d0cb5437a9acfbc1d7eb2eaa52754ecb44ac2c7e427fbb`, `experiments_completed == 0`, `timing_integrity_mismatch == true`) zero-execution lineage honestly.

Exp9622 SHALL implement `python/carnot/victris/coupled_conformal_shield.py` (`v15_exp9622`) integrating:
1. Online Conformal Shielding under Coupled Distribution Shifts (NeurIPS 2026 OpenReview): online adaptive risk threshold reducing policy shielding to Online Conformal Abstention (OCA) when bot updates shift future opponent state distributions (`coupled_shield_rows`).
2. Two-Sided Conformal Evidence Sets (CES, `arXiv:2611.10335`): separate support and refutation conformal evidence sets yielding calibrated accept, reject, and abstain move decisions (`two_sided_ces_rows`).
3. Matchability-Aware Conformal Prediction (CAELUM, `arXiv:2611.10738`): kernel von Neumann entropy separating aleatoric and epistemic uncertainty before split conformal calibration (`caelum_epistemic_rows`).
4. Adaptive Conformal Risk Masking (CARM, `arXiv:2611.06151`): temporal shift-adaptive risk masks (`carm_risk_mask_rows`).
5. Conformal Context Eviction (TRACE, `arXiv:2611.34954`): risk-budgeted memory and feature eviction keeping per-tick latency strictly below `5.0 ms/tick` (`trace_eviction_rows`).
6. Carried v13 (`v13_exp9594`) and v14 (`v14_exp9608`) conformal self-learning mechanisms: Stability-Compensated Threshold Calibration (`arXiv:2611.21384`, `stability_threshold_rows`), Smoothed Small-Set Conformal Testing (`arXiv:2611.27315`, `smoothed_small_set_rows`), False-Abstention Control (`arXiv:2611.21379`, `false_abstention_rows`), Credit-Assigned Online Conformal Risk Control (`CA-OCRC`, `arXiv:2611.17059`, `ca_ocrc_delayed_rows`), Universal Delayed OCO (`arXiv:2610.28058`, `universal_delayed_oco_rows`), Conformal Regret Calibration (`arXiv:2611.11973`, `conformal_regret_rows`), Blackwell-ACI (`arXiv:2510.15824`, `blackwell_aci_rows`), and Semi-Bandit OCP (`arXiv:2604.17984`, `semi_bandit_ocp_rows`).
7. Fifteen-generation Conformal Elo (`v1_exp9258`..`v15_exp9622`) under GC-guarded `time.thread_time_ns()` `< 5.0 ms/tick` timing (`conformal_elo_rows`, `tick_latency_rows`). When the optional local wheel `arena-sim` (`sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c`) is absent, qualify cleanly offline with `arena_sim_installed=false`, `heldout_matches_played=0`, `verdict_class="null"`, `honest_verdict="complete_null_victris_v15_coupled_conformal_shield"`, and zero fabricated matches.

#### SCENARIO-VICTRIS-9622-V15 (SCENARIO-VICTRIS-9622-V814): Coupled conformal shielding, Two-Sided CES, CAELUM von Neumann entropy decomposition, CARM temporal risk masking, TRACE eviction, carried v13/v14 conformal controls, clean-env direct_consumers regression, and 15-generation sub-5ms Conformal Elo

Across deterministic coupled opponent-shift trajectories, `OnlineCoupledConformalShield` reduces coupled policy-induced distribution shift risk below the target risk ceiling via Online Conformal Abstention (OCA). `TwoSidedConformalEvidenceController` separates support and refutation evidence sets into calibrated accept (`support_only`), reject (`refutation_only`), and abstain (`ambiguous_or_neither`) decisions while bounding false acceptance on refutation-dominated actions. `MatchabilityAwareCAELUMCalibrator` computes normalized Gram matrix eigenvalues to evaluate kernel von Neumann entropy and separates epistemic non-matchability from aleatoric noise before split conformal quantile calibration. `AdaptiveConformalRiskMasker` updates temporal shift-adaptive risk masks, and `ConformalContextEvictor` evicts high-latency low-utility context entries within the risk budget so all 15 Victris generations (`v1_exp9258`..`v15_exp9622`) execute strictly below `5.0 ms/tick` under GC-guarded `time.thread_time_ns()` while preserving caller `gc.isenabled()` state. All carried v13/v14 controllers satisfy their respective risk, regret, false-abstention, and coverage invariants, and the clean-environment `direct_consumers` regression check proves inherited `COVERAGE_*` variables are scrubbed before subprocess execution.

## Implementation Status (REQ-VICTRIS-9622-V15)

| Requirement | Implementation | Tests |
|---|---|---|
| REQ-VICTRIS-9622-V15 | Implemented (`python/carnot/victris/coupled_conformal_shield.py`, `scripts/experiments/experiment_9622_v814_victris_coupled_conformal_shield.py`, `results/experiment_9622_v814_victris_coupled_conformal_shield.json`) | Implemented (`tests/python/test_victris_coupled_conformal_shield_9622.py`) |

## REQ-VICTRIS-9636-MONITOR: v16 online evidence guard (FR-11)

The v16 guard SHALL compose with v15 without changing historical files. It SHALL
monitor randomized sequential PIT ranks with predictable histogram density bets,
a proper geometric prior over changepoints, and log-space mixture evidence.
Posterior changepoint probabilities SHALL include the unstarted prior tail.
Anytime validity requires exchangeable stable PIT observations and independent
randomized ties; synthetic fixtures SHALL NOT establish live calibration.

### SCENARIO-VICTRIS-9636-MONITOR

Stable and shifted PIT streams, tied values, invalid inputs, density normalization,
mixture arithmetic, and posterior mass conservation are checked independently.

## REQ-VICTRIS-9636-MARGIN: closed-loop margin evidence

Candidate margins SHALL use nonnegative sequential bets against conditional
exceedance risk at least alpha, with simultaneous candidate error allocation.
Certification SHALL NOT claim transfer to arbitrary future shifts. The guard
SHALL fail closed on missing feedback, detected drift, or missing certification.

### SCENARIO-VICTRIS-9636-MARGIN

Safe observations accumulate certificates; violations reduce evidence; missing
feedback and drift prevent certification from authorizing a candidate action.

## REQ-VICTRIS-9636-CONFORMAL: confounded and batch e-prediction

Observed confounders SHALL enter the smoothed backdoor e-value construction
(2603.11134, equations 2 and 4). Ambiguous annotations SHALL average valid
e-values. Batch score e-values SHALL normalize by the augmented sample mean,
with predictable mixing and capital updates only after outcome release.
Conditional batch exchangeability is required; no arbitrary dependence claim.
Decision-loss-aware split conformal diagnostics (2409.20534) SHALL select
uncertainty shape on training data and calibrate on a separate split. No model
training or full neural end-to-end reproduction is claimed.

### SCENARIO-VICTRIS-9636-CONFORMAL

Independent formula checks cover confounder adjustment, ambiguous-label
averaging, released-label capital, zero scores, and coupled constraint loss.

## REQ-VICTRIS-9636-QUALIFY: current milestone qualification and honest publication

The producer SHALL authenticate v1-v11 and pinned v15 readiness, record v12
readiness zero and V812/V813 zero execution, and retain sixteen archive versions.
Elo SHALL use measured fixture utilities without generation-index bonuses and
SHALL identify surrogate matchups as synthetic, never held-out arena games.
Gates SHALL require all owned checks and direct importers, strict types, scoped
lint and format, spec references, zero missing/excluded owned statements, cold
replay, and the external 1000 ms wall-clock reply budget. All other timing is
measurement only. Older Victris tests and the repository Python suite SHALL run
after gates, each with a 300 second safety cap and clean COVERAGE_* environment;
health outcomes SHALL NOT affect readiness or verdicts. Every score artifact
SHALL carry gate_policy=current_milestone_only_v1. Publication SHALL use
primary_publication, unchanged adversarial verification and strict row lint.

### SCENARIO-VICTRIS-9636-QUALIFY

Missing checks, failed owned coverage, altered source/logs, replay tampering,
invalid date, and an unavailable simulator fail honestly. An offline qualified
run has verdict complete_null_victris_v16_pitmonitor_evalue_guard, zero held-out
matches, no model loads and no generated tokens. Health failures cannot change
the readiness reduction; changing internal timing alone cannot change it.

Implementation: `python/carnot/victris/pitmonitor_evalue_guard.py` and
`scripts/experiments/experiment_9636_v815_victris_pitmonitor_evalue_guard.py`.
Tests: `tests/python/test_victris_pitmonitor_evalue_guard_9636.py`.


## REQ-VICTRIS-9649-PACE: proactive conformal step sizes

V17 SHALL implement the PACE dual-signal step size and released-error update
(equations 5 and 14, Liu and Wu, ICML 2026). A bounded shift signal SHALL be
available before the outcome. Predictions SHALL freeze thresholds before release.
Stable, abrupt and gradual synthetic streams SHALL compare proactive and reactive
coverage, without claiming arbitrary-shift finite-sample guarantees or live wins.

### SCENARIO-VICTRIS-9649-PACE

Independent arithmetic checks verify step sizes, update direction, pending-label
custody, out-of-range adaptive alpha, invalid values and reproducible shift rows.

## REQ-VICTRIS-9649-RECURSIVE: fresh folds and coverage chains

Each recursive stage SHALL use disjoint case identities, filter its fresh fold
through all previous thresholds, and use ceil((m+1)*beta) with an infinite sentinel
when rank exceeds m. Prefix marginal lower bounds SHALL multiply stage levels.
The Binomial(N,prefix)-thinned Beta(rank,m+1-rank) chain SHALL report simulated
coverage separately from analytical lower/upper bounds. Exact chain validity
requires IID folds, predictable scores and atomless survivor score distributions;
ties retain the lower bound only. Reuse SHALL be rejected, including rejected cases.

### SCENARIO-VICTRIS-9649-RECURSIVE

Hand ranks, survivor selection, empty folds, duplicate cases, ties, multi-stage
chain transitions and the weak-reuse 10/41 < 1/4 counterexample are checked.

## REQ-VICTRIS-9649-POLICY: adaptive three-zone decisions

A boundary controller SHALL distinguish single-action commit, set-valued fallback
and selective abstention, and tune ordered boundaries only from released feedback.
V17 SHALL compose these decisions with V16 PITMonitor and e-value margin guards.
Missing feedback, fresh calibration or V16 clearance SHALL retain a conservative
harness turn. Abstention is a policy diagnostic, never a fabricated game outcome.
The supplied citation arXiv:2502.03159 resolves to PICBench, not the claimed
abstention paper. Artifacts SHALL record this mismatch and describe the boundary
controller as a local diagnostic, without attributing its guarantee to that paper.

### SCENARIO-VICTRIS-9649-POLICY

All three zones, tied alternatives, boundary updates, reset, missing evidence and
inherited drift protection are exercised with actual and controlled observations.

## REQ-VICTRIS-9649-QUALIFY: current-code validation and honest evidence

Authenticate pinned ready v1-v11, v15 and v16; retain failed Exp9580 and unexecuted
V812/V813 history unchanged. Evaluate all 17 implementations on labelled synthetic
fixtures and fit Conformal Elo without generation bonuses. No fixture is a match.
Every readiness artifact SHALL carry gate_policy=current_milestone_only_v1.
Gates SHALL require owned tests plus existing direct importers, scoped ruff/format,
strict mypy, spec references, 100 percent owned statements with zero missing and
zero excluded, foreign-CWD cold replay and the external 1000 ms reply budget.
Internal timing SHALL be reported only. Historical Victris and repository Python
suites SHALL run after gates in COVERAGE_*-scrubbed processes, each capped at 300s.
The required health_run SHALL retain exact commands, failures and timeouts with
affects_gate=false. Missing checks fail. Offline publication SHALL have readiness
one only after gates pass, verdict complete_null_victris_v17_pace_recursive_conformal,
zero held-out matches, MODEL_SPECS=[], no model loads and zero generated tokens.
Publication SHALL use primary_publication with unchanged adversarial and strict
row validators. Real CLI success/refusal and tamper rejection implement the
applicable E2E-018/021 lifecycle; no persisted trainer/recovery change uses E2E-020.

### SCENARIO-VICTRIS-9649-QUALIFY

Lineage hashes, receipt authentication, missing/failed checks, coverage tampering,
cold replay, CLI date refusal, changed operands and health/timing gate independence
are tested. An installed simulator alone cannot authorize a positive verdict.

Implementation: `python/carnot/victris/pace_recursive_conformal.py` and
`scripts/experiments/experiment_9649_v816_victris_pace_recursive_conformal.py`.
Tests: `tests/python/test_victris_pace_recursive_conformal_9649.py`.
