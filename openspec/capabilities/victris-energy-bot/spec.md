# Victris energy bot: V818 continuous self-learning

## REQ-VICTRIS-9675-ORCA

Use the score-then-update Brier probe in arXiv:2604.01170, equations 5–7,
with deterministic task-level meta-selection of initialization and gain. Use
released outcomes only. Calibrate bounded confidence residuals with the finite
sample ceil((n+1)(1-alpha)) rank. An early-stop controller spends at most its
integer step budget. This CPU feature adaptation does not load an LLM or claim
the paper's learned hidden representations or LTT risk guarantee under shift.

SCENARIO-VICTRIS-9675-ORCA: paired abrupt/smooth opponent shifts retain all
adaptive and frozen-probe losses, stopping decisions, and coverage measurements.

## REQ-VICTRIS-9675-DELAY

Implement the equal communication/verification delay recurrence of
arXiv:2606.27409v2, Corollary 3: x[t+1]=x[t]-dose*x[t-d], with strictly
positive dose below 2*sin(pi/(4*d+2)); at d=2 this is the inverse golden ratio.
Quantize the guarded gain down to Q16 and check every grounded eigenmode's
characteristic-root modulus is below one against an undamped unstable baseline.
Greedy soft-pin placement reduces trace(inv(G+W+kappa*I)); this static surrogate
is distinct from delayed-loop stability. The cited author is Igor Itkin.

SCENARIO-VICTRIS-9675-DELAY: delays 0, 1, 2 and 4, rejected bad parameters,
greedy placement, and stable/unstable trajectories verify the boundary.

## REQ-VICTRIS-9675-ROLLBACK

Use nested contiguous step sets and finite-sample conformal ranks inspired by
arXiv:2605.06788. Calibrate distance from an independently scored peak to the
verified offending step. Report exact leave-one-out rank coverage on finite
exchangeable trajectory fixtures. Roll back to the latest verified checkpoint
strictly before the predicted interval, within a bounded retained history.
Empty calibration returns the whole trajectory, without invented certainty.

SCENARIO-VICTRIS-9675-ROLLBACK: isolate a single injected step, include ties and
finite-rank overflow, and reject invalid feedback/checkpoints without state loss.

## REQ-VICTRIS-9675-QUALIFY

Authenticate Exp9662 sha256:8a62b0b27c564995d4a53cc33379edebed071ca4adcbc6a757d8af92060b32fb
and readiness one. Preserve its eighteen generations and append v19_exp9675.
Shared Python files remain byte-identical. Every readiness artifact declares
gate_policy=current_milestone_only_v1. Require owned tests, actual 100% statement
coverage with zero missing/excluded, importer checks, Ruff, strict mypy, spec
coverage and cold replay. Timing gates only the external 1000ms reply budget.
After gates, run clean-environment bounded historical/repository health checks;
record all errors and timeouts with affects_gate=false. An absent arena_sim
means zero matches, null verdict and readiness one when owned checks pass.
Publish through primary_publication after adversarial and strict row checks.

SCENARIO-VICTRIS-9675-QUALIFY: foreign-directory CLI replay rejects tampering;
failed health and internal latency never alter readiness; missing checks fail.

## REQ-VICTRIS-9688-CCO

Implement the absolute-deviation collective penalty and conservative tie break
from arXiv:2605.28807. Use released losses only, bounded delay d_r <= D,
bounded pending storage and a fixed-point CDT accumulator. State the safe-zero-loss
baseline assumption and report a finite-time bound, including delayed feedback.
Reject stale, duplicate, invalid and future feedback without changing state.

SCENARIO-VICTRIS-9688-CCO: immediate and delayed adversarial streams compare
adaptive oversight with a frozen controller and verify the finite-time bound.

## REQ-VICTRIS-9688-ITCR

Adapt arXiv:2606.08831 to a bounded reasoning DAG. Allocate a total risk budget
across steps before observing outcomes. Use finite-sample conformal residual
ranks, upward quantization, dependency closure and conservative empty calibration.
Coverage requires exchangeable calibration/test residuals at each fixed step;
synthetic shift diagnostics do not establish an arbitrary-shift guarantee.

SCENARIO-VICTRIS-9688-ITCR: finite exchangeable rank enumeration, uncertain
ancestors, graph size limits and invalid dependencies exercise the controller.

## REQ-VICTRIS-9688-PROBEGUARD

Adapt arXiv:2610.07570 using consensus agreement, process disagreement,
rationale-cluster Gini entropy proxy and one active counter-evidence probe for
unverified unanimous branches. A fixed threshold grid uses stratified
Learn-then-Test binomial tests with familywise correction. Uncalibrated strata,
failed probes and missing independent evidence abstain. Certificates apply only
to exchangeable data from the declared synthetic substrate, not live games.

SCENARIO-VICTRIS-9688-PROBEGUARD: unanimous wrong answers trigger probing and
abstention; verified low-risk controls pass only with a valid stratum certificate.

## REQ-VICTRIS-9688-QUALIFY

Authenticate Exp9675 sha256:247f84d8ab668267ac0e98e9a13331900975b8f5049d09a52b6e14850c4c17e6
and readiness one. Preserve all nineteen prior generations and shared Python
bytes. Append v20_exp9688 with deterministic online replay and twenty-generation
Conformal Elo on measured fixture utilities. Report CPU timing descriptively and
map bounded integer datapaths to FPGA LUT/comparators; hardware is not measured.
Only the external 1000ms reply budget gates timing. MODEL_SPECS is empty.
Every readiness artifact uses gate_policy=current_milestone_only_v1. Gate on
owned tests, 100% statements in both owned production files, zero missing/excluded
statements, importer discovery, Ruff check/format, strict mypy, spec coverage and
cold replay. Run clean-env historical Victris and full Python health afterward
with bounded subprocesses; record failures/timeouts with affects_gate=false.
Missing arena_sim means zero held-out matches, a null verdict and readiness one
when gates pass. Publish atomically through primary_publication after real
adversarial verification and strict row consistency. Leave reconciliation to the
operator's separate conductor step for this invocation.

SCENARIO-VICTRIS-9688-QUALIFY: execute the CLI from a foreign directory, reject
tampered evidence and missing checks, and prove health cannot change readiness.

## REQ-VICTRIS-9701-CALIBRATION

Adapt arXiv:2604.23987 with bounded adjacent sliding windows of independently
released coverage and top-1 correctness labels. Warn and tighten when coverage
falls faster than accuracy, and request rollback for a larger gap. This monitor
does not prove conformal validity under arbitrary shift. Reject invalid labels
without changing state; do not use unreleased outcomes in decisions.

SCENARIO-VICTRIS-9701-CALIBRATION: stable and accuracy-only controls remain calm;
coverage-only collapse triggers early warning, tightening and rollback.

## REQ-VICTRIS-9701-LEDGER

Adapt arXiv:2609.06921 with nonnegative projected dual multipliers over bounded
noisy constraint values. Damp updates using declared variance bounds and observed
second moments. Report signed cumulative and maximum interval budget violation,
hard violation separately, measured comparator regret and square-root scaling
envelopes. These are synthetic diagnostic envelopes, not a reproduction or proof
of the Ledger theorem. Conditional unbiasedness is an explicit caller assumption.

SCENARIO-VICTRIS-9701-LEDGER: zero-sum bounded noise, adversarial positive debt,
variance damping and invalid feedback exercise the guard deterministically.

## REQ-VICTRIS-9701-VERIFY

Adapt arXiv:2603.03538 with released truth labels and typed accept/reject/escalate
decisions. Track false-accept and false-reject rates with their own denominators
in a bounded window. Tighten the respective margin conservatively after errors
or a regime change. No independent verifier or oracle is claimed.

SCENARIO-VICTRIS-9701-VERIFY: asymmetric verifier errors and regime shift expand
the escalation region; missing calibration and invalid feedback fail closed.

## REQ-VICTRIS-9701-QUALIFY

Create only new V820 production/test files; authenticate pinned Exp9688 bytes
sha256:7b41cf863d3fd261df33fde69bdeedb43bfd2a758c7e7022ad1c375d17f1c2b5
and preserve all inherited Victris source bytes. Append v21_exp9701 to the complete
v1_exp9258..v20_exp9688 lineage and refit 21-generation Conformal Elo from actual
synthetic policy utilities. No upstream readiness score or historical test gates
this milestone. MODEL_SPECS=[]; no model load; generated_tokens=0.
Use gate_policy=current_milestone_only_v1. Require owned tests, zero pre-existing
importers, 100% owned statements with zero missing/excluded, Ruff check/format,
strict mypy, spec coverage and foreign-directory cold replay. Only the external
1000 ms Victris reply budget gates timing; report internal latency descriptively.
Record monotonic controls_s, benchmark_s, validation_s, cold_replay_s,
health_run_s and publication_s, with task_classification=synthesis_only.
After gates, run clean-env historical Victris and repository Python health once
with 300-second process limits and affects_gate=false; retain failures/timeouts.
Absent arena_sim means zero held-out matches, null verdict and readiness one
when current-code gates pass. If installed, execute real held-out matches before
a positive verdict. Publish atomically through primary_publication after actual
adversarial and strict-row scanners. Leave ops/status/traceability reconciliation
to the separate conductor step for this invocation.

SCENARIO-VICTRIS-9701-QUALIFY: real CLI/cold replay reject tampering and missing
checks; health failures and internal timing never change readiness; external
reply budget failure disqualifies. All 21 generations retain authenticated custody.

## REQ-VICTRIS-9713-PORTFOLIO

Adapt arXiv:2602.03168 with a deterministic two-asset universal portfolio over
conservative and aggressive risk thresholds. Integrate a uniform prior exactly
using a normalized beta-mixture recurrence, without a learning-rate parameter.
Release pinball subgradients only after prediction and report measured linearized
regret against the best fixed endpoint under non-stationary scores. Bounded risk
thresholds are an adaptation, not the paper's unbounded interval guarantee.

SCENARIO-VICTRIS-9713-PORTFOLIO: compare universal weights with independent
numerical integration, recompute regret and reject invalid releases atomically.

## REQ-VICTRIS-9713-MONOTONE

Adapt arXiv:2605.12668 with projected online pinball updates at simultaneous
quantile levels. Euclidean isotonic projection guarantees
accept_tau <= escalate_tau <= reject_tau with zero crossings, including ties.
Report measured regret without claiming an arbitrary-stream coverage theorem.

SCENARIO-VICTRIS-9713-MONOTONE: crossing proposals pool adjacent violators;
non-stationary updates preserve ordering and invalid releases leave state intact.

## REQ-VICTRIS-9713-HARMONIC

Adapt arXiv:2610.07740 with harmonically smoothed past action outcomes and
harmonic replay aggregation. Track forecast-bin residuals for each action and
pooled empirical calibration error, with deterministic absolute-residual upper
bounds. These are measured finite-stream bounds, not certified population rates.

SCENARIO-VICTRIS-9713-HARMONIC: calibrated and deliberately wrong forecasts
produce independently recomputable action errors and valid empirical bounds.

## REQ-VICTRIS-9713-QUALIFY

Create only the three new V821 source/test files. Pin Exp9701 bytes at
sha256:78d39fce13ae12be33cc6827077d9b8b9e711edc3792880ff741344ae7ec3d18;
preserve every earlier Victris module and archive entry. Append v22_exp9713 to
v1_exp9258..v21_exp9701 and fit 22-generation Conformal Elo from fixture utilities.
No upstream readiness gate. Use gate_policy=current_milestone_only_v1 in every
readiness artifact. Gate on owned tests, zero prior importers, 100% statements
in both owned files with zero missing/excluded, scoped Ruff check/format, strict
mypy, spec coverage and foreign-directory cold replay. Only the external 1000ms
reply budget gates timing; internal latency is measurement only. MODEL_SPECS=[];
no model loads; generated_tokens=0. Missing arena_sim means no fabricated games,
zero held-out matches and a null verdict. Installed arena_sim must run actual
held-out matches before a positive verdict. Run clean-env --no-cov historical
Victris and full Python health once after gates, bounded to 300s, recording
failures/timeouts with affects_gate=false. Publish atomically below 10MB after
adversarial and strict-row validation. Ops/traceability reconciliation belongs
to the conductor for this invocation.

SCENARIO-VICTRIS-9713-QUALIFY: missing checks and tampered operands fail closed;
health failures and internal timings cannot alter readiness. A foreign-CWD CLI
recomputes controls and immutable lineage, preserving all 22 generations.

## REQ-VICTRIS-9725-COMA

Adapt COMA (arXiv:2403.15527) with normalized causal online weights, weighted
majority prediction sets, empirical marginal coverage, per-model errors and
weight/error correlation across opponent shifts. Report the weighted miscoverage
bound: majority exclusion implies at least half the voting mass missed the label.
Its marginal guarantee requires conditionally valid base sets at half the target
error level; empirical drift controls do not establish that assumption.

SCENARIO-VICTRIS-9725-COMA: independently recompute votes, weights and coverage;
exercise shifted and deliberately failing predictors and detect coverage collapse.

## REQ-VICTRIS-9725-ATTS

Adapt ATTS/A1 (arXiv:2509.15148) as three lazy ordinal rollout tiers: heuristic,
Ising/energy and lookahead. Use past released desirable-candidate scores for
finite-sample conformal rank thresholds, split the error budget across three
stages, preserve ties, and abstain from pruning without calibration. Record each
stage, actual callbacks avoided and false prunes. The union-bound certificate is
conditional on stagewise exchangeability; it is not an arbitrary-drift theorem.
Independent candidate arrivals require no barrier or synchronization wait.

SCENARIO-VICTRIS-9725-ATTS: verify rank thresholds by enumeration, all three
prune stages, retained candidates, cold starts, ties, and hostile false pruning.

## REQ-VICTRIS-9725-GMOCP

Adapt GMOCP/EGMOCP (arXiv:2506.20898) with a dynamic bipartite graph connecting
selected models to released residual and set-size observations. Select a bounded
subset using loss-plus-size weights and exploration, update only observed models,
and report subset efficiency, set size and measured coverage regret under shifts.
Do not claim the paper's regret theorem for this deterministic CPU adaptation.

SCENARIO-VICTRIS-9725-GMOCP: observe only graph-connected models, independently
recompute updates, prefer smaller valid sets, explore and recover after shifts.

## REQ-VICTRIS-9725-QUALIFY

Create only the three new V822 module/CLI/test files; preserve all existing
Victris and Python test bytes. Authenticate Exp9713 with
sha256:1417084ef1dc91db469235aa49b27f06d87a5c2841509ad17dbacd65dc709b10.
Retain its archive entries unchanged and append v23_exp9725 to 23-generation
fixture Conformal Elo. Use gate_policy=current_milestone_only_v1, MODEL_SPECS=[],
no_model_load, zero generated tokens, per-unit controls and current-work receipts.
Gate only owned tests, all direct importers (expected zero), 100% owned statements
with zero missing/excluded, scoped Ruff check/format, strict mypy, spec coverage,
cold replay and the external 1000 ms reply budget. Internal latency is measurement
only. Missing checks fail closed. Absent arena_sim means zero held-out games and
a null verdict; positive requires actual held-out evaluation passing. After gates,
run clean-env --no-cov older Victris and repository Python health once with 300s
limits, retaining exact failures/timeouts with affects_gate=false. Publish atomically
below 10MB after adversarial/strict-row validation. Leave ops and traceability to
the conductor's separate reconciliation step for this invocation.

SCENARIO-VICTRIS-9725-QUALIFY: verify foreign-CWD CLI and cold replay, tamper
rejection, immutable 23-generation custody, optional real arena adapter, absent
check refusal, health independence, and the external reply-budget gate.


## REQ-VICTRIS-9737-SEMIBANDIT

Implement seeded, replayable EXP3 semi-bandit threshold and set-size adaptation
(arXiv:2604.17984). Reveal labels only when the acted set covers them; a miss
reveals only its binary indicator and logically implied smaller-set misses.
Use positive exploration probabilities and inverse observation-probability
loss estimates. Record drift, full-information evaluator regret and set sizes.
This CPU adaptation does not claim the paper's exact OCP-Unlock+ theorem.

SCENARIO-VICTRIS-9737-SEMIBANDIT: independently recompute probabilities,
importance weights, set membership and causal updates; reject leaked labels,
duplicate releases and invalid probabilities before changing state.

## REQ-VICTRIS-9737-CORRUPTED

Implement F-ROCP boundary filtering and AC-ROCP compensation
w=(2*observed_miss-1)*predicted_flip_probability (arXiv:2605.20515).
Learn flip probabilities only from active empty/full-set probes with known
binary outcomes. Qualify exact 5, 10 and 15 percent deterministic corruptions,
including uncorrected and filtering-only controls. Never expose true in-range
feedback to the learner. Report calibration rather than asserting superiority.

SCENARIO-VICTRIS-9737-CORRUPTED: verify both boundary filters, active probes,
compensated in-range updates, invalid releases and measured corruption counts.

## REQ-VICTRIS-9737-CSA

Implement the single-epoch CSA algorithm (arXiv:2605.20270 Algorithm 1):
log e-process per threshold, past-measurable clipped running-mean bets,
Bonferroni delta/(2m) allocation and maximum certified threshold for the next
round. Verify outcomes even on abstentions. State exact-stability, monotone
conditional-risk and valid-verifier assumptions; do not claim them for arbitrary
drift. Report a simultaneous selective-risk envelope and act/abstain traces.

SCENARIO-VICTRIS-9737-CSA: recompute every e-process increment, cold abstention,
certification, largest-threshold release and unsafe-stream noncertification;
verify a finite-horizon union-Hoeffding pathwise envelope under conditional risk.

## REQ-VICTRIS-9737-QUALIFY

Create only the new V823 module, CLI and local-fixture test file plus this spec
and generated evidence. Authenticate Exp9725 bytes against
08e41cf24ffb028f2781fc05158002142c99038cd7f32f8b83f72e43149a387e;
preserve all v1_exp9258 through v23_exp9725 archive entries and append v24_exp9737
with honestly scoped 24-generation fixture Conformal Elo. Freeze older Victris
source bytes. Gate only current code: owned tests, every direct consumer (zero
expected), 100% statements in both owned implementation files with no exclusions,
Ruff, strict mypy, spec coverage, foreign-directory cold replay and the external
1000 ms reply budget. Missing or unrun checks fail closed. Put
gate_policy=current_milestone_only_v1 in every readiness artifact. Internal
timing is measurement only. Check the optional wheel's supplied SHA-256; absent
arena_sim means zero held-out games and a null verdict. This offline milestone
makes no arena performance claim. MODEL_SPECS=[]; no_model_load; zero tokens.
Run clean-env older Victris and repository Python health after gating, once each
with 300s safety limits and exact failure/timeout receipts, affects_gate=false.
Run adversarial and strict verdict-row scanners and cold artifact replay before
atomic publication. Ops/status/traceability reconciliation belongs to conductor.

SCENARIO-VICTRIS-9737-QUALIFY: missing validation, changed source, altered
archive, tampered replay, unverified wheel and missing receipt fail closed;
health failures cannot change readiness. Recompute deterministic work from a
foreign working directory and authenticate the published evidence and logs.

## REQ-VICTRIS-9749-IPW

Implement arXiv:2609.30811 equations 11 and 13 with one unprojected ACI index
per action, predictable sets, and only the selected action's released score.
Use Z(a)=1{selected=a}*miss/max(propensity(a),clip_floor); update every action
by gamma*(alpha-Z(a)). Compare against selected-only naive ACI. Reject invalid
or duplicate releases without mutation. Record clipping bias explicitly: exact
unbiasedness requires known positive propensities and inactive clipping.

SCENARIO-VICTRIS-9749-IPW: independently calculate selected/unselected updates,
boundary sets, clipping bias and selection-biased naive versus IPW estimates;
hidden counterfactual labels remain evaluator-only data.

## REQ-VICTRIS-9749-NONMONO

Enumerate a fixed multidimensional grid without monotonicity assumptions.
Apply the bounded-loss finite-grid correction from arXiv:2602.20151 Proposition
2 using grid cardinality M: s-log(s)=log(4*n*M^2), s>1,
beta=(sqrt(s)+1/sqrt(s))/(2*sqrt(n)). Choose the first grid point whose mean
loss is at most alpha-beta, otherwise abstain with assumed zero loss. This is
an expected-risk guarantee under IID calibration and a fixed grid, not a
conditional high-probability certificate. Report assumptions and correction.

SCENARIO-VICTRIS-9749-NONMONO: recompute the correction, exercise disconnected
safe regions, permutation invariance, invalid losses and empty feasible sets.

## REQ-VICTRIS-9749-BANDITS

Implement arXiv:2512.09850 split-conformal order statistics and Algorithm 1's
index (1-lambda)*upper+lambda*lower, two-cycle warmup and seeded exploration.
Keep predictors and independent calibration scores frozen to preserve fixed
time marginal reward coverage; allocate alpha/K to each arm so selecting from
the simultaneous intervals does not invalidate the union-bound guarantee.
Release only selected rewards. Report empirical weak-gap pseudo-regret and
coverage; do not assert a distribution-free regret theorem or arena strength.

SCENARIO-VICTRIS-9749-BANDITS: verify finite-sample quantiles including insufficient
calibration, exact index, exploration, causal feedback and weak-gap replay.

## REQ-VICTRIS-9749-QUALIFY

Create only V824-owned module, runner, CLI, tests, this spec and generated
evidence. Authenticate Exp9737 SHA-256
9330f80f4bb086cea8878f5e25c2c8928ea040bee9b86cd2e657d09087d649e9;
preserve v1_exp9258..v24_exp9737 verbatim and append v25_exp9749 with fixture
Conformal Elo. Freeze older Victris/reporting bytes. Require all owned tests,
all existing importers (zero expected), 100% owned implementation statements
without exclusions, Ruff check/format, strict mypy, spec coverage, cold replay,
and only the external 1000 ms reply budget. Internal latency is measurement.
Require monotonic elapsed phase timestamps and a primary JSON below 10 MB.
Use gate_policy=current_milestone_only_v1. Run repository Python health once
after gates with a 180s process safety limit; record all failures/timeouts and
affects_gate=false. Authenticate optional arena_sim-0.83.0.whl against the pinned
hash; absent simulator means zero heldout matches and complete_null offline
qualification. No model loads or tokens. Run adversarial verification and
strict row consistency, then publish atomically. Conductor owns ops reconciliation.

SCENARIO-VICTRIS-9749-QUALIFY: missing checks, incomplete coverage, source or
lineage tampering and wheel mismatch fail closed; health results never change
readiness; exercise CLI failure paths and foreign-directory deterministic replay.

## REQ-VICTRIS-9775-INJECTION

Implement arXiv:2611.28579 Algorithm 1 for a finite threshold class (VC dimension
one), known uniform clean distribution on [0,1], realizable labels and arbitrary
injected instances. Compute the exact weighted shattering potential
Theta(V)=1+beta*(max(V)-min(V)), zero for empty V. Abstain when both restricted
potentials exceed 3*Theta/4; otherwise predict the larger branch and restrict
only on mistakes. Qualify the pathwise log(Theta_initial)/log(4/3) mistake bound
and exact clean-abstention probability bound 2/beta. Report empirical mistakes,
clean false abstentions and injected abstentions separately, with nonzero
prediction activity. This specialization does not cover corrupted labels.

SCENARIO-VICTRIS-9775-INJECTION: independently compute branch potentials,
mistake contractions, no-update abstentions, unrealizable feedback rejection,
clean and adaptive-injection traces and nondegenerate prediction rates.

## REQ-VICTRIS-9775-SHIFT

Audit arXiv:2610.28937 inference-configuration shift with exact empirical KS,
one-dimensional Wasserstein and upward residual-quantile drift, including tied
and unequal samples. Inflate the conformal margin by their maximum on bounded
scores, never decrease it. Report runtime/policy/quantization synthetic shifts
and matched controls; finite-sample diagnostics and margin inflation are a
conservative heuristic, not a restored exchangeability or coverage theorem.

SCENARIO-VICTRIS-9775-SHIFT: exact distances, matched streams, upward and
downward shifts, invalid scores, and nondecreasing margins are checked locally.

## REQ-VICTRIS-9775-STREAM

Implement arXiv:2610.27740 equations 4 and 9-11 using ridge-initialized recursive
least squares with forgetting and projected pinball residual-quantile updates.
Freeze predictions before released targets, reject duplicate/invalid feedback
without mutation, and compare against fixed-window conformal residuals using
the same adaptive predictor and data. Report coverage and width on stationary,
gradual, abrupt and recurring drift, without requiring empirical superiority.

SCENARIO-VICTRIS-9775-STREAM: compare RLS to batch discounted normal equations,
check gradient steps and projection, causal feedback, and paired baseline data.

## REQ-VICTRIS-9775-ARCHIVE

Authenticate Exp9762 SHA-256
0534ec96d8f79518f31a180829f84c31e4a8b34bdbaf58a98c63a3ea630baa42;
preserve v1_exp9258..v26_exp9762 exactly and append v27_exp9775. Fit all 351
pairwise Bradley-Terry matchups from explicitly offline synthetic self-play
traces derived from archived tactical utilities. Separate fitting, calibration
and evaluation random draws; conformal probability intervals assume exchangeable
synthetic residuals and imply no arena strength. Preserve original archive rows.

SCENARIO-VICTRIS-9775-ARCHIVE: local authenticated fixtures, tampered bytes,
malformed lineage, 27 ratings, all pairings and held-out synthetic calibration.

## REQ-VICTRIS-9775-QUALIFY

Create only V826-owned module, runner and tests, this spec and generated evidence;
freeze pre-existing Victris/reporting files. Gate current code only, including
every existing AST importer (zero expected), owned pytest, 100% statements in
both implementation files with zero exclusions, Ruff check/format, strict mypy,
spec coverage and cold replay. Missing/unrun checks fail closed. The only
latency gate is the external Victris reply budget: max_tick_ms < 1000.0 and
within_1000ms_budget=true. All other times are measurements; process safety
deadlines remain. Use gate_policy=current_milestone_only_v1 in all readiness
artifacts. Run adversarial verification and strict row lint; then run the full
Python suite once with a 120s bound and record every failure/timeout in
health_run, affects_gate=false. No model loads, MODEL_SPECS=[], zero tokens.
Absent arena_sim requires verdict_class="null", zero heldout games, no arena
strength claim, and complete_null_victris_v27_adversarial_shift_stream when
owned checks pass. Publish finite JSON atomically. Conductor owns ops/status
and traceability reconciliation. Flush phase boundaries and subprocess heartbeats.

SCENARIO-VICTRIS-9775-QUALIFY: missing gates/coverage, source and replay tampering,
budget boundary and absent simulator are checked; health never changes readiness.
The actual full-policy benchmark and foreign-directory fresh-process replay
provide this isolated Python milestone's applicable end-to-end checks.

## REQ-VICTRIS-9787-SHIFTJEV

Implement a CPU adaptation of arXiv:2610.34329: simultaneous Hoeffding
Learn-then-Test risk certification over a fixed threshold grid, empirical KS
and label-prior detectors, and paired bounded expected-gain lower bounds.
Accept improvements only when every held-out prior regime satisfies a declared
noninferiority tolerance. Rejected updates must preserve the deployed parameter.
Certificates assume IID held-out examples and fixed candidates; repeated adaptive
reuse needs new data or a separate multiplicity budget. No arena claim follows.

SCENARIO-VICTRIS-9787-SHIFTJEV: independently calculate certificates and gain
bounds, exercise genuine improvements, forgetting, weak gains, matched and
shifted streams, per-regime memory and invalid inputs without mutation.

## REQ-VICTRIS-9787-PAUSE

Implement score-weighted candidate trajectory voting and monotone conformal
risk control using (calibration confident errors + 1)/(n + 1). Measure weighted
and unweighted vote accuracy and correct/error confidence survival separability.
Confident-error risk is unconditional; selective error among answered examples
is a separate measurement. State exchangeability and fixed scorer assumptions.

SCENARIO-VICTRIS-9787-PAUSE: exact weighted votes, tied scores, CRC ranks,
abstain-all low-data behavior, majority comparisons and separability controls.

## REQ-VICTRIS-9787-D2D

Implement distribution-valued input/output regression with frozen training pairs,
empirical quantile coordinates, scale-normalized max-coordinate residuals and
finite-sample split-conformal ranks. Adapt causal rolling calibration separately
by regime, recording prediction/radius before target release. Audit coverage and
nominal target on stationary, gradual, abrupt and recurring multi-seed streams.
This empirical quantile adaptation is inspired by arXiv:2611.06320, rather than
its orthonormal-density implementation; arbitrary-shift or exact conditional
coverage is not claimed. IID regime-specific split calibration is qualified.

SCENARIO-VICTRIS-9787-D2D: independent distances, small-sample full radius,
regime isolation, causal releases, coverage audits, and invalid feedback safety.

## REQ-VICTRIS-9787-ARCHIVE

Authenticate Exp9775 SHA-256
f237801645bd72c721f0f514831ce5c150c2be3cf3aa947a4ef189c3776882e3.
Preserve its 27 archive versions and utility rows and append v28_exp9787.
Report 28-generation Bradley-Terry Conformal Elo with 378 synthetic pairings,
independent calibration/evaluation traces and no arena-strength implication.

SCENARIO-VICTRIS-9787-ARCHIVE: authenticated local fixtures, tamper rejection,
unchanged prior lineage, 28 ratings, all pairings and finite calibrated intervals.

## REQ-VICTRIS-9787-QUALIFY

Create only the V827 module, runner, tests, this spec and generated evidence.
Freeze all pre-existing Victris/reporting bytes. Inspect AST consumers (zero
expected). Current-code gates require owned tests, all current importers, 100%
owned statements with no exclusions, Ruff check/format, strict mypy, spec
coverage, cold replay, adversarial verification and strict row lint. Missing
checks fail closed. Use gate_policy=current_milestone_only_v1. Only the external
max_tick_ms <= 1000 reply budget gates timing. Run the full Python health suite
once after owned gates with a 120s safety limit; record failures/timeouts with
affects_gate=false. Publish atomically. MODEL_SPECS=[], no_model_load, zero
tokens, honest offline null and zero held-out arena games. Applicable E2E is
legal full-policy ticks plus foreign-CWD fresh-process replay. Conductor owns
ops/status and traceability reconciliation for this invocation.

SCENARIO-VICTRIS-9787-QUALIFY: fail-closed checks, full owned coverage, immutable
sources, replay tampering, inclusive external budget and health-independent null.


## REQ-VICTRIS-9811-SCRC

V30 SHALL implement two-stage inductive selective conformal risk control
(arXiv:2512.12844, SCRC-I equations 17–23). A finite, declared confidence grid
selects inputs without labels. Stage two counts miscoverage only on that
selected subset, with DKW participation lower bounds and simultaneous Hoeffding
numerator bounds. Reusable certificates require IID calibration and deployment
from the same population and frozen scores. No feasible certificate means
abstention. Avoid symmetric regression-residual acceptance dead-zones.

SCENARIO-VICTRIS-9811-SCRC: independent formulas, selected-only errors,
nonzero confident participation, uncertain abstention, no-data refusal and
invalid-input custody.

## REQ-VICTRIS-9811-OCPQ

V30 SHALL implement the query-versus-deploy partial-monitoring protocol of
arXiv:2608.07139 with seeded exponential threshold weights and inverse-query
probability updates. Query replaces deployment and only a query reveals a
label. Enforce a declared integer hard query budget and horizon. Track query
rate and auditor-only deployed coverage. Budget exhaustion disables queries;
the paper's uncapped stochastic regret theorem is not claimed for this
budget-capped adaptation. Hidden deployed labels SHALL never update the learner.

SCENARIO-VICTRIS-9811-OCPQ: independent reward/update arithmetic, seeded
replay, pending-feedback isolation, budget exhaustion, missing labels and
stationary/drift/adversarial audit streams.

## REQ-VICTRIS-9811-TECP

V30 SHALL adapt arXiv:2509.00461 entropy nonconformity and split-conformal
rank ceil((n+1)(1-alpha)) to finite legal action sequences. Sum Shannon entropy
of each candidate's declared action distributions; calibrate one correct action
score per independent case. Candidate completeness, frozen scoring and
exchangeability are necessary for marginal coverage, not arbitrary pointwise
correctness. Insufficient calibration SHALL return full support.

SCENARIO-VICTRIS-9811-TECP: hand entropy/rank, zero-probability terms,
empty calibration, invalid distributions, independent held-out coverage and
candidate-set membership.

## REQ-VICTRIS-9811-ARCHIVE

Authenticate Exp9798 SHA256
1e2409268e9ca8935e891b2048c464cf45839a0aa7f532eef5205e7a12498f08.
Preserve v1_exp9258 through v29_exp9798 utility records unchanged and append
v30_exp9811. Evaluate all 435 synthetic pairings and independently calibrate
and evaluate future-block performance Conformal Elo intervals for every
archived generation. Clearly distinguish prediction intervals from confidence
intervals on latent strength. Never infer live strength from synthetic outcomes.
Compose all three guards with legal energy fallback and measure full ticks.

SCENARIO-VICTRIS-9811-ARCHIVE: pinned lineage, archive tampering, independent
random streams and case identities, 30 interval rows, legal ticks and cold replay.

## REQ-VICTRIS-9811-QUALIFY

Only new V829 module, runner and tests plus this spec and generated evidence
may change. Freeze all older Victris bytes. Require current tests plus AST-found
existing importers, zero missing/excluded owned statements, scoped Ruff and
format, strict mypy, spec coverage, independent foreign-CWD cold replay,
adversarial verifier max_severity=0 with no warnings/criticals, and strict row
lint. Missing checks fail. Use gate_policy=current_milestone_only_v1. Only the
external 1000 ms reply budget gates timing. Run historical Victris tests and
the repository Python suite once afterward in a combined <=600s non-blocking
health_run with exact failures/timeouts and affects_gate=false. Emit cumulative
monotonic phases, runner identity and authenticated work receipts. Without
arena matches, readiness one is an offline complete_null_victris_v30_scrc_ocpq_tecp,
with no model loads, no generated tokens and no established arena strength.
Conductor owns ops/status/traceability reconciliation for this invocation.
Applicable E2E is full legal policy ticks and foreign-CWD fresh-process replay.

SCENARIO-VICTRIS-9811-QUALIFY: inclusive external budget, fail-closed checks,
health-independent readiness, source/work/reduction tamper rejection and real
CLI success/refusal with exact owned coverage.

## REQ-VICTRIS-9824-SAFER

V31 SHALL add a read-only composition with v30_exp9811. Stage one SHALL choose
the minimum declared candidate budget whose exact one-sided Clopper-Pearson
Beta(1-delta/K; errors+1,n-errors) upper bound is at most alpha, using delta/K
for simultaneous budget search. Empty or all-error samples have upper bound one.
Stage two SHALL use a disjoint held-out fold, restricted to cases with an
admissible candidate inside the chosen budget, and select the smallest threshold
satisfying (filter_errors+1)/(accepted_n+1) <= beta. Missing evidence abstains.
The SAFER adaptation requires IID cases, fixed scoring and exchangeable future
cases; it does not certify singleton actions after intersecting other guards.

SCENARIO-VICTRIS-9824-SAFER: independent binomial-tail inversion, edge counts,
search multiplicity, CRC rank/ties, disjoint identities, empty folds, invalid
inputs and nontrivial accepted/rejected predictions.

## REQ-VICTRIS-9824-REPLAY

A bounded per-regime calibration replay buffer SHALL store labeled calibration
examples held out from learning. After scoring changes it SHALL rescore retained
examples with the current scorer and fit the Mondrian split rank
ceil((n+1)(1-alpha)); insufficient or stale calibration returns full support.
Regime keys include opponent, board and pressure context. Per-regime capacity
and total regime count SHALL be bounded. Eviction, additions and model-version
changes cannot silently reuse stale quantiles. Finite-sample validity requires
exchangeability within a regime and calibration data independent of training;
arbitrary opponent shifts have no unconditional guarantee.

SCENARIO-VICTRIS-9824-REPLAY: rescore changed mechanisms, task isolation,
finite-sample ranks, capacity/LRU eviction, duplicate retained identities, stale
version refusal and sequential synthetic shift audits with independent labels.

## REQ-VICTRIS-9824-SHIFT

A condition-aware score guard SHALL latch conservative fallback immediately on
new pressure/context, excessive paired solo/context score movement or detected
reference/window CDF drift. Fresh condition-specific labeled calibration and
rescoring SHALL be required before clearing the latch. This is a diagnostic
guard motivated by arXiv:2609.04445, not a distribution-free adversarial detector.
Compose it with the inherited policy and legal energy fallback without editing
any earlier Victris module. Only the external inclusive 1000 ms reply budget
may gate wall-clock latency; no new test asserts measured latency.

SCENARIO-VICTRIS-9824-SHIFT: unchanged scores, targeted pressure, context
changes, latched recovery, distribution drift, missing calibration and legal
full policy turns.

## REQ-VICTRIS-9824-QUALIFY

Authenticate Exp9811 SHA256
a42d4f2ce9d7c135bc275f1a36b826694d843124dabecbb60c19523c1af017c7.
Preserve all thirty archive utilities and append v31_exp9824. Evaluate 465
synthetic pairings and independent future-block calibration/evaluation for all
31 generations; call these offline surrogate self-play, never arena matches.
Current checks include owned tests, all AST-detected importers, 100 percent
owned statements with zero exclusions, scoped Ruff/format, strict mypy, spec
coverage, foreign-CWD cold replay, semantic adversarial verification and strict
row consistency. Missing checks fail closed. Every readiness artifact SHALL use
gate_policy=current_milestone_only_v1. Historical suites including the exact
pytest tests/python -q command run once after gates within a combined 600s
health_run, recording failures/timeouts with affects_gate=false. Publish hashed
bulky sidecars, cumulative monotonic phases, runner identity, source/log receipts
and all required fields. Without arena evidence use complete_null_victris_v31_safer_continual_cal,
readiness one only after current checks pass, and heldout_matches_played=0.
Conductor owns ops/status/traceability reconciliation for this invocation.
Applicable E2E: full legal policy ticks and a real fresh-process foreign-CWD replay.

SCENARIO-VICTRIS-9824-QUALIFY: source/work/reduction tamper rejection, real CLI
replay and date refusal, exact archive lineage, fail-closed coverage/checks,
AST importer inspection and health-independent verdict reduction.
