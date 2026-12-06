# Victris v34: delayed feedback, Bayesian rewards, online shielding

Status: implemented; qualification is recorded by the experiment artifact.
Scope: FR-11, deterministic finite-support offline controllers; no arena strength claim.

## REQ-VICTRIS-9863-CAOCRC
Maintain a finite tracking buffer. Draw independent proxy lifetimes from a declared
nonincreasing survival function, evict expired entries, and discard untracked,
expired and duplicate feedback. Released bounded losses update the risk radius by
eta * (loss - target) / (delivery_probability * survival(delay)). Record capacity
saturation separately: IPW does not erase saturation bias. Use a known independent
delivery probability; do not infer it from selected feedback. No unseen label may
influence tracking. Validate all probability, capacity, time and loss inputs.

### SCENARIO-VICTRIS-9863-CAOCRC
Check exact survival probabilities and unsaturated expected IPW updates, delayed
release, capacity saturation, expiry, dropped feedback, duplicate rejection and
seeded reproducibility. Higher observed risk expands the radius.

## REQ-VICTRIS-9863-BAYES
Maintain ensemble reliability beliefs in log space with tempered binomial
log likelihood. Keep those beliefs separate from inference-time exponential
lower-reward reweighting. Expose epistemic variance and policy conservatism
separately. Conservative expected reward must not exceed reliability-only reward.
This is a finite ensemble calculation, not a trained amortized belief network.

### SCENARIO-VICTRIS-9863-BAYES
Compare with a hand-computed posterior; reject invalid domains; exercise long
likelihood sequences, equal rewards and severe optimistic policy shifts.

## REQ-VICTRIS-9863-OCS
Before execution, apply an online conformal abstention cutoff to a bounded risk
score adjusted by declared exogenous and endogenous score shifts. Keep a legal
fallback available. Update only from released binary feedback using executed
unsafe loss minus target. Track the frozen execution decision. Never consult a
current label before deciding. Claim bounded cumulative loss only for the declared
immediate full-feedback fixture, not arbitrary delayed or adversarial arena data.
OCS bibliographic descriptor supplied by V833: OpenReview, September 2026; exact
paper identifier unavailable. Do not invent a URL or claim a verified replication.

### SCENARIO-VICTRIS-9863-OCS
Exercise cold abstention, acceptance, fallback, both coupled shifts, and cutoff
adaptation; verify the telescoping cumulative risk identity on a finite stream.

## REQ-VICTRIS-9863-ARCHIVE
Authenticate Exp9850 SHA256
`d84166407f4d97b65bc08f3c1ece5363796deb61e44cd506da485e4b0e7c66e6`.
Preserve v1..v33 names and utility rows byte-semantically; append v34_exp9863.
Fit 561 synthetic Bradley-Terry pairs across 34 generations with disjoint seeded
calibration and evaluation blocks. Report corrected-rank conformal intervals.
Synthetic Elo is not arena strength. Print progress every five generations.

## REQ-VICTRIS-9863-QUALIFY
Gate only current owned code and AST-discovered test consumers. Require executed
owned pytest, 100.0% statement coverage of module and runner, zero exclusions,
ruff, formatting, strict mypy, spec coverage, outside-checkout cold replay,
adversarial verifier max_severity 0 and strict verdict-row consistency. Missing
checks fail closed. Only the external 1000 ms reply budget is a timing gate;
measure all other timings without pass/fail thresholds. Record a bounded post-gate
repository health run including the full `.venv/bin/pytest tests/python -q`
invocation, every observed failure and timeout; health never affects readiness.
Detect local arena_sim. Without held-out arena matches, qualify only null and
report zero matches and no established arena strength, even if installed.
Use gate_policy=current_milestone_only_v1 in scored artifacts. Bind deterministic
work and sources with SHA256 and reject replay tampering. Publish the complete
required schema only after owned validation. Keep existing Victris code and the
conductor untouched; ops/traceability reconciliation belongs to the conductor.

### SCENARIO-VICTRIS-9863-QUALIFY
Exercise missing/failed gates, missing/excluded coverage, AST consumers, malformed
history, authentic cold CLI replay, rehashed work and aggregate tampering, bounded
health failures/timeouts and successful/failed publication reduction. Apply the
source-custody and negative-replay principles of E2E-018 and E2E-021.

## References
- https://arxiv.org/html/2611.17059v1, Algorithm 1 and equations 19–23.
- https://arxiv.org/html/2610.23223v1, equations 7 and 9.
