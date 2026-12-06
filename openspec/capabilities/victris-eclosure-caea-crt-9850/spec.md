# Victris FR-11 v33: exact finite-state recertification and targeted rollback

## REQ-VICTRIS-9850-ECLOSURE
Implement 2610.35821 equations 3.4/3.7 on the complete two-type, two-label
calibration space with loss g(z)(1-lambda), g in {1/2,1}, alpha=1/2.
Use rational arithmetic to enumerate every augmented multiset, including repeated
labels. Recertification must preserve every state budget, dominate envelope CRC,
and strictly recover unused slack. Implement randomized e-BH recertified tails
from equation 4.5, verify each rank's charge, baseline containment, and integrate
FDR exactly over a specified finite e-value law and every null subset.

### SCENARIO-VICTRIS-9850-ECLOSURE
Independent held-out loss sums, saturated and zero e-values, tied ranks, invalid
levels and repeated recertification establish the finite-support theorem. No
claim is made about unenumerated observation spaces.

## REQ-VICTRIS-9850-CAEA
Implement 2605.06788 two-way filtration: intersect longest eligible prefix and
suffix; score labelled calibration trajectories by the smallest inclusion
threshold. Preserve full-space and empty-space sentinels and corrected split
conformal ranks. Prediction must not consume decisive-step labels. Verify exact
exchangeable leave-one-out rank coverage, synthetic single-error isolation, and
rollback from the earliest retained step with the original prefix unchanged.

### SCENARIO-VICTRIS-9850-CAEA
Use observed transition residuals as a disclosed synthetic scorer. Independently
check interval nesting, singleton and ambiguous sets, warmup and rollback repair.
Coverage concerns the decisive-step set, not arbitrary causal attribution.

## REQ-VICTRIS-9850-CARE
Order candidate policies using only independent out-of-fold training scores.
Run exact binomial fixed-sequence tests on fresh IID Bernoulli document losses,
stopping at the first non-rejection. Enumerate the complete multinomial sampling
law and prove exact FWER <= delta; report the assumed law and rational result.
An uncertified family uses a predeclared zero-risk review-all fallback and never
empties the legal action set. This is a CARE-inspired binary-loss specialization.
Implement an analytic scalar CRT specialization differentiating through envelope
CRC on training folds. Compare its gradient with finite differences and refreeze
the fitted parameter before independent risk calibration. No neural training or
clinical replication is claimed. CRT is NeurIPS 2025; CARE v2 is ML4H 2026.

### SCENARIO-VICTRIS-9850-CARE
Check fold custody, exact first-null error control, rejected-family fallback,
gradient arithmetic, fresh calibration and zero empty-set cliff.

## REQ-VICTRIS-9850-QUALIFY
Authenticate frozen Exp9837 SHA256
38f144a48aee39daf00dbeb110fcb80dc26409f487358b2c1fbab1fac80697d4.
Preserve its 32 utility rows and append actual legal v33 policy utilities.
Evaluate all 528 synthetic Bradley-Terry pairs over 33 generations, using
independent fitting, calibration and evaluation streams. Conformal Elo intervals
predict future synthetic performance blocks, not latent arena strength.
Record LACI verified citation 2611.37953 and the historical 2611.36016 mismatch.
Compose new risk controls with frozen v32 policy decisions and released feedback.

### SCENARIO-VICTRIS-9850-QUALIFY
Require owned tests plus every AST-discovered importing test, 100% statement
coverage on both implementation files with zero exclusions, ruff, format, strict
mypy, spec references, source authentication, foreign-CWD replay, adversarial
max_severity zero and strict verdict-row consistency before publication.
Gates use current_milestone_only_v1 and fail on missing evidence. The external
1000 ms reply budget is the only latency assertion. Run bounded historical and
repository-wide health checks after gates; record failures and timeouts with
affects_gate=false. Use E2E-018/021 lifecycle and tamper-replay patterns.
Without arena_sim: null verdict, zero held-out matches, no arena strength claim,
readiness one only if all current gates pass. Installed simulator availability
alone cannot produce a positive verdict. Publish measured durations, raw receipts,
complete required schema and deterministic evidence; conductor reconciles ops.

Implementation: python/carnot/victris/eclosure_caea_crt_9850.py and
scripts/experiments/experiment_9850_v832_victris_eclosure_caea_crt.py.
Tests: tests/python/test_victris_eclosure_caea_crt_9850.py.
