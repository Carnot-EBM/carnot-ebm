# V831 FEVER shifted continuous self-learning (Exp9839)

## REQ-REPORT-9839-AUTH: Isolated authenticated cross-corpus inputs
Authenticate Exp9830 cohort, Exp9836 static/online views and Exp9825 fitted QA
heads by SHA256. Require exactly 450 TRAIN, 150 CAL and 300 TEST claims, unique
FEVER identities, matching public roster and feature names. Own all cohort
helpers locally; import neither Exp9838 nor Exp9825 implementation modules.
TEST outcomes must never be decoded; label reads permit only TRAIN450 or CAL150.

### SCENARIO-REPORT-9839-AUTH
Reject changed public bytes, roles, identities, features and any TEST label request.

## REQ-REPORT-9839-LEARN: Nine causal arms with CAL rollback
Use the six Exp9826 adaptive arms with identical objectives, spline bases,
optimizer, regularization and temperature bounds. Offset frozen Exp9825 QA
localized and probability heads. Frozen QA controls retain their corresponding
prior; frozen FEVER prevalence is the preregistered balanced 0.5 constant.
Fix residual feature scales from public block one. Predict and durably seal all
nine arms for block b before releasing any of its outcomes. Fit only cumulative
released TRAIN blocks. Accept each candidate iff CAL150 logloss does not increase.
STREAM450 sorts TRAIN450 by answer length then selection order into 15 blocks of30.

### SCENARIO-REPORT-9839-LEARN
Check gradients, exact initial priors, vector refit sensitivity, CAL-only rollback,
no future outcome fitting and frozen-arm stability.

## REQ-REPORT-9839-RECOVERY: Real exit73 and exact resume
Run fresh uninterrupted, hard-exit and resume subprocesses. Exit73 with seven
completed blocks and the next prediction block sealed before release. Require
bit-exact full states, all15 stream blocks and final TEST300 probabilities.

### SCENARIO-REPORT-9839-RECOVERY
Verify real exit sequence 0/73/0, 210 released labels at crash, complete event
ordering and rejection of changed checkpoint/request hashes (E2E-020).

## REQ-REPORT-9839-SHADOWS: Non-interfering causal diagnostics
Retain V830 through V825 diagnostic proxies and add V831 LACI2611.36016
local-window miscoverage, COP2512.07770 optimistic interval width,
Retrospective-OCP2511.04275 leave-one-out residual shift and PriceCheck2609.37493
fixed-sequence binomial testing. Seal traces by SHA256. Use only earlier released
residuals for pre-block settings. Label these as paper-inspired heuristic proxies,
with no theorem reproduction or target coverage certificate claimed.

### SCENARIO-REPORT-9839-SHADOWS
Shadows leave learner state unchanged; future labels cannot change earlier traces.

## REQ-REPORT-9839-SEAL: Pre-audit null publication
Seal stream predictions, events, block heads, final TEST predictions and shadows.
Outside-checkout cold replay authenticates evidence and reproduces every stream
and TEST probability exactly. Publish verdict_class=null and complete_null_v831_fever_shifted_learning
when current qualification passes; disqualified otherwise. Efficacy belongs to Exp9840.

### SCENARIO-REPORT-9839-SEAL
Rehashed tampered predictions or transforms must fail replay; no TEST efficacy claim.

## REQ-REPORT-9839-GATES: Current-code-only qualification
Publish gate_policy=current_milestone_only_v1. Gate owned pytest plus AST-discovered
existing test consumers, 100 percent owned statements without exclusions, Ruff,
format, strict mypy, spec references, isolation, recovery, cold replay, adversarial
max_severity=0 and strict row lint. Run the repository suite once afterward with
a process safety cap; record health failures/timeouts without affecting readiness.
Timing is measurement only. Conductor owns ops and traceability reconciliation.

### SCENARIO-REPORT-9839-GATES
Exercise failure gates, AST import detection, CLI paths, process timeout/heartbeat,
coverage accounting and non-gating historical failures. Never publish a win.
