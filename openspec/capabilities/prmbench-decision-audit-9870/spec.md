# PRMBench sealed decision audit (Exp9870, V833)

## REQ-REPORT-9870: Authenticate before one evaluator opening
Authenticate pinned Exp9862/9867/9868/9869 artifacts, the public protocol,
prediction seals, fitted heads, and checkpoints before reading evaluator bytes.
Require exactly 200 unique TEST200 question identities and complete sealed arms.
Require a read-only 0444 vault. Persist an exclusive opening receipt before the
single read. Restarts and replay use the retained authenticated label subset.
No fitting, inference, threshold selection, or TEST-based tuning is permitted.

### SCENARIO-REPORT-9870-SEALS
Tampered bytes, duplicate/missing identities, invalid probabilities, exposed
producer labels, changed policies, or a second evaluator opening fail closed.

## REQ-REPORT-9870-SCIENCE: Reduce the frozen experiment honestly
Use 10,000 paired replacement draws of 200 questions, seed 9862, linear
quantiles at .025/.975; redraw single-class samples with the same RNG stream.
Share draws across static, dual-pass, four-source transfer and online contrasts.
The primary localized energy versus probability/length contrast requires both
strictly positive lower bounds, nonempty acceptance in both arms, and energy
accepted risk no greater than control. Independent generalization additionally
requires the balanced independent TEST200 support and frozen donor controls.
Auxiliary wins cannot promote a failed primary to positive.
Retain all 13 static arms, six online arms, all 200 per-unit rows, eight reasoning
categories, stable length tertiles, CRC feasibility diagnostics and an explicitly
descriptive BayesianPRM-inspired conservative uncertainty slice. Literature
anchors are inherited operator references, never claims of reproduced models.

### SCENARIO-REPORT-9870-SCIENCE
Compare tied-score bootstrap results to an independent scalar reference.
Undefined risk, zero lower bounds, or empty acceptance cannot pass the primary.
Slices partition the complete panel and never select policies or affect scores.

## REQ-REPORT-9870-CERT: Apply sealed certification lanes
Report Lane A SAFER CP, SCoRE marginal-risk deployment and SCRC Hoeffding;
Lane A calibration reuse prevents an independent certificate. Report Lane B
TRAIN300 OOF quantile FST-CP at per-arm and family-adjusted delta and e-Closure
at alpha .1/.2/.4. Recompute deployment masks from frozen policies and compare
against sealed per-unit masks. The primary FST alpha .1 score uses the fixed
localized arm and family-adjusted policy, nonempty acceptance and risk <= .1.
Keep conditional binomial accepted-risk and expected wrong-submission loss
separate. Balanced selection establishes neither iid nor exchangeability.

### SCENARIO-REPORT-9870-CERT
Empty acceptance stays undefined. Policy/mask drift and pure-CAL reuse fail.
No certificate is inferred from e-Closure expected-loss control.

## REQ-REPORT-9870-GATES: Validate changed code before publication
Require owned pytest plus every existing AST test importer, 100.0% statement
coverage with zero exclusions, ruff, format, strict mypy, spec references,
nonmutation, outside-checkout replay, adversarial max_severity 0 and strict
row lint. Use gate_policy=current_milestone_only_v1. Missing or failed checks
produce a disqualified audit. A complete audit is positive only when independent
generalization is 1; otherwise it is a complete scientific null. Run bounded
historical E2E and `.venv/bin/pytest tests/python -q` after gates, record all
failures/timeouts in health_run with affects_gate=false. Timings never gate.

### SCENARIO-REPORT-9870-GATES
Replay rebuilds science from retained labels and rejects rehashed row, score,
identity, gate-log or opening-receipt tampering without reopening the vault.
Health failures cannot affect verdicts. Flush progress at phase boundaries and
at least every 60 seconds. Write only V833-owned source and evidence files.
