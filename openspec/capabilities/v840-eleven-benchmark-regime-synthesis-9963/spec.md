# V840 eleven benchmark regime synthesis (Exp9963)

## REQ-SYNTHESIS-9963-1: authenticated, closed roster
Authenticate the ten operator-pinned audit byte streams and a captured SHA256 of
live Exp9960 before extracting aggregate fields. Include exactly 11 benchmarks,
3,200 sealed TEST items. Never load a model, read raw vault files, refit a head,
recalibrate thresholds, select cohorts, or access item labels.

## REQ-SYNTHESIS-9963-2: exact, directional evidence
Preserve exact localized_contrastive_energy and probability_length_rich AUROC
and Brier, their primary paired bootstrap contrast and CI95, all online contrasts,
Pure-CAL FST-CP evidence at alpha 0.10/0.20, and every static frozen transfer arm.
Absent certification is unavailable, never false certification. All deltas favor
energy: AUROC(t)-AUROC(c), Brier(c)-Brier(t). Distinguish wins, losses, and
inconclusive intervals without declaring equivalence.

## REQ-SYNTHESIS-9963-3: prespecified aggregate statistics
Use DerSimonian-Laird inverse-variance random effects for both deltas overall,
within all five Mycelium-inspired regimes, and after each single benchmark
omission. Estimate variance as ((bootstrap upper-lower)/(2*1.959963984540054))^2;
this normal approximation does not recover bootstrap covariance. Report tau2,
Q, I2 percent, weights and normal CI95. Singleton pools have tau2/I2 zero by
convention. Reject malformed, nonfinite or zero-width intervals.
Regimes are interpretive, fixed by task semantics before pooling: dialogue and
summarization are grounded long-form synthesis; QA, FEVER, README, tool-output
and NLI-FEVER are grounded short QA/claim; PRMBench and GSM-Plus are math/step
reasoning; MMLU-Pro is non-executable expert MC; general is open-domain ungrounded.
This adapts the supplied Mycelium anchor, not a reproduction of that paper.

## REQ-SYNTHESIS-9963-4: transfer and qualification
Build an 11x11 source-to-target matrix with lists preserving every transfer
variant, including combined heads. Unmeasured cells remain empty and diagonal
cells are not zero-shot. Do not infer reverse directions or missing scores.
Report online matched probability comparisons and frozen-prior comparisons
separately; calibration certification is conditional and never a target guarantee.

## REQ-SYNTHESIS-9963-5: publication and verification
Pin experiment_id integer 9963, task_id exp9963-eleven-benchmark-regime-synthesis,
and milestone 2026.12.840. Ready requires every required owned-code check,
including AST-discovered test consumers, to pass and exact 100.0 percent owned
statement coverage with zero exclusions. Unified verifier accepts clean or
info-only loaded reports, fails closed on warning, critical, crash or timeout.
Positive requires BOTH overall lower bounds strictly positive; otherwise null.
Failed owned qualification yields disqualified. Historical health never changes
a gate, score or verdict and records all failures/timeouts and full captured logs.
Clock begins at runner entry. Append disjoint monotonic phase spans. Measurement
stops by 3300 seconds; all subprocesses have safety deadlines and progress.
Outside-checkout replay reauthenticates sources and recomputes every science
field and its checksum, rejects tampering. Publish only after artifact checks.

## Scenarios
- SCENARIO-SYNTHESIS-9963-1: hash drift and missing/malformed fields fail closed.
- SCENARIO-SYNTHESIS-9963-2: known analytic pools and all 11 omissions agree.
- SCENARIO-SYNTHESIS-9963-3: clean/info pass; warning/critical/crash/timeout fail.
- SCENARIO-SYNTHESIS-9963-4: real roster replays outside checkout; mutations fail.

## Verification
Owned unit tests, AST import discovery, exact statement coverage, ruff check,
ruff format --check, mypy --strict, spec coverage, cold replay, unified adversarial
verification and strict row lint. Post-gate time-limited E2E-018/E2E-021 and full
Python suite are health only. Ops/status/traceability reconciliation is delegated
to the conductor by the operator; no changes to those shared files.
