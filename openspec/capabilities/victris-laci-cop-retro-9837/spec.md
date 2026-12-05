# Victris FR-11 v32: local coverage, optimistic CDF and retrospective alignment

## REQ-VICTRIS-9837-LACI
Track released prediction errors in a bounded operational window and report both
local and global miscoverage. Apply local-error weighting to ACI, retaining
unclipped adaptive levels and full/empty support sentinels. The supplied citation
2611.36016 resolves to AbstentionOPSD; use verified LACI 2611.37953 instead and
preserve this correction in the required laci_summary_2611_36016 field.

### SCENARIO-VICTRIS-9837-LACI
A short burst of misses after a long covered prefix is visible locally despite
small global error. Exact update arithmetic, window eviction and invalid inputs
are tested. No arbitrary-window coverage guarantee is claimed.

## REQ-VICTRIS-9837-COP
Use COP equations 4 and 5 (2512.07770): update the primary radius from the actual
issued interval error, then refine it with the past-score empirical CDF. Disable
optimism on local alarms; retain the unprojected OGD radius and bounded hints.
Test predictable shrinkage, adversarial alternating scores and the telescoping
coverage identity. Never claim per-action safety from long-run calibration.

### SCENARIO-VICTRIS-9837-COP
Predictions freeze before labels; duplicate or missing releases fail closed.
CDF extremes, negative radii, warmup and fallback are tested independently.

## REQ-VICTRIS-9837-RETRO
Recompute every retained residual with the exact intercept-only linear-smoother
LOO formula after each release. Use bounded rolling memory, Jackknife+ endpoints
and released-error adaptive levels. This is an intercept-only specialization of
2511.04275, not the paper's general KRR benchmark or guaranteed shift recovery.

### SCENARIO-VICTRIS-9837-RETRO
Closed-form residuals and interval endpoints match independent leave-one-out
refits. Existing residuals change after a shift, with no current-label leakage.

## REQ-VICTRIS-9837-QUALIFY
Add only V831-owned code; preserve older Victris source bytes. Authenticate
Exp9824 and extend its 31 utilities to 32 generations. Exercise stable, abrupt,
gradual and recurrent shift streams with prediction-before-release traces and
progress every eight generations. Fit 496 synthetic Bradley-Terry pairings with
independent calibration and evaluation streams; intervals predict synthetic
64-trial performance blocks, never latent arena strength. Compose the three
controllers with the frozen v31 legal policy and released feedback.

### SCENARIO-VICTRIS-9837-QUALIFY
Require owned tests and all AST-discovered importing tests, 100.0 percent owned
statements with zero exclusions, ruff, format, strict mypy, spec coverage,
outside-checkout cold replay, unchanged adversarial verifier max severity zero
and strict verdict row consistency. Missing checks fail. Gate policy is
current_milestone_only_v1; only external max_tick_ms <= 1000 gates latency.
Run historical tests and .venv/bin/pytest tests/python -q after gates under
process safety limits; record ran/passed/failed/timeouts/wall_time_s and
affects_gate=false. Test health independence, absent and installed simulators,
CLI success/refusal, source/data/reduction tamper rejection and cold replay
(E2E-018/021 lifecycle pattern). Installed arena_sim runs exact held-out rows;
absent arena_sim means null, zero matches and no strength claim. Publish complete
schema and current-work receipts only after checks, then stop. Conductor owns
ops/status/changelog/traceability reconciliation.

Implementation: python/carnot/victris/victris_laci_cop_retro_9837.py and
scripts/experiments/experiment_9837_v831_victris_laci_cop_retro.py.
Tests: tests/python/test_victris_laci_cop_retro_9837.py.
