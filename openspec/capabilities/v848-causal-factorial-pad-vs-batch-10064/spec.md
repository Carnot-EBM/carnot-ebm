# V848: Measure the padding and batch factorial

## Requirements

- REQ-V848-FACTORIAL-1: Authenticate the frozen model, Exp10029 cohort, and public frozen heads.
  Use the same first 100 TEST300 items. Open no evaluator labels.
- REQ-V848-FACTORIAL-2: Run four fresh GPU1 processes under exclusive GpuLease ownership.
  Use C0=(512,512), C1=(512,1024), C2=(1024,512), and C3=(1024,1024).
  Each pair states padding and batch size. Match microbatch size to batch size.
  Keep context capacity at 2048. Keep all other qualified runtime settings.
  Run 200 forwards per cell. Generate no tokens. Let Llama.eval split C2 into two native chunks.
- REQ-V848-FACTORIAL-3: Compute both batch effects, both padding effects, and signed interaction before absolute summaries.
  Use (C3-C2)-(C1-C0). Measure full logits, energy, probabilities, and frozen conformal scores.
  Compute each main effect as the mean of its two paired effects.
  Report the C2 versus C0 zero-shift audit. Report drift against Exp10029 for C0 and C3.
- REQ-V848-FACTORIAL-4: Gate only owned files and existing tests that import owned modules.
  Require tests, strict types, lint, format, spec links, and 100.0 percent owned statement coverage.
  Require CPU replay outside the checkout. Use one predicate for all four verifier severity branches.
  Run the real adversarial verifier on full-schema completed and blocked synthetic payloads. Require zero flags.
  Run older suites after gates. Bound health work to 180 seconds. Record all failures and timeouts.
  Health results and measured timing never affect readiness.
- REQ-V848-FACTORIAL-5: Seal identity, clocks, telemetry, evidence, and results with SHA256.
  Store detailed arrays in hashed sidecars. Keep the primary JSON below 2000000 bytes.
  Keep 100 compact item rows in rows and per_unit_rows. Nest planned budgets in run_spec.
  Emit only total_live_forwards as the top-level forward count. Emit no top-level slice bounds.
  Use blocked_no_run for blocked verdicts. Use model_load_no_generation for completed inference.
  Set verifier_is_oracle=false. Bind milestone, task, experiment, and integer seed to V848.
- REQ-V848-FACTORIAL-6: Print timestamped progress at phase boundaries and around every long subprocess.
  Print heartbeat lines within 60 seconds. Stop measurement by 3300 seconds.
  Reserve 1200 seconds for verification and 300 seconds for publication.

## Scenarios

- SCENARIO-V848-FACTORIAL-1: Reject changed hashes, cohort order, model bytes, or evaluator exposure.
- SCENARIO-V848-FACTORIAL-2: Complete all four cells with 800 forwards and separate GPU1 process receipts.
- SCENARIO-V848-FACTORIAL-3: Recover signed effects from distinct synthetic cells. Reject altered logit operands.
- SCENARIO-V848-FACTORIAL-4: Pass owned tests and all required checks. Check clean, info, warn, and critical reports.
  Check production-count completed and blocked payloads with the real verifier. Assert zero flags.
- SCENARIO-V848-FACTORIAL-5: Replay hashes and aggregates. Reject changed sidecars and rehashed aggregate edits.
  Keep compact publication below 2000000 bytes. Keep health failures outside readiness.
- SCENARIO-V848-FACTORIAL-6: Preserve blocked receipts after native failure, missing source data, or the safety deadline.
