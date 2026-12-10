# V847: Separate padding and batch effects

## Requirements

- REQ-V847-FACTORIAL-1: Authenticate Exp10029, its first 100 TEST300 items, and the frozen Exp10026 heads.
- REQ-V847-FACTORIAL-2: Run C0, C1, C2, and C3 in fresh GPU1 processes under exclusive leases.
  Keep n_ctx=2048 and flash_attn=True. Keep all other frozen runtime settings.
  Score 200 forwards per cell. Generate no tokens. Open no TEST300 labels.
  Let Llama.eval split C2 into native batches. Save atomic hashed cell receipts.
- REQ-V847-FACTORIAL-3: Measure both batch effects, both padding effects, and the signed factorial interaction.
  Use ((C3-C2)-(C1-C0)) before taking absolute values.
  Measure full logits, energy features, frozen probabilities, and conformal scores.
  Compare C0 and C3 with Exp10029. Retain 100 matched item rows.
- REQ-V847-FACTORIAL-4: Gate only owned code and tests that directly import changed modules.
  Require strict types, lint, spec links, cold replay, and 100.0 percent owned statement coverage.
  Use one verifier predicate for clean, info, warning, and critical reports.
  Run older tests after gates. Bound health work to 180 seconds. Record each failure and timeout.
- REQ-V847-FACTORIAL-5: Seal task identity, clocks, telemetry, checks, and results with SHA256.
  Use blocked_no_run for every blocked verdict. Use model_load_no_generation for completed inference.
  Keep verifier_is_oracle=false. Keep health results outside readiness calculations.
- REQ-V847-FACTORIAL-6: Print timestamped progress before and after each long call.
  Keep heartbeats below 60 seconds. Stop measurement at 3300 seconds.
  Reserve 1200 seconds for checks and 300 seconds for publication.

## Scenarios

- SCENARIO-V847-FACTORIAL-1: Reject changed source hashes, cohort order, model bytes, or evaluator exposure.
- SCENARIO-V847-FACTORIAL-2: Complete four fresh cells with 800 live forwards and task-linked GPU1 leases.
- SCENARIO-V847-FACTORIAL-3: Recover a nonzero interaction from four signed cells. Reject missing cells and altered operands.
- SCENARIO-V847-FACTORIAL-4: Pass owned tests, strict mypy, lint, format, spec coverage, and outside-checkout replay.
  Check all verifier severity branches. Verify completed and blocked synthetic payloads with the real verifier.
- SCENARIO-V847-FACTORIAL-5: Keep failed health checks outside scores. Reject rehashed aggregate or evidence changes.
- SCENARIO-V847-FACTORIAL-6: Preserve honest blocked receipts after native failure or the safety deadline.
