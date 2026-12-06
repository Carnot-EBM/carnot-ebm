# PRMBench Shard B live logits (Exp9865, V833)

## Requirements

- **REQ-REPORT-9865-AUTH**: Authenticate pinned Exp9861 retained-runtime score 1,
  Exp9862 cohort score 1 and Shard B hash, Exp9774 runtime and V832 retro.
  Match the retained GPU1 flash-attention, FP32 cuBLAS, no-graphs runtime,
  model/native hashes and literal sealed token boundaries. Reject label paths
  before hashing or opening them; never follow evaluator-label references.
- **REQ-REPORT-9865-COLLECT**: Own exactly one GPU1 model under exclusive
  GpuLease. Collect public selection_order 200:400 in order, retaining TRAIN300 for
  200:300 and CAL100 for 300:400, 400 collection forwards,
  right padding to 512 and clearing native memory before each pass. Generate
  zero tokens. Archive every tenth dual-pass pair (20 pairs), with SHA256.
  Repeat indices 0, 50, 100 and 150 (8 additional validation forwards), and
  require exact equality. Record collection and validation forward counts
  separately. Preserve partial evidence and release the lease on failure.
- **REQ-REPORT-9865-FEATURES**: Reuse frozen float64 energy/probability vectors;
  retain per-token M=-logsumexp(z), E_tok=-z[a], nll=logsumexp(z)-z[a],
  entropy=-sum(p log p), D_t=logsumexp(z_(t+1))-z_t[a_t], and conditional
  minus unconditional context differences. DeltaPRM diagnostic is -delta_nll
  per token and its mean. Do not relabel this as paper-defined Stepwise MIG.
  Record the preregistered MIG formula and an unmeasured diagnostic because
  reference answers and extra prefix probes are absent from sealed dual passes.
- **REQ-REPORT-9865-PROVENANCE**: Include current invocation receipts,
  GPU1 utilization/VRAM samples, runner identity, concurrent_model_count=1,
  runner_selection=single_gpu_leased_gpu1, generated_tokens=0 and
  label_access_count=0. Phase timings are durations of explicit disjoint
  monotonic launch/model_load/compute/validation/publication intervals.
  Report timings without imposing scientific speed gates. Stop live collection
  at 3300 seconds from launch and reserve verification/publication budget.
- **REQ-REPORT-9865-GATES**: current_milestone_only_v1 requires nonempty executed
  owned pytest plus AST-discovered test importers, 100% statements with no
  exclusions, ruff, format, strict mypy, spec references, outside-checkout cold
  replay, adversarial JSON max_severity==0 and strict verdict-row lint.
  Readiness is collection integrity, not efficacy. Reject missing checks.
  Run bounded repository pytest health after gates, recording every failure or
  timeout with affects_gate=false. Never let health change the score.
- **REQ-REPORT-9865-PUBLISH**: Publish canonical experiment_9865_v833_prmbench_logits_b.json
  only after validation; include all requested schema fields, authenticated
  feature and raw-pair sidecars, checksum and health evidence. Successful
  collection is complete_positive_v833_prmbench_logits_b; failed integrity is
  complete_disqualified_v833_prmbench_logits_b. Cold replay recomputes archived
  features, checks all code/source hashes and rejects changed evidence.

## Scenarios

- **SCENARIO-REPORT-9865-AUTH**: CPU fixtures authenticate valid public shards;
  reject labels, changed authorities, altered configuration and token drift.
- **SCENARIO-REPORT-9865-FEATURES**: Independent small matrices check all token
  formulas and context signs; invalid logits fail without made-up values.
- **SCENARIO-REPORT-9865-COLLECT**: Fixture model exercises all 200 slots,
  twenty archives, four repeats, failure cleanup and real invocation receipts.
- **SCENARIO-REPORT-9865-GATES**: Fixture orchestration covers strict validation,
  informational verifier notes, missing gates, health failures/timeouts and CLI.
- **SCENARIO-REPORT-9865-PUBLISH**: Hash-bound replay succeeds outside checkout;
  changed rows, counts, features, source bytes or checksum fail closed.

## Verification

Run owned tests with statement coverage, lints, types and spec coverage first.
The live GPU1 CLI and outside-checkout replay exercise the applicable collection
E2E path. Historical tests remain bounded repository health. Ops/traceability
reconciliation is conductor-owned per the operator's final instruction.
