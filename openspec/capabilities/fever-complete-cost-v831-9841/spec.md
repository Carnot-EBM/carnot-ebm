# V831 FEVER complete-service cost (Exp9841)

- **REQ-REPORT-9841-AUTH:** Authenticate Exp9774 runtime and Exp9838/9839 seals,
  FEVER authority and admission. Use first 100 sealed TEST300 claims in order.
  Never decode TEST outcomes. Pin unsloth/Qwen3.8-27B-GGUF Q4_K_M.
- **SCENARIO-REPORT-9841-AUTH:** Reject source, runtime and label-seal drift;
  exported Lane A and Lane B probabilities and decisions replay within 1e-6.
- **REQ-REPORT-9841-LIVE:** Run three fresh exclusive GPU1 leased processes with
  flash_attn=True, pad512 and retained memory_clear runtime: 600 teacher-forced
  forwards, zero generation. Require zero cross-process probability drift and
  full native probability, typed-decision and selective-policy parity.
  Record task-linked GPU utilization, memory, power, temperature, UUID, PID,
  stages and nondecreasing cumulative monotonic phase timings.
- **SCENARIO-REPORT-9841-LIVE:** Retained worker bindings restore after use;
  incomplete forwards, parity drift, missing telemetry or lease fail readiness.
- **REQ-REPORT-9841-ADAPT:** Time six actual Exp9839 learners, durable checkpoint
  readback and noninterfering causal guard bundle. Include LACI, COP,
  Retrospective-OCP, FST-CP, SAFER and SCoRE proxies, with shared costs disclosed.
- **SCENARIO-REPORT-9841-ADAPT:** Replay fifteen released TRAIN blocks and CAL
  promotion, ninety proposals; no TEST label access or paper reproduction claim.
- **REQ-REPORT-9841-MAP:** Compute exact disjoint Amdahl ceilings for frozen_LLM,
  statistics_and_heads and guards, on explicitly named service/adaptation scopes.
  Map requested external hardware/solver primary sources with source mismatches
  disclosed and local_speedup_claim=false on every lead.
- **SCENARIO-REPORT-9841-MAP:** Component partition sums to measured complete
  time; negative remainder rejects; external ratios never enter Amdahl arithmetic.
- **REQ-REPORT-9841-GATES:** current_milestone_only_v1 gates executed owned tests
  and every AST-discovered importing test, 100% statement coverage with zero
  exclusions, ruff, format, strict mypy, spec coverage, outside-checkout replay,
  adversarial verifier severity zero and strict row lint before publication.
  Historical/E2E and repository suites run once afterward under a safety cap,
  health_run affects_gate=false. Timing is measurement, never a speed gate.
  Publish positive or disqualified only, with byte-authenticated sidecars.
- **SCENARIO-REPORT-9841-GATES:** Missing checks fail closed; health failures
  cannot alter scores. Cold replay recomputes parity, costs and readiness and
  rejects rehashed field/evidence tampering. CLI routes worker/replay/run modes.
