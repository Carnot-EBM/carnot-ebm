# V838 NLI-FEVER Shard C logits (Exp9931)

## Requirements

- REQ-REPORT-9931-AUTH: Authenticate Exp9774, Exp9926 retained runtime score 1,
  Exp9927 authority score 1, its label-free Shard C, frozen GGUF and native
  libraries. Reject label paths, including symlinks, before opening or hashing.
- REQ-REPORT-9931-COLLECT: Exclusively lease GPU1, load once under the exact retained
  flash-attention, fp32 cuBLAS, no-graphs nb512 configuration; clear native memory
  and pad both passes to 512. Collect public rows 600:900 (Shard C), 300 public
  items, 600 collection forwards,
  zero generated tokens and zero label accesses. Record two additional spot
  validation forwards separately, for 602 overall live forwards.
- REQ-REPORT-9931-FEATURES: Preserve V837 feature order and float64 reduction, with
  localized energy, rich probability, legacy raw energy and label-free donor
  input vectors. Also expose the first eleven canonical energy summary entries
  as an explicitly named view; the inherited full schema is 16/14/4 dimensions.
  Store all seven per-claim-token traces from the same two passes, including
  the same-pass terminal normalizer for spill, and UTF-8 byte offsets.
- REQ-REPORT-9931-ARCHIVE: Checkpoint every item; save every tenth float32 raw pair
  (30 pairs, 60 arrays), hash all sidecars, and re-forward the first pair with
  exactly zero maximum absolute error. Cold replay recomputes archived vectors
  and rejects rehashed semantic tampering without loading a model or labels.
- REQ-REPORT-9931-OPS: Start the monotonic clock at runner entry. Append closed,
  disjoint spans for setup, preparation, model_load, inference, validation and
  publication. Bind telemetry before_load, resident, every 25 items and
  after_inference to this task, PID, GPU1 and exclusive single-model runner.
  Print flushed progress and a heartbeat at least once per 60 seconds.
- REQ-REPORT-9931-GATES: Gate only owned code and AST-discovered test importers. Require
  executed pytest, 100 percent statements with zero exclusions, ruff, format,
  strict mypy, spec coverage, outside-checkout cold replay, adversarial severity
  zero and strict row lint before canonical publication. Run the repository
  suite once after gates with a bounded timeout and affects_gate=false.
- REQ-REPORT-9931-PUBLISH: Publish experiment_id integer 9931, exact task_id
  exp9931-nlifever-logits-c, milestone 2026.12.838, current_milestone_only_v1,
  truthful collection counts, receipts, hashes, rows and telemetry. A failure
  disqualifies readiness; health results never change it. Stop measurements by
  3300 seconds and preserve 1200 seconds for checks and 300 for publication.

## Scenarios

- SCENARIO-REPORT-9931-AUTH: Changed pins, duplicate IDs, unexpected fields, tokens,
  native bytes, runtime configuration and label symlinks are rejected.
- SCENARIO-REPORT-9931-FEATURES: Tiny logits independently establish seven traces,
  spill alignment, entropy difference, summary dimensions and zero extra calls.
- SCENARIO-REPORT-9931-COLLECT: A fake native binding demonstrates 600 collection
  forwards plus two spot forwards, one load, checkpoints and lease cleanup.
- SCENARIO-REPORT-9931-FAILURE: Native errors, deadlines and failed checks cannot pass.
- SCENARIO-REPORT-9931-PUBLISH: Identity assertions and rehashed tamper controls run
  before publication; failed repository health has no gate effect.

## Verification

Owned tests, lint, strict types and spec checks precede live GPU collection.
The live runner plus outside-checkout CPU replay are the applicable end-to-end
checks. Historical E2E families remain in the bounded repository health run.
Status: implemented; the runner requires 100 percent owned statement coverage.
The live invocation archives collection and final verification receipts.
