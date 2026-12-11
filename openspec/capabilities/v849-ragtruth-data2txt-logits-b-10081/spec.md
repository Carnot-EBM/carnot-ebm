# V849 RAGTruth Data2txt Shard B logits

The collector uses public sealed prompts. It must never read the TEST180 evaluator vault.

## REQ-V849-RAG-SHARDB-1: Authenticate public inputs

Require the pinned Exp10076 public roster and Shard B rows 200:400. Require the pinned
Exp10078 C2 runtime and frozen model SHA256. Reject private paths before file access.
Require global selection order 200 through 399. Require TRAIN240 before row 240 and CAL180 after it.
Keep slice bounds and planned counts inside `shard_spec` only.

### SCENARIO-V849-RAG-SHARDB-1

Accept the frozen public projection. Reject changed bytes, labels, order, tokens,
runtime settings, model bytes and evaluator paths before model load.

## REQ-V849-RAG-SHARDB-2: Collect with one leased GPU1 model

Use CUDA_VISIBLE_DEVICES=1, L_pad=1024, n_batch=512, n_ubatch=512,
n_ctx=2048 and flash_attn=True. Clear recurrent memory before every pass.
Run 400 collection forwards and two fresh spot-check forwards. Generate no tokens.
Stamp each GPU telemetry row with milestone `2026.12.849` and this task identity.

### SCENARIO-V849-RAG-SHARDB-2

A complete collection has 402 forwards, one model load, zero label reads and zero
new tokens. Failure closes the model and releases the lease. Report timing only.

## REQ-V849-RAG-SHARDB-3: Retain aligned answer traces

Retain token IDs, half-open UTF-8 answer byte offsets, conditional and unconditional
logit features. Save float32 full-vocabulary answer logits for every tenth item,
for 20 pairs. Use hashed sidecars and keep the primary JSON below 10 MB.

### SCENARIO-V849-RAG-SHARDB-3

Retokenize both literal prompts and verify answer suffixes. Split UTF-8 characters
retain exact byte offsets. Cold replay authenticates all retained operands.

## REQ-V849-RAG-SHARDB-4: Prove exact checks and resume

Write atomic per-item checkpoints with input bindings and content hashes. Resume
with the same reader and compare recovered features and traces with 0.0 difference.
Require both fresh spot-check forwards to have 0.0 maximum absolute logit error.

### SCENARIO-V849-RAG-SHARDB-4

An interrupted synthetic collection resumes exactly. Reject checkpoint gaps,
changed identities, hashes, operands and fresh-forward drift.

## REQ-V849-RAG-SHARDB-5: Gate current owned code

Use gate_policy `current_milestone_only_v1`. Require owned pytest, AST importers,
100.0 percent owned statement coverage with zero exclusions, ruff, strict mypy,
spec coverage, cold replay, adversarial verification and strict row consistency.
Readiness must fail if any required check is absent or fails. Test all four
verifier severity branches. Synthetic schemas for all three shard ranges and
blocked_no_run must produce zero adversarial verifier flags.

### SCENARIO-V849-RAG-SHARDB-5

Tests assert exact task, experiment and milestone IDs, integer seed 10081,
SHA256 checksum, telemetry identity, strict types and primary JSON size.
No historical test or timing threshold changes the gate.

## REQ-V849-RAG-SHARDB-6: Bound and report work

Flush progress at each phase boundary, around model load and each ten items.
Keep a heartbeat within 60 seconds. Stop measurement within 3300 seconds and
bound the runner to 4800 seconds. Run the full Python suite once after owned
gates as a non-gating health run capped at 300 seconds. Record failures and
wait limits. Publish the required schema, timestamps and hashed clock evidence.

### SCENARIO-V849-RAG-SHARDB-6

The CLI collects and publishes real evidence. Its CPU replay makes no model
call. Missing prerequisites produce an honest blocked artifact. Health failures
remain visible and cannot change readiness. The conductor reconciles ops docs.
