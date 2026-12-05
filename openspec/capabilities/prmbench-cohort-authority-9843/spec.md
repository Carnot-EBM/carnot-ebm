# V831 PRMBench step cohort authority (Exp9843)

- **REQ-PRMBENCH-9843-SOURCE:** Read only the pinned local PRMBench JSONL and
  authenticated Qwen3.8 GGUF tokenizer. Load vocabulary metadata with
  `vocab_only=True`, `n_gpu_layers=0`; never run inference or load weights.
- **REQ-PRMBENCH-9843-ELIGIBILITY:** Use the first one-based error step only when
  preceding original and modified steps agree and the selected steps differ.
  Both arms must have exact conditional and unconditional token boundaries,
  at least two answer tokens including the leading space, no terminal newline
  in the answer slice, and at most 512 total tokens. Normalize questions with
  NFKC, casefold and collapsed whitespace; deduplicate eligible questions by
  ascending SHA256("9843:cand:" + source idx).
- **REQ-PRMBENCH-9843-EXPOSURE:** Scan bounded public corpus/roster/manifest
  files, ignoring numeric sidecars and this experiment. Reject candidates with
  dataset-qualified source-ID or normalized 12-word prose-shingle exposure
  in question, prior steps or either answer arm. Timing is measured only.
- **REQ-PRMBENCH-9843-SEAL:** Rank unique eligible questions by
  SHA256("9843:rank:" + question_sha256), select 600, assign even positions to
  the correct arm and odd positions to the error arm. Seal the label-free
  roster, three 200-item shards, TRAIN300/CAL100/TEST200 roles and protocol
  before deriving evaluator outcomes. Every role and shard is balanced.
  Exclusively create a read-only evaluator vault and never reopen it.
- **REQ-PRMBENCH-9843-PROTOCOL:** Preserve Exp9830's standard feature and
  statistical plans, adapted to the new role sizes, alongside a zero-leakage
  Pure-CAL100 plan: five-fold TRAIN300 OOF temperature selection, frozen refit,
  fixed-sequence Clopper-Pearson (2609.37493), SAFER/SCoRE/SCRC comparisons,
  November 2026 Tail-CRC diagnostics, and 10,000 paired TEST200 bootstrap draws
  with seed 9843. This authority claims no detector efficacy or certificate.
- **REQ-PRMBENCH-9843-GATES:** Gate only owned code and tests identified by
  Python AST imports. Require 100% owned statement coverage without exclusions,
  ruff, format, strict mypy, spec coverage, replay outside the checkout,
  adversarial severity zero and strict verdict-row consistency. Report a
  bounded subsequent repository health run separately, with affects_gate=false.
  Publish all required provenance and readiness fields with
  gate_policy=current_milestone_only_v1; missing or failed gates disqualify.

Scenarios: synthetic source mutations reject invalid indices, divergent prefixes,
identical arms, duplicates, exposure, long arms and merged token boundaries;
rehashing a mutated seal cannot rescue role or token drift; a vault read guard
covers build and replay; fixture CLI runs exercise positive and disqualified
publication, every gate and health isolation. No wall-clock assertion is used.
