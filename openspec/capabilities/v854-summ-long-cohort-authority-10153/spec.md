# V854 HaluEval summarization Long authority

Status: implemented. The runner records owned gates and cold replay results.
Experiment 10153. Task `exp10153-summ-long-cohort-authority`.

## REQ-V854-SUMMLONG-1

Authenticate the cached summarization Parquet before parsing.
Require SHA256 `cd76d30208ac70446426a7f124c00c62c5e257077e46455f3e928cf888ae48cf`.
Authenticate frozen `unsloth/Qwen3.8-27B-GGUF` bytes.
Require SHA256 `7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`.
Load vocabulary metadata with `vocab_only=True`. Use `add_bos=False` and `special=False`.
Use the exact V835 Document/Summary conditional and unconditional templates.
Require matching answer token slices in both templates.
Require `512 < min(lr, lh)` and `max(lr, lh) <= 1024` for paired conditional lengths.
Require at most eight tokens between paired standalone answer lengths.
Report zero forward passes and generated tokens. Measure no scientific efficacy.

### SCENARIO-V854-SUMMLONG-1

Reject changed input bytes before creating evidence.
Reject short prompts, oversized prompts, unequal answer slices, and unmatched answer lengths.

## REQ-V854-SUMMLONG-2

Deduplicate NFKC, casefold, and whitespace normalized documents before token admission.
Keep the first valid source row per document.
Scan exact normalized twelve-word document shingles against every prior public prose body.
Use `prior_authorities = (*MUSR_PRIOR, 10141)`. Require all 57 retained V823-V853 public rosters.
Skip token arrays. Never open a prior private evaluator.
Remove every overlapping document. Require at least 600 eligible unique documents.
Use range admission. Never require an exact eligible pool size.

### SCENARIO-V854-SUMMLONG-2

Find normalized shingle overlap. Reject missing rosters or authorities.
Admit pools of 600 and more. Reject pools below 600 and duplicate identities.

## REQ-V854-SUMMLONG-3

Use integer seed 10153. Rank documents by SHA256 of the seed and normalized document hash.
Select 600 unique documents. Assign one alternating class per document after deterministic selection.
Use TRAIN240, CAL180, and TEST180 in order. Balance every role exactly.
Create equal shards `a=[0,300]` and `b=[300,600]`. Set Zero-Shift C2 k to two.
Seal public roster, shards, and roles before exclusive private TEST vault creation.
Keep labels and alternative summaries outside public evidence. Keep the vault unopened.

### SCENARIO-V854-SUMMLONG-3

Reverse candidate order and require identical selection.
Assert 120/120, 90/90, and 90/90 class counts. Check seal chronology and public field isolation.

## REQ-V854-SUMMLONG-4

Replay outside the checkout with isolated Python. Rebuild selection and expected vault bytes without private reads.
Check vault size and permissions through metadata only.
Reject changed public rows, references, reductions, model provenance, and vault metadata.
Emit required identity, per-unit rows, length AUROCs, and SHA256 references to sidecars.
Keep primary JSON strictly below 10000000 bytes. Keep pretraining exposure unknown.

### SCENARIO-V854-SUMMLONG-4

Guard private reads during replay. Reject rehashed changes.
Require strict verdict row lint to exit zero on the final schema.

## REQ-V854-SUMMLONG-5

Use `current_milestone_only_v1`. Gate owned files and existing tests that import changed modules.
Find direct consumers through AST imports. Import shared functions from their defining modules.
Require strict mypy, lint, spec links, and 100.0 percent owned statement coverage without exclusions.
Accept verifier severity minus one and informational severity zero with flags and exit code one.
Reject warning severity one and critical severity two through the same verifier check.
Run historical E2E checks and the full Python suite after gates. Bound total health work to 120 seconds.
Record every observed failure and timeout. Keep health results separate from readiness and verdicts.
Emit structured phase timings, task timestamps, clock reference, and runner identity.
Initialize timings at runner entry. Flush timestamped phase boundaries and subprocess boundaries.
Emit loop heartbeats within 60 seconds. Stop measurement within 3300 seconds.

### SCENARIO-V854-SUMMLONG-5

Assert exact milestone, task, experiment, integer seed, checksum, and all four verifier severity branches.
Assert health isolation, actual owned coverage, strict types, and primary size.
