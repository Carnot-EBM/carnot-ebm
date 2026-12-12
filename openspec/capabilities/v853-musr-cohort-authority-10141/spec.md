# V853 MuSR cohort authority

Status: implemented. Owned gates and cold replay pass.
Experiment 10141. Task `exp10141-musr-cohort-authority`.

## REQ-V853-MUSR-AUTH-1

Authenticate three local TAUR-Lab/MuSR CSV files with SHA256 before parsing.
Pin these source digests:

| Subtask | SHA256 |
|---|---|
| team_allocation | ddbef3bb61857a7cc3b73db62fac4605679e1b7ff4357d57fdfcf91f7caaa1f8 |
| object_placements | 98cd17d2c9ea53664e274365e901c90dfcaa40d17547dfbd369f1cd26fd2a81c |
| murder_mystery | ce19b6dc0b953f698e79528c72705804bc97e772a4303734808971f63ce233a7 |

Authenticate the frozen `unsloth/Qwen3.8-27B-GGUF` bytes.
Use digest `7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`.
Load with `vocab_only=True`. Tokenize with `add_bos=False` and `special=False`.
Join narrative and question with two newlines. Use the V852 conditional and unconditional answer templates.
Require matching answer slices. Limit both prompts to 1024 tokens.
Report zero forward passes and generated tokens. Keep pretraining exposure unknown.

### SCENARIO-V853-MUSR-AUTH-1

Reject changed source or tokenizer bytes before creating evidence.
Reject malformed rows, long prompts, and changed answer slices.

## REQ-V853-MUSR-AUTH-2

Scan all 56 retained V823-V852 public rosters. Require all 35 source authorities.
Use exact normalized twelve-word shingles. Scan the narrative, question, and all answer choices.
Scan text recursively. Skip token arrays. Never read a private evaluator.
Remove prior exposure hits. Deduplicate normalized narratives after token admission.
Choose duplicate representatives by subtask and source row index.
Require zero selected prior exposure hits and 300 unique selected narratives.

### SCENARIO-V853-MUSR-AUTH-2

Find case-normalized shingle hits. Reject missing rosters and authorities.
Keep one narrative when several questions share it.

## REQ-V853-MUSR-AUTH-3

Validate each source answer index and answer text.
Require a distinct wrong choice. Pair the closest distractor by answer token length.
Break ties by answer text, then choice index. Reject any invalid paired prompt.
Freeze these subtask quotas. Each cell has equal faithful and incorrect counts.

| Role | team_allocation | object_placements | murder_mystery |
|---|---:|---:|---:|
| TRAIN120 | 98 | 14 | 8 |
| CAL90 | 74 | 10 | 6 |
| TEST90 | 72 | 12 | 6 |

### SCENARIO-V853-MUSR-AUTH-3

Check distractor ties, source key errors, and insufficient subtask pools.
Check every role and subtask class count.

## REQ-V853-MUSR-AUTH-4

Use integer seed 10141. Rank narratives with SHA256 of the seed and narrative digest.
Select TRAIN120, CAL90, and TEST90 in that order. Create one 300-item shard named a.
Seal public roles and shard before exclusive TEST vault creation.
Keep labels, source keys, and alternative answers outside the public roster.
Report `evaluator_vault_unopened=true`. Measure no detector efficacy.

### SCENARIO-V853-MUSR-AUTH-4

Reverse input order and require the same selection.
Check uniqueness, seal order, shard size, and public label isolation.

## REQ-V853-MUSR-AUTH-5

Replay from outside the checkout. Rebuild source evidence and expected private vault bytes.
Check opaque vault metadata without opening the vault.
Reject changed checksums, references, source evidence, public rows, summaries, and vault metadata.
Emit per-unit rows, length AUROCs, subtask counts, and the fraction above 512 tokens.
Keep primary JSON below 10000000 bytes. Bind sidecars with SHA256 references.

### SCENARIO-V853-MUSR-AUTH-5

Guard private reads during replay. Reject rehashed summary and public schema changes.
Require strict verdict row lint to exit zero on the final schema.

## REQ-V853-MUSR-AUTH-6

Use `current_milestone_only_v1`. Gate owned files and tests that directly import them.
Find consumers with AST inspection. Require strict types, lint, spec links, and 100.0 percent owned statement coverage.
Accept clean severity minus one. Accept informational severity zero with flags and exit code one.
Reject warning severity one and critical severity two. Use one verifier check for all severities.
Run historical checks and the full Python suite after gates. Limit total health work to 300 seconds.
Record every failure and timeout. Keep health separate from readiness and verdicts.
Emit exact task identity, integer seed, SHA256 checksum, clocks, runner identity, and structured phase timings.
Initialize timings at runner entry. Flush timestamped phase lines and subprocess boundaries.
Emit loop heartbeats within 60 seconds. Stop measurement within 3300 seconds.

### SCENARIO-V853-MUSR-AUTH-6

Assert exact identity, all four verifier branches, coverage, and health isolation.
Require a real cold replay and a primary file below 10 MB.
