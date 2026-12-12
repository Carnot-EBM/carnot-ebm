# V852 MMLU cohort authority

## REQ-V852-MMLU-AUTH-1

Authenticate source bytes before parsing. Use programmatic SHA256 checks.
Pin official validation and test files to these digests:

- validation: `66cdf0b090ccb657d18d13cd81e31fdc55c3467da9642ffb178653268a97c8ef`
- test: `74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7`

Pin the frozen Qwen3.8-27B GGUF digest. Load only its vocabulary.
Use `vocab_only=True`, `add_bos=False`, and `special=False`.
Require equal answer token slices. Limit each prompt to 1024 tokens.
Run no inference. Report zero forward passes and generated tokens.

### SCENARIO-V852-MMLU-AUTH-1

Reject changed source or vocabulary bytes before cohort creation.
Reject long prompts and changed answer token slices.

## REQ-V852-MMLU-AUTH-2

Scan all retained V823-V851 public rosters with exact normalized twelve-word shingles.
Scan question text and all answer choices. Never read an evaluator vault.
Require all 34 retained authorities and the 54-file baseline.
Scan extra retained copies too. Require each extra copy to match a baseline digest.
Report baseline and extra copy counts separately.
Remove prior exposure hits. Deduplicate normalized questions within each split.
Give validation priority. Remove test question hashes and shingles that overlap clean validation.
Require zero selected prior exposure and cross-split overlaps.

### SCENARIO-V852-MMLU-AUTH-2

Exclude a case-normalized twelve-word hit. Reject missing authorities or new unmatched retained files.
Exclude exact and shingle cross-split matches. Preserve disjoint questions.

## REQ-V852-MMLU-AUTH-3

Require one correct choice and at least one distinct incorrect choice.
Select the closest distractor by absolute answer token count difference.
Break ties by answer text, then choice index.
Tag subjects as STEM, Humanities, Social Sciences, or Other.
Reject unknown subjects. Freeze the subject map in the role seal.
Require clean validation size within 1400 through 1531.
Require clean test size within 11000 through 14042.

### SCENARIO-V852-MMLU-AUTH-3

Test tie breaks and every discipline. Test both inclusive pool bounds and adjacent failures.

## REQ-V852-MMLU-AUTH-4

Use integer seed 10118 and deterministic question hash ranks.
Select 900 unique questions. Assign one answer per question.
Select TRAIN360 and CAL240 only from official validation.
Select TEST300 only from official test. Balance each role equally by class.
Create three consecutive 300-item shards named a, b, and c.
Seal roles, public roster, and shards before exclusive TEST vault creation.
Keep TEST labels and alternative answers private. Keep the evaluator vault unopened.

### SCENARIO-V852-MMLU-AUTH-4

Reverse input order and require identical selection.
Check role purity, class balance, uniqueness, shard sizes, and seal order.

## REQ-V852-MMLU-AUTH-5

Replay from outside the checkout. Rebuild source evidence and expected vault bytes.
Check opaque vault metadata without opening the vault.
Reject checksum, roster, shard, source, summary, and vault metadata drift.
Keep the primary JSON below 10000000 bytes. Hash all sidecar references.

### SCENARIO-V852-MMLU-AUTH-5

Guard vault reads during replay. Reject tampered evidence and aggregates.
Run strict verdict row lint on the final schema.

## REQ-V852-MMLU-AUTH-6

Use gate policy `current_milestone_only_v1`.
Gate owned files and existing tests that directly import changed modules.
Inspect imports with AST. Require strict types, lint, spec links, and 100.0 percent owned statement coverage.
Accept verifier severity minus one and zero. Reject severity one and two.
Run bounded historical and full-suite health checks after gates, within 300 seconds.
Record each failure and timeout. Never let health change readiness or verdict.
Record task identity, integer seed, SHA256 checksum, runner identity, clocks, and phase timings.
Initialize phase timings at runner entry. Flush progress at every phase and subprocess boundary.
Emit loop heartbeats within 60 seconds. Stop measurement within 3300 seconds.

### SCENARIO-V852-MMLU-AUTH-6

Check all four verifier severities and invalid reports.
Check positive and failed owned gates. Check health isolation and complete artifact fields.
