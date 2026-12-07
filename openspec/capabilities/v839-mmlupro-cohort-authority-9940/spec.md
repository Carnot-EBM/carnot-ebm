# V839 MMLU-Pro cohort authority (Exp9940)

Status: implemented and qualified only when owned gates pass. No inference or
scientific efficacy is claimed. Existing modules and historical evidence remain immutable.

## REQ-MMLUPRO-9940-1: authenticated expert-domain source
Authenticate the local TIGER-Lab/MMLU-Pro test parquet against
sha256:0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8
before parsing. Admit only law, economics, health, psychology, biology, history,
philosophy and business. Exclude math, computer science, physics, chemistry,
engineering and other. Authenticate upstream Exp9939 contract and Qwen3.8-27B
GGUF sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169.

## REQ-MMLUPRO-9940-2: exact distractors and token boundaries
For each unique question_id, choose the incorrect option minimizing
(abs(character length minus gold length), original option index, option text),
requiring >=12 characters and difference <=max(8, .25*gold length).
Do not substitute a different distractor after token filtering. Both gold and
chosen distractor must have >=5 answer tokens and literal conditional prompt
`Domain: <cat>\nQuestion:\n<q>\nCandidate Answer:\n<ans>` and unconditional
`Candidate Answer:\n<ans>` <=500 tokens, with exactly identical answer slices.
Load vocabulary metadata only: vocab_only=True, n_gpu_layers=0, add_bos=False,
special=False. Never invoke inference or load inference weights.

## REQ-MMLUPRO-9940-3: prior exposure exclusion
Scan all V823-V838 public_roster.json copies including retained contract copies.
Require all fourteen historical authority experiment IDs and at least eighteen
retained roster files. NFKC/casefold word shingles of length twelve in question,
gold, hard distractor and literal candidate prompts must have no collision with
prior public prose. Missing prior authorities fail closed. Pretraining exposure
is unknown; this is a bounded public-roster exposure check.

## REQ-MMLUPRO-9940-4: unique balanced deterministic roles
Ascending SHA256(9940:question:<question_id>) determines question ranking;
Within each frozen role/domain pool, sort by question character length, gold
character length and question hash; pair adjacent questions. Ascending
SHA256(9940:class:<question_id>) assigns labels 0/1 within each pair. This
predeclared covariate matching uses no observed AUROC and permits no retries.
Choose exactly 900 unique question IDs and 900 unique NFKC/casefold/whitespace-
normalized question texts, never repeated across labels or roles. Deduplicate
question text before token admission, keeping the first ascending question ID.
TRAIN360 counts per class: law/economics/health/psychology 23 each,
biology/history/philosophy/business 22 each. CAL240: 15 each domain/class.
TEST300: law/economics/health/psychology/biology/history 19 each class,
philosophy/business 18 each. No AUROC-driven resampling. Both answer and question
character-length AUROCs must be in [.45,.55] for all rows and each role.
Within each role, public rows are sorted by SHA256(9940:public:<question_id>)
so public row order does not disclose the alternating class assignment.
Shards A/B/C cover consecutive 300 public units. Seed is 9940.

## REQ-MMLUPRO-9940-5: public commitments and private labels
Public roster rows contain exactly item_id, role, shard_id, question_id, domain,
src_family, conditional_prompt, unconditional_prompt, answer_text, token_counts,
answer_token_span, answer_char_len and question_char_len. No labels, gold indices,
option lists or distractor indices escape. Commit public roster and role seal
before exclusive evaluator vault creation; set vault mode 0400 and pin SHA256.
Trusted selection uses source annotations; downstream consumers do not.
Cold replay authenticates references and reconstructs labels from source without
opening the retained evaluator vault, verifying its digest, size and permissions.

## REQ-MMLUPRO-9940-6: milestone-owned gates and honest publication
Assert exact artifact identity: integer experiment_id=9940,
task_id=exp9940-mmlupro-cohort-authority, milestone=2026.12.839.
Gate policy current_milestone_only_v1 requires owned tests and all importing tests,
100.0% statements in both new production files with zero exclusions, Ruff lint
and format, strict mypy, spec tracing, outside-checkout cold replay, adversarial
exit=0/flagged_count=0/every max_severity<=0, strict verdict-row lint.
Missing/unrun/failed checks disqualify; historical health never changes readiness.
Run bounded historical E2E-018/021 and .venv/bin/pytest tests/python -q after gates,
retaining logs, all observed failures/timeouts, wall duration and affects_gate=false.
Initialize the monotonic phase clock at runner entry; append disjoint phase spans
without disk mtime. Stop measurement by 3300s, verification by 4500s, publication
by 4800s. Flush progress at phase boundaries and at least every 60s during calls.
Publish all requested schema fields only after terminal artifact checks.

## SCENARIO-MMLUPRO-9940-1: fail-closed controls
Tests reject changed pins, executable domains, duplicates, absent distractors,
wrong ties, token overflow, answer mismatch, exposure in retained copies,
imbalanced pools, shortcut AUROCs, public label leakage, tampered replay,
missing checks, advisory flags, stale identity and deadline overruns.
