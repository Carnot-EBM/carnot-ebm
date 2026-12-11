# V851 RAGTruth QA cohort authority

## Requirements

- REQ-V851-QA-COHORT-1: Authenticate both approved RAGTruth JSONL digests before parsing.
  Authenticate the frozen Qwen3.8-27B digest before vocabulary use. Run no inference.
  Report zero forward passes and generated tokens. Use add_bos=False and special=False.
- REQ-V851-QA-COHORT-2: Admit good QA responses with exact character spans and known severity tags.
  Require a source dict with nonempty question and passages strings.
  Format context as `Question:\n{question}\n\nPassages:\n{passages}`. Prefix the prompt with `Context:\n`.
  Preserve source text and exact human span fields. Derive binary labels from nonempty spans.
  Require equal answer token slices in conditional and unconditional sequences. Limit both sequences to 1024 tokens.
  Compute unique word recall for question and answer words against passage words without labels.
  Normalize words with NFKC, case folding, and Unicode word matching. Empty word sets score zero.
  These lexical proxies follow the retrieval coverage concern in https://arxiv.org/abs/2610.22615.
  They do not reproduce the paper's semantic features or measure detector efficacy.
- REQ-V851-QA-COHORT-3: Scan all retained public rosters for all 33 V823 through V850 authorities.
  Include Exp10090. Reject normalized 12-word shingles shared with context or answers.
  Keep one response per source and context. Pair classes by closest answer token length.
  Break pair ties by response id. Rank sources with seed 10104. Assign forced classes before flexible sources.
  Do not select again to improve covariates. Report zero selected exposure overlap.
- REQ-V851-QA-COHORT-4: Require 5 through 25 clean official test sources, inclusive.
  Admit every official source into TEST180. Require all 10 official sources for the approved inputs.
  Seal 600 unique sources. Balance TRAIN240 at 120 per class and CAL180 at 90 per class.
  Balance TEST180 at 90 per class. Fill other slots from disjoint train sources.
  Use shards a=[0,200], b=[200,400], and c=[400,600].
- REQ-V851-QA-COHORT-5: Publish public_roster.json and TRAIN240/CAL180 annotations before TEST vault creation.
  Exclude TEST annotations from public rows. Bind annotations and shards into the public role seal.
  Store TEST labels, spans, and severity tags in an exclusively created read-only vault.
  Never open the vault after creation. Replay source evidence outside checkout and rebuild expected vault bytes.
  Report token lengths, length AUROCs, lexical coverage, and severity pool counts.
- REQ-V851-QA-COHORT-6: Gate owned code and AST direct test importers only.
  Require 100.0% owned statement coverage without exclusions. Require strict mypy, ruff, and spec coverage.
  Require cold replay, adversarial verification, and row consistency checks.
  Use one verifier_check for clean -1, info 0, warn 1, and critical 2.
  Run bounded historical health checks after gates. Limit health work to 300 seconds.
  Run `.venv/bin/pytest tests/python -q` as health work. Record failures and timeouts.
  Health results and measured timing cannot change readiness. Use gate_policy=current_milestone_only_v1.
  Bind artifacts to exact identity, integer seed, and SHA256 checksum. Use no oracle verifier.
  Include rows, per_unit_rows, phase timings, timestamps, clock reference, runner identity, and model provenance.
  Keep primary JSON below 10 MB. Store large evidence in hashed sidecars.
  Flush timestamped progress at phase boundaries. Emit loop and subprocess heartbeats within 60 seconds.
  Initialize phase timings at runner entry. Stop measurement within 3300 seconds.

## Scenarios

- SCENARIO-V851-QA-COHORT-1: Changed source or vocabulary bytes fail before parsing or publication.
- SCENARIO-V851-QA-COHORT-2: Invalid QA dicts, spans, severity tags, token boundaries, and overflow fail admission.
  Lexical scores depend only on question, passages, and answer text. Test empty and normalized word sets.
- SCENARIO-V851-QA-COHORT-3: Missing authorities fail. Shared shingles exclude responses. Reversed inputs preserve selection.
- SCENARIO-V851-QA-COHORT-4: Official counts 5, 10, and 25 pass. Counts 4 and 26 fail.
  Every admitted official source stays in balanced TEST180. All 600 selected sources remain unique.
- SCENARIO-V851-QA-COHORT-5: Annotation leaks and changed public seals fail replay.
  TRAIN240 and CAL180 retain exact annotations. Public files precede vault creation. Replay forbids vault reads.
- SCENARIO-V851-QA-COHORT-6: Unified verification accepts severities -1 and 0. It rejects severities 1 and 2.
  Missing reports and invalid JSON fail. Tests assert exact identity, checksum, size, and 100.0% owned coverage.
