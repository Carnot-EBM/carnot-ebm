# V850 RAGTruth Summary cohort authority

## Requirements

- REQ-V850-RAGTRUTH-SUMM-COHORT-1: Authenticate both approved JSONL digests before parsing.
  Authenticate the frozen Qwen3.8-27B GGUF digest before vocabulary use.
  Load only the vocabulary. Run no inference. Report zero forward passes and generated tokens.
- REQ-V850-RAGTRUTH-SUMM-COHORT-2: Admit only good Summary responses with exact character spans and known severity types.
  Accept Evident Conflict, Evident Baseless Info, Subtle Conflict, and Subtle Baseless Info.
  Derive labels from nonempty spans. Keep all original span fields and severity tags.
  Use the source text directly as context. Set the prompt to `Context:\n{context}`.
  Encode `{prompt}\n\nAnswer:\n{answer}` and `Answer:\n{answer}` with add_bos=False and special=False.
  Require equal answer token slices and at most 1024 tokens in each sequence.
- REQ-V850-RAGTRUTH-SUMM-COHORT-3: Scan all retained public rosters for all 32 V823 through V849 authorities.
  Include Exp10076. Reject exact normalized 12-word shingles shared with source text or answers.
  Keep one response per unique source and context. Use seed 10090 for stable source ranks.
  Pair faithful and hallucinated responses by closest answer token length. Break ties by response id.
  Use forced classes before flexible sources. Do not select again to improve length metrics.
- REQ-V850-RAGTRUTH-SUMM-COHORT-4: Require 15 through 45 clean official test sources.
  Admit all official sources into TEST180. Balance TEST180 at 90 per class.
  Fill all other slots from disjoint train sources. Balance TRAIN180 at 90 per class.
  Balance CAL150 at 75 per class. Seal exactly 510 sources.
  Use shards a=[0,170], b=[170,340], and c=[340,510].
- REQ-V850-RAGTRUTH-SUMM-COHORT-5: Publish exact human spans, binary labels, and severity tags for TRAIN180 and CAL150.
  Exclude TEST180 annotations from public rows. Seal the public roster and roles before exclusive vault creation.
  Store TEST180 annotations in the read-only evaluator vault. Never open that vault after creation.
  Replay source evidence outside checkout. Rebuild expected vault bytes without reading the vault.
- REQ-V850-RAGTRUTH-SUMM-COHORT-6: Gate owned code and AST direct test importers only.
  Require 100.0% owned statement coverage with no exclusions. Require strict mypy, ruff, and spec coverage.
  Require outside-checkout replay, adversarial verification, and row consistency checks.
  Run bounded historical health checks after gates. Health and measured timing cannot change readiness.
  Use gate_policy=current_milestone_only_v1. Bind artifacts to the exact milestone, task, experiment, integer seed, and SHA256 checksum.
  Include rows, per_unit_rows, phase timings, clock origins, timestamps, runner identity, and model provenance.
  Keep primary JSON strictly below 10 MB. Store large evidence in hashed sidecars.
  Flush timestamped progress at phase boundaries. Report heartbeats at most 60 seconds apart during long work.
  Stop measurement within 3300 seconds. Use no oracle verifier.

## Scenarios

- SCENARIO-V850-RAGTRUTH-SUMM-COHORT-1: Changed source or vocabulary bytes fail before parsing and artifact creation.
- SCENARIO-V850-RAGTRUTH-SUMM-COHORT-2: Bad quality, invalid spans, wrong severity, and token overflow fail admission.
- SCENARIO-V850-RAGTRUTH-SUMM-COHORT-3: Missing authorities fail closed. Shared shingles exclude responses. Reversed inputs preserve selection.
- SCENARIO-V850-RAGTRUTH-SUMM-COHORT-4: Official counts 15, 23, and 45 pass. Counts 14 and 46 fail.
  Every accepted official source stays in balanced TEST180. All 510 selected sources remain unique.
- SCENARIO-V850-RAGTRUTH-SUMM-COHORT-5: Public annotation leaks and changed seals fail replay.
  TRAIN180 and CAL150 retain exact annotations. Outside-checkout replay forbids vault reads.
- SCENARIO-V850-RAGTRUTH-SUMM-COHORT-6: Unified verifier_check accepts severities -1 and 0.
  It rejects severities 1 and 2. It rejects missing reports and invalid JSON.
  Tests assert exact identity, integer seed, checksum format, primary size, and 100.0% owned statement coverage.
