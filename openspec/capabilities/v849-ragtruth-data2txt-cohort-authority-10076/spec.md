# V849 RAGTruth Data2txt cohort authority

## Requirements

- REQ-V849-RAGTRUTH-COHORT-1: Authenticate both approved JSONL digests and the
  frozen Qwen3.8-27B GGUF digest before parsing or vocabulary use. Load only the
  vocabulary. Do not run inference.
- REQ-V849-RAGTRUTH-COHORT-2: Admit only Data2txt responses with good quality,
  valid character spans, and one of the four source annotation types: Evident
  Conflict, Evident Baseless Info, Subtle Conflict, Subtle Baseless Info. Derive
  binary labels from nonempty spans. Keep each exact span and its severity.
  Both token sequences must fit 1024 tokens with equal answer token slices.
  Encode the structured source as sorted JSON with Unicode text. The public
  prompt is `Context:\n{context}`. Append `\n\nAnswer:\n{answer}` for conditional
  tokens. Use `Answer:\n{answer}` for unconditional tokens. This removes the
  repeated source instruction, keeps all source data, and fixes the template.
- REQ-V849-RAGTRUTH-COHORT-3: Scan exact normalized 12-word shingles against
  every retained public roster for all 31 V823–V848 authorities, including
  Exp9750 and Exp10062. Exclude exposed source prose and exposed responses.
  Admit one response per unique source and source text. Use seed 10076 and
  closest answer-length pairs when both classes are available. Break ties by
  response id. Never change selection to improve length statistics.
- REQ-V849-RAGTRUTH-COHORT-4: Require 25 through 60 clean official test sources.
  Admit all of them into TEST180, balanced at 90 per class. Fill from disjoint
  train sources. Use other train sources for TRAIN240 and CAL180, balanced at
  120 and 90 per class. Use shards a=[0,200], b=[200,400], c=[400,600].
- REQ-V849-RAGTRUTH-COHORT-5: Publish only prompt, answer, token, source model,
  source split, identity and role fields. Seal public roles before exclusive
  TEST180 vault creation. Store binary labels, exact spans and severity tags
  in the vault. Never open or read vault bytes after creation, including replay.
  Replay must rebuild public rows and the expected vault digest from sources.
- REQ-V849-RAGTRUTH-COHORT-6: Gate only owned files and AST direct importers.
  Require complete owned statement coverage without exclusions, strict mypy,
  ruff, spec coverage, outside-checkout replay, adversarial verification and
  row consistency. Report a bounded historical health run after gates. Health
  and measured timing do not affect readiness. Bind all artifacts to exact
  V849 identity, seed, model provenance and SHA256 checksums. Keep the primary
  JSON below 10 MB and use hashed sidecars. Flush timestamped progress at phase
  boundaries and at most 60 seconds apart in long work.

## Scenarios

- SCENARIO-V849-RAGTRUTH-COHORT-1: Changed source or tokenizer bytes fail before
  parsing, tokenization, roster creation or vault creation.
- SCENARIO-V849-RAGTRUTH-COHORT-2: Bad quality, invalid spans, wrong source span
  text, bad severity or token overflow cannot enter the cohort.
- SCENARIO-V849-RAGTRUTH-COHORT-3: Missing roster authority fails closed. An exact
  shared shingle removes exposed candidates. Reverse input order gives the
  same selection. No source appears in more than one role.
- SCENARIO-V849-RAGTRUTH-COHORT-4: Official counts 25, 34 and 60 pass. Counts 24
  and 61 fail. All official sources remain in balanced TEST180.
- SCENARIO-V849-RAGTRUTH-COHORT-5: Public annotation leaks and changed seals fail.
  Cold replay runs outside checkout while vault reads are forbidden. The vault
  is read-only and its expected bytes match the write-time digest.
- SCENARIO-V849-RAGTRUTH-COHORT-6: Verifier severities -1 and 0 can pass; warning
  and critical reports fail. Missing or invalid reports fail. Exact identity,
  integer seed, checksum, small JSON, strict types and 100.0% coverage are gates.
