# V838 NLI-FEVER cohort authority (Exp9927)

## Requirements

- REQ-NLIFEVER-9927-1: Authenticate the V838 ready contract, both pinned local
  Arrow streams and frozen Qwen3.8-27B GGUF before parsing. Vocabulary metadata
  only: vocab_only=True, no inference weights, no generated tokens.
- REQ-NLIFEVER-9927-2: Claim=premise.strip(), evidence=hypothesis.strip(); retain
  SUPPORTS=0 and NOT ENOUGH INFO=1 only. Claim >=15 characters, evidence 120..450
  characters. Literal Evidence:\n{evidence}\n\nClaim:\n{claim} and Claim:\n{claim}
  prompts must each fit 500 tokens. All 900 selected cids, normalized claims and
  normalized evidence passages are unique. Public schema is an allowlist.
- REQ-NLIFEVER-9927-3: Bounded corpus-only NFKC/casefold 12-word exposure scan
  covers every public roster under Exp9738..Exp9914, including retained copies.
  Only Exp9843 is excluded under the Authenticated Evaluated-Exposure Rule:
  its pinned disqualified authority records zero generation and vocabulary-only
  metadata access. Require every evaluated cohort authority. Train candidates
  must have no cid, normalized claim/evidence or 12-word overlap with ANY dev
  candidate, including dev candidates later rejected for tokens/exposure.
- REQ-NLIFEVER-9927-4: Fix seed=9927 and a hash rank independent of outcomes.
  Read the entire official dev stream and first 15000 official train rows.
  Deduplicate dev first, then train, in rank order. Use label-independent dev
  evidence-length tertile cutpoints for both splits. Sample 50 per class/tertile
  into TEST300 from dev, 60 into TRAIN360 and next 40 into CAL240 from train.
  Reject insufficient strata; no outcome-driven resampling. TEST claim/evidence
  length AUROCs must satisfy 0.42 < AUROC < 0.58.
- REQ-NLIFEVER-9927-5: Freeze public roles, three contiguous 300-item shards and
  preregistered protocol before evaluator vault materialization. Public files
  contain no labels or fever_gold_label strings. Evaluator vault preserves cid,
  binary label, source fever_gold_label and evidence_length_tertile, is exclusive,
  read-only, and is never reopened. Source annotations are inspected privately
  for eligibility and stratification; role-before-label applies to evaluator
  materialization, not to trusted source sampling.
- REQ-NLIFEVER-9927-6: Protocol freezes localized_contrastive_energy versus
  probability_length_rich, temporal_bipartite_energy versus
  temporal_bipartite_prob_control; V835 Summ versus V831 FEVER transfer contrast;
  Pure-CAL240 Primary-First FST-CP (q_start=.15,n_min=29,alpha=.10), HG-CRC
  evidence-length tertiles, DS-CP, CSA and e-Closure. No scientific win claimed.
- REQ-NLIFEVER-9927-7: Outside-checkout isolated replay reconstructs public bytes,
  shards, protocol and expected private hash from authenticated sources without
  opening retained evaluator labels. Authenticate all public references and
  chronology, validate vault size/mode and its sealed digest sidecar.
- REQ-NLIFEVER-9927-8: Exact integer experiment_id=9927,
  task_id=exp9927-nlifever-cohort-authority, milestone=2026.12.838 are tested
  before publication. Readiness requires every owned/importer test, 100.0%
  statement coverage on BOTH new production files, zero exclusions, ruff check,
  format, strict mypy, spec references, cold replay, adversarial severity zero
  and strict verdict row lint. Missing/unrun checks fail closed. Policy is
  current_milestone_only_v1; post-gate bounded full pytest and historical E2E
  health receipts never affect readiness. Initialize clock at runner entry;
  record append-only disjoint monotonic spans and process safety deadlines.

## Scenarios

- SCENARIO-NLIFEVER-9927-1: Mutated source/model/contract fails before parsing.
- SCENARIO-NLIFEVER-9927-2: Prior exposure, dev/train overlap, duplicates,
  malformed rows, token overflow and shortcut imbalance cannot be admitted.
- SCENARIO-NLIFEVER-9927-3: Vault reads are forbidden during replay; mutations
  of any public seal, shard, summary or private digest fail closed.
- SCENARIO-NLIFEVER-9927-4: Failed or missing owned gate disqualifies; a failed
  or timed out health run changes only diagnostic fields.

## Verification / implementation status

Spec and tests precede implementation. Qualification receipts and final status
are recorded by the owned runner in the Exp9927 artifact; ops/traceability
reconciliation is performed separately by the conductor.
