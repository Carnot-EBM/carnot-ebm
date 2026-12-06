# V835 HaluEval summarization cohort authority (Exp9888)

## Requirements

- **REQ-SUMM-SOURCE-9888**: Offline-only pminervini/HaluEval summarization cached
  Arrow must match the pinned path and SHA256 0207d029e4d3a36d69dc81766949f97b3fd0bb48e0755e476482095998161fc4.
  Deduplicate NFKC/casefold/whitespace normalized document SHA256; reject invalid pairs.
  Preserve literal cached document and summary whitespace in all prompts.
- **REQ-SUMM-EXPOSURE-9888**: Reject documents sharing a 12-word NFKC/casefold
  prose-body shingle with any public roster from experiments 9738, 9750, 9763,
  9794, 9804, 9817, 9830, 9843, 9862, 9875. Fail closed on missing rosters.
  Bound the shingle index to token-eligible documents; skip numeric arrays.
- **REQ-SUMM-TOKENS-9888**: Authenticate frozen Qwen3.8-27B GGUF SHA256
  7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169.
  Load vocab_only=True, n_gpu_layers=0, no inference weights and no inference.
  Both summaries fit both literal Document/Summary and Summary prompts within
  512 tokens with matching nonempty answer token slices and explicit spans.
- **REQ-SUMM-SEAL-9888**: Fresh SHA256("9888:rank:"+document_sha256) ranking,
  seed 9888; mean of both summary token lengths defines three equal-count
  eligible tertiles, with rank breaking ties. Choose 300 per tertile and
  interleave short/medium/long. Seal candidate-free roles and protocol before
  binary candidate assignment. TRAIN450/CAL150/TEST300 and A/B/C shards of 300
  must have unique documents, equal tertiles and balanced binary assignments.
  Store evaluator outcomes separately, exclusively, hashed and read-only;
  never reopen the vault, including during replay.
- **REQ-SUMM-PROTOCOL-9888**: Freeze localized_contrastive_energy versus fair
  probability_length_rich; Primary-First Hierarchical Pure-CAL150 OOF-Quantile
  FST-CP with delta_primary=.05 (n_min 29/14/6 for alpha .1/.2/.4).
  Predeclare alpha=.1 primary; other risks/heads diagnostic unless separately
  family-adjusted; no three-alpha or fourteen-head divisor on primary.
  Fit temperatures, transforms, heads and quantile sequence on TRAIN450 OOF
  only. CAL150 only certifies; TEST300 opens once after every choice freezes.
  Freeze B2 CFC-PAC (2603.27403) conditional tertiles and CiteGuard BH-FDR
  (2609.15830), B3 marginal e-Closure (2610.35821), A SAFER/SCoRE/SCRC,
  CONCOR grounding margin diagnostic, and a six-source transfer matrix.
  This authority claims no efficacy, certificate or cheap executable oracle.
- **REQ-SUMM-GATES-9888**: Exact integer experiment_id=9888,
  task_id=exp9888-summ-cohort-authority, milestone=2026.12.835. Require owned
  tests and every AST-discovered test importer, 100.0% owned production
  statement coverage without exclusions, ruff, format, strict mypy, spec
  coverage, in-run outside-checkout cold replay, adversarial max_severity=0,
  strict verdict/row lint before canonical publication. Readiness depends
  only on current milestone checks (current_milestone_only_v1).
  Run bounded post-gate repository health separately, recording failures and
  timeouts without affecting verdict. Record durable task-local UTC start/end
  timestamps and disjoint monotonic phase spans; timing is measurement only.

## Scenarios

- **SCENARIO-SUMM-REPLAY-9888**: Fresh isolated replay authenticates all public
  references, reruns input admission and selection, checks reductions and
  expected vault digest/size/permissions without reading evaluator bytes.
  Rehashed roster, chronology, tokenizer provenance and vault metadata
  mutations fail closed.
- **SCENARIO-SUMM-GATE-9888**: Failed or absent current checks disqualify;
  historical health failure or timeout does not alter readiness.

## Verification

Owned tests: tests/python/test_v835_summ_cohort_authority_9888.py.
E2E: run the owned CLI, including isolated replay and artifact validators.
Status: specified before implementation; empirical receipts accompany result JSON.
