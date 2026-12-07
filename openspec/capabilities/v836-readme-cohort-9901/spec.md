# V836 README cohort authority (Exp9901)

## Requirements

- **REQ-README-9901**: Authenticate the two exact local parquet SHA256 pins and
  Qwen3.8-27B GGUF pin. Read only lettucedetect-readme. Use vocabulary metadata
  only (vocab_only=True; no inference weights or generated tokens). Admit unique
  normalized contexts only when both literal Context/Question/Answer and
  Question/Answer prompts fit 512 tokens, identical answer tokens have explicit
  token boundaries, and source hallucination character spans are valid.
- **REQ-README-9902**: Reject candidate contexts sharing any normalized Unicode
  12-word shingle with each evaluated prior public roster in Exp9738, Exp9750,
  Exp9763, Exp9804, Exp9817, Exp9830, Exp9862, Exp9875 and Exp9888. Also include
  Exp9794 and Exp9843 (the other evaluated V823-V835 cohort authorities).
  Bound the shingle index to eligible candidate contexts. Reject train contexts
  sharing identity or shingles with ANY official test context. Fail closed if a
  prior authority is missing. Do not read any prior evaluator vault.
- **REQ-README-9903**: Use seed 9901 and SHA256(9901:rank:<context_sha256>).
  Select TEST300 only from official test; TRAIN360/CAL240 only from train shard
  zero. Each role has equal class counts and equal class-by-length-tertile counts.
  Assign label-independent tertiles within each source split by answer-token
  length then fresh rank; balance classes inside those fixed bins.
  Seal three 300-item shards, each 150/150, and STREAM360 as twelve balanced
  30-item blocks. Rank-order final rows without publishing stratum labels.
- **REQ-README-9904**: Persist separate hashed public roster, preregistered
  protocol and exclusive mode-0400 evaluator vault. The authority alone reads
  source annotations for eligibility and balanced sampling. Publish that fact.
  Seal roles and protocol before evaluator-label materialization or access;
  roles_sealed_before_label_access refers to this evaluator boundary, not blind
  source sampling. No public schema field may contain an item label, source
  annotation, metadata, character span or recoverable class stratum.
  Freeze evaluator-vault embargo for Exp9903-9908 and Exp9910-9911.
- **REQ-README-9905**: Preregister GAP-ORACLE-DISTINCT replication, paired item
  AUROC/Brier, contrastive token/span AUROC and Top-K precision, Pure-CAL240
  Primary-First Hierarchical FST-CP (q_start=.15, delta_primary=.05,
  n_min=29, primary alpha=.10), CFC-PAC 2603.27403, CiteGuard BH-FDR
  2609.15830 with 120 null calibration items and separate span FDR,
  and marginal e-Closure 2610.35821. Measure no efficacy or certification here.
- **REQ-README-9906**: An in-run isolated subprocess outside the checkout must
  reproduce roster, protocol and vault hashes from authenticated raw sources,
  without opening the vault. Verify all public reductions and seals, reject
  tampering, require returncode=0 and immutable private-vault metadata.
- **REQ-README-9907**: Assert exact integer experiment_id=9901,
  task_id=exp9901-readme-cohort-authority and milestone=2026.12.836 in owned
  tests before publication. Use current_milestone_only_v1, 100% owned statement
  coverage without exclusions, owned/importer pytest, Ruff, strict mypy,
  spec coverage, cold replay, zero-severity adversarial verification and strict
  verdict-row lint. Missing or unrun gates fail. After gates run bounded older
  cohort/E2E and full pytest health once, recording all failures/timeouts with
  affects_gate=false. Record durable UTC endpoints and disjoint monotonic spans.

## Scenarios

- **SCENARIO-README-9901**: Authentic cached data produces 900 independent
  contexts, correct source splits, all prompt lengths <=512, 450/450 classes,
  balanced roles/tertiles/shards/stream blocks, no prior or cross-split overlap.
- **SCENARIO-README-9902**: Bad source pins, invalid spans, duplicate contexts,
  prompt overflows, merged answer boundaries, prior exposure, missing priors,
  insufficient strata, public label injection and replay drift are rejected.
- **SCENARIO-README-9903**: Outside-checkout replay leaves the vault unopened;
  hash, role, protocol and reduction tampering fail; health failure cannot alter
  readiness, and wrong identity cannot reach canonical publication.

## Implementation and verification

Owned implementation: python/carnot/reporting/readme_cohort_authority_9901.py;
runner: scripts/experiments/experiment_9901_v836_readme_cohort_authority.py;
tests: tests/python/test_v836_readme_cohort_authority_9901.py.
The runner retains check logs, task clock, sealed artifacts and the gate report.
