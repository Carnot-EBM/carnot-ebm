# V833 PRMBench cohort authority (Exp9862)

- **REQ-PRMBENCH-9862-SOURCE:** Authenticate the cached hitsmy/PRMBench_Preview
  JSONL (sha256:3efe79ff688751369da6161635c247318611032071ee46cde6a20a95125bc966),
  pinned Qwen3.8-27B GGUF (sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169),
  and Exp9861 contract_ready_score=1. Load vocabulary metadata only with
  vocab_only=True and n_gpu_layers=0. Never invoke inference or load weights.
- **REQ-PRMBENCH-9862-ELIGIBILITY:** Admit only a first differing step after an
  unchanged prefix. Both correct and error arms require identical conditional
  and unconditional answer slices, at least two answer tokens, and <=512 total
  tokens. Deduplicate NFKC/casefold/whitespace normalized questions after both
  arms pass. Use V833-owned seed9862 hashes for candidate ties and selection.
- **REQ-PRMBENCH-9862-EXPOSURE:** Authenticated Evaluated-Exposure Rule:
  scan every prior public_roster.json under results/raw/*cohort*/ (including
  invocation rosters), plus named public manifests, rosters and cohorts. Every
  unknown or evaluated roster remains in the rejection set, including Exp9738,
  Exp9750, Exp9763, Exp9794, Exp9804, Exp9817 and Exp9830. Exclude ONLY the exact
  Exp9843 public roster with SHA256 4eb1c021f0a0d7f5ac94392a8a6955d48d57c31646123aa7ef69cdab71e6d546
  after all eight pinned result hashes and typed zero-evaluation fields verify:
  Exp9843 ready=0 and evaluator_labels_unopened=true; Exp9844/45/46 and
  Exp9851/52/53 blocked_gate_check_failed with duration_s=0.0; Exp9849
  item_count=0, ready=0 and evaluator_labels_unopened=true. Missing, altered,
  substituted or semantically invalid proofs fail closed before sealing.
  Persist unevaluated_prior_exclusion_proof and authenticate it again before
  label derivation and during cold replay. Compare source identities and
  normalized 12-word prose shingles in question, prefix and both arms; reject
  all overlaps. Require >=600 unique eligible questions; never open any vault.
- **REQ-PRMBENCH-9862-SEAL:** Select600 unique questions, alternating correct
  and error arms to yield300 each. Seal TRAIN300/CAL100/TEST200 and balanced
  200-item shards A/B/C and protocol before deriving evaluator outcomes.
  Exclusively create evaluator_labels.json, chmod0444, and never reopen it.
  Authenticate public structures and compare regenerated expected vault digest
  and filesystem metadata without reading vault bytes.
- **REQ-PRMBENCH-9862-PROTOCOL:** Preregister10000 paired shared TEST200
  bootstrap draws, seed9862, tail0.025; dual-pass localized energy formulas;
  Stepwise Marginal Information Gain (2602.01034) as a distinct diagnostic;
  Lane A CAL100 temperature, accept<=0.1/reject>=0.9, SAFER CP, SCoRE e-values
  and SCRC Hoeffding; Lane B TRAIN300 five-fold OOF temperature and ascending
  TRAIN-OOF score quantiles q=[.10,.15,.20,.25,.30,.35,.40,.45,.50,.60,.70,.80,.90]
  for fixed-sequence CP (2609.37493; CARE2606.08969). CAL100 cannot choose the
  sequence. No Bonferroni divisor within a sequence; family control must still
  account for heads and alpha=[.1,.2,.4]. Empty CAL support is uncertifiable;
  TRAIN quantiles do not guarantee nonempty CAL support. Preregister e-closure
  recertification (2610.35821) with explicit loss/guarantee limits; no claim
  that expected-risk recertification automatically improves a CP certificate.
  Include four-source frozen transfer (V831 FEVER, V830 QA, V829 dialogue,
  V828 general) and FEVER-to-PRMBench shifted TRAIN-only self-learning.
- **REQ-PRMBENCH-9862-GATES:** Gate current code and all AST-identified
  importer tests only. Require actual owned tests,100% statements and zero
  exclusions, ruff, format, strict mypy, spec coverage, absolute-path cold
  replay from /tmp with returncode==0, adversarial max_severity==0 and strict
  verdict-row consistency before canonical publication. Missing checks fail.
  Run the full tests/python suite once after gates in a bounded health_run
  with affects_gate=false and complete failure/timeout/log receipts. Report
  timings without timing assertions. All readiness artifacts must include
  gate_policy=current_milestone_only_v1 and required provenance fields.

SCENARIO-PRMBENCH-9862-1: Synthetic mutations cover malformed pairs, both-arm
limits, duplicate identities, exposure and untouched numeric sidecars.
SCENARIO-PRMBENCH-9862-2: Vault-open guard covers seal and replay; rehashed
mutations cannot rescue changed roles, protocol, token ranges or vault metadata.
SCENARIO-PRMBENCH-9862-3: Authenticate synthetic zero-evaluation proofs;
byte tampering, altered fields even with repinned fixture hashes, missing proof,
roster substitutions and rehashed stored exclusion-proof tampering fail closed.
Unproved historical rosters remain exposure even when labelled unevaluated.
SCENARIO-PRMBENCH-9862-4: Positive/disqualified CLI and outside-checkout replay
check current owned gates; bounded historical health never changes readiness.

- **REQ-PRMBENCH-9862-TIMINGS:** Record disjoint monotonic intervals with start_s,
  end_s and duration_s for launch, exposure_scan, tokenizer_metadata, sealing,
  validation, cold_replay and publication. Report elapsed time without gating
  on speed. Flush every phase and subprocess boundary and heartbeat at least
  every60 seconds during long loops.

Implementation status: specified; synthetic tests and current-run receipts
provide verification. Operational reconciliation belongs to the conductor.
