# V832 PRMBench cohort authority (Exp9849)

- **REQ-PRMBENCH-9849-SOURCE:** Authenticate the cached hitsmy/PRMBench_Preview
  JSONL (sha256:3efe79ff688751369da6161635c247318611032071ee46cde6a20a95125bc966),
  pinned Qwen3.8-27B GGUF (sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169),
  and Exp9848 contract_ready_score=1. Load vocabulary metadata only with
  vocab_only=True and n_gpu_layers=0. Never invoke inference or load weights.
- **REQ-PRMBENCH-9849-ELIGIBILITY:** Admit only a first differing step after an
  unchanged prefix. Both correct and error arms require identical conditional
  and unconditional answer slices, at least two answer tokens, and <=512 total
  tokens. Deduplicate NFKC/casefold/whitespace normalized questions after both
  arms pass. Use V832-owned seed9849 hashes for candidate ties and selection.
- **REQ-PRMBENCH-9849-EXPOSURE:** Scan only bounded, explicitly named public
  corpus/roster/manifest/cohort files; never arbitrary result JSON or vaults.
  Check source identities and normalized 12-word prose shingles in question,
  prefix and both arms. Include prior public rosters regardless of verdict.
  Exclude only this invocation's own V832 authority. Record Exp9843 roster
  comparison separately; its verdict is never an admission input. If fewer
  than600 clean unique questions remain, fail closed without creating labels.
- **REQ-PRMBENCH-9849-SEAL:** Select600 unique questions, alternating correct
  and error arms to yield300 each. Seal TRAIN300/CAL100/TEST200 and balanced
  200-item shards A/B/C and protocol before deriving evaluator outcomes.
  Exclusively create evaluator_labels.json, chmod0444, and never reopen it.
  Authenticate public structures and compare regenerated expected vault digest
  and filesystem metadata without reading vault bytes.
- **REQ-PRMBENCH-9849-PROTOCOL:** Preregister10000 paired shared TEST200
  bootstrap draws, seed9849, tail0.025; dual-pass localized energy formulas;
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
- **REQ-PRMBENCH-9849-GATES:** Gate current code and all AST-identified
  importer tests only. Require actual owned tests,100% statements and zero
  exclusions, ruff, format, strict mypy, spec coverage, absolute-path cold
  replay from /tmp with returncode==0, adversarial max_severity==0 and strict
  verdict-row consistency before canonical publication. Missing checks fail.
  Run the full tests/python suite once after gates in a bounded health_run
  with affects_gate=false and complete failure/timeout/log receipts. Report
  timings without timing assertions. All readiness artifacts must include
  gate_policy=current_milestone_only_v1 and required provenance fields.

SCENARIO-PRMBENCH-9849-1: Synthetic mutations cover malformed pairs, both-arm
limits, duplicate identities, exposure and untouched numeric sidecars.
SCENARIO-PRMBENCH-9849-2: Vault-open guard covers seal and replay; rehashed
mutations cannot rescue changed roles, protocol, token ranges or vault metadata.
SCENARIO-PRMBENCH-9849-3: A prior600-item diagnostic roster leaves fewer than600
admissible questions: publish disqualified with measured counts, never reseal
exposed questions or claim a readiness score of1.
SCENARIO-PRMBENCH-9849-4: CLI fixtures cover positive and disqualified outcomes,
AST importer discovery, real outside-checkout entry point and health isolation.
