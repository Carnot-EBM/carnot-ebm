# V834 GSM-Plus cohort authority (Exp9875)

Status: specified; implementation and verification receipts accompany the artifact.

## REQ-GSMPLUS-SOURCE-9875
Use only the cached qintongli/GSM-Plus test split with
`download_mode="reuse_cache_if_exists"`, offline, and pin its local Arrow SHA256.
Admit nonempty distinct questions and derivations, unequal non-None answers,
and only the five requested arithmetic/algebraic perturbation types.

## REQ-GSMPLUS-TOKENS-9875
Authenticate the exact Qwen3.8-27B GGUF SHA256
`7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169`.
Use vocab_only=True and n_gpu_layers=0. Both candidate solutions must fit both
`Question: {question}\nSolution:\n{candidate}` and `Solution:\n{candidate}`
within 512 tokens. Identical answer token slices are required. Record metadata
only provenance, zero inference weights, zero inference calls and zero generations.

## REQ-GSMPLUS-EXPOSURE-9875
Scan all public cohort roster copies for Exp9738, 9750, 9763, 9794, 9804,
9817, 9830, 9843 and 9862 using normalized 12-word prose shingles.
Require every historical cohort to be present; never open evaluator vaults or
iterate numeric token buffers. Reject exposed seed families before selection.
The claim covers recorded cohorts, not unknown exposure or pretraining.

## REQ-GSMPLUS-SEAL-9875
Rank with fresh SHA256 prefix `9875:rank:` and seed 9875. Select 900 unique
normalized seed_questions, 180 per perturbation type. Seal roles TRAIN450,
CAL150, TEST300 and three consecutive balanced 300-item shards before candidate
label assignment. Then choose 450 solution/y=0 and 450 seed_solution/y=1,
balanced within every split, shard and perturbation type. Public consumers
must never open evaluator_labels.json. Write it exclusively and authenticate
its expected digest and file metadata on replay without reading its bytes.

## REQ-GSMPLUS-PROTOCOL-9875
Preregister localized_contrastive_energy versus probability_length_rich with
GAP-ORACLE-DISTINCT. Lane A: SAFER CP, SCoRE 2603.24704 and Hoeffding SCRC.
Lane B: TRAIN450-only five-fold OOF temperature and Minimum-Support OOF-Quantile
FST-CP (2609.37493 / CARE 2606.08969), no CAL150 access for sequence choice.
For alpha in {0.10,0.20,0.40}, delta=0.05, use n_min=ceil(log(delta)/log(1-alpha))
and q_start=max(0.25, ceil(((n_min+5)/150)/0.05)*0.05).
Freeze ascending quantiles from that start through 0.90; stop at first CP
failure. OOF quantiles do not guarantee actual CAL support. Family multiplicity
must be frozen before CAL, with n_min/q_start recomputed at the effective delta.
Bai & Ramdas e-Closure 2610.35821 concerns marginal wrong-submission loss;
CoLD length debiasing and PACR step-confidence slope remain diagnostic anchors.
Preserve V833's closed PRMBench AUROC null; claim no present efficacy/certificate.

## REQ-GSMPLUS-GATES-9875
Every readiness score uses current_milestone_only_v1. Require actual owned and
existing importer tests, 100.0% statements with zero exclusions, ruff check,
format, strict mypy, spec coverage, AST importer inventory, in-invocation
outside-checkout replay returncode 0, adversarial max_severity 0 and strict row
consistency. Fail closed on missing checks. Assert exact identity 9875,
exp9875-gsmplus-cohort-authority, 2026.12.834 before canonical publication.
After gates run one bounded repository health pass including the full Python
suite; record all runs, failures and timeouts with affects_gate=false.
Wall time is measured, never a scientific or readiness threshold.

## SCENARIO-GSMPLUS-REPLAY-9875
An outside-checkout process reproduces admission, roles, candidates, protocol,
all public references and expected evaluator digest without opening the vault.
Rehashed role/token/protocol changes, source/model pins, exposure drift and
writable or truncated evaluator files fail verification.
