# PRMBench public feature admission (Exp9867, V833)

## REQ-REPORT-9867-AUTH
Authenticate byte-pinned Exp9862 and Exp9864/9865/9866 artifacts, the public seal,
protocol, 600-item roster, each shard roster, work binding, features, runtime, and
raw-pair manifest. Never open evaluator labels, including for hashing or through
symlinks. Public evidence rejects annotation fields. Verify 600 unique item IDs
and independently normalized question hashes, exact source order, roles
TRAIN300/CAL100/TEST200, three shards of 200, all eight sealed category counts,
zero collector label accesses, GPU1 pad512 dual passes and zero spot-check error.
Historical readiness scores are provenance, never gates on this milestone.

## REQ-REPORT-9867-RAW
Independently reduce every one of 60 archived float32 conditional/unconditional
NPY pairs using float64 full-vocabulary stable logsumexp, quantile linear and
population standard deviation. Authenticate file and tensor hashes. Verify every
energy/probability aggregate, conditional/unconditional/context token potential,
and DeltaPRM likelihood-gain diagnostic, with finite values and maximum absolute
difference <=1e-12. Check all 600 feature schemas and token alignments.
Stepwise MIG (https://arxiv.org/abs/2602.01034) requires reference-answer prefix
probes absent from these archives: preserve measured=false and value=null.
The conditional/unconditional step likelihood gain is a diagnostic inspired by
DeltaPRM (https://openreview.net/forum?id=1uKiakJHan), not a reproduction of its
reference-answer likelihood changes or trained rewards. Do not fabricate MIG.

## REQ-REPORT-9867-VIEWS
Publish SHA256-pinned feature-only full, static TRAIN300/CAL100/TEST200, and
online STREAM300 views. STREAM300 contains exactly TRAIN300 ordered by answer
length then selection order in 15 blocks of 20, disjoint from CAL100/TEST200.
Each causal block declares that its entire prediction precedes label release
and that only earlier blocks may supply fitting data. This milestone publishes
no labels and performs no fitting or prediction. Explicitly record the operator
20-item override of the older sealed protocol's 30-item blocks; do not rewrite
historical protocol bytes. Static rows must not be mutated by online metadata.

## REQ-REPORT-9867-GATES
Use gate_policy=current_milestone_only_v1. Readiness requires executed owned
pytest and all AST-discovered test importers, 100.0% owned statement coverage
with zero exclusions, ruff, format, mypy --strict, spec coverage, outside-checkout
cold replay, adversarial verifier normalized max_severity=0, and strict row lint.
Missing, empty, duplicate or failed checks fail readiness. Health runs are
bounded, occur after gating, record all failures/timeouts and never affect gates.
Wall-clock measurements are reported, never quality thresholds.

## REQ-REPORT-9867-PUBLICATION
The canonical JSON records experiment/task/milestone identity, run date, phases,
CPU-only no-model substrate, empty MODEL_SPECS, generated_tokens=0, oracle=false,
seed, checksum, sources, owned code, work receipts, sidecars, all counts, per-unit
rows, coverage, gates, health and verdict. Cold replay reauthenticates original
sources, reruns all 60 reductions and compares every substantive derived claim
and sidecar, rejecting rehashed tampering. Publish only after candidate checks.
Progress flushes at every phase and subprocess boundary, every ten raw pairs,
and at least once per minute during long work. Measurement safety cap is 3300s.

## Scenarios
- SCENARIO-REPORT-9867-AUTH: seals, hashes, label denial and rehashed binding drift.
- SCENARIO-REPORT-9867-RAW: independent small-vocabulary oracle and feature tampering.
- SCENARIO-REPORT-9867-VIEWS: exact static splits and causal disjoint stream blocks.
- SCENARIO-REPORT-9867-GATES: complete owned checks, no exclusions, health isolation.
- SCENARIO-REPORT-9867-PUBLICATION: real CLI, outside-checkout replay and tampering.

## Verification
`.venv/bin/pytest tests/python/test_prmbench_admission_9867.py` under Coverage.py
with rcfile=/dev/null and only the two owned implementation files included.
Run all gates above, then a time-limited `.venv/bin/pytest tests/python -q` health
run. Cold replay provides the applicable feature-publication end-to-end check.
Ops and traceability reconciliation is delegated to the conductor by the task.
