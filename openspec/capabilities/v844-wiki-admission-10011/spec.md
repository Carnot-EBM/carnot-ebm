# V844 Wikipedia admission (Exp10011)

## REQ-REPORT-10011-CUSTODY
Authenticate pinned Exp10006 retention, Exp9994 public roster and role seal,
and Exp10008 through Exp10010 public shard receipts. Never open or hash the
evaluator vault. Admit exactly 900 disjoint items in selection order:
TRAIN360, CAL240, TEST300. All TEST300 rows must use the official test split.
Require three 300-item GPU1 L_pad=1024 dual-pass shards and 90 raw NPY pairs.

### SCENARIO-REPORT-10011-CUSTODY
Real small float32 arrays exercise all shard schemas. Reject changed hashes,
duplicate identities, overlapping shard bounds, role drift and private paths.

## REQ-REPORT-10011-RECOMPUTE
Cold-reduce every raw dual-pass T+1 vocabulary array in float64. Compare retained
features, top-k alternatives and candidate margins within 1e-12. Authenticate
every raw receipt and report progress after every 15 pairs. Reject nonfinite data.

### SCENARIO-REPORT-10011-RECOMPUTE
Raw value tampering, numerical feature drift and candidate drift fail admission.

## REQ-REPORT-10011-TRACES
Verify all token identities and continuous half-open UTF-8 byte partitions.
Allow token boundaries within multibyte characters. Check all retained signals,
same-pass terminal spill normalizers, predictability and top-k diagnostics.

### SCENARIO-REPORT-10011-TRACES
Broken byte partitions, token identity drift and rehashed trace mutations fail.

## REQ-REPORT-10011-FEATURES
Derive matched energy and probability controls with identical pooling, shared-rival
symmetric CGM, vocabulary Semantic Energy (2508.14496), Spilled Energy (2602.18671),
uniform causal CORTEX residuals, GURI margin stability and SHARS prefix drift.
Derive causal input-conditioned predictability (2608.15804). Derive public input
covariates and TRAIN360-fitted relative Mahalanobis distances inspired by PACE.
Publish descriptive split feature shifts inspired by configuration shift
(2608.01460). No labels, learned evidence alignment, semantic clustering, attention,
detector accuracy or conformal coverage are measured by these diagnostics.

### SCENARIO-REPORT-10011-FEATURES
Check exact prefix, residual, predictability, symmetric margin and covariance math.
Hold CAL/TEST out of all PACE reference fitting. Reject nonfinite diagnostics.

## REQ-REPORT-10011-VIEWS
Publish SHA256-bound full, static, online and trace views. STREAM360 has twelve
30-item blocks, ten per public answer-length rank tertile. Preserve sealed roles.
Keep the primary compact; do not add duplicate numerical summary aliases.

### SCENARIO-REPORT-10011-VIEWS
Each TRAIN360 identity occurs once in the stream. Rehashed view tampering fails replay.

## REQ-REPORT-10011-GATES
Use current_milestone_only_v1. Require owned pytest and every AST importing test,
100.0 percent owned statement coverage with zero exclusions, ruff, format, strict
mypy with direct helper imports, spec coverage, outside-checkout cold replay,
unified adversarial verification and strict row lint before canonical publication.
Accept clean and info-only verifier reports. Reject missing checks, warnings,
critical flags, invalid exits and timeouts. Run bounded E2E-018/021 and repository
Python health after gates, recording failures/timeouts with affects_gate=false.
Elapsed time is a measurement. Safety timeouts still apply.

### SCENARIO-REPORT-10011-GATES
Explicitly test clean (-1, exit 0, no flags), info (0, exit 1), warning (1) and
critical (2). Health failure cannot change a readiness score.

## REQ-REPORT-10011-PUBLICATION
Publish experiment_id=10011, task_id=exp10011-wiki-admission,
milestone=2026.12.844, integer random_seed=10011 and a SHA256 checksum.
Declare no model load, MODEL_SPECS=[], verifier_is_oracle=false and zero label access.
Start the monotonic clock at runner entry. Close disjoint append-only launch,
input_load, compute, owned_gates, cold_replay, artifact_gates, health_run and
publication phases. Record UTC endpoints, wall time, clock reference and runner.
Stop measurement before 3300 seconds. Flush boundaries and heartbeat long calls.
Validate private candidate bytes before atomic canonical publication.

### SCENARIO-REPORT-10011-PUBLICATION
Check exact typed task identity, SHA256 reproducibility and actual runner entry.
Cold replay reconstructs numerical claims and rejects rehashed aggregate tampering.

Status: specified before tests and implementation; verification receipts in artifact.
