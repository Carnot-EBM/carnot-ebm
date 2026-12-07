# V836 README admission (Exp9906)

## REQ-REPORT-9906-AUTH
Authenticate the SHA256-pinned Exp9901 authority and Exp9903–Exp9905 manifests.
Follow only public roster, protocol, role seal, inventory and shard sidecars.
Reject label paths before hashing, including symlink targets. Never open source
annotations or evaluator_labels.json. Require exact upstream identities, sealed
roles, unique contexts, dual-pass token boundaries and L_pad=512 GPU1 provenance.

## REQ-REPORT-9906-RAW
Independently reduce all 90 archived float32 dual-pass NPY pairs in float64.
Authenticate file and tensor hashes. Require every item feature and the four
per-token trace arrays to agree within 1e-12. Validate finite feature schemas,
CONCOR likelihood-gain sign, token potentials, tail spans and confidence slopes.

## REQ-REPORT-9906-TRACE
Verify every one of 900 token traces against its public answer and features.
UTF-8 byte offsets must be integer, positive, contiguous half-open intervals
covering the whole answer, with identical conditional/unconditional answer IDs.
Tokens may split UTF-8 characters; concatenated bytes must decode to the answer.
Publish diagnostic-only TokenHD/PALIMPSEST fixed nonoverlapping eight-token
windows, retaining the final short window, with no gold spans or efficacy claim.

## REQ-REPORT-9906-VIEWS
Publish hashed admitted dataset, TRAIN360/CAL240/TEST300 static views, STREAM360
in exactly twelve sealed-order blocks of thirty, and all token traces. Keep
causal fit blocks and evaluator-only release semantics explicit. Never sort the
sealed online stream by observed scores, length or labels.

## REQ-REPORT-9906-GATES
Use current_milestone_only_v1. Gate owned pytest and all AST-discovered test
importers, 100.0 percent owned statement coverage with zero exclusions, ruff,
format, strict mypy, spec coverage, outside-checkout cold replay, adversarial
verification with max_severity=0, and strict verdict-row lint. Missing checks
fail closed. Run bounded repository health only after gates; record all failures
and timeouts with affects_gate=false. Elapsed time is measurement, not quality.

## REQ-REPORT-9906-PUBLICATION
Require integer experiment_id=9906, task_id=exp9906-readme-admission and
milestone=2026.12.836 before canonical publication. Record no model load,
no generation, pinned upstream GGUF provenance and label_access_count=0.
Persist task-local UTC and monotonic start/end timestamps. Record disjoint
input_load, recompute_validation, trace_alignment, view_serialization,
owned_gates, health_run and publication spans, with explicit timing basis.
Flush progress at every boundary and every fifteen raw pairs; heartbeat during
long work. Stop measurement by 3300 seconds; bound verification and health.
Cold replay must reauthenticate sources, recompute tensors, reconstruct views,
and reject rehashed aggregate or view tampering.

## SCENARIO-REPORT-9906-INTEGRITY
A complete public-only replay admits 900 items and 90 pairs. Tampered identity,
features, offsets, raw bytes, dtype, partition, stream or readiness fails closed.
Health failures cannot alter the admission verdict or readiness score.
