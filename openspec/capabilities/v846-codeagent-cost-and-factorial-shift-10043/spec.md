# V846 CodeAgent complete service and causal configuration decomposition

## REQ-REPORT-10043-IDENTITY
All receipts bind experiment_id=10043 (integer), task_id=exp10043-codeagent-cost-and-factorial-shift,
milestone=2026.12.846, integer random_seed=10043 and a sha256 checksum. Scores use
gate_policy=current_milestone_only_v1. Authentication pins Exp9774, Exp9981,
Exp10020, Exp10026, Exp10029, Exp10034, Exp10040 and Exp10041 and used sidecars.

## REQ-REPORT-10043-SERVICE
Three fresh sequential leased GPU1 children each score the first 100 public TEST180
CodeAgent requests at native pad1024/n_batch1024/n_ubatch1024/n_ctx1024. Each runs
200 memory-cleared teacher-forced forwards. Retain full logits, frozen-head decision
parity, cross-process drift, preparation A/B equality, complete service components,
cold loads, GPU telemetry, released TRAIN180 adaptation/guard costs and conditional
frozen-LLM Amdahl ceilings. Evaluator annotations remain closed; no generation occurs.

## REQ-REPORT-10043-SHIFT
Three fresh matched TruthfulQA cells score exactly Exp10029 first100 TEST300 items
with n_ctx=2048: C0=(pad512,batch512,ubatch512), C1=(pad512,batch1024,ubatch1024),
C2=(pad1024,batch1024,ubatch1024). Authenticate 24 frozen Exp10026 heads and
Exp10020 public roster. Compare C0 and C2 full logits to authenticated Exp10029.
Report max/median absolute logit, energy and 24-head probability changes and
FST-CP/e-CRC flips on C0->C1, C1->C2 and C0->C2. Explicitly name median populations.
Set pure_batch_kernel_effect_identified and pure_padding_effect_identified only
for the respective conditional contrasts. Report pointwise telescoping residuals.
The three requested cells are an incomplete 2x2: full factorial interaction and
unconditional main effects require the unmeasured (pad1024,batch512) cell. Never
label the telescoping residual as an identified factorial interaction. No claim
that the observed implementation change proves a specific GPU kernel mechanism.
There are 1200 current live forwards across the six children, zero label accesses,
zero generated tokens, formal_risk_guarantee_claimed=false, evaluator_vault_opened=false.

## REQ-REPORT-10043-CLOCK
Capture monotonic and UTC origin at runner entry before imports. Append disjoint
launch/input_load/compute/owned_gates/cold_replay/artifact_gates/health_run/publication
intervals; retain child GPU subphases, true PID identity and clock references.
Flush every phase, every 20 items, and every 45 seconds during long calls.
Stop measurement at 3300s; verification/publication obey the 4800s safety cap.
Timing magnitudes are reported measurements and never readiness thresholds.

## REQ-REPORT-10043-GATES
Tests precede implementation. Qualify owned module and CLI with 100% statements,
zero exclusions, all AST-discovered test importers, ruff, format, strict mypy direct
imports and spec coverage. Outside-checkout isolated replay recomputes features
from authenticated full logits, predictions, reductions and gates. Run adversarial
verification and strict row lint before canonical publication. Missing checks fail.
A bounded post-gate full pytest health run records ran/passed/failed/timeouts and
wall time with affects_gate=false; health never changes scores or verdicts.

### SCENARIO-REPORT-10043-REPLAY-BUDGET
Cold replay uses the remaining verification budget, capped at 900 seconds. This
is a process safety limit, not a latency gate. Retained source leads must not
claim a current primary-source read when that source was not accessible.

## REQ-REPORT-10043-INTERRUPTED
If the measurement safety deadline interrupts a cell, retain completed receipts
and report the actual completed forward count. Publish a null artifact with
all readiness scores zero. Missing adaptation costs and incomplete contrasts
remain explicitly unmeasured. Never replace missing current forwards with older
receipts. Continue verification from the original runner-entry clock journal.
The verdict must state that execution was interrupted. A blocked-no-run substrate
must never replace evidence that the model actually ran.
Cold replay of a null interruption receipt authenticates the completed forward
count against its retained stdout. It rejects rehashed count or readiness changes.
It verifies the failure receipt and does not certify numerical closure.

### SCENARIO-REPORT-10043-VERIFIER
Clean max_severity=-1/exit0/flags=[] and info-only max_severity=0/exit1 pass.
Warning max_severity=1 and critical max_severity=2 fail, as do timeouts and
unloaded reports. Require warning_count=critical_count=0 and max_severity<=0.

### SCENARIO-REPORT-10043-TAMPER
Reject changed source, raw logits, identity, policy predictions, cell assignments,
cohort order and rehashed aggregate modifications. Failed QA suppresses scores.

## REQ-REPORT-10043-EXTERNAL
Map thermodynamic/Ising hardware, KANELE, jaxKAN, SPYRES, frankenjax, Extropic
Z1/THRML and Kona/Aleph operations with source URLs and integration gaps. Current
source checks or retained-source status must be explicit; all local hardware
speedup claims remain false. No source benchmark is local evidence.
