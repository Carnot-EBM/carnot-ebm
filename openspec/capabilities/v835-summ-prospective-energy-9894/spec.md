# V835 summarization prospective calibrated decisions

REQ-REPORT-9894-AUTH: Authenticate SHA256-pinned Exp9887, Exp9888 and Exp9893,
role/protocol seals, unique 900 documents, admitted feature order and six retained
source-head authorities (9881, 9868, 9838, 9825, 9812, 9799). Decode only authorized
TRAIN450 and CAL150 scalar outcomes; reject TEST300 requests before vault access.

REQ-REPORT-9894-FIT: Fit eight target arms and preserve seven frozen source heads.
Use five TRAIN-only folds stratified by label and summary-length tertile. Refit
all learned transforms within each fold; select pooled OOF temperature and score
quantile sequences before any CAL150 input or outcome is consumed. Freeze the
categorical OOF quantile-regression parameters for B2 at the same boundary.

REQ-REPORT-9894-PRIMARY: The single preregistered primary hypothesis is localized
contrastive energy at alpha .10, delta .05. Support floors are 29, 14 and 6 at
alpha .10, .20 and .40; the latter two levels are diagnostic. FST-CP stops at its
first failed or empty cut. Secondary arms have separate unadjusted diagnostics
and Bonferroni .05/(14*3) diagnostics. No secondary adjustment reduces primary
delta and no successful primary result recycles error budget.

REQ-REPORT-9894-LANES: Seal descriptive Lane A SAFER/SCoRE/SCRC and diagnostic B2
tertile-conditional categorical quantile regression with a conservative PAC
margin and pure-CAL fixed-sequence risk checks. Report the adaptation and
unestablished sampling/stability assumptions. Seal split-conformal null rank
p-values and BH step-up across one TEST300 summary family. Summary null labels
cannot establish sentence-level FDR; do not claim sentence annotations or a
CiteGuard BH theorem. Lane B3 e-closure controls marginal wrong-submission loss,
not conditional accepted risk. No held-out efficacy claim or model inference.

REQ-REPORT-9894-SEAL: SHA256-seal portable fitted_heads.json and label-free
full_predictions.json for all 900 items. Refit and reproduce all predictions,
parameters and deterministic aggregates in an outside-checkout replay; reject
rehashing attacks. Artifact identity is integer experiment 9894, task
exp9894-summ-prospective-energy, milestone 2026.12.835.

REQ-REPORT-9894-GATE: Current-milestone-only gates include owned pytest and every
AST-importing test, 100.0% statement coverage with zero exclusions, ruff check
and format, strict mypy, spec coverage, cold replay, adversarial verifier severity
zero and strict row consistency. Missing, duplicate or failed checks disqualify.
Repository tests run once as bounded health after gates and never alter readiness.
Durable UTC start/end and disjoint monotonic spans record actual work. Timings
are measurements, except process safety caps. Emit flushed phase heartbeats.

SCENARIO-REPORT-9894-ISOLATION: CAL access occurs after a durable TRAIN choice
seal; TEST labels are never decoded, searched for or derived from cohort order.
SCENARIO-REPORT-9894-TAMPER: Reject changed source bytes, role drift, fitted
parameters, rehashed predictions, malformed artifacts and forged aggregates.
SCENARIO-REPORT-9894-PRIMARY: One error in 34 is rejected at alpha .10 but passes
at .20 with delta .05; the secondary family adjustment does not change primary.
