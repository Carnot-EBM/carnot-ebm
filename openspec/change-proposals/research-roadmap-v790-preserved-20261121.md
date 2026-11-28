# Carnot Research Roadmap v790: Validation Shard Remediation, Complete Forward Qualification, Victris Ensemble Self-Play RSI, and Human Energy Decisions

**Milestone:** 2026.11.790
**Created:** 2026-11-21 UTC
**Status:** Proposed; no experiment execution or queue activation.
**Predecessor:** 2026.11.789, scheduling complete.
**Execution contract:** Exactly **14 tasks, Exp9283 through Exp9296**, in the
order below, across **four phases**. The full embedded YAML contract below must
equal `research-roadmap-next.yaml`, including prompts, gates, and model metadata.

The [V789 preserved design](research-roadmap-v789-preserved-20261121.md)
(`sha256:3919f12ad042205f9603e7a9acc8420d908f8091084931ad9f75f8f4c1bc8158`) and
[V789 preserved queue](research-roadmap-v789-queue-preserved-20261121.yaml)
(`sha256:4348b28ecb3adc28c39d2406bf3a59e2a1fdcfbc6c922accdefc8f011788391f`) are
saved byte for byte. The active queue, conductor, completion archive, and
exclusion manifest remain unchanged.

## What V789 proved

| Experiment | Observed outcome | What it does not establish |
|---|---|---|
| Exp9269 | `complete_null_v789_contract` (`sha256:0d0aa11d...`, `7.7 MB`). Passed `contract_ready_score=1`, `replay_authority_ready_score=1`, `source_ready_score=1`, `static_methods_ready_score=1`, `online_methods_ready_score=1`, all 8 consumer shards (`core`, `v782`–`v788`), compact hashed sidecars, and 100% owned statement coverage | Isolated V782–V788 roots only; did not isolate V780, V781, or post-run V789 roots needed by full forward validation |
| Exp9270 | `complete_null_v789_corpus_prefilter` (`sha256:2c13ec62...`, `298 KB`, `1229.9s`). **PASSED** `corpus_scan_ready_score=1` and `required_checks_passed=true` across all **775,834** recursive `results/**/*.json` files with zero semantic discrepancies, 6/6 mutation controls, all 9 scoped checks, compact hashed sidecars, and 100% owned+modified coverage | Retires the multi-milestone lossless corpus-scan bottleneck; establishes corpus-walk integrity only, not scientific verifier gain |
| Exp9271 | `complete_null_v789_forward_qualification` (`sha256:6f593b2e...`, `240 KB`, `3098.3s`). Ran the **entire 1,226-node** validation union (621 original + 53 V779 + 552 affected V780–V789) across 21 disjoint shards for the first time (`13` passed, `13` failed commands, `forward_validation_ready_score=0`) | Failed on **five exact mechanical defects**: (1) `e2e018_021` outside-checkout `No module named 'scripts.conductor_gates'`; (2) missing isolated V780/V781/V789 roots (6 shards); (3) live-checkout SHA drift on `adversarial_verify.py`, `experiment_9111`, and `validation_schedule_9139.py` (3 shards); (4) `test_7158` substrate-class precedence + `test_v784_contract_9208` child CLI rejection (2 shards); (5) `test_arc_mechanic_routing_9178`/`9192` matrix row + missing `arc_solver_kit.py` coverage scope (1 shard) |
| Exp9272 | `complete_null_victris_epo_trainer_qualified_no_arena_sim` (`sha256:a0372b25...`, `71 KB`). **PASSED** `victris_trainer_ready_score=1`, `required_checks_passed=true`, 100% owned coverage, monotonic pairwise NCE loss (`0.509 -> 0.229`), `max_ms=1.3869`, untrusted-shout isolation, and `DEV_SEEDS`/`HELDOUT_SEEDS` disjointness | `arena_sim_installed=false`, `heldout_matches_played=0`, `scientific_effect_measured=false`; real simulator win rates remain unmeasured until the `arena-sim` wheel is installed |
| Exp9273–Exp9281 | Nine declared-gate skips (`Exp9273` failed `exp9271.forward_validation_ready_score==1`; eight downstream tasks skipped on retired upstream) | No frozen Qwen3.8-27B forward collection, static training, continuous learning, or cost timing ran |
| Exp9282 | `complete_blocked_declared_gate` (`sha256:0b9ad0e4...`, `7.6 MB`). Passed `reconciliation_ready_score=1`, `required_checks_passed=true`, `paper_ready=true`, `unmet_gates=[]` | `current_science_paper_ready=false`; exposed human-panel measurements remain pending |

**Five tasks ran and nine skipped.** Authority is
`results/experiment_9269_v789_contract.json`,
`results/experiment_9270_v789_corpus_prefilter.json`,
`results/experiment_9271_v789_forward_qualification.json`,
`results/experiment_9272_v789_victris_epo_trainer.json`,
`results/experiment_9273_logit_runtime.json`,
`results/experiment_9282_v789_capstone.json`, and `ops/conductor-log.md`.

Three concrete changes govern V790:

1. **Retire the solved corpus-prefilter slot and fix all five measured `Exp9271`
   shard defects in dedicated `Exp9284`.** `Exp9270` already proved
   `corpus_scan_ready_score=1` across 775,834 files. `Exp9283` isolates V780,
   V781, and pre-run V789 historical roots alongside V782–V788. `Exp9284` fixes
   all five measured `Exp9271` defects cleanly (outside-checkout `sys.path` for
   `scripts.conductor_gates`, V780/V781/V789 root wiring, authenticated git
   baseline snapshots for 9139/9153/9181/9140 pins, `test_7158`/V784 CLI fix,
   and `arc_solver_kit.py` coverage/matrix fix) and verifies every single one of
   the 13 previously-failing shards passes before `Exp9285` runs the complete
   1,226+ node union to achieve `forward_validation_ready_score=1`.
2. **Advance Victris Arena RSI from single-head trainer to calibrated ensemble
   self-play (`Exp9286`).** Building on `Exp9258` and `Exp9272`, `Exp9286` uses
   the ungated Phase 1 CPU slot to implement a `K=5` bootstrap EPO ensemble
   uncertainty-aware calibrated action selector (`calibrated_selector.py`) and a
   bounded `K=3` round-robin self-play / hard-negative RSI tournament
   (`selfplay_arena.py`). It qualifies cleanly offline when `arena_sim` is
   absent (`verdict_class=null`, `heldout_matches_played=0`, zero fabricated
   matches) and runs real `DEV_SEEDS` RSI plus `n=100` `HELDOUT_SEEDS` Wilson-CI
   evaluation automatically when `arena_sim` is present.
3. **Unblock the full frozen Qwen3.8-27B human-panel pipeline and add V790
   stability-plasticity and rare-error thermodynamic diagnostics.** Once
   `Exp9285` sets `forward_validation_ready_score=1`, `Exp9287`–`Exp9295`
   collect all 900 answers, fit the five calibrated binary Gibbs energy arms
   (`Exp9292`), run six-arm continuous delayed learning with E2E-020 recovery
   plus `Exp9225`, `Exp9244`, `arXiv:2610.10829` partial-verification, and
   `arXiv:2611.23427` stability-vs-plasticity shadows (`Exp9293`), audit all
   branches including `arXiv:2611.20248` rare-error information-cost floors
   (`Exp9294`), and time complete raw-text and durable adaptation costs
   (`Exp9295`).

## Three biggest gaps between current state and PRD

1. **FR-12: an oracle-distinct factual verifier.** Authenticated human labels
   (`Exp9097`), frozen static/online methods (`Exp9126`, `Exp9132`), lossless
   corpus scanning (`Exp9270`), and descriptive ambiguity/deferral/conformal
   protocols (`Exp9211`, `Exp9225`, `Exp9244`) are all qualified. Only the five
   mechanical shard defects surfaced by `Exp9271` stand between the project and
   the matched frozen `unsloth/Qwen3.8-27B-GGUF` energy-versus-probability test.
   V790 fixes all five defects (`Exp9283`–`Exp9285`), collects all three shards
   (`Exp9287`–`Exp9291`), trains all five calibrated decision arms (`Exp9292`),
   and audits every primary and descriptive branch (`Exp9294`).
2. **FR-06/FR-11: autonomous continuous self-learning.** Durable recovery and
   the single-head Victris EPO trainer exist, but real online future-loss gain
   on human errors and closed-loop ensemble self-play RSI remain unmeasured.
   V790 advances both: `Exp9286` builds and qualifies the `K=5` uncertainty-aware
   EPO calibrated selector and bounded `K=3` self-play hard-negative RSI
   tournament for Victris Arena, while `Exp9293` runs the frozen six-arm delayed
   learner (`Exp9132`) with real E2E-020 hard-exit recovery plus non-interfering
   `Exp9225`, `Exp9244`, partial-verification, and stability-plasticity shadows.
3. **FR-05/FR-08/NFR-01: reproducible, affordable whole-service execution.**
   Compact sidecars and lossless corpus walking are solved (`Exp9269`–`Exp9270`).
   V790 finishes the complete single-pass 1,226+ node qualification
   (`Exp9284`–`Exp9285`) and measures end-to-end cold/warm raw-text forwards
   and durable adaptation costs mapped to supported hardware operations
   (`Exp9295`).

The November 7 north star remains the oracle-distinct verifier. ARC stays
opportunistic and is not scheduled in V790. Generator weights stay frozen.

## Research recorded before experiment design

The V790 scan in [research-references.md](../../research-references.md) checks
all eight primary arXiv topics and all six secondary channels on 2026-11-21 UTC.

| Finding | Experiment use | Boundary |
|---|---|---|
| [An Energy-Based Perspective on ML, 2611.14383](https://arxiv.org/abs/2611.14383); [Distributional EBMs, 2605.18871](https://arxiv.org/abs/2605.18871) | `K=5` bootstrap EPO ensemble uncertainty-aware calibrated selector (`E_mean + lambda*sigma_E`) and bounded self-play RSI in `Exp9286`; calibrated decision separation in `Exp9292` | Offline only; never connects to live ladder or fabricates `arena-sim` matches when wheel is absent |
| [Stability Does Not Mirror Plasticity, 2611.23427](https://arxiv.org/abs/2611.23427) | Non-interfering stability-versus-plasticity update telemetry in `Exp9293` shadows and `Exp9294` audit | Shadow and descriptive only; never alters primary `Exp9132` arms or `CAL50` promotion guard |
| [Logarithmic Thermodynamic Cost of Prediction from Rare Observations, 2611.20248](https://arxiv.org/abs/2611.20248) | Descriptive rare-error information-cost / work-floor diagnostic in `Exp9294` and hardware cost reference in `Exp9295` | Descriptive bound only; never alters primary acceptance or claims local thermodynamic hardware |
| [Thermodynamic Geometry of Three Coupled Ising Spins, 2611.08072](https://arxiv.org/abs/2611.08072); `NoahBSchwartz/Optimal_KAN_Abstractions`; `d2k-daniel/KAN_Analysis`; `zachbe/digial-ising` | Future Ising/KAN formal verification and FPGA/HLS operation-mapping leads recorded honestly in `Exp9295` | Future leads only; never local FPGA/TSU measurements or speedup claims |
| [UCLIR, 2611.24093](https://arxiv.org/abs/2611.24093); [KAN-CL, 2605.12306](https://arxiv.org/abs/2605.12306); [Flow Matching + Constrained A*, 2611.02304](https://arxiv.org/abs/2611.02304) | Recorded in `research-references.md` for future continual-learning and CSP comparisons | Deferred; do not reopen retired importance-anchor experiment or alter frozen 57-column B-spline basis |

Secondary channel notes: checked `arXiv:2507.02092` (EBT) and `arXiv:2512.15605`
(ARM–EBM) citing lines (retaining V789 verified citation counts 47 / 11 without
inventing totals), OpenReview / Hugging Face Papers (*Spilled Energy*,
*Semantic Energy*, *Behaviorally Calibrated RL*), GitHub
(`Optimal_KAN_Abstractions`, `KAN_Analysis`, `digial-ising`, `wwillchen/ebr`,
`OpenEBFM`), Extropic (THRML/Torx/Thermalizers/`XTR-0`/`Z1`), and Logical
Intelligence Kona. All vendor figures stay leads only, never local Carnot claims.

## Architecture

```mermaid
flowchart TD
  O["Authenticated Exp9097 and qualified Exp9126/9132/9211/9225/9244/9258/9270/9272 authorities"]
  R["Nine split consumer shards and isolated V780-V789 roots"]
  C["Exp9283: Compact 14-task V790 parity and isolated V780/V781/V789 roots"]
  F["Exp9284: Remediate all 5 measured Exp9271 shard defects and verify 13 shards"]
  V["Exp9285: Complete 1,226+ node V790 validation union"]
  U["Exp9286: Independent Victris K-head calibrated selector and self-play RSI tournament"]
  Q["Exp9287: Frozen Qwen3.8-27B forward qualification"]
  A["Exp9288: Shard A (qids 0:100)"]
  B["Exp9289: Shard B (qids 100:200)"]
  D["Exp9290: Shard C (qids 200:300)"]
  J["Exp9291: Exact 900-answer cohort admission"]
  S["Exp9292: Five static calibrated binary-energy decision arms"]
  L["Exp9293: Six delayed-learning arms, E2E-020 recovery, deferral/CA-OCRC/partial-verify/stability shadows"]
  E["Exp9294: Multi-lens audit + rare-error thermodynamic floor + stability-plasticity slices"]
  K["Exp9295: Complete raw-text and durable adaptation service costs"]
  Z["Exp9296: Unconditional 14-outcome capstone reconciliation"]
  R --> C --> F --> V --> Q
  O --> C
  O -. "qualified Exp9270 lossless prefilter" .-> F
  O -. "qualified Exp9258 and Exp9272 Victris stack" .-> U
  Q --> A --> J
  Q --> B --> J
  Q --> D --> J
  J --> S --> E
  J --> L --> E
  O -. "qualified Exp9225 and Exp9244 shadow masks" .-> L
  O -. "qualified Exp9211, Exp9225 and Exp9244 descriptive reducers" .-> E
  Q --> K
  S -. "eligible static service" .-> K
  L -. "eligible online service" .-> K
  E --> Z
  K --> Z
  U --> Z
  C --> Z
```

Labels stay outside model inputs. Static fitting uses `TRAIN150`; online fitting
uses its separate `TRAIN100` initialization. `CAL50` guards promotion; `TEST100`
retention never selects updates. All five GPU tasks run teacher-forced forwards
only and generate zero tokens.

## Phase 1 — Isolated V780–V789 Roots, Five-Defect Validation Remediation, Full Validation Union, and Victris Ensemble Self-Play RSI (Exp9283–Exp9286)

`Exp9283` extends `historical_contract_inputs.py` to isolate V780, V781, and
pre-run V789 historical roots alongside V782–V788, partitions `direct_consumers`
across nine bounded shards (`core`, `v782`–`v789`) with distinct `.coverage.<shard>`
files, preserves exact `owned_changed_paths` coverage-list parity and compact
hashed sidecars (`<10 MB`), and authenticates all 14 matching V790 tasks.

`Exp9284` fixes all five exact mechanical defects surfaced by `Exp9271` without
weakening a single assertion: (1) add `ROOT` to `sys.path` in
`primary_publication.py` before importing `scripts.conductor_gates` so
`e2e018_021` passes outside checkout without `PYTHONPATH`; (2) wire V780/V781
and pre-run V789 tests to their isolated historical roots; (3) materialize
exact git-commit historical baseline snapshots matching original SHA256 pins for
`adversarial_verify.py`, `experiment_9111_v777_forward_evidence.py`, and
`validation_schedule_9139.py`; (4) reconcile `test_7158` substrate precedence
and fix `test_v784_contract_9208` child CLI rejection; (5) fix the failing row
in `arc_mechanic_routing_9178` and include `arc_solver_kit.py` in shard coverage.
`Exp9284` proves all 13 previously-failing shards pass individually while
preserving `Exp9270`'s lossless corpus prefilter.

`Exp9285` executes the complete remediated 1,226+ node validation union once
across parallel disjoint whole-module shards with compact hashed sidecars,
achieving `forward_validation_ready_score=1`.

`Exp9286` has no upstream gate. It advances both the mandatory 2026-11-19
`Victris Arena Self-Improvement Floor` and FR-11 continuous self-learning by
building a `K=5` bootstrap EPO ensemble uncertainty-aware calibrated action
selector (`python/carnot/victris/calibrated_selector.py`) and bounded `K=3`
round-robin self-play / hard-negative RSI tournament
(`python/carnot/victris/selfplay_arena.py`). It enforces untrusted-shout
isolation, sub-5ms tick latency, and strict `DEV_SEEDS`/`HELDOUT_SEEDS`
disjointness. If `arena_sim` is importable, it runs real `DEV_SEEDS` self-play
RSI and one `n=100` `HELDOUT_SEEDS` Wilson-CI evaluation. If `arena_sim` is
absent, it qualifies cleanly offline (`verdict_class=null`,
`heldout_matches_played=0`, zero fabricated matches).

## Phase 2 — Collect Frozen Qwen3.8-27B Logits for the Unchanged Human Panel (Exp9287–Exp9291)

`Exp9287` qualifies serial versus `chunk128` teacher-forced forwards for frozen
`unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) on GPU0 and projects all three 300-answer
shard budgets. `Exp9288`–`Exp9290` share one collector module with per-qid
checkpoints across disjoint lexical ranges (`0:100`, `100:200`, `200:300`) and
hashed sidecars. `Exp9291` admits exactly the original 900 answers and 300 qids,
cold-recomputes designated raw-vector statistics, and emits separate static
(`TRAIN150`) and online (`TRAIN100`) views plus token-entropy sequences for CES.

## Phase 3 — Static Energy Decisions, Continuous Self-Learning, and Multi-Lens Audit (Exp9292–Exp9294)

`Exp9292` fulfills the `Energy-Based Calibrated-Decision Training Floor` by
fitting the five fixed binary Gibbs energy arms (`Exp9126`) on `TRAIN150`,
calibrating temperature on `CAL50`, and sealing all `TEST100` typed decisions
before evaluator access. `Exp9293` executes the continuous self-learning (FR-11)
six-arm delayed learner (`Exp9132`) with real E2E-020 hard-exit recovery plus
non-interfering `Exp9225` selective-deferral, `Exp9244` CA-OCRC,
`arXiv:2610.10829` partial-verification, and `arXiv:2611.23427`
stability-versus-plasticity shadow streams. `Exp9294` audits every eligible
static and learning branch independently against the frozen two static, seven
learning, and three secondary CES bounds, plus exact Brier moments, qualified
`Exp9211`/`Exp9225`/`Exp9244` reducers, partial-verification label-cost savings,
behavioral-calibration abstention-risk curves, stability-plasticity slices, and
`arXiv:2611.20248` rare-error logarithmic information-cost floors.

## Phase 4 — Complete Service Costs, Hardware Operation Limits, and Reconciliation (Exp9295–Exp9296)

`Exp9295` times every eligible raw-text forward and durable continuous-learning
service end-to-end across three fresh processes and maps measured component
fractions to actual supported hardware operations (Amdahl ceilings, local board
limits, and V789/V790 thermodynamic/KAN/FPGA/TSU leads). `Exp9296`
unconditionally reconciles all 14 V790 outcomes, recomputes stable historical
G1–G4 via `scripts/publication_gate.py --json`, preserves V789 history, and
freezes exact continuation boundaries.

## Inherited methods and acceptance thresholds

V790 preserves all immutable scientific methods, arms, cohorts, and acceptance
thresholds from `Exp9126`, `Exp9132`, `Exp9211`, `Exp9225`, `Exp9244`,
`Exp9258`, `Exp9270`, and `Exp9272`:

- **Lossless corpus walk (`Exp9270` baseline):** Preserve the qualified
  `v788_corpus_prefilter.py` lossless five-sentinel streaming reader across all
  recursive `results/**/*.json` files with hashed sidecars and unchanged
  `adversarial_verify` semantics.
- **Whole-answer forward statistics (`Exp9287`–`Exp9291`):** Frozen
  `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) via embedded `llama.cpp` tokenizer
  (no BOS, no chat template), literal `Question:\n` / `\nAnswer:\n` prefix,
  right caps 256/768, `chunk128`, float64 `L_i`, `NLL_i`, `H_i`, `M_i=-L_i`,
  `D_i=-z_i[a_i]+L_(i+1)`. Retain designated full-vocabulary vectors for global
  first 20 lexical qids / all siblings / first 8 positions.
- **Static binary Gibbs energy (`Exp9292`):** Five arms (`prevalence`,
  `probability_length`, `raw_energy`, `combined`, `combined_donor`), `TRAIN150`
  imputation/scaling, ridge `0.01`, L-BFGS-B zero start (`gtol=1e-7`,
  `ftol=1e-12`, grad inf-norm `<= 1e-6`), `CAL50` temperature in `[0.5, 1, 2, 4]`,
  accept `<= 0.1`, reject `>= 0.9`, else escalate. `energy_increment_score=1`
  requires both combined Brier improvement lower bounds `> 0` vs
  `probability_length` and `donor` (10000 paired `TEST100`-qid draws, seed
  `777121`, one-sided tail `0.05/2`), defined accepted risk, and no
  accepted-risk increase vs `probability_length`.
- **Continuous delayed self-learning (`Exp9293`):** `SHA256('v776-online'+qid)`
  split (`TRAIN100` init, ten 5-qid streams, `CAL50` guard, `TEST100` retention),
  fixed 57-column cubic B-spline basis (`knots=[-1,-1,-1,-1,-0.5,0,0.5,1,1,1,1]`),
  six primary arms, AdaGrad `lr=0.05`, L2 clip `1.0`, anchor `0.01`, `CAL50`
  promotion guard (Brier increase `<= 0.005`, error increase `<= 0`), atomic
  snapshots with genuine E2E-020 hard-exit recovery, plus non-interfering
  `Exp9225`, `Exp9244`, `arXiv:2610.10829`, and `arXiv:2611.23427` shadows.
  `learning_signal_score=1` requires all five adaptive-spline future Brier
  lower bounds `> 0`, retained Brier upper `<= 0.005`, retained error upper
  `<= 0` (10000 paired stream draws, seed `778135`, tail `0.05/7`), and exact
  hard-exit recovery.
- **Descriptive and secondary audits (`Exp9294`):** Exact population Brier
  moments within `1e-12`, gauge shifts (`c_i=3` and `c_i=3*(-1)^i`), secondary
  CES entropy reference (`seed=782190`, tail `0.05/3`), qualified `Exp9211`
  label-ambiguity endpoints, qualified `Exp9225` selective-deferral IPW and
  spline-support slices, qualified `Exp9244` qid-cluster conformal risk bounds,
  CA-OCRC IPW risk, and Mycelium provenance slices, plus descriptive
  `arXiv:2610.10829` label-cost savings, behavioral-calibration abstention
  curves, `arXiv:2611.23427` stability-plasticity slices, and `arXiv:2611.20248`
  rare-error logarithmic information-cost floors.

## Complete cost and hardware requirements

`Exp9295` uses the original first 20 `TEST` qids (60 siblings), three fresh
processes, seed `776108`, probability parity `atol=1e-5 / rtol=1e-4`, and exact
typed decisions. Separate cold load, warm uncached raw-text verification, and
cached-feature head costs, plus durable online proposal/guard/fsync/recovery
costs. Compute Amdahl ceilings `1/(1-f)` from measured nonoverlapping fractions
only (`f >= 0.99` for 100x, `f >= 0.90` for 10x; unknown fractions stay unknown).

| Resource | Requirement and claim boundary |
|---|---|
| CPU/RAM | Validation remediation, 1,226+ node validation union, Victris ensemble self-play RSI, small-head fitting, bootstrap, conformal/CA-OCRC bounds, and durable updates; stream vocabulary stats and write large tables to hashed sidecars. |
| Private disk | At least 2 GiB free for designated raw vectors, hashed sidecars, checkpoints, and logs; verify before model runs. |
| GPU0 RTX 3090 24 GB | Verify CUDA offload via `cached_current_model(gpu_index=0)` under the existing lease. Five model tasks run serially; leave GPU1 untouched. |
| Mandated model | Frozen `unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`); pin GGUF, embedded tokenizer, and `llama.cpp` hashes; `generated_tokens=0`. |
| Victris `arena-sim` wheel | Optional local wheel (`sha256:5393811a...`); absent wheel qualifies `Exp9286` calibrated selector and self-play RSI offline (`verdict_class=null`, `heldout_matches_played=0`, zero fabricated matches). |
| KV260 | Preserve qualified Ising fabric at `k_max <= 5`; dense Qwen forwards and spline updates require distinct kernels. |
| PolarFire | Preserve qualified Linux CPU dispatch only; no fabric speedup claim. |
| GateMate | Preserve unchanged physical/JTAG `0xffffffff` blocker; no repeated identical probe. |
| Wishlist / leads | `2611.20248`, `2611.08072`, `Optimal_KAN_Abstractions`, `KAN_Analysis`, `digial-ising`, `2512.12850` (KANELÉ), `2607.00170`, `2610.03972`, `2609.15439`, `2611.17309` (CRAM), Extropic Z1/XTR-0, NPU, and larger FPGAs stay future operation-mapping leads until access and matching bottlenecks are measured. |

## Execution, routing and stop rules

Every task prompt includes a numbered step requiring flushed progress lines at
each phase boundary, before and after minute-scale calls, inside long loops,
and supervised 60-second heartbeats so every silence gap stays below 600 seconds.
Files over 200 lines must be written in chunks of at most 200 lines with progress
messages between calls. Each task stops measurement by 3300 seconds, reserving
1200 seconds for verification and 300 seconds for publication within the
4800-second hard cap.

`Exp9283`–`Exp9285` use Claude Opus (`max_turns=100`) for historical root
isolation, five-defect validation remediation, and complete validation
coordination. Formulaic runtime, sharded forward collection, and admission
(`Exp9287`–`Exp9291`) use Codex `gpt-6.1-sol`. Scientific analysis, Victris
ensemble self-play RSI, continuous learning, complete cost, and reconciliation
(`Exp9286`, `Exp9292`–`Exp9296`) use Claude Sonnet. All five GPU tasks declare
`unsloth/Qwen3.8-27B-GGUF` (`Q4_K_M`) with `model_load_no_generation` (2-second
floor, `generated_tokens=0`); all nine CPU tasks declare `no_model_load` and
`MODEL_SPECS: []`. No `gpt-6-luna` or Gemini tasks are scheduled.

## Dependency graph and exact gate contract

Conductor execution follows the exact table order below. `Exp9283`, `Exp9286`,
and `Exp9296` have no structured upstream gate; `Exp9288`–`Exp9290` share
independent gates.

| Consumer | Required current upstream field(s), each == 1 |
|---|---|
| exp9283-contract | None; authenticate own inputs |
| exp9284-validation-remediation | exp9283-contract.contract_ready_score; exp9283-contract.replay_authority_ready_score |
| exp9285-forward-qualification | exp9284-validation-remediation.shard_remediation_ready_score |
| exp9286-victris-ensemble-selfplay | None; authenticate own inputs |
| exp9287-logit-runtime | exp9285-forward-qualification.forward_validation_ready_score; exp9283-contract.static_methods_ready_score |
| exp9288-logits-a | exp9283-contract.source_ready_score; exp9287-logit-runtime.logit_runtime_ready_score; exp9287-logit-runtime.shard_feasible_score |
| exp9289-logits-b | exp9283-contract.source_ready_score; exp9287-logit-runtime.logit_runtime_ready_score; exp9287-logit-runtime.shard_feasible_score |
| exp9290-logits-c | exp9283-contract.source_ready_score; exp9287-logit-runtime.logit_runtime_ready_score; exp9287-logit-runtime.shard_feasible_score |
| exp9291-logit-admission | exp9288-logits-a.logits_a_ready_score; exp9289-logits-b.logits_b_ready_score; exp9290-logits-c.logits_c_ready_score |
| exp9292-static-energy | exp9291-logit-admission.admission_ready_score; exp9283-contract.static_methods_ready_score |
| exp9293-delayed-learning | exp9291-logit-admission.admission_ready_score; exp9283-contract.online_methods_ready_score |
| exp9294-decision-audit | exp9291-logit-admission.admission_ready_score |
| exp9295-complete-cost | exp9287-logit-runtime.logit_runtime_ready_score |
| exp9296-capstone | None; authenticate own inputs |

## Task contract

Exactly 14 tasks, Exp9283 through Exp9296, in this exact order. Each path is a
distinct canonical deliverable.

| Order | Phase | Task ID | Deliverable |
|---|---|---|---|
| 1 | 1 | exp9283-contract | results/experiment_9283_v790_contract.json |
| 2 | 1 | exp9284-validation-remediation | results/experiment_9284_v790_validation_remediation.json |
| 3 | 1 | exp9285-forward-qualification | results/experiment_9285_v790_forward_qualification.json |
| 4 | 1 | exp9286-victris-ensemble-selfplay | results/experiment_9286_v790_victris_ensemble_selfplay.json |
| 5 | 2 | exp9287-logit-runtime | results/experiment_9287_v790_logit_runtime.json |
| 6 | 2 | exp9288-logits-a | results/experiment_9288_v790_logits_a.json |
| 7 | 2 | exp9289-logits-b | results/experiment_9289_v790_logits_b.json |
| 8 | 2 | exp9290-logits-c | results/experiment_9290_v790_logits_c.json |
| 9 | 2 | exp9291-logit-admission | results/experiment_9291_v790_logit_admission.json |
| 10 | 3 | exp9292-static-energy | results/experiment_9292_v790_static_energy.json |
| 11 | 3 | exp9293-delayed-learning | results/experiment_9293_v790_delayed_learning.json |
| 12 | 3 | exp9294-decision-audit | results/experiment_9294_v790_decision_audit.json |
| 13 | 4 | exp9295-complete-cost | results/experiment_9295_v790_complete_cost.json |
| 14 | 4 | exp9296-capstone | results/experiment_9296_v790_capstone.json |

## Planning verification

Verify exact object and table parity between the embedded YAML contract below
and `research-roadmap-next.yaml`, prompt brace encoding, backward gate field
existence, four-field `prior_failures` compliance, operation-accurate model
metadata, and all roadmap linters (`exclusion_manifest_lint.py`,
`harness_fit_lint.py`, `overdue_priority_lint.py`, `audit_roadmap_gates.py`).
Planning does not activate the queue or execute any proposed experiment.

## Full machine-readable contract

```yaml
milestone: 2026.11.790
milestone_title: Validation Shard Remediation, Complete Forward Qualification, Victris Ensemble Self-Play RSI, and Human Energy Decisions
milestone_doc: openspec/change-proposals/research-roadmap-vNEXT.md
tasks:
- id: exp9283-contract
  title: 'Exp9283: Isolate V780/V781/V789 historical roots, qualify nine consumer shards with compact sidecars, and bind fourteen V790 tasks'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9283_v790_contract.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  prior_failures:
  - experiment_id: exp9241-contract
    verdict: complete_blocked_v787_contract
    addressed_by: Exp9255 and Exp9269 passed all contract and replay readiness scores (contract_ready_score=1, replay_authority_ready_score=1, 7.7 MB compact primary). Exp9283 extends isolated historical roots to V780, V781, and V789, adds direct_consumers_v789, and binds all 14 V790 tasks.
    retire_if_same_verdict: true
  - experiment_id: exp9227-contract
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Commit 5930e6195a cleared smart pre-test skips and V790 embeds all 14 tasks verbatim.
    retire_if_same_verdict: true
  - experiment_id: exp9222-contract
    verdict: complete_blocked_v785_contract
    addressed_by: Retain prior failure. V790 mechanically verifies exact 14-task object and table parity across both contract files.
    retire_if_same_verdict: true
  - experiment_id: exp9208-contract
    verdict: complete_disqualified_v784_contract
    addressed_by: Retain prior failure. Split consumer shards passed 8/8 in Exp9269; Exp9283 adds isolated V780, V781, and V789 roots plus direct_consumers_v789.
    retire_if_same_verdict: true
  - experiment_id: exp9194-contract
    verdict: complete_disqualified_v783_contract
    addressed_by: Retain prior failure. Protocol-owner cold replay and isolated roots hold across V780-V789.
    retire_if_same_verdict: true
  - experiment_id: exp7329-contract
    verdict: complete_disqualified_v644_contract_mismatched_or_invalid
    addressed_by: Retain prior failure. V790 verifies all 14 ordered task objects across research-roadmap-vNEXT.md and research-roadmap.yaml.
    retire_if_same_verdict: true
  - experiment_id: exp7421-contract-ingestion
    verdict: complete_disqualified_stale_markdown_contract_with_method_ingestion
    addressed_by: Retain prior failure. V790 preserves V789 bytes and embeds research-roadmap-next.yaml verbatim inside research-roadmap-vNEXT.md.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation after passing Exp9269 (contract_ready_score=1, replay_authority_ready_score=1) and Exp9270 (corpus_scan_ready_score=1); extends isolated historical roots to V780, V781, and V789 to eliminate the root-drift defects measured in Exp9271.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. In V789, Exp9269 passed all five readiness scores (contract_ready_score=1, replay_authority_ready_score=1, source_ready_score=1, static_methods_ready_score=1, online_methods_ready_score=1) at 7.7 MB compact size, Exp9270 passed the 775,834-file lossless corpus walk (corpus_scan_ready_score=1), Exp9272 passed Victris EPO trainer qualification (victris_trainer_ready_score=1), and Exp9271 ran all 1,226 validation nodes to completion, proving that six of its thirteen shard failures came from missing isolated historical roots for V780, V781, and post-run V789. Exp9283 isolates V780, V781, and V789 historical roots in historical_contract_inputs.py, adds a bounded direct_consumers_v789 shard, keeps bulky manifest tables in hashed sidecars (<10 MB primary), and binds all fourteen V790 tasks (Exp9283-Exp9296). No independent generalization is claimed.
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); openspec/change-proposals/research-roadmap-v789-preserved-20261121.md; openspec/change-proposals/research-roadmap-v789-queue-preserved-20261121.yaml; openspec/change-proposals/research-roadmap-v780-preserved-20261116.md; openspec/change-proposals/research-roadmap-v780-queue-preserved-20261116.yaml; openspec/change-proposals/research-roadmap-v781-preserved-20261117.md; openspec/change-proposals/research-roadmap-v781-queue-preserved-20261117.yaml; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/protocol_owners.py; python/carnot/reporting/historical_contract_inputs.py; python/carnot/reporting/v789_contract.py; python/carnot/reporting/v789_contract_evidence.py; results/experiment_9269_v789_contract.json; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json; results/experiment_9272_v789_victris_epo_trainer.json; results/experiment_9282_v789_capstone.json; tests/python/test_v789_contract_9269.py; tests/python/test_v789_capstone_9282.py; tests/python/test_victris_epo_trainer_9272.py; research-roadmap.yaml
    TASK:
    Exp9283: Isolate V780/V781/V789 historical roots, qualify nine consumer shards with compact sidecars, and bind fourteen V790 tasks. Deliver results/experiment_9283_v790_contract.json. Implement scripts/experiments/experiment_9283_v790_contract.py using existing seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. No current LLM load or generation; current_llm_invocations=0, generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate exact inputs, immutable producer hashes and named gate operands. Check CPU, memory, private free disk and required tools. Record missing_file, missing_field and observed zero separately in gate_check_summary. External absence is terminal blocked, never partial. Do not repin historical evidence to mutable checkout bytes.
    3. Before implementation use rg to inspect every caller. Confirm REQ-REPORT-9283-V790 and SCENARIO-REPORT-9283-V790 in openspec/capabilities/research-reporting/spec.md, extend the spec first, then add failing controls before code (including primary-JSON compactness <10 MB, owned_changed_paths coverage-list parity, and isolated V780/V781/V789 historical root controls).
    4. Authenticate V789 primaries without copying bulky inline arrays: Exp9269 (sha256:0d0aa11d171cf91085491cf59b6add32b221068d487e110e5b0c1a3009ca4e4e, contract_ready_score=1, replay_authority_ready_score=1), Exp9270 (sha256:2c13ec623618640f04468164f27cb315fca3aba06c8d2ad888919e19130e6831, corpus_scan_ready_score=1), Exp9271 (sha256:6f593b2e0306410b78d9c5bd8cbf83e2147ce2cde04f205f3b0c6843427302c1, forward_validation_ready_score=0), Exp9272 (sha256:a0372b2505d3e3e79cb1d85cc5a525bd00d4fe8967d1772751694aa89aaa941f, victris_trainer_ready_score=1), Exp9273 skip (sha256:f72298f2dc55f4f74ae40284bb6744cd7dfc650429293077c7b0f5f44bc6db67), and Exp9282 (sha256:0b9ad0e428aa0ab867f726eaff2555d0556aa8efd24095d56a8c96bac26c527b, reconciliation_ready_score=1). Preserve V789 outcomes as immutable historical facts.
    5. Extend python/carnot/reporting/historical_contract_inputs.py with isolated historical roots for V780 (research-roadmap-v780-preserved-20261116.md sha256:a0e721c8b7eaaf50f220d746d9868b588eadea928e683b1625db5b45158a5727, research-roadmap-v780-queue-preserved-20261116.yaml sha256:7c8cff073b0e5e8508efe525977413fc6ff932c7d2e3d057fd55ccbe7c768194), V781 (research-roadmap-v781-preserved-20261117.md sha256:c889e68dcd772efcdc54948b9a7a4abd6545bd65d858f400b7e6f3baae81a3a9, research-roadmap-v781-queue-preserved-20261117.yaml sha256:82cc4d3e33aef8e75289ebe5f395f02848d2b23df90a8e7b3bfe953448515f9a), and V789 (research-roadmap-v789-preserved-20261121.md sha256:3919f12ad042205f9603e7a9acc8420d908f8091084931ad9f75f8f4c1bc8158, research-roadmap-v789-queue-preserved-20261121.yaml sha256:4348b28ecb3adc28c39d2406bf3a59e2a1fdcfbc6c922accdefc8f011788391f). For the isolated V789 contract root, provide a clean pre-run results view that omits post-run V789 deliverables so test_v789_contract_9269.py id_availability passes cleanly without weakening a single assertion. Update fixture root resolution in test_v789_contract_9269.py and test_v789_capstone_9282.py only where needed to read the isolated V789 root when research-roadmap-vNEXT.md or research-roadmap.yaml moves to V790; preserve every original assertion and tamper check.
    6. Keep exact owned_changed_paths coverage-list parity in v790_contract.py (pass work['scope']['owned_changed_paths'] identically to legacy.lifecycle.measured) and store bulky validation_scope_manifest, validation_obligations, and historical_input_roots tables as hashed sidecars under results/raw/experiment_9283_v790_contract/ so results/experiment_9283_v790_contract.json stays strictly under 10 MB.
    7. Partition direct_consumers in v790_contract.py into nine bounded shards with distinct COVERAGE_FILE (.coverage.<shard>) paths: direct_consumers_core, direct_consumers_v782, direct_consumers_v783, direct_consumers_v784, direct_consumers_v785, direct_consumers_v786, direct_consumers_v787, direct_consumers_v788, and direct_consumers_v789 (tests/python/test_v789_contract_9269.py, tests/python/test_v789_capstone_9282.py, tests/python/test_victris_epo_trainer_9272.py). Keep corpus_prefilter and forward_qualification tests in Exp9284/Exp9285 obligation manifests so every shard stays well below 1200 seconds.
    8. Keep protocol_owners validation strict in fresh cold-replay processes for entropy_reference_protocol, label_ambiguity_protocol, selective_deferral_protocol, and conformal_risk_protocol. Parse the fenced YAML block under Full machine-readable contract in openspec/change-proposals/research-roadmap-vNEXT.md and compare all fourteen complete ordered V790 task objects (exp9283 through exp9296) against the active queue, accepting only conductor literal-brace encoding. Verify V789 preserved design and queue hashes.
    9. Authenticate original Exp9097 human source (300 qids/900 siblings, TRAIN150/CAL50/TEST100, shards 0:100, 100:200, 200:300), Exp9126 static five-arm protocol, Exp9132 online six-arm protocol, Exp9211 target/ambiguity, Exp9225 selective-deferral/spline-support, Exp9244 conformal/CA-OCRC/Mycelium, Exp9258 Victris harness, Exp9270 lossless corpus prefilter, and Exp9272 Victris EPO trainer artifacts. Inventory all original 674 validation units plus affected V780-V790 obligations in a hashed sidecar for Exp9284/Exp9285.
    10. Require owned tests, all nine partitioned direct-consumer shards (core, V782-V789), and rejecting tamper/interleaved-replay controls to pass in fresh private processes outside the checkout without PYTHONPATH. Set contract_ready_score=1 and replay_authority_ready_score=1 only when every shard, 100 percent owned statement coverage with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and E2E-018/021 checks pass.
    11. Stop measurement by 3300 seconds using one monotonic deadline for descendants and cleanup. Reserve 1200 seconds for final verification and 300 for publication within the 4800-second cap. Recompute every claim from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication only after actual checker receipts pass. Reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue, change the exclusion manifest, publish externally or modify historical results.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - protocol_references: source, evaluator labels, static, online, diagnostic, qualified Exp9211/Exp9225/Exp9244/Exp9258/Exp9270/Exp9272 authorities and three shard rosters; principle: Consumers share immutable inputs with exact names.
    - replay_authority_ready_score: integer 0/1; principle: Split consumer shards, isolated V780-V789 roots, exact coverage file-set parity and fresh-process cold replay must all pass.
    - contract_ready_score: integer 0/1; principle: Exact fourteen-object agreement and passing affected checks establish administrative readiness.
    - source_ready_score: integer 0/1; principle: Original authenticated roles and labels cannot be replaced with mutable bytes.
    - static_methods_ready_score: integer 0/1; principle: Exp9126 five arms and both original bounds remain fixed.
    - online_methods_ready_score: integer 0/1; principle: Exp9132 six arms, recovery and seven bounds remain fixed.
    - historical_input_roots: hashed sidecar reference plus per-suite isolated V780-V789 root summaries; principle: Successor queues cannot contaminate historical test authority or bloat primary JSON.
    - consumer_shard_rows: shard name, test files, coverage shard path, duration_s, exit_code and passed; principle: Splitting V782-V789 shards eliminates timeout contention without dropping any test.
    - protocol_owner_rows: protocol, owning configuration, original hash, sidecar and cold-replay outcome; principle: Inherited replay reads its own immutable protocol authority.
    - full_task_objects: fourteen ordered complete objects; principle: A short aspirational task list is not an execution contract.
    - validation_scope_manifest: hashed sidecar reference plus unit counts and code/test hashes for original plus V780-V790 obligations; principle: Contract checks grant no omitted-test credit for Exp9285.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9283_v790_contract.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9284-validation-remediation
  title: 'Exp9284: Remediate all five measured Exp9271 validation shard defects without weakening any assertion'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9284_v790_validation_remediation.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9283-contract
    artifact_field: contract_ready_score
    op: ==
    value: 1
  - upstream: exp9283-contract
    artifact_field: replay_authority_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9271-forward-qualification
    verdict: complete_null_v789_forward_qualification
    addressed_by: Exp9271 executed the full 1,226-node union for the first time and isolated five exact mechanical shard defects across its 13 failing commands. Exp9284 fixes all five defects cleanly (sys.path for scripts.conductor_gates outside checkout, V780/V781/V789 historical root wiring, immutable git-commit baseline snapshots for 9139/9153/9181/9140, 7158 substrate precedence + v784 CLI rejection, and arc_solver_kit coverage/matrix row in 9178/9192) and verifies all 13 previously-failing shards pass individually before Exp9285 runs the full union.
    retire_if_same_verdict: true
  - experiment_id: exp9256-corpus-prefilter
    verdict: complete_disqualified_v788_corpus_prefilter
    addressed_by: Retain prior failure. Exp9270 already achieved corpus_scan_ready_score=1 across all 775,834 files; Exp9284 preserves Exp9270 lossless prefilter parity intact while remediating the five Exp9271 shard defects.
    retire_if_same_verdict: true
  - experiment_id: exp9181-validation-loop-repair
    verdict: complete_disqualified_causal_validation
    addressed_by: Retain prior failure. Exp9284 supplies authenticated historical baseline snapshots for Exp9125/Exp9139/Exp9181 pins without relaxing any original SHA256 assertion.
    retire_if_same_verdict: true
  - experiment_id: exp9167-causal-validation
    verdict: complete_disqualified_causal_validation
    addressed_by: Retain prior failure. Exp9284 targets the exact five measured shard failures from Exp9271 rather than repeating an unmeasured validation repair.
    retire_if_same_verdict: true
  - experiment_id: exp9153-measured-validation
    verdict: complete_blocked_validation_prerequisite
    addressed_by: Retain prior failure. Exp9284 resolves the exact 9153 historical byte pin drift via immutable authenticated snapshots.
    retire_if_same_verdict: true
  - experiment_id: exp9125-receipt-qualification
    verdict: complete_disqualified_bounded_receipt_qualification
    addressed_by: Retain prior failure. Exp9284 fixes outside-checkout plugin import of scripts.conductor_gates and preserves all original receipt assertions.
    retire_if_same_verdict: true
  - experiment_id: exp9111-forward-evidence
    verdict: complete_disqualified_owned_checks
    addressed_by: Retain prior failure. Exp9284 requires 100 percent owned and modified statement coverage with zero exclusions.
    retire_if_same_verdict: true
  - experiment_id: exp9140-forward-qualification
    verdict: complete_blocked_infeasible_forward_schedule
    addressed_by: Retain prior failure. Exp9284 fixes the validation_schedule_9139 reference_drift that caused all 12 Exp9140 setup errors in Exp9271.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): targeted remediation of the five exact mechanical defects newly surfaced by Exp9271 first complete 1,226-node execution after Exp9270 passed corpus_scan_ready_score=1.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. In V789, Exp9270 passed corpus_scan_ready_score=1 across all 775,834 JSON files, and Exp9271 ran the entire 1,226-node validation union for the first time (3098.3s, 13 passed / 13 failed commands). Forensic inspection of Exp9271 logs reduced all 13 failing checks to FIVE exact mechanical defects: (1) e2e018_021 outside-checkout ImportError: No module named 'scripts.conductor_gates' via primary_publication.py:17; (2) missing isolated historical roots for V780/V781 (5 historical_module shards) and post-run V789 deliverable collision in test_v789_contract_9269.py; (3) live-checkout SHA drift on scripts/adversarial_verify.py, scripts/experiments/experiment_9111_v777_forward_evidence.py, and validation_schedule_9139.py affecting 9139/9140/9153/9181; (4) one substrate-precedence mismatch in test_adversarial_verify_exact_source_fixture_7158.py:27 and candidate_rejected in test_v784_contract_9208.py::test_private_cli_and_interleaved_replays; (5) four failures in shard_v781_v782_arc_and_regressions (one matrix row in test_arc_mechanic_routing_9178.py plus missing arc_solver_kit.py coverage scope for 9178/9192). Exp9284 fixes all five defects cleanly without weakening any assertion and proves all 13 previously-failing shards pass before Exp9285 executes the complete 1,226+ node union.
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/receipt_qualification_9125.py; python/carnot/reporting/historical_contract_inputs.py; python/carnot/reporting/v789_forward_qualification.py; python/carnot/reporting/validation_schedule_9139.py; python/carnot/reporting/validation_schedule_9153.py; python/carnot/reporting/causal_validation_9181.py; python/carnot/reporting/arc_mechanic_routing_9178.py; tests/python/test_adversarial_verify_exact_source_fixture_7158.py; tests/python/test_v784_contract_9208.py; tests/python/test_v780_contract_9152.py; tests/python/test_v780_capstone_9165.py; tests/python/test_v781_contract_9166.py; tests/python/test_v781_capstone_9179.py; tests/python/test_v781_queue_binding.py; tests/python/test_arc_mechanic_routing_9178.py; tests/python/test_arc_mechanic_routing_9192.py; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json
    TASK:
    Exp9284: Remediate all five measured Exp9271 validation shard defects without weakening any assertion. Deliver results/experiment_9284_v790_validation_remediation.json. Implement scripts/experiments/experiment_9284_v790_validation_remediation.py and targeted module fixes. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. No current LLM load or generation; current_llm_invocations=0, generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate Exp9283 (contract_ready_score==1 and replay_authority_ready_score==1), Exp9270 (sha256:2c13ec623618640f04468164f27cb315fca3aba06c8d2ad888919e19130e6831, corpus_scan_ready_score==1), and Exp9271 (sha256:6f593b2e0306410b78d9c5bd8cbf83e2147ce2cde04f205f3b0c6843427302c1). Check CPU, memory, git history access, and private free disk. Missing external inputs write terminal blocked with gate_check_summary.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9284-V790 and SCENARIO-REPORT-9284-V790 in openspec/capabilities/research-reporting/spec.md, extend the spec first, then write failing reproduction controls for all five Exp9271 defect buckets before editing production code.
    4. Fix Defect 1 (e2e018_021 outside-checkout ImportError): in python/carnot/reporting/primary_publication.py ensure repo ROOT (Path(__file__).resolve().parents[3]) is inserted on sys.path before importing scripts.conductor_gates (without requiring PYTHONPATH or checkout cwd). Verify e2e018_021 runs cleanly outside the checkout with --unset=PYTHONPATH and completes all 19 nodes.
    5. Fix Defect 2 (V780/V781/V789 historical root isolation): wire tests/python/test_v780_capstone_9165.py, test_v780_contract_9152.py, test_v781_capstone_9179.py, test_v781_contract_9166.py, and test_v781_queue_binding.py to read the isolated V780 and V781 roots from historical_contract_inputs.py when research-roadmap-vNEXT.md or research-roadmap.yaml moves past V780/V781, and confirm test_v789_contract_9269.py passes against the isolated pre-run V789 root from Exp9283. Preserve every original assertion, hash check, and tamper control.
    6. Fix Defect 3 (historical Exp9125/Exp9139/Exp9153/Exp9181/Exp9140 byte-pin drift): extract the exact historical bytes matching the original pinned SHA256s from git history into immutable authenticated baseline files under results/raw/experiment_9284_v790_validation_remediation/historical_baselines/ (verifying exact SHA256 match for scripts/adversarial_verify.py sha256:232a887591efdb1f2b3e39e8f2c3b199bb10a9458ec713f7191ef33827f22a1f, scripts/experiments/experiment_9111_v777_forward_evidence.py sha256:df472898780fb30373596f5b5cbba225202900f0b051119f44ff799147ff5458, and the original validation_schedule_9139.py hash expected by test_forward_qualification_9140.py). Wire historical-baseline resolution cleanly using the existing hist_floor pattern without changing any expected SHA256 constant.
    7. Fix Defect 4 (7158 substrate precedence + v784 private CLI rejection): inspect scripts/adversarial_verify.py and test_adversarial_verify_exact_source_fixture_7158.py to reconcile deterministic exact_source_fixture_construction precedence without weakening any duration floor; inspect why test_v784_contract_9208.py::test_private_cli_and_interleaved_replays returned refused:candidate_rejected (check adversarial_verify / strict_rows stdout on that candidate) and fix the root cause while keeping every refusal and tamper test strict.
    8. Fix Defect 5 (shard_v781_v782_arc_and_regressions): inspect the exact failing row in arc_mechanic_routing_9178 124-row matrix and fix its root cause without weakening any ordering/mechanic assertion; confirm test_arc_mechanic_routing_9178.py and test_arc_mechanic_routing_9192.py pass with --cov including python/carnot/agentic/arc_solver_kit.py so all selector statements report 100 percent covered.
    9. Verify all 13 previously-failing Exp9271 shards pass individually in fresh subprocesses (with per-shard .coverage.<shard> files and 0 failures/errors/missing/censored nodes) AND confirm Exp9270 lossless corpus prefilter parity tests remain 100 percent green. Keep primary JSON strictly under 10 MB using hashed sidecars under results/raw/experiment_9284_v790_validation_remediation/.
    10. Set shard_remediation_ready_score=1 only when all five defect controls, all 13 previously-failing shards, 100 percent owned and modified statement coverage with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and outside-checkout private CLI E2E-018/021 checks pass.
    11. Stop measurement by 3300 seconds using one monotonic deadline; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue, edit the exclusion manifest or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - shard_remediation_ready_score: integer 0/1; principle: All five measured Exp9271 defects and all 13 previously-failing shards must pass without weakening any assertion.
    - defect_remediation_rows: defect_id, target_shards, root_cause, fix_files, before_failures, after_failures, passed; principle: Every remediated failure must map one-to-one to a verified root cause and passing re-check.
    - historical_baseline_pins: relative_path, git_commit, expected_sha256, materialized_path, observed_sha256, matched; principle: Historical byte pins must match exact original git bytes, never relaxed hashes.
    - remediated_shard_rows: shard_name, module_count, completed, failed, missing, censored, duration_s, exit_code, passed; principle: Every previously-failing Exp9271 shard must pass cleanly before Exp9285 runs the full union.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9284_v790_validation_remediation.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9285-forward-qualification
  title: 'Exp9285: Execute the complete remediated V790 validation union once across disjoint shards'
  phase: 1
  track: infrastructure
  priority: high
  requires_gpu: false
  max_turns: 100
  estimated_wall_time_min: 75
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9285_v790_forward_qualification.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: opus
  agent_type: claude
  gated_on:
  - upstream: exp9284-validation-remediation
    artifact_field: shard_remediation_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9271-forward-qualification
    verdict: complete_null_v789_forward_qualification
    addressed_by: Exp9271 ran all 1,226 nodes in 3098.3s and failed on five exact mechanical shard defects (outside-checkout sys.path, V780/V781/V789 roots, historical baseline pins, 7158/v784, and arc_solver_kit coverage). Exp9284 fixes and individually verifies all five defects and all 13 previously-failing shards before Exp9285 executes the complete union once.
    retire_if_same_verdict: true
  - experiment_id: exp9257-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9270 cleared corpus_scan_ready_score=1 and Exp9284 cleared all five Exp9271 shard defects.
    retire_if_same_verdict: true
  - experiment_id: exp9243-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9243 skipped in V787.
    retire_if_same_verdict: true
  - experiment_id: exp9229-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9229 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9224-forward-qualification
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9224 skipped in V785.
    retire_if_same_verdict: true
  - experiment_id: exp9210-forward-qualification
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9283 isolates V780-V789 roots and Exp9284 remediates all 13 failing shards before Exp9285 executes.
    retire_if_same_verdict: true
  - experiment_id: exp9196-forward-qualification
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9283 and Exp9284 supply verified replay and shard-remediation prerequisites.
    retire_if_same_verdict: true
  - experiment_id: exp9182-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9285 gates on Exp9284 shard_remediation_ready_score==1 rather than retired Exp9181/9182.
    retire_if_same_verdict: true
  - experiment_id: exp9168-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9285 runs only after Exp9284 qualifies all remediated shards.
    retire_if_same_verdict: true
  - experiment_id: exp9154-forward-qualification
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9285 uses measured-cost parallel single-pass orchestration.
    retire_if_same_verdict: true
  - experiment_id: exp9140-v779-forward-qualification
    verdict: complete_blocked_infeasible_forward_schedule
    addressed_by: Retain prior failure. Exp9285 executes each obligation once with measured elapsed clocks and lossless corpus traversal.
    retire_if_same_verdict: true
  - experiment_id: exp9125-receipt-qualification
    verdict: complete_disqualified_bounded_receipt_qualification
    addressed_by: Retain prior failure. Exp9285 preserves every original assertion and real CLI receipt check.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9271-forward-qualification; Exp9271 reached full execution for the first time and isolated five exact mechanical defects which Exp9284 fixes and verifies before Exp9285 runs.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. In V789, Exp9270 passed corpus_scan_ready_score=1 and Exp9271 executed the complete 1,226-node validation union in 3098.3s, exposing five exact mechanical defects that Exp9284 has now fixed and verified. Exp9285 executes the complete original 621 plus 53 V779 nodes and every affected V780-V790 obligation (including Exp9270 lossless corpus traversal, Exp9272 Victris EPO trainer, Exp9283 contract, and Exp9284 remediation controls) once under the current revision in parallel disjoint whole-module shards before any frozen Qwen3.8-27B forward task runs.
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/v789_forward_qualification.py; python/carnot/reporting/forward_qualification_9140.py; python/carnot/reporting/receipt_qualification_9125.py; tests/python/test_v789_forward_qualification_9271.py; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json; results/experiment_9282_v789_capstone.json
    TASK:
    Exp9285: Execute the complete remediated V790 validation union once across disjoint shards. Deliver results/experiment_9285_v790_forward_qualification.json. Implement scripts/experiments/experiment_9285_v790_forward_qualification.py reusing v789_forward_qualification.py seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9284 shard_remediation_ready_score==1, Exp9283 contract_ready_score==1, Exp9270 corpus_scan_ready_score==1) before dependent work. Check imports, CPU/memory limits and private free disk. Distinguish missing_file, missing_field and observed zero. Missing external inputs produce terminal blocked evidence with gate_check_summary.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9285-V790 and SCENARIO-REPORT-9285-V790. Extend specs first, then write failing controls before code. Freeze units, exclusions, formulas and the complete obligation union before outcomes.
    4. Freeze the complete union of all 621 original nodes, 53 V779 additions, and all affected V780-V790 obligations (explicitly including test_causal_validation_9181.py, isolated V780-V789 contract/capstone suites, Exp9211, Exp9225, Exp9244, Exp9258, Exp9270, Exp9272, Exp9283, Exp9284, and Exp9285 controls). Store large per-node lists in a hashed sidecar under results/raw/experiment_9285_v790_forward_qualification/ so primary JSON stays strictly under 10 MB. Past completions grant zero current execution credit; no retired task ID is a dependency.
    5. Execute the complete normal orchestration once under the current code revision across balanced parallel disjoint whole-module shards with distinct COVERAGE_FILE (.coverage.<shard>) paths, ensuring shard_v781_v782_arc_and_regressions includes python/carnot/agentic/arc_solver_kit.py in its coverage scope and e2e018_021 runs cleanly with zero missing nodes. Preserve whole-module fixture lifetimes and measured setup/call/teardown clocks. Count each obligation once in this invocation and consume same-invocation authenticated receipts in final verification rather than running the suite twice.
    6. Emit forward_validation_ready_score=1 only when the entire node and command union (0 failed, 0 missing, 0 duplicate, 0 censored), exact code/config revision, 100 percent owned statement coverage with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and outside-checkout private CLI E2E-018/021 checks pass within budget. Any missing, failed or censored obligation leaves forward_validation_ready_score=0.
    7. Stop measurement by 3300 seconds using one monotonic deadline for all descendants; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Preserve historical primaries, quarantines and exclusions. Do not activate a queue or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - forward_validation_ready_score: integer 0/1; principle: Only complete normal-path execution authorizes current model evidence.
    - node_completion_rows: per-shard summary rows plus hashed sidecar reference for all original and added node IDs, phase exits and actual durations; principle: No duplicated or absent node can satisfy the full union.
    - qualified_revision_reference: exact code and configuration plus full validation receipts; principle: Downstream work uses only the revision actually tested.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9285_v790_forward_qualification.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9286-victris-ensemble-selfplay
  title: 'Exp9286: Build uncertainty-aware K-head Victris EPO calibrated selector and bounded self-play RSI tournament'
  phase: 1
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 50
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9286_v790_victris_ensemble_selfplay.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
  - experiment_id: exp9258-victris-energy-bot
    verdict: complete_blocked_arena_sim_wheel_missing
    addressed_by: Exp9258 qualified the baseline Gibbs scorer and Exp9272 qualified the 4-head EPO composite Gibbs trainer and Gymnasium adapter (victris_trainer_ready_score=1, max_ms=1.3869). Exp9286 advances beyond both by implementing a K=5 bootstrap ensemble uncertainty-aware calibrated action selector (calibrated_selector.py) and a bounded K=3 round-robin self-play / hard-negative RSI tournament (selfplay_arena.py) that qualifies offline when arena_sim is absent and runs real DEV/HELDOUT arena_sim evaluation when installed.
    retire_if_same_verdict: true
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. This ungated Phase 1 CPU research slot advances BOTH CLAUDE.md Victris Arena Self-Improvement Floor (MANDATORY — 2026-11-19) and Continuous Self-Learning (FR-11), plus the Energy-Based Calibrated-Decision principle. In V789, Exp9272 (sha256:a0372b2505d3e3e79cb1d85cc5a525bd00d4fe8967d1772751694aa89aaa941f) qualified victris_trainer_ready_score=1 for the single-head 4-module EPO composite Gibbs trainer (python/carnot/victris/epo_trainer.py) and Gymnasium adapter (gym_adapter.py) at max_ms=1.3869. Exp9286 extends python/carnot/victris/ with two new modules inspired by arXiv:2605.18871 (decomposed energy + epistemic uncertainty) and arXiv:2611.14383 (energy-based inference separation): (1) calibrated_selector.py, a K=5 bootstrap EPO ensemble computing per-action mean energy E_mean(s, a), epistemic spread sigma_E(s, a), and calibrated risk-averse selection argmin_a (E_mean + lambda*sigma_E) with temperature-scaled Boltzmann action probabilities under <5ms per tick; and (2) selfplay_arena.py, a bounded K=3 round-robin self-play tournament over the rsi_loop.py archive with Bradley-Terry / Elo skill tracking and hard-negative trajectory mining. Never connect to the live ladder, never create accounts or tokens, never modify the game repository, and never fabricate arena-sim matches when the wheel is absent.
    EXISTING CODE TO READ FIRST:
    CLAUDE.md (Victris Arena Self-Improvement Floor); docs/research-notes/victris-arena-rsi-challenge-2026-11-19.md; research-references.md (V789 and V790 planning scans); scripts/victris_offline_harness.py; python/carnot/victris/energy_bot.py; python/carnot/victris/rsi_loop.py; python/carnot/victris/epo_trainer.py; python/carnot/victris/gym_adapter.py; tests/python/test_victris_energy_bot_9258.py; tests/python/test_victris_epo_trainer_9272.py; results/experiment_9258_v788_victris_energy_bot.json; results/experiment_9272_v789_victris_epo_trainer.json; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; openspec/capabilities/research-reporting/spec.md; ops/e2e-test-plan.md; scripts/experiment_template.py
    TASK:
    Exp9286: Build uncertainty-aware K-head Victris EPO calibrated selector and bounded self-play RSI tournament. Deliver results/experiment_9286_v790_victris_ensemble_selfplay.json. Implement python/carnot/victris/calibrated_selector.py, python/carnot/victris/selfplay_arena.py, and scripts/experiments/experiment_9286_v790_victris_ensemble_selfplay.py. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. No current LLM load or generation; current_llm_invocations=0, generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: check Python, JAX/NumPy, CPU/memory, private free disk, Exp9258 primary SHA256 (sha256:7c66714ad53ba5c88e38a94df68a74ab808f0b1773c3ce1f062d93b927ec5640), Exp9272 primary SHA256 (sha256:a0372b2505d3e3e79cb1d85cc5a525bd00d4fe8967d1772751694aa89aaa941f), and whether arena_sim is importable in .venv (checking CARNOT_ARENA_SIM_WHEEL sha256:5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c if set). Never download wheels, touch live ladder URLs, or fabricate arena_sim matches. Do not gate on Exp9283 or any GPU task.
    3. Before implementation inspect callers with rg. Add REQ-VICTRIS-9286-V790 and SCENARIO-VICTRIS-9286-V790 in openspec/capabilities/research-reporting/spec.md, extend the spec first, then write failing unit and CLI controls before code.
    4. Implement python/carnot/victris/calibrated_selector.py: train a deterministic K=5 bootstrap ensemble of four-module EPO composite Gibbs heads (reusing epo_trainer.py), compute per-action mean energy E_mean(s, a), epistemic std sigma_E(s, a), temperature-calibrated Boltzmann probabilities, pairwise Brier/ECE calibration metrics, and risk-averse selection argmin_a (E_mean + lambda*sigma_E) while enforcing strict untrusted-shout stripping and <5ms per-tick inference latency.
    5. Implement python/carnot/victris/selfplay_arena.py: a bounded K=3-round self-play RSI tournament operating over the rsi_loop.py archive that pairs archive candidates in round-robin matches, computes deterministic Bradley-Terry / Elo skill estimates with confidence bounds, mines hard-negative decision pairs from losing/high-uncertainty ticks, retrains candidate ensemble heads on DEV_SEEDS only, and promotes a new archive version only on improved DEV skill with <5ms tick latency and strict DEV_SEEDS (0..999) vs HELDOUT_SEEDS (10000..10999) disjointness.
    6. Execute cleanly under two honest branches: (a) If arena_sim is importable in .venv, run the K=3 bounded RSI self-play rounds on DEV_SEEDS against ts-starter, random, and archived bots, then evaluate Exp9258 baseline vs Exp9272 single-head EPO vs Exp9286 ensemble ONCE on n=100 HELDOUT_SEEDS with Wilson CI95, per-match rows, and measured tick latency. (b) If arena_sim is absent in .venv, qualify the complete K=5 calibrated selector, K=3 hard-negative RSI self-play loop, Bradley-Terry rating convergence, untrusted-shout isolation, sub-5ms tick latency, and split enforcement on deterministic tactical fixtures (explicitly labeled exposure_scope=synthetic_tactical_fixture_not_arena_sim); set victris_selfplay_ready_score=1, arena_sim_installed=false, heldout_matches_played=0, scientific_effect_measured=false, verdict_class=null, honest_verdict=complete_null_victris_ensemble_selfplay_qualified_no_arena_sim, and record the absent arena_sim wheel explicitly in gate_check_summary without claiming real simulator wins.
    7. Run 100 percent owned statement coverage with zero exclusions on python/carnot/victris/calibrated_selector.py, python/carnot/victris/selfplay_arena.py, and scripts/experiments/experiment_9286_v790_victris_ensemble_selfplay.py, plus existing test_victris_energy_bot_9258.py and test_victris_epo_trainer_9272.py, scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI checks (verifying success/refusal/tamper controls).
    8. Stop measurement by 3300 seconds using one monotonic deadline; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute all summary metrics and CIs from per-unit rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not connect to the live ladder, activate a queue, or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - victris_selfplay_ready_score: integer 0/1; principle: K-head calibrated selector, bounded self-play RSI tournament, untrusted-shout isolation, sub-5ms tick latency and split enforcement must pass 100 percent coverage.
    - arena_sim_installed: boolean; principle: Real simulator availability must be attested by an actual import receipt, never mocked as live play.
    - heldout_matches_played: integer; principle: Held-out win rates require real arena-sim replays on HELDOUT_SEEDS; zero when simulator wheel is absent.
    - scientific_effect_measured: boolean; principle: True only when real held-out arena-sim matches ran against unseen opponents; false on method qualification without arena-sim.
    - ensemble_calibration_rows: head_id, lambda_risk, pairwise_brier, pairwise_nll, mean_sigma_e, theta_sha256; principle: Ensemble uncertainty and Boltzmann calibration must be auditable per head.
    - selfplay_round_rows: round_idx, candidate_id, parent_id, hard_negatives_mined, bt_elo, pairwise_brier, max_tick_ms, promoted; principle: Every bounded RSI round must be reproducible and auditable.
    - heldout_summary: opponent, n, wins, draws, win_rate, ci95, baseline_win_rate, max_tick_ms; principle: Held-out evaluation runs once on unseen seeds with Wilson intervals.
    - tick_latency_rows: candidate_id, n_ticks, median_ms, p99_ms, max_ms, within_5ms_target, within_1000ms_budget; principle: Live Victris requires sub-second replies without per-tick LLM calls.
    - site_rules_checks: live_ladder_contacted=false, game_repo_modified=false, opponent_shout_ignored=true, dev_heldout_disjoint=true; principle: Site rules and anti-cheat boundaries are mechanically checked.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9286_v790_victris_ensemble_selfplay.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9287-logit-runtime
  title: 'Exp9287: Qualify frozen Qwen forwards and all three shard budgets'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9287_v790_logit_runtime.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9285-forward-qualification
    artifact_field: forward_validation_ready_score
    op: ==
    value: 1
  - upstream: exp9283-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9273-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: Exp9273 skipped in V789 because Exp9271 emitted forward_validation_ready_score=0 due to five mechanical shard defects. Exp9284 fixes and verifies all five defects so Exp9285 qualifies forward_validation_ready_score=1 and unblocks Exp9287.
    retire_if_same_verdict: true
  - experiment_id: exp9259-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9259 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9245-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9245 skipped in V787.
    retire_if_same_verdict: true
  - experiment_id: exp9231-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9231 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9226-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9226 skipped in V785.
    retire_if_same_verdict: true
  - experiment_id: exp9212-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9212 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9198-logit-runtime
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9283-Exp9285 resolve contract, five measured shard defects, and complete validation before Exp9287 loads Qwen3.8-27B.
    retire_if_same_verdict: true
  - experiment_id: exp9183-logit-runtime
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9287 gates on Exp9285 forward_validation_ready_score==1 and Exp9283 static_methods_ready_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9169-logit-runtime
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9287 runs only after the complete validation chain passes.
    retire_if_same_verdict: true
  - experiment_id: exp9155-logit-runtime
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9287 budgets three 100-qid/300-answer shards from measured per-token forward clocks.
    retire_if_same_verdict: true
  - experiment_id: exp9142-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9285 uses measured single-pass qualification.
    retire_if_same_verdict: true
  - experiment_id: exp9127-logit-runtime
    verdict: blocked_gate_check_failed
    addressed_by: Retain prior failure. Exp9287 uses teacher-forced serial and chunk128 forwards with operation-accurate model_load_no_generation receipts.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9273-logit-runtime; Exp9273 skipped on Exp9271 forward_validation_ready_score==0 after Exp9270 passed corpus_scan_ready_score=1. Exp9284 fixes all five Exp9271 defects so Exp9285 unblocks Exp9287.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. Exp9273 skipped in V789 on Exp9271 forward_validation_ready_score==0 after Exp9270 cleared the lossless corpus prefilter. After Exp9283-Exp9285 qualify isolated V780-V789 roots, five remediated shard defects, and the complete validation union, Exp9287 qualifies frozen unsloth/Qwen3.8-27B-GGUF teacher-forced forwards on GPU0 and projects all three 100-qid shard budgets. The original human panel remains exposed development; no independent generalization is claimed.
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/embedding_runtime_9098.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9098_v776_embedding_runtime.json; results/experiment_9126_v778_logit_methods.json
    TASK:
    Exp9287: Qualify frozen Qwen forwards and all three shard budgets. Deliver results/experiment_9287_v790_logit_runtime.json. Implement scripts/experiments/experiment_9287_v790_logit_runtime.py using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0. model_load_no_generation has a 2-second floor; do not add token generation or duration padding.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9285 forward_validation_ready_score==1 and Exp9283 static_methods_ready_score==1). Check imports, CPU/memory limits and private free disk (>=2 GiB). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M; verify GGUF embedded tokenizer via llama.cpp (never AutoTokenizer), GPU0 lease, free VRAM and llama_supports_gpu_offload()==True. Pin GGUF and llama.cpp build hashes. Leave GPU1 untouched. Any missing resource writes terminal blocked_no_run with gate_check_summary; no download or small-model fallback.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9287-V790 and SCENARIO-REPORT-9287-V790, extend specs first, and write failing controls before code.
    4. Bind the frozen Exp9126 tokenization, Question/Answer prefix bytes, caps 256/768, full vocabulary and chunk128 protocol. Freeze a six-text pilot selected by text-length quantiles from the label-blind roster before model access.
    5. Verify serial versus chunk128 logit parity within atol 1e-5 / rtol 1e-4, identical token IDs, exact first-answer alignment, context reset, one-token answers, adjacent chunk boundaries and nonfinite-output refusal.
    6. Measure load, forward, float64 reduction, serialization, checkpoint and memory/disk costs. Project each of the three 300-answer shards from its capped token lengths and worst observed per-token rate plus load/checkpoint overhead. Require each full shard projection <= 3300 seconds and free disk >= 2 GiB plus measured storage. Emit logit_runtime_ready_score and shard_feasible_score separately; generated_tokens remains 0.
    7. Run owned unit and real child-process coverage with 100 percent owned statements and zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and outside-checkout private CLI E2E-018/021 checks.
    8. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - logit_runtime_ready_score: integer 0/1; principle: Correct supported forwards and actual receipts precede collection.
    - shard_feasible_score: integer 0/1; principle: The complete planned populations must fit measured budgets.
    - runtime_reference: model/build/tokenizer hashes, prefix and role-blind pilot roster, full-vocabulary parity rows and actual counters; principle: A forward-only canary must be reproducible.
    - shard_budget_rows: load, tokens, worst observed rate, overhead, memory, disk and per-shard upper projection; principle: Feasibility includes the whole intended workload.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9287_v790_logit_runtime.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9288-logits-a
  title: 'Exp9288: Collect complete frozen Qwen logit shard A'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9288_v790_logits_a.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9283-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9287-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9287-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9274-logits-a
    verdict: blocked_upstream_retired
    addressed_by: exp9274-logits-a skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects so Exp9283-Exp9287 unblock shard A.
    retire_if_same_verdict: true
  - experiment_id: exp9260-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. exp9260-logits-a skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9246-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9288 collects all 100 lexical qids 0:100 (300 answers) using frozen Qwen3.8-27B teacher-forced forwards after Exp9283-Exp9287 pass.
    retire_if_same_verdict: true
  - experiment_id: exp9232-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9232 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9213-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9213 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9199-logits-a
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9288 executes only after Exp9283 source_ready_score==1 and Exp9287 logit_runtime_ready_score==1 and shard_feasible_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9184-logits-a
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. V790 remediates all five Exp9271 shard defects and qualifies full validation before shard A collection.
    retire_if_same_verdict: true
  - experiment_id: exp9170-logits-a
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9288 collects all 100 lexical qids 0:100 (300 answers) using frozen Qwen3.8-27B teacher-forced forwards.
    retire_if_same_verdict: true
  - experiment_id: exp9156-logits-a
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9288 uses measured shard budgets from Exp9287 with per-qid checkpointing.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9274-logits-a; shard A never executed because Exp9271 failed on five mechanical shard defects which Exp9284 fixes.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. Shard A skipped in V789 after Exp9271 failed on five mechanical shard defects. After Exp9283-Exp9287 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9288 collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 0:100 (100 qids, 300 answers). The human panel remains exposed development; no independent generalization is claimed.
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py; results/experiment_9126_v778_logit_methods.json
    TASK:
    Exp9288: Collect complete frozen Qwen logit shard A. Deliver results/experiment_9288_v790_logits_a.json. Implement scripts/experiments/experiment_9288_v790_logits_a.py using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9283 source_ready_score==1, Exp9287 logit_runtime_ready_score==1 and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0 lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources write terminal blocked_no_run with gate_check_summary.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9288-V790 and SCENARIO-REPORT-9288-V790, extend specs first, and write failing controls before code.
    4. Authenticate shard A from Exp9283: lexical qid indices 0:100, 100 qids and all three siblings (300 answers). Preserve original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator tags and annotation metadata as model features.
    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Retain designated raw full-vocabulary vectors for the global first 20 lexical qids, all siblings, first 8 answer positions. Keep per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9288_v790_logits_a/.
    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve cross-chunk adjacent pairs and reset context between answers.
    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty forwards, exact model custody and all required fields for logits_a_ready_score=1. Share one collector module across Exp9288, Exp9289 and Exp9290.
    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.
    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - logits_a_ready_score: integer 0/1; principle: An incomplete shard cannot authorize a smaller favorable corpus.
    - feature_shard_reference: token/statistic sidecar rows, model receipts, role and roster hashes; principle: Every feature traces to actual frozen Qwen work.
    - raw_vector_reference: selected full-vocabulary arrays with positions and hashes; principle: Aggregate energy statistics remain independently checkable.
    - checkpoint_reference: completed IDs and exact resume ledger; principle: Resume cannot silently duplicate or replace evidence.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9288_v790_logits_a.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9289-logits-b
  title: 'Exp9289: Collect complete frozen Qwen logit shard B'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9289_v790_logits_b.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9283-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9287-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9287-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9275-logits-b
    verdict: blocked_upstream_retired
    addressed_by: exp9275-logits-b skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects so Exp9283-Exp9287 unblock shard B.
    retire_if_same_verdict: true
  - experiment_id: exp9261-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. exp9261-logits-b skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9247-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9289 collects all 100 lexical qids 100:200 (300 answers) using frozen Qwen3.8-27B teacher-forced forwards after Exp9283-Exp9287 pass.
    retire_if_same_verdict: true
  - experiment_id: exp9233-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9233 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9214-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9214 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9200-logits-b
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9289 executes only after Exp9283 source_ready_score==1 and Exp9287 logit_runtime_ready_score==1 and shard_feasible_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9185-logits-b
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. V790 remediates all five Exp9271 shard defects and qualifies full validation before shard B collection.
    retire_if_same_verdict: true
  - experiment_id: exp9171-logits-b
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9289 collects all 100 lexical qids 100:200 (300 answers) using frozen Qwen3.8-27B teacher-forced forwards.
    retire_if_same_verdict: true
  - experiment_id: exp9157-logits-b
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9289 uses measured shard budgets from Exp9287 with per-qid checkpointing.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9275-logits-b; shard B never executed because Exp9271 failed on five mechanical shard defects which Exp9284 fixes.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. Shard B skipped in V789 after Exp9271 failed on five mechanical shard defects. After Exp9283-Exp9287 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9289 collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 100:200 (100 qids, 300 answers). The human panel remains exposed development; no independent generalization is claimed.
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py; results/experiment_9126_v778_logit_methods.json
    TASK:
    Exp9289: Collect complete frozen Qwen logit shard B. Deliver results/experiment_9289_v790_logits_b.json. Implement scripts/experiments/experiment_9289_v790_logits_b.py using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9283 source_ready_score==1, Exp9287 logit_runtime_ready_score==1 and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0 lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources write terminal blocked_no_run with gate_check_summary.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9289-V790 and SCENARIO-REPORT-9289-V790, extend specs first, and write failing controls before code.
    4. Authenticate shard B from Exp9283: lexical qid indices 100:200, 100 qids and all three siblings (300 answers). Preserve original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator tags and annotation metadata as model features.
    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9289_v790_logits_b/.
    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve cross-chunk adjacent pairs and reset context between answers.
    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty forwards, exact model custody and all required fields for logits_b_ready_score=1. Reuse the shared collector module from Exp9288.
    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.
    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - logits_b_ready_score: integer 0/1; principle: An incomplete shard cannot authorize a smaller favorable corpus.
    - feature_shard_reference: token/statistic sidecar rows, model receipts, role and roster hashes; principle: Every feature traces to actual frozen Qwen work.
    - raw_vector_reference: selected full-vocabulary arrays with positions and hashes; principle: Aggregate energy statistics remain independently checkable.
    - checkpoint_reference: completed IDs and exact resume ledger; principle: Resume cannot silently duplicate or replace evidence.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9289_v790_logits_b.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9290-logits-c
  title: 'Exp9290: Collect complete frozen Qwen logit shard C'
  phase: 2
  track: research
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9290_v790_logits_c.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9283-contract
    artifact_field: source_ready_score
    op: ==
    value: 1
  - upstream: exp9287-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  - upstream: exp9287-logit-runtime
    artifact_field: shard_feasible_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9276-logits-c
    verdict: blocked_upstream_retired
    addressed_by: exp9276-logits-c skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects so Exp9283-Exp9287 unblock shard C.
    retire_if_same_verdict: true
  - experiment_id: exp9262-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. exp9262-logits-c skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9248-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9290 collects all 100 lexical qids 200:300 (300 answers) using frozen Qwen3.8-27B teacher-forced forwards after Exp9283-Exp9287 pass.
    retire_if_same_verdict: true
  - experiment_id: exp9234-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9234 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9215-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9215 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9201-logits-c
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9290 executes only after Exp9283 source_ready_score==1 and Exp9287 logit_runtime_ready_score==1 and shard_feasible_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9186-logits-c
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. V790 remediates all five Exp9271 shard defects and qualifies full validation before shard C collection.
    retire_if_same_verdict: true
  - experiment_id: exp9172-logits-c
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9290 collects all 100 lexical qids 200:300 (300 answers) using frozen Qwen3.8-27B teacher-forced forwards.
    retire_if_same_verdict: true
  - experiment_id: exp9158-logits-c
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9290 uses measured shard budgets from Exp9287 with per-qid checkpointing.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9276-logits-c; shard C never executed because Exp9271 failed on five mechanical shard defects which Exp9284 fixes.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. Shard C skipped in V789 after Exp9271 failed on five mechanical shard defects. After Exp9283-Exp9287 pass contract parity, five-defect shard remediation, full validation, and runtime qualification, Exp9290 collects frozen unsloth/Qwen3.8-27B-GGUF teacher-forced logits for lexical qid indices 200:300 (100 qids, 300 answers). The human panel remains exposed development; no independent generalization is claimed.
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; python/carnot/reporting/embedding_runtime_9098.py; results/experiment_9126_v778_logit_methods.json
    TASK:
    Exp9290: Collect complete frozen Qwen logit shard C. Deliver results/experiment_9290_v790_logits_c.json. Implement scripts/experiments/experiment_9290_v790_logits_c.py using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9283 source_ready_score==1, Exp9287 logit_runtime_ready_score==1 and shard_feasible_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0 lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources write terminal blocked_no_run with gate_check_summary.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9290-V790 and SCENARIO-REPORT-9290-V790, extend specs first, and write failing controls before code.
    4. Authenticate shard C from Exp9283: lexical qid indices 200:300, 100 qids and all three siblings (300 answers). Preserve original TRAIN/CAL/TEST roles and source identities. Pass question and answer text only; forbid labels, references, generator tags and annotation metadata as model features.
    5. Run the frozen Exp9126 forward/statistic protocol: question cap 256, answer cap 768, literal Question/Answer prefix bytes, no BOS or chat template, chunk128 streaming, and float64 sufficient statistics (L_i, NLL_i, H_i, M_i, D_i). Keep per-token IDs, offsets, selected logits, logsumexp, entropy and hashes in hashed sidecars under results/raw/experiment_9290_v790_logits_c/.
    6. Checkpoint after each qid and print progress inside every answer/chunk loop. Resume only matching hashes and unfinished units. Keep failed and empty answers in their intended slots with reasons; never replace or skip difficult answers. Preserve cross-chunk adjacent pairs and reset context between answers.
    7. Independently verify shard completeness and recompute sampled statistics. Require all 300 intended records, valid nonempty forwards, exact model custody and all required fields for logits_c_ready_score=1. Reuse the shared collector module from Exp9288.
    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.
    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - logits_c_ready_score: integer 0/1; principle: An incomplete shard cannot authorize a smaller favorable corpus.
    - feature_shard_reference: token/statistic sidecar rows, model receipts, role and roster hashes; principle: Every feature traces to actual frozen Qwen work.
    - raw_vector_reference: selected full-vocabulary arrays with positions and hashes; principle: Aggregate energy statistics remain independently checkable.
    - checkpoint_reference: completed IDs and exact resume ledger; principle: Resume cannot silently duplicate or replace evidence.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9290_v790_logits_c.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9291-logit-admission
  title: 'Exp9291: Admit the exact full cohort and retain separate fit views'
  phase: 2
  track: research
  priority: high
  requires_gpu: false
  max_turns: 30
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9291_v790_logit_admission.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  agent_type: codex
  model: gpt-6.1-sol
  gated_on:
  - upstream: exp9288-logits-a
    artifact_field: logits_a_ready_score
    op: ==
    value: 1
  - upstream: exp9289-logits-b
    artifact_field: logits_b_ready_score
    op: ==
    value: 1
  - upstream: exp9290-logits-c
    artifact_field: logits_c_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9277-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Exp9277 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects so Exp9288-Exp9290 feed Exp9291.
    retire_if_same_verdict: true
  - experiment_id: exp9263-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9263 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9235-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9235 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9216-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9216 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9202-logit-admission
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9291 gates on all three V790 shard readiness scores.
    retire_if_same_verdict: true
  - experiment_id: exp9187-logit-admission
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9291 admits exactly 900 answers / 300 qids without dropping or substituting rows.
    retire_if_same_verdict: true
  - experiment_id: exp9173-logit-admission
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9291 retains separate static TRAIN150 and online TRAIN100 views plus token-entropy sequences for CES.
    retire_if_same_verdict: true
  - experiment_id: exp9159-logit-admission
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9291 cold-recomputes raw-vector statistics and verifies exact model custody hashes.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9277-logit-admission; admission never ran because Exp9271 failed on five mechanical shard defects which Exp9284 fixes.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. Logit admission skipped in V789 after Exp9271 failed on five mechanical shard defects. After Exp9288-Exp9290 collect all three 100-qid shards, Exp9291 joins the exact 900-answer / 300-qid human cohort, verifies raw-vector recomputation, and emits separate static and online feature views without model calls.
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; results/experiment_9126_v778_logit_methods.json; results/experiment_9132_v778_online_methods.json
    TASK:
    Exp9291: Admit the exact full cohort and retain separate fit views. Deliver results/experiment_9291_v790_logit_admission.json. Implement scripts/experiments/experiment_9291_v790_logit_admission.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9288 logits_a_ready_score==1, Exp9289 logits_b_ready_score==1, Exp9290 logits_c_ready_score==1). Distinguish missing_file, missing_field and observed zero. Missing external inputs produce terminal blocked evidence with gate_check_summary.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9291-V790 and SCENARIO-REPORT-9291-V790, extend specs first, and write failing controls before code.
    4. Join exactly 900 answers / 300 qids from the three disjoint 100-qid shards. Verify original TRAIN150/CAL50/TEST100 membership, sibling order and exact model/tokenizer/build hashes. Prove equality to the original Exp9097 population. Retain every failed or empty slot; never select a favorable subset.
    5. Cold-recompute all retained raw-vector statistics and token indexing. Check full-vocabulary dimensions, prefix/answer boundary, clipping/cap accounting and chunk adjacency. Reject model-input label fields and opaque aggregate-only evidence.
    6. Emit separate static and online feature views in hashed sidecars. Static preprocessing fits TRAIN150 only; online initialization fits only its prescribed 100 TRAIN groups. Keep evaluator labels outside both scoring views. Retain token-entropy sequences in the admitted view for the frozen CES diagnostic without extra model calls.
    7. Emit admission_ready_score=1 from complete custody and parity only, independently of downstream scientific gain. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.
    8. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - admission_ready_score: integer 0/1; principle: Complete custody is not scientific benefit.
    - static_features_reference: all role-bound feature records; principle: Static fitting cannot silently alter the population.
    - online_features_reference: initial100 and stream50 roles; principle: Static150 information cannot leak into online initialization.
    - evaluator_reference: private labels plus original authority; principle: Scoring cannot observe TEST truth.
    - raw_reduction_rows: per-token parity, joins, exclusions and exact support; principle: The admission decision can be recomputed.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9291_v790_logit_admission.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9292-static-energy
  title: 'Exp9292: Train the five fixed human energy decision arms'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 60
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9292_v790_static_energy.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9291-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9283-contract
    artifact_field: static_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9278-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Exp9278 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects so Exp9291 feeds Exp9292.
    retire_if_same_verdict: true
  - experiment_id: exp9264-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9264 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9236-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9236 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9217-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9217 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9203-static-energy
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9292 gates on Exp9291 admission_ready_score==1 and Exp9283 static_methods_ready_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9188-static-energy
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9292 fits the five frozen Exp9126 binary Gibbs energy arms on TRAIN150/CAL50/TEST100.
    retire_if_same_verdict: true
  - experiment_id: exp9174-static-energy
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9292 seals all TEST probabilities, logits and typed decisions before evaluator access.
    retire_if_same_verdict: true
  - experiment_id: exp9160-static-energy
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9292 runs on CPU without LLM calls once admitted features exist.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9278-static-energy; static training never executed because Exp9271 failed on five mechanical shard defects which Exp9284 fixes.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. Static calibrated-decision energy training (CLAUDE.md Energy-Based Calibrated-Decision Training Floor) skipped in V789 after Exp9271 failed on five mechanical shard defects. Once Exp9291 admits the exact 900-answer feature views, Exp9292 fits the five frozen binary Gibbs energy arms from Exp9126 on TRAIN150, calibrates temperature on CAL50, and seals all TEST100 typed decisions (accept/reject/escalate) before evaluator access.
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/logit_methods_runner_9126.py; results/experiment_9126_v778_logit_methods.json
    TASK:
    Exp9292: Train the five fixed human energy decision arms. Deliver results/experiment_9292_v790_static_energy.json. Implement scripts/experiments/experiment_9292_v790_static_energy.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9291 admission_ready_score==1 and Exp9283 static_methods_ready_score==1). Distinguish missing_file, missing_field and observed zero. Missing external inputs produce terminal blocked evidence with gate_check_summary.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9292-V790 and SCENARIO-REPORT-9292-V790, extend specs first, and write failing controls before code.
    4. Use the frozen seven features and five arms: prevalence, probability+length logistic, raw-energy logistic, combined logistic, and combined with whole-qid TRAIN donor labels. Treat each classifier as a binary Gibbs energy E(0)=0, E(1)=-theta.phi, p(error)=sigmoid(theta.phi). Keep original TRAIN150/CAL50/TEST100 roles, ridge 0.01, zero start, L-BFGS-B maxiter 2000, gtol 1e-7, ftol 1e-12, and gradient infinity norm <= 1e-6.
    5. Fit imputation and scaling on TRAIN150 only. Select CAL50 temperature over [0.5, 1, 2, 4] with ascending tie-break. Emit accept at p(error)<=0.1, reject at p(error)>=0.9, otherwise escalate. Retain empty-answer escalation slots. Do not use generator identity or evaluator masks as features.
    6. Seal all per-answer TEST probabilities, raw logits and typed decisions before evaluator access. Record actual changed donor-label counts rather than assuming every label changed. Emit static_predictions_ready_score=1 from completeness, convergence and provenance only; retain fitted parameters and transforms for Exp9295 service replay.
    7. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.
    8. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - static_predictions_ready_score: integer 0/1; principle: Complete null results must reach the independent audit.
    - static_prediction_reference: five arms by qid/sibling with prediction seal; principle: Every risk and coverage comparison uses identical units.
    - fitted_heads_reference: parameters, transforms, CAL temperatures and convergence receipts; principle: Service replay must use the measured policy.
    - donor_change_rows: original and permuted training-label identities; principle: An unchanged donor is not a valid information control.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9292_v790_static_energy.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9293-delayed-learning
  title: 'Exp9293: Measure continuous small-energy learning with recovery, selective-deferral, CA-OCRC, partial-verification and stability-plasticity shadows'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9293_v790_delayed_learning.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9291-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  - upstream: exp9283-contract
    artifact_field: online_methods_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9279-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Exp9279 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects so Exp9291 feeds Exp9293, adding non-interfering arXiv:2611.23427 stability-versus-plasticity update telemetry alongside Exp9225, Exp9244, and arXiv:2610.10829 shadows.
    retire_if_same_verdict: true
  - experiment_id: exp9265-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9265 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9237-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9237 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9218-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9218 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9204-delayed-learning
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9293 gates on Exp9291 admission_ready_score==1 and Exp9283 online_methods_ready_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9189-delayed-learning
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9293 runs the six frozen Exp9132 continuous-learning arms with real E2E-020 hard-exit recovery.
    retire_if_same_verdict: true
  - experiment_id: exp9175-delayed-learning
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9293 seals raw pre-sigmoid logits before and after every update plus shadow streams from Exp9225 and Exp9244.
    retire_if_same_verdict: true
  - experiment_id: exp9161-delayed-learning
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9293 preserves exact TRAIN100 initialization, CAL50 guard and untouched TEST100 retention.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9279-delayed-learning; continuous learning never executed because Exp9271 failed on five mechanical shard defects which Exp9284 fixes.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. Continuous self-learning (FR-11) skipped in V789 after Exp9271 failed on five mechanical shard defects. Both Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af) and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693) are qualified. Once Exp9291 admits the exact 900-answer online feature view, Exp9293 executes the unchanged six frozen delayed-learning arms from Exp9132 with genuine E2E-020 hard-exit recovery, plus non-interfering Exp9225 selective-deferral, Exp9244 CA-OCRC capacity-constrained, arXiv:2610.10829 partial-verification label-cost, and arXiv:2611.23427 stability-versus-plasticity shadow streams.
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/online_methods_runner_9132.py; python/carnot/memory/human_online_9099.py; python/carnot/reporting/conformal_risk_9244.py; tests/python/test_hard_exit_learning_qualification_8206.py; results/experiment_9132_v778_online_methods.json; results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json
    TASK:
    Exp9293: Measure continuous small-energy learning with recovery, selective-deferral, CA-OCRC, partial-verification and stability-plasticity shadows. Deliver results/experiment_9293_v790_delayed_learning.json. Implement scripts/experiments/experiment_9293_v790_delayed_learning.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9291 admission_ready_score==1 and Exp9283 online_methods_ready_score==1). Independently authenticate Exp9225 (sha256:73125a9151fc8be16793ccd1daf3e2b369c5ac0929eac5a088cea7863ed8a4af) and Exp9244 (sha256:36890bc36e8a84c4d91b8d8bff2d60698de061938f591dafbf7845c38fe2e693) for shadow streams; missing shadow authority blocks only its own shadow branch, not the primary six arms.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9293-V790 and SCENARIO-REPORT-9293-V790, extend specs first, and write failing controls before code.
    4. Reuse Exp9132 exactly: original 100-group initialization, ten disjoint five-qid streams from the other 50 TRAIN groups, CAL50 operational guard and TEST100 research retention. Fit transforms on initialization only. Keep the fixed 57-column cubic B-spline basis and six primary arms: frozen spline, adaptive spline, bias-only spline, adaptive linear, donor-label spline and temperature-only spline.
    5. Apply original AdaGrad 0.05, L2 clip 1.0, anchor 0.01, donor map and temperature bounds [log(0.5), log(4)]. Seal all 18 sibling/arm predictions for group g before releasing g-1 labels. Guard promotion once per released qid using CAL50 only (Brier increase <= 0.005 and classification-error increase <= 0 vs initialization). TEST100 retention never chooses an update.
    6. Persist predictions, parameters, accumulators, temperature, pending feedback and acknowledgments atomically. Run real hard-exit children at prediction fsync, feedback receipt and state replacement under E2E-020; require exact uninterrupted/resumed state and prediction equality.
    7. In separate non-interfering shadow copies (never writing into primary states), replay adaptive_spline and temperature_only_spline under (a) Exp9225 frozen selective-deferral regimes (escalation_only 0.1 < p < 0.9 and audited_deferral at alpha in [0.10, 0.25]), (b) Exp9244 frozen CA-OCRC capacity-constrained delayed-feedback tracking (capacities C in [1, 2, 5], delays in [1, 3], seed 787245, IPW inclusion probabilities pi_i), (c) descriptive partial-verification label-cost accounting (arXiv:2610.10829) recording exact fraction of labels queried vs preserved conformal sets, and (d) descriptive stability-versus-plasticity update telemetry (arXiv:2611.23427) logging per-update L2 parameter shift on spline vs bias/temperature blocks paired with label-free retained-TEST prediction drift without inspecting TEST labels. Seal all shadow streams separately for Exp9294.
    8. Seal complete primary online and retention predictions including raw pre-sigmoid logits before and after every update, plus label-free probability-change (>=0.05) and 0.5-crossing memberships. Emit online_predictions_ready_score=1 from valid causal execution and recovery regardless of gain. Run 100 percent owned unit+child statement coverage with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/020/021 checks.
    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - online_predictions_ready_score: integer 0/1; principle: Complete causal nulls must remain auditable.
    - online_prediction_reference: six primary arms, stream/qid/sibling order and timestamps; principle: Prediction must precede feedback.
    - shadow_deferral_prediction_reference: escalation_only and audited_deferral shadow streams keyed to Exp9225 seeds; principle: Shadow deferral streams cannot alter primary states or promotion.
    - shadow_ca_ocrc_prediction_reference: capacity-constrained C in [1, 2, 5] delayed-feedback IPW shadow streams keyed to Exp9244 seed 787245 plus partial-verification label-query counts (arXiv:2610.10829) and stability-plasticity block-shift logs (arXiv:2611.23427); principle: Shadow tracking cannot alter primary states or promotion.
    - retention_prediction_reference: initial and post-update TEST predictions; principle: Repeated evaluation does not create new independent questions.
    - raw_logit_reference: initial and per-update pre/post logits keyed by stream, released qid, update, arm, qid, sibling and state hash; principle: Scale diagnostics require original logits, not inversion of clipped probabilities.
    - durable_state_reference: all state, release, proposal, rejection and acknowledgment rows; principle: Learning must survive real process failure without data loss.
    - recovery_rows: actual exit codes, state hashes and prediction equality; principle: A simulated exception is not hard-exit recovery.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9293_v790_delayed_learning.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9294-decision-audit
  title: 'Exp9294: Audit primary gains, entropy, ambiguity, deferral, spline support, conformal risk, CA-OCRC, partial verification and rare-error bounds'
  phase: 3
  track: research
  priority: high
  requires_gpu: false
  max_turns: 50
  estimated_wall_time_min: 65
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9294_v790_decision_audit.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9291-logit-admission
    artifact_field: admission_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9280-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Exp9280 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects so Exp9291-Exp9293 feed Exp9294.
    retire_if_same_verdict: true
  - experiment_id: exp9266-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9266 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9238-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9238 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9219-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9219 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9205-decision-audit
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9294 gates on Exp9291 admission_ready_score==1 and audits static and online branches independently.
    retire_if_same_verdict: true
  - experiment_id: exp9190-decision-audit
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9294 evaluates all original two static, seven learning, and three CES bounds without altering primary thresholds.
    retire_if_same_verdict: true
  - experiment_id: exp9176-decision-audit
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9294 keeps exact Brier moments, gauge controls and label-ambiguity envelopes descriptive only.
    retire_if_same_verdict: true
  - experiment_id: exp9162-energy-audit
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9294 recomputes static TEST bounds from per-unit rows under seed 777121.
    retire_if_same_verdict: true
  - experiment_id: exp9163-learning-audit
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9294 recomputes whole-stream learning bounds under seed 778135.
    retire_if_same_verdict: true
  - experiment_id: exp6980-spilled-energy-requalification
    verdict: complete_null_spilled_energy_requalification_retired
    addressed_by: Retain prior failure. Exp9294 scores frozen whole-answer Qwen3.8-27B forward logits on authenticated human responses with matched probability+length and donor controls.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9280-decision-audit; the audit never ran because Exp9271 failed on five mechanical shard defects which Exp9284 fixes.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. The decision audit skipped in V789 after Exp9271 failed on five mechanical shard defects. Once Exp9291 admits the exact 900-answer feature views, Exp9294 independently audits Exp9292 static predictions, Exp9293 primary and shadow online predictions, exact Brier moments, secondary CES ranking, qualified Exp9211 target-identifiability and label-ambiguity envelopes, qualified Exp9225 selective-deferral IPW risk and B-spline support-density calibration slices, qualified Exp9244 cluster-valid conformal accepted-risk bounds, CA-OCRC IPW risk, and Mycelium provenance slices, plus descriptive partial-verification label savings (arXiv:2610.10829), behavioral-calibration abstention-risk curves (ICLR 2026 / arXiv:2604.23987), stability-versus-plasticity update slices (arXiv:2611.23427), and rare-error logarithmic information-cost floors (arXiv:2611.20248).
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/logit_methods_9126.py; python/carnot/reporting/online_methods_9132.py; python/carnot/reporting/human_contrast_9141.py; python/carnot/reporting/conformal_risk_9244.py; python/carnot/verify/restricted_decision_audit_8210.py; results/experiment_9211_v784_label_ambiguity.json; results/experiment_9225_v785_selective_deferral_protocol.json; results/experiment_9244_v787_conformal_risk_protocol.json
    TASK:
    Exp9294: Audit primary gains, entropy, ambiguity, deferral, spline support, conformal risk, CA-OCRC, partial verification and rare-error bounds. Deliver results/experiment_9294_v790_decision_audit.json. Implement scripts/experiments/experiment_9294_v790_decision_audit.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9291 admission_ready_score==1). Check Exp9292 static_predictions_ready_score and Exp9293 online_predictions_ready_score independently; audit either complete branch even if the other is absent or blocked. Independently authenticate Exp9211, Exp9225 and Exp9244 authorities; missing secondary authority blocks only its own secondary branch.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9294-V790 and SCENARIO-REPORT-9294-V790, extend specs first, and write failing controls before code.
    4. Recompute the original two static Brier bounds using 10000 paired TEST-qid bootstrap draws, seed 777121, tail 0.05/2, preserving siblings and exact-half-coverage reselection inside each draw. Require both lower bounds > 0 versus probability+length and donor, with no accepted-risk increase and defined accepted risk, for energy_increment_score=1. Recompute gauge controls (c_i=3 and c_i=3*(-1)^i) and diagnostic masks.
    5. Recompute the original five future contrasts plus two retention bounds using 10000 paired whole-stream draws, seed 778135, tail 0.05/7. Require every future lower bound > 0, retained Brier upper <= 0.005, retained error upper <= 0, and exact hard-exit recovery for learning_signal_score=1. Forty future qids and 100 unique retention qids remain the effective supports.
    6. Compute exact population Brier moments: (mean(p)-mean(y))^2 + (sd(p)-sd(y))^2 + 2*(sd(p)*sd(y)-cov(p,y)), requiring identity agreement within 1e-12 without clamping roundoff, plus RMS-logit, tie-aware AUROC, Brier and class counts across static TEST, future groups, and retention updates.
    7. Execute the frozen CES entropy-reference diagnostic from admitted TRAIN150 A1-correct token entropies (F0 sealed before TEST). Compare CES AUROC against mean H, max H, and probability+length using 10000 paired TEST-qid draws, seed 782190, tail 0.05/3. Emit entropy_reference_complete_score and entropy_reference_signal_score separately; CES never rescues primary bounds.
    8. Consume qualified Exp9211 target-identifiability and exact label-ambiguity reducers, Exp9225 selective-deferral IPW vs naive risk and B-spline support slices, and Exp9244 qid-cluster-valid finite-sample conformal accepted-risk bounds, CA-OCRC IPW risk with corrupted-feedback envelopes, and Mycelium per-provenance descriptive slices. Also report descriptive partial-verification label-cost savings (arXiv:2610.10829), behavioral-calibration abstention-risk curves across accept/reject/escalate thresholds (ICLR 2026 / arXiv:2604.23987), stability-versus-plasticity update slices (arXiv:2611.23427), and rare-error logarithmic information-cost work floors (arXiv:2611.20248). None of these descriptive branches may alter primary acceptance or promotion.
    9. Run independent row recomputation, tamper controls, 100 percent owned unit+child statement coverage with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.
    10. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - static_audit_complete_score: integer 0/1; principle: A complete static null is still an auditable result.
    - learning_audit_complete_score: integer 0/1; principle: A blocked static branch cannot erase eligible learning evidence.
    - energy_increment_score: integer 0/1; principle: Both original static bounds and accepted-risk requirements must pass.
    - learning_signal_score: integer 0/1; principle: All seven original bounds plus exact recovery must pass.
    - branch_outcomes: static, learning, CES, ambiguity, selective-deferral, spline-support, conformal, CA-OCRC, partial-verification, stability-plasticity and rare-error-bound branch verdict_class and gate_check_summary; principle: One blocked input cannot masquerade as a scientific null.
    - brier_components: mean_bias_squared, variance_mismatch, covariance_deficit, direct_brier, identity_residual; principle: Exact descriptive identities explain score changes without a new promotion threshold.
    - gauge_rows: original, constant and alternating shifts with all metrics; principle: Raw-energy sensitivity cannot be hidden by favorable gauge selection.
    - entropy_reference_complete_score: integer 0/1; principle: Completeness requires all three declared comparisons independently of a positive effect.
    - entropy_reference_signal_score: integer 0/1; principle: All three registered qid-clustered ranking bounds must exceed zero; this never replaces primary gates.
    - entropy_reference_rows: qid, sibling, token count, mean/max entropy, CES, comparator scores, exclusions and correlation; principle: Reference-distribution claims must be reproducible from individual answers.
    - label_ambiguity_rows: paired contrast, fixed support, observed-disagreement interval, missing-annotation interval and counts; principle: Conditional label robustness is separate from statistical confidence and primary benefit.
    - selective_deferral_audit_rows: regime, alpha, observed_fraction, naive_brier, ipw_brier, identifiability_status; principle: Escalation-only feedback leaves un-audited accepted drift unidentifiable.
    - spline_support_rows: stratum, count, brier, mean_bias, accepted_error; principle: Boundary clipping effects are descriptive and cannot refit frozen knots.
    - conformal_audit_complete_score: integer 0/1; principle: Cluster-valid conformal risk bounds, CA-OCRC IPW estimates, partial-verification label-cost slices, stability-plasticity slices and rare-error information bounds remain descriptive and cannot override primary gates.
    - conformal_risk_rows: arm, alpha_risk, accepted_qids, empirical_accepted_error, cluster_clopper_pearson_upper, cluster_evalue_upper, provenance_slice; principle: Finite-sample risk guarantees require independent question-cluster denominators.
    - ca_ocrc_audit_rows: arm, capacity, delay, naive_risk, ipw_risk, corrupted_envelope_lo, corrupted_envelope_hi, partial_verification_label_fraction, stability_plasticity_ratio, rare_error_info_floor_nats; principle: Descriptive tracking and thermodynamic bounds never override primary learning bounds.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9294_v790_decision_audit.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9295-complete-cost
  title: 'Exp9295: Measure complete service costs and operation-matched hardware limits'
  phase: 4
  track: hardware
  priority: high
  requires_gpu: true
  max_turns: 50
  estimated_wall_time_min: 70
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9295_v790_complete_cost.json
  inference_substrate_class: model_load_no_generation
  MODEL_SPECS:
  - hf_id: unsloth/Qwen3.8-27B-GGUF
    quantization: Q4_K_M
  model: sonnet
  agent_type: claude
  gated_on:
  - upstream: exp9287-logit-runtime
    artifact_field: logit_runtime_ready_score
    op: ==
    value: 1
  prior_failures:
  - experiment_id: exp9281-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Exp9281 skipped in V789 because Exp9271 failed on five mechanical shard defects. Exp9284 fixes those defects so Exp9287 unblocks Exp9295.
    retire_if_same_verdict: true
  - experiment_id: exp9267-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9267 skipped in V788.
    retire_if_same_verdict: true
  - experiment_id: exp9239-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9239 skipped in V786.
    retire_if_same_verdict: true
  - experiment_id: exp9220-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9220 skipped in V784.
    retire_if_same_verdict: true
  - experiment_id: exp9206-complete-cost
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9295 gates on Exp9287 logit_runtime_ready_score==1.
    retire_if_same_verdict: true
  - experiment_id: exp9191-complete-cost
    verdict: blocked_upstream_retired
    addressed_by: Retain prior failure. Exp9295 times cold/warm raw-text forwards, durable updates, guards and recovery with honest Amdahl operation mapping.
    retire_if_same_verdict: true
  - experiment_id: exp9177-complete-cost
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9295 preserves KV260 k_max<=5, PolarFire CPU, and GateMate JTAG limits without repeated identical board probes.
    retire_if_same_verdict: true
  - experiment_id: exp9164-complete-cost
    verdict: 'GATE_BLOCK: upstream retired; no canonical honest_verdict artifact'
    addressed_by: Retain prior failure. Exp9295 maps measured component fractions against CPU, GPU and future KAN/Ising/thermodynamic/FPGA/TSU kernels.
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): versioned lineage continuation vs exp9281-complete-cost; complete-cost timing never executed because Exp9271 failed on five mechanical shard defects which Exp9284 fixes.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. Complete-service cost measurement skipped in V789 after Exp9271 failed on five mechanical shard defects. After Exp9287 qualifies frozen unsloth/Qwen3.8-27B-GGUF forwards on GPU0, Exp9295 times every eligible raw-text verification and durable continuous-learning service end-to-end and maps measured nonoverlapping component fractions to actual supported hardware operations (preserving KV260 k_max<=5, PolarFire CPU, GateMate JTAG blocker, and V789/V790 literature leads: 2611.20248 Logarithmic Thermodynamic Cost, 2611.08072 Coupled Ising Curvature, NoahBSchwartz/Optimal_KAN_Abstractions, d2k-daniel/KAN_Analysis, zachbe/digial-ising, 2512.12850 KANELÉ LUT-KAN FPGA, 2607.00170 Scaling Up Thermodynamic AI, 2610.03972 Ising Machines Review, 2609.15439 Online Local Thermodynamic Learning, 2611.17309 CRAM, and Extropic Z1/XTR-0).
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); openspec/change-proposals/research-roadmap-vNEXT.md; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/complete_cost_9150.py; python/carnot/reporting/online_methods_9132.py; research-hardware-wishlist.md; ops/known-issues.md
    TASK:
    Exp9295: Measure complete service costs and operation-matched hardware limits. Deliver results/experiment_9295_v790_complete_cost.json. Implement scripts/experiments/experiment_9295_v790_complete_cost.py using existing library seams. MODEL_SPECS: [{{"hf_id": "unsloth/Qwen3.8-27B-GGUF", "quantization": "Q4_K_M"}}]. Requested inference_substrate_class: model_load_no_generation. Use frozen Qwen teacher-forced forwards only; generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate exact required paths, hashes and gate fields (Exp9287 logit_runtime_ready_score==1). Resolve cached_current_model(gpu_index=0) for unsloth/Qwen3.8-27B-GGUF Q4_K_M, verify GPU0 lease, free VRAM, embedded tokenizer and CUDA offload. Pin model and llama.cpp hashes; leave GPU1 untouched. Missing resources write terminal blocked_no_run with gate_check_summary.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9295-V790 and SCENARIO-REPORT-9295-V790, extend specs first, and write failing controls before code.
    4. Inventory exact source, admission, static (Exp9292) and online (Exp9293) readiness. Measure each eligible service independently; scientific benefit is not a timing prerequisite. If no service is eligible, write terminal blocked evidence with exact gate_check_summary.
    5. Use original first 20 TEST qids / all 60 siblings, three fresh processes, and order seed 776108. Match scientific probabilities within atol 1e-5 / rtol 1e-4 and typed decisions exactly. Separate cold load, warm uncached raw-text verification, and cached-feature head timing, including tokenization, GPU forwards, transfers, float64 statistics, transforms, scores and serialization.
    6. For available online service, time initialization, proposals, all CAL guard scans, rejected updates, atomic write/fsync, acknowledgment, final drain, and E2E-020 recovery across all six arms. Preserve censored units and complete denominators.
    7. Map measured nonoverlapping component fractions to CPU, GPU, and future native/FPGA/TSU kernels. Compute Amdahl ceilings 1/(1-f) from actual measured fractions only (noting f>=0.99 for 100x and f>=0.90 for 10x; unknown fractions stay unknown). Preserve KV260 k_max<=5 Ising fabric boundary, PolarFire Linux CPU boundary, and GateMate unchanged physical/JTAG 0xffffffff blocker (no repeated identical probe). Record 2611.20248, 2611.08072, Optimal_KAN_Abstractions, KAN_Analysis, digial-ising, 2512.12850, 2607.00170, 2610.03972, 2609.15439, 2611.17309, and Extropic Z1/XTR-0 honestly as future operation-mapping leads only, never as local measurements or speedup claims.
    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/020/021 checks.
    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue or publish externally.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - cost_inventory_ready_score: integer 0/1; principle: Complete availability accounting survives upstream failure.
    - service_cost_ready_score: integer 0/1; principle: Whole raw-text service requires actual matched outputs and complete clocks.
    - adaptation_cost_ready_score: integer 0/1; principle: Durable guard and feedback work belongs in learning cost.
    - cost_rows: unit, arm, cold/warm boundary, component clocks, complete clock and censor reason; principle: A head-only speedup cannot stand in for end-to-end benefit.
    - hardware_operation_rows: actual supported operation, measured fraction, Amdahl ceiling or unavailable reason; principle: Hardware recommendations require matching work.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu CARNOT_FORCE_LIVE=1 .venv/bin/python -u scripts/experiments/experiment_9295_v790_complete_cost.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
- id: exp9296-capstone
  title: 'Exp9296: Reconcile fourteen V790 outcomes and exact continuation boundaries'
  phase: 4
  track: research
  priority: high
  requires_gpu: false
  max_turns: 30
  estimated_wall_time_min: 45
  per_unit_rows: true
  milestone: 2026.11.790
  deliverable: results/experiment_9296_v790_capstone.json
  inference_substrate_class: no_model_load
  MODEL_SPECS: []
  model: sonnet
  agent_type: claude
  prior_failures:
  - experiment_id: exp9282-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Unconditional reconciliation of fourteen NEW V790 outcomes (exp9283-exp9296), preserving V789 authenticated record (Exp9269 passed contract_ready_score=1, Exp9270 passed 775,834-file lossless corpus walk corpus_scan_ready_score=1, Exp9271 ran all 1,226 nodes and exposed five exact shard defects, Exp9272 passed Victris EPO trainer victris_trainer_ready_score=1, Exp9282 passed reconciliation_ready_score=1) and V790 new Exp9284 remediation + Exp9286 Victris ensemble self-play RSI.
    retire_if_same_verdict: true
  - experiment_id: exp9268-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 reconciles all fourteen V790 outcomes unconditionally without inventing verdicts for absent primaries.
    retire_if_same_verdict: true
  - experiment_id: exp9240-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 keeps missing_file, missing_field and observed zero distinct.
    retire_if_same_verdict: true
  - experiment_id: exp9221-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 preserves retired Exp9181/Exp9182 status and evaluates fresh V790 outcomes only.
    retire_if_same_verdict: true
  - experiment_id: exp9207-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 emits stable G1-G4 publication gate status via scripts/publication_gate.py --json.
    retire_if_same_verdict: true
  - experiment_id: exp9193-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 separates administrative completeness from scientific outcome and sets current_science_paper_ready=false for exposed development.
    retire_if_same_verdict: true
  - experiment_id: exp9179-capstone
    verdict: complete_blocked_declared_gate
    addressed_by: Retain prior failure. Exp9296 reconciles all fourteen V790 outcomes compactly (<10 MB primary JSON).
    retire_if_same_verdict: true
  operator_override: '2026-05-29 operator directive (standing): routine milestone transition vs exp9282-capstone; unconditional reconciliation of fourteen NEW V790 outcomes across V780-V789 isolated roots, five-defect validation remediation, full validation union, Victris ensemble self-play RSI, frozen Qwen forward collection, static/online learning, and complete costs.'
  prompt: |-
    CONTEXT:
    Work in {project_root} on {date}. Unconditionally reconcile all fourteen V790 tasks (Exp9283 through Exp9296) and preserve V789 authenticated record: Exp9269 passed contract_ready_score=1 and replay_authority_ready_score=1 across eight shards; Exp9270 passed corpus_scan_ready_score=1 across all 775,834 recursive JSON files; Exp9271 ran all 1,226 nodes and exposed five exact mechanical shard defects; Exp9272 passed victris_trainer_ready_score=1 with max_ms=1.3869 and arena_sim_installed=false; Exp9273-Exp9281 skipped at declared gates; Exp9282 passed reconciliation_ready_score=1. Administrative completeness stays separate from scientific benefit; no independent generalization is claimed for the exposed human panel.
    EXISTING CODE TO READ FIRST:
    research-references.md (V790 planning scan); openspec/change-proposals/research-roadmap-v789-preserved-20261121.md; openspec/change-proposals/research-roadmap-v789-queue-preserved-20261121.yaml; CLAUDE.md; CODEX.md; ops/north-star.md; ops/e2e-test-plan.md; ops/exclusion_manifest.yaml; openspec/change-proposals/research-roadmap-vNEXT.md; openspec/capabilities/research-reporting/spec.md; scripts/experiment_template.py; python/carnot/reporting/primary_publication.py; python/carnot/reporting/current_work_receipt.py; python/carnot/reporting/v789_capstone.py; python/carnot/reporting/v789_capstone_evidence.py; scripts/publication_gate.py; scripts/recurring_blocker_ledger.py; results/experiment_9269_v789_contract.json; results/experiment_9270_v789_corpus_prefilter.json; results/experiment_9271_v789_forward_qualification.json; results/experiment_9272_v789_victris_epo_trainer.json; results/experiment_9282_v789_capstone.json; research-roadmap.yaml
    TASK:
    Exp9296: Reconcile fourteen V790 outcomes and exact continuation boundaries. Deliver results/experiment_9296_v790_capstone.json. Implement scripts/experiments/experiment_9296_v790_capstone.py using existing library seams. MODEL_SPECS: []. Requested inference_substrate_class: no_model_load. Do not load an LLM; current_llm_invocations=0, generated_tokens=0.
    CONCRETE STEPS:
    1. Emit a flushed progress line at each phase boundary and before and after every model load, generation, benchmark or subprocess that can take minutes. Print inside long loops and supervise blocking calls with flushed heartbeats every 60 seconds. Keep every silence gap below 600 seconds. Write any file over about 200 lines in several tool calls of at most 200 lines; send a progress message between calls. Never use one huge tool call.
    2. PRECONDITIONS: authenticate both complete V790 contracts and all fourteen task outcomes in order (exp9283 through exp9296). Accept canonical primaries or explicitly identified scheduler skips; absent scientific primaries remain absent. No positive upstream gate applies to this unconditional capstone.
    3. Before implementation inspect callers with rg. Confirm REQ-REPORT-9296-V790 and SCENARIO-REPORT-9296-V790, extend specs first, and write failing controls before code.
    4. Preserve V789 history explicitly: Exp9269 passed contract_ready_score=1 and replay_authority_ready_score=1 (8/8 shards); Exp9270 passed corpus_scan_ready_score=1 across 775,834 files (9/9 checks, 6/6 mutations); Exp9271 ran 1,226 nodes and exposed five mechanical shard defects (forward_validation_ready_score=0); Exp9272 passed victris_trainer_ready_score=1 with arena_sim_installed=false; Exp9273-Exp9281 skipped; Exp9282 passed reconciliation_ready_score=1.
    5. Account for all fourteen V790 outcomes in exact order: isolated V780-V789 roots and compact 9-shard contract parity (Exp9283), five-defect validation shard remediation (Exp9284), complete 1,226+ node validation union (Exp9285), independent Victris K-head calibrated selector and self-play RSI tournament (Exp9286), frozen Qwen runtime and three shards (Exp9287-Exp9290), exact 900-answer admission (Exp9291), static five-arm energy decisions (Exp9292), six-arm continuous delayed learning with E2E-020 recovery plus Exp9225/Exp9244/partial-verification/stability-plasticity shadows (Exp9293), multi-lens decision audit with rare-error thermodynamic floor (Exp9294), and complete service costs with hardware operation limits (Exp9295). Keep primary JSON compact (<10 MB) by referencing bulky historical tables via hashed sidecars.
    6. Reduce the two original static bounds, seven original learning bounds, three CES ranking bounds, descriptive ambiguity/deferral/spline-support/conformal/CA-OCRC/partial-verification/stability-plasticity/rare-error branches, and Victris ensemble self-play or held-out outcome from independently eligible rows only. Keep missing_file, missing_field and observed zero distinct. External absence is terminal blocked, never partial.
    7. Recompute stable historical G1-G4 publication gates using scripts/publication_gate.py --json and report unmet_gates separately from current_science_paper_ready=false. Apply repeated-verdict retirement recommendations only to authenticated repeated failed scope without editing ops/exclusion_manifest.yaml directly.
    8. Run owned unit and child-process coverage at 100 percent statements with zero exclusions, scoped Ruff check/format, strict mypy, spec coverage, and private outside-checkout CLI E2E-018/021 checks.
    9. Stop measurement by 3300 seconds; reserve 1200 seconds for verification and 300 for publication within 4800 seconds. Recompute claims from rows. Run scripts/adversarial_verify.py and scripts/verdict_row_consistency_lint.py --strict with heartbeats; publish through primary_publication; reconcile openspec/, _bmad/traceability.md, ops/status.md and ops/changelog.md. Do not activate a queue, edit the exclusion manifest, publish externally or push.
    REQUIRED ARTIFACT FIELDS:
    - honest_verdict: complete_* for terminal outcomes; partial_* only for retryable owned work; principle: A terminal prefix must agree with its verdict class.
    - verdict_class: positive | circular_positive | null | blocked | disqualified | partial; principle: External absence, retirement or gate failure is blocked. Only unfinished owned work is partial.
    - gate_check_summary: check, upstream, path, sha256, artifact_field, op, expected, observed, passed; principle: Every blocked result names its failed operand; missing evidence differs from an observed zero.
    - preconditions_checked: resource, available and actual check receipt; principle: Unavailable resources cannot produce invented measurements.
    - rows: unit_id, qid/group, sibling, arm/condition, seed, absolute metrics, numerator, denominator, status, exclusion_reason, censor_reason; principle: All comparative headlines must be reproducible from their independent units.
    - sample_size_budget: intended, attempted, completed, failed, censored, effective_independent_groups; principle: Siblings and repeated retention do not multiply independent sample size.
    - verifier_is_oracle: boolean; principle: Reusing executable truth as the verifier requires circular_positive, not an independent verifier win.
    - claim_scope: exposure_scope, independent_generalization_score=0 and allowed claims; principle: Exposed development and fixtures cannot close the independent-verifier gaps.
    - MODEL_SPECS: actual requested list and invocation status; principle: An upstream model reference is not current model work.
    - inference_substrate_class: actual class and requested_inference_substrate_class; principle: Use blocked_no_run for refusal before loading; attempted loads remain attempted loads.
    - inference_substrate: operation-accurate work description; principle: Forward work, generation and cached CPU reduction have different evidence requirements.
    - model_invocation_counts: current_llm_invocations, loads attempted/completed/failed, forward calls, generated_tokens; principle: Counters must agree with actual operation-specific receipts.
    - duration_s: measured wall time; principle: No artificial sleeping or duration padding may satisfy a substrate floor.
    - random_seed: fixed before outcomes; principle: A frozen seed permits replay without favorable seed selection.
    - reproducibility_checksum: inputs and configuration digest; principle: Changed inputs cannot pass as the original experiment.
    - source_references: original producer paths, SHA256 and imported fields; principle: Historical evidence retains its original authority.
    - code_config_hashes: owned implementation, tests and configuration; principle: Validation qualifies the executed revision.
    - current_work_receipts: operation-specific records; principle: Historical receipts cannot certify current inference.
    - validation_receipts: commands, logs, exit codes and coverage references; principle: Self-reported passing checks do not establish readiness.
    - required_checks_passed: boolean; principle: Readiness requires every affected check.
    - acceptance_gates: fixed conditions, each with a principle annotation; principle: Outcome-dependent thresholds cannot manufacture success.
    - reconciliation_ready_score: integer 0/1; principle: Administrative completeness stays separate from scientific success.
    - outcome_rows: fourteen ordered task IDs with actual paths, classes and gate operands; principle: No blocked branch disappears from the milestone record.
    - publication_gates: historical G1-G4, unmet_gates and current_science_paper_ready=false; principle: Historical paper readiness cannot authorize a new exposed-panel claim.
    Run command: cd {project_root} && JAX_PLATFORMS=cpu .venv/bin/python -u scripts/experiments/experiment_9296_v790_capstone.py --date {date}
    Do NOT push. Do NOT modify scripts/research_conductor.py.
```
